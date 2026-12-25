#!/usr/bin/env python3
"""Sizing the prototype-repulsion terms (2026-11-21): on training-mode batches (grad enabled, no optimizer step) the gradient
norm on the student mask-head prototype direction parameter from (a) the cell's own objective, (b) KoLeo on the prototype
matrix, (c) plain decorr (Barlow Twins) and (d) decorr hinge at m = 0.9 / 0.95, the decorr terms head-only (similarities
recomputed from detached up-cast features) and, for the hinge, also with the full graph. weight_x = g_obj / g_x is the
weight at which term x pulls on the prototypes as hard as the objective does.
    python3 lartpc/pretraining_studies/probe_orchestration/prototype_grad_ratio.py --run-dir <run> --weight <w> [--batch-size 16 --n-batches 3]"""
import argparse, copy, functools, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretext_val_loss import load_checkpoint, VAL_LIST  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--weight", default="model/model_last.pth")
ap.add_argument("--n-batches", type=int, default=3); ap.add_argument("--batch-size", type=int, default=16); ap.add_argument("--label", default=None)
ap.add_argument("--out", default="exp/probes/analysis/prototype_grad_ratio.jsonl")
args = ap.parse_args(); sys.path.insert(0, os.getcwd())
from pointcept.utils.config import Config
from pointcept.models import build_model
from pointcept.models.sonata.sonata_v1m1_base import Sonata
from pointcept.datasets import build_dataset, point_collate_fn
from pointcept.engines.defaults import worker_init_fn
run_dir = os.path.abspath(args.run_dir.rstrip("/")); run = os.path.basename(run_dir)
weight = args.weight if os.path.isabs(args.weight) else os.path.join(run_dir, args.weight)
cfg = Config.fromfile(os.path.join(run_dir, "config.py")); model = build_model(cfg.model).cuda(); ep, it = load_checkpoint(model, weight)
model.mask_size, model.mask_ratio, model.teacher_temp = model.mask_size_base, model.mask_ratio_base, model.teacher_temp_base
model.train()
head = model.student.mask_head
v = [p for n_, p in head.named_parameters() if n_.startswith("prototype.") and ("original1" in n_ or "weight_v" in n_)][0]
cap = {}
h1 = head.register_forward_pre_hook(lambda m, i: cap.__setitem__("inp", i[0].detach()))
h2 = head.register_forward_hook(lambda m, i, o: cap.__setitem__("sim", o))
dcfg = copy.deepcopy(cfg.data.train); dcfg.data_list_file, dcfg.loop = VAL_LIST, 1; dcfg.label_version = "asis"
ds = build_dataset(dcfg); idx = np.sort(np.random.RandomState(12345).choice(len(ds), 5000, replace=False))
loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=8,
                                     pin_memory=True, collate_fn=functools.partial(point_collate_fn, mix_prob=0),
                                     worker_init_fn=functools.partial(worker_init_fn, num_workers=8, rank=0, seed=0), drop_last=False)
def gnorm(loss):
    v.grad = None; loss.backward(retain_graph=True); g = float(v.grad.norm()); v.grad = None; return g
rows = []
for bi, d in enumerate(loader):
    if bi >= args.n_batches: break
    for k in d:
        if isinstance(d[k], torch.Tensor): d[k] = d[k].cuda(non_blocking=True)
    cap.clear()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        od = model(d)
    sim_full = cap["sim"].float()                                        # graph to features and prototypes
    with torch.no_grad():
        emb = torch.nn.functional.normalize(head.mlp(cap["inp"]).float(), dim=-1)
    sim_head = head.prototype(emb)                                       # graph to prototypes only
    r = dict(n_points=int(sim_full.shape[0]), loss_objective=float(od["loss"]),
             g_objective=gnorm(od["loss"]),
             g_koleo=gnorm(Sonata.prototype_repulsion_loss(head.prototype.weight, "koleo")),
             g_bt_head=gnorm(Sonata.prototype_decorrelation_loss(sim_head, 16384)),
             g_hinge90_head=gnorm(Sonata.prototype_decorrelation_loss(sim_head, 16384, margin=0.9)),
             g_hinge95_head=gnorm(Sonata.prototype_decorrelation_loss(sim_head, 16384, margin=0.95)),
             g_hinge90_full=gnorm(Sonata.prototype_decorrelation_loss(sim_full, 16384, margin=0.9)),
             v_koleo=float(Sonata.prototype_repulsion_loss(head.prototype.weight, "koleo")),
             v_bt_head=float(Sonata.prototype_decorrelation_loss(sim_head, 16384)),
             v_hinge90_head=float(Sonata.prototype_decorrelation_loss(sim_head, 16384, margin=0.9)),
             v_hinge95_head=float(Sonata.prototype_decorrelation_loss(sim_head, 16384, margin=0.95)))
    rows.append(r); del od, sim_full, sim_head; torch.cuda.empty_cache()
h1.remove(); h2.remove()
m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
res = dict(label=args.label or run, run_id=run, weight=os.path.relpath(weight, run_dir), epoch=ep, batch_size=args.batch_size, n_batches=len(rows), **m,
           w_equal=dict(koleo=m["g_objective"] / max(m["g_koleo"], 1e-30), bt_head=m["g_objective"] / max(m["g_bt_head"], 1e-30),
                        hinge90_head=m["g_objective"] / max(m["g_hinge90_head"], 1e-30), hinge95_head=m["g_objective"] / max(m["g_hinge95_head"], 1e-30),
                        hinge90_full=m["g_objective"] / max(m["g_hinge90_full"], 1e-30)))
print(json.dumps(res))
print(f"{res['label']:18s} obj loss {m['loss_objective']:.3f} |grad_v| obj {m['g_objective']:.3e} koleo {m['g_koleo']:.3e} bt_head {m['g_bt_head']:.3e} "
      f"h90_head {m['g_hinge90_head']:.3e} h95_head {m['g_hinge95_head']:.3e} h90_full {m['g_hinge90_full']:.3e} | values koleo {m['v_koleo']:.2f} bt {m['v_bt_head']:.1f} h90 {m['v_hinge90_head']:.3f} h95 {m['v_hinge95_head']:.3f} | "
      f"weight for equal pull: koleo {res['w_equal']['koleo']:.3g} bt {res['w_equal']['bt_head']:.3g} h90 {res['w_equal']['hinge90_head']:.3g} h95 {res['w_equal']['hinge95_head']:.3g} h90full {res['w_equal']['hinge90_full']:.3g}")
with open(args.out, "a") as f: f.write(json.dumps(res) + "\n")
