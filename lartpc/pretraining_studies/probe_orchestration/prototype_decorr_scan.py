#!/usr/bin/env python3
"""Usage-side prototype duplication of a Sonata checkpoint on held-out events (GPU): the student mask-head similarity
(n points x K) over N batches of the val list, the K x K correlation of its columns over points, and the Barlow-Twins-type
decorrelation value (Sonata.prototype_decorrelation_loss) that a 'decorr' prototype-repulsion cell would see.
Reports: decorr loss (16k-point subsample as in training, and over all pooled points), finite-sample floor (K-1)/n,
spectral effective rank of C (distinct USAGE directions), prototypes with a sibling at |C| > 0.9 / 0.99, column-std
quantiles (near-constant columns = prototypes that fire on nothing), and the KoLeo value of the prototype vectors.
    python3 lartpc/pretraining_studies/probe_orchestration/prototype_decorr_scan.py --run-dir <run> --weight <rel/abs> [--n-batches 8]
Appends one JSON line to exp/probes/analysis/prototype_decorr_scan.jsonl (git add -f)."""
import argparse, copy, functools, json, os, re, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretext_val_loss import load_checkpoint, VAL_LIST  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True); ap.add_argument("--weight", default="model/model_last.pth")
ap.add_argument("--list", default=VAL_LIST); ap.add_argument("--n-events", type=int, default=5000); ap.add_argument("--subset-seed", type=int, default=12345)
ap.add_argument("--batch-size", type=int, default=48); ap.add_argument("--n-batches", type=int, default=8); ap.add_argument("--num-workers", type=int, default=8)
ap.add_argument("--label", default=None); ap.add_argument("--out", default="exp/probes/analysis/prototype_decorr_scan.jsonl")
args = ap.parse_args()
sys.path.insert(0, os.getcwd())
from pointcept.utils.config import Config
from pointcept.utils.env import set_seed
from pointcept.models import build_model
from pointcept.models.sonata.sonata_v1m1_base import Sonata
from pointcept.datasets import build_dataset, point_collate_fn
from pointcept.engines.defaults import worker_init_fn

run_dir = os.path.abspath(args.run_dir.rstrip("/")); run = os.path.basename(run_dir)
weight = args.weight if os.path.isabs(args.weight) else os.path.join(run_dir, args.weight)
cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
model = build_model(cfg.model).cuda(); ep, it = load_checkpoint(model, weight)
model.mask_size, model.mask_ratio, model.teacher_temp = model.mask_size_base, model.mask_ratio_base, model.teacher_temp_base
model.eval()
sims = []
hk = model.student.mask_head.register_forward_hook(lambda m, i, o: sims.append(o.detach().float()))
dcfg = copy.deepcopy(cfg.data.train); dcfg.data_list_file, dcfg.loop = args.list, 1; dcfg.label_version = "asis"
ds = build_dataset(dcfg); n = len(ds)
idx = np.sort(np.random.RandomState(args.subset_seed).choice(n, args.n_events, replace=False)) if n > args.n_events else np.arange(n)
loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                                     num_workers=args.num_workers, pin_memory=True, collate_fn=functools.partial(point_collate_fn, mix_prob=0),
                                     worker_init_fn=functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=0), drop_last=False)
set_seed(0); t0 = time.time()
per_batch = []
with torch.no_grad():
    for bi, d in enumerate(loader):
        if bi >= args.n_batches: break
        for k in d:
            if isinstance(d[k], torch.Tensor): d[k] = d[k].cuda(non_blocking=True)
        sims.clear(); model(d)
        s = sims[0]   # (n_points, K) student mask-head similarities of the masked global views
        per_batch.append(dict(n=int(s.shape[0]), loss16k=float(Sonata.prototype_decorrelation_loss(s, 16384)), loss_all=float(Sonata.prototype_decorrelation_loss(s, 10**9))))
        sims_keep = s if bi == 0 else torch.cat([sims_keep, s[torch.randperm(s.shape[0], device=s.device)[:65536]]])
hk.remove()
x = sims_keep; K = x.shape[1]; npts = x.shape[0]
loss_pool, c = Sonata.prototype_decorrelation_loss(x, 10**9, return_corr=True)
off = c - torch.diag_embed(torch.diagonal(c)); amax = off.abs().max(dim=1).values
ev = torch.linalg.eigvalsh(c).clamp_min(0); p = ev / ev.sum(); erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()))
std = x.std(dim=0); q = lambda t, qs: [float(torch.quantile(t, qq)) for qq in qs]
w = [v for k_, v in model.student.mask_head.state_dict().items() if k_.startswith("prototype.") and ("original1" in k_ or "weight_v" in k_)][0]
kol = float(Sonata.prototype_repulsion_loss(w, "koleo"))
hinge = {f"m{m}": float((torch.nn.functional.relu(off.abs() - m) ** 2).sum() / K) for m in (0.9, 0.95, 0.99)}
rank_floor = K / erank - 1.0
res = dict(label=args.label or run, decorr_hinge=hinge, rank_floor=rank_floor, run_id=run, weight=os.path.relpath(weight, run_dir), epoch=ep, iter=it, n_points_pooled=npts, K=K,
           decorr_loss_16k_mean=float(np.mean([b["loss16k"] for b in per_batch])), decorr_loss_batch_all_mean=float(np.mean([b["loss_all"] for b in per_batch])),
           decorr_loss_pooled=float(loss_pool), floor_pooled=(K - 1) / npts, floor_16k=(K - 1) / 16384,
           corr_effective_rank=erank, frac_sibling_gt_0p9=float((amax > 0.9).float().mean()), frac_sibling_gt_0p99=float((amax > 0.99).float().mean()),
           abs_corr_max_quantiles=dict(zip(["q10", "q50", "q90"], q(amax, [0.1, 0.5, 0.9]))), col_std_quantiles=dict(zip(["q01", "q10", "q50", "q90"], q(std, [0.01, 0.1, 0.5, 0.9]))),
           koleo_prototypes=kol, seconds=time.time() - t0)
print(json.dumps(res))
print(f"{res['label']:22s} {res['weight']:40s} decorr 16k {res['decorr_loss_16k_mean']:7.2f} pooled {res['decorr_loss_pooled']:7.2f} (floor {res['floor_pooled']:.3f}) | "
      f"usage eff.rank {erank:6.1f} | sibling |C|>0.9 {res['frac_sibling_gt_0p9']:.3f} >0.99 {res['frac_sibling_gt_0p99']:.3f} | |C|max med {res['abs_corr_max_quantiles']['q50']:.3f} | "
      f"rank floor {rank_floor:6.1f} | hinge m0.9/0.95/0.99 {hinge['m0.9']:7.2f} {hinge['m0.95']:7.2f} {hinge['m0.99']:7.3f} | KoLeo {kol:.2f}")
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "a") as f: f.write(json.dumps(res) + "\n")
