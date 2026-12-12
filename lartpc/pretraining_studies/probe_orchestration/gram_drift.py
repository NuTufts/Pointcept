#!/usr/bin/env python3
"""Gram drift between two checkpoints of one Sonata run (2026-11-20, PI: sizing the Gram-anchoring weight).

For N held-out batches (val list, eval mode, no masking): the up-cast pre-head point features of the global views
from checkpoint A and checkpoint B, matched 1:1 by coordinate (same backbone geometry), and
    Sonata.gram_anchor_loss(F_A, F_B) = mean over clouds of || X_A X_Aᵀ - X_B X_Bᵀ ||²_F / n²
  = the mean squared difference of the within-cloud pairwise cosine similarities (what the anchoring term penalises).
Also reported: student-vs-teacher of A and of B (the term's value at the start of a branch, ~0), and A-teacher vs
B-teacher per batch. Output: json + a table w x drift for candidate weights.

usage (GPU, container):
  gram_drift.py --run-dir sonata/p5e/<run> --weight-a model/epoch_5.pth --weight-b model/epoch_10.pth
                [--n-batches 20] [--batch-size 48] [--out <json>]
"""
import argparse, copy, functools, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretext_val_loss import load_checkpoint, VAL_LIST  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--weight-a", required=True, help="relative to run-dir, or absolute")
    ap.add_argument("--weight-b", required=True)
    ap.add_argument("--list", default=VAL_LIST)
    ap.add_argument("--n-batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def upcast_feats(model, backbone, data_dict, Point):
    p = Point(feat=data_dict["global_feat"], coord=data_dict["global_coord"],
              origin_coord=data_dict["global_origin_coord"], offset=data_dict["global_offset"],
              grid_size=data_dict["grid_size"][0])
    return model.up_cast(backbone(p))


def main():
    args = parse()
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.engines.defaults import worker_init_fn
    from pointcept.models.sonata.sonata_v1m1_base import Point, Sonata

    run_dir = os.path.abspath(args.run_dir.rstrip("/"))
    wa = args.weight_a if os.path.isabs(args.weight_a) else os.path.join(run_dir, args.weight_a)
    wb = args.weight_b if os.path.isabs(args.weight_b) else os.path.join(run_dir, args.weight_b)
    cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
    models = []
    for w in (wa, wb):
        m = build_model(cfg.model).cuda()
        ep, it = load_checkpoint(m, w)
        m.eval()
        models.append(m)
        print(f"loaded {os.path.relpath(w, run_dir)} (epoch {ep}, iter {it})", flush=True)
    ma, mb = models
    dcfg = copy.deepcopy(cfg.data.train)
    dcfg.data_list_file, dcfg.loop = args.list, 1
    ds = build_dataset(dcfg)
    n_ev = args.n_batches * args.batch_size
    idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), min(n_ev, len(ds)), replace=False))
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=functools.partial(point_collate_fn, mix_prob=0), worker_init_fn=init_fn, drop_last=False)
    set_seed(args.seed)
    rec = dict(teacherA_vs_teacherB=[], studentA_vs_teacherA=[], studentB_vs_teacherB=[], studentA_vs_teacherB=[],
               n_points=[], n_clouds=[], match_frac=[])
    t0 = time.time()
    with torch.no_grad():
        for bi, d in enumerate(loader):
            for k, v in d.items():
                if isinstance(v, torch.Tensor):
                    d[k] = v.cuda(non_blocking=True)
            ta = upcast_feats(ma, ma.teacher.backbone, d, Point)
            tb = upcast_feats(mb, mb.teacher.backbone, d, Point)
            sa = upcast_feats(ma, ma.student.backbone, d, Point)
            sb = upcast_feats(mb, mb.student.backbone, d, Point)

            def gram(p, q):
                ix = ma.match_neighbour(p.origin_coord, p.offset, q.origin_coord, q.offset)
                return (Sonata.gram_anchor_loss(p.feat[ix[:, 0]], q.feat[ix[:, 1]], p.batch[ix[:, 0]]).item(),
                        ix.shape[0] / p.feat.shape[0])
            g, f = gram(ta, tb); rec["teacherA_vs_teacherB"].append(g); rec["match_frac"].append(f)
            rec["studentA_vs_teacherA"].append(gram(sa, ta)[0])
            rec["studentB_vs_teacherB"].append(gram(sb, tb)[0])
            rec["studentA_vs_teacherB"].append(gram(sa, tb)[0])
            rec["n_points"].append(int(ta.feat.shape[0])); rec["n_clouds"].append(int(len(ta.offset)))
            if bi % 5 == 0:
                print(f"batch {bi}: tA-tB {g:.3e}  sA-tA {rec['studentA_vs_teacherA'][-1]:.3e}  "
                      f"sB-tB {rec['studentB_vs_teacherB'][-1]:.3e}  pts/cloud {ta.feat.shape[0] / len(ta.offset):.0f}  "
                      f"match {f:.4f}  {time.time() - t0:.0f}s", flush=True)
    summ = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) for k, v in rec.items()}
    drift = summ["teacherA_vs_teacherB"]["mean"]
    out = dict(run_dir=run_dir, weight_a=wa, weight_b=wb, list=args.list, n_batches=len(rec["n_points"]),
               batch_size=args.batch_size, summary=summ, per_batch=rec,
               weight_table={str(w): w * drift for w in (1, 3, 10, 30, 100, 300)})
    print("\nsummary (mean +- sd over batches):")
    for k, v in summ.items():
        print(f"  {k:24s} {v['mean']:.4e} +- {v['sd']:.1e}")
    print("  w x drift(teacherA vs teacherB):", {w: f"{w * drift:.3f}" for w in (1, 3, 10, 30, 100, 300)})
    outp = args.out or os.path.join(run_dir, f"gram_drift_{os.path.basename(wa).split('.')[0]}_vs_{os.path.basename(wb).split('.')[0]}.json")
    json.dump(out, open(outp, "w"), indent=1)
    print("wrote", outp)


if __name__ == "__main__":
    main()
