"""Empirical spatial extent of the pretraining crop and views on an event list.

Replays the TRAINING data pipeline of a pretraining config up to BiasedSphereCrop (GridSample -> crop of the
``point_max`` nearest points to a random point), then measures, for each crop, the diameter of the sphere that a
global view (scale 0.4..1.0 of the crop's points) and a local view (0.1..0.4) would cover around a random centre.

    python3 crop_extent.py --config configs/lartpc/p05/pretrain-sonata-p5e-sc1-lr8-mc-lm-416k.py \
        --event-list <list> --n-events 300 --out results/<set>/crop_extent.json
"""
import argparse, json, os, sys, numpy as np
p = argparse.ArgumentParser()
p.add_argument("--config", required=True); p.add_argument("--event-list", required=True); p.add_argument("--out", required=True)
p.add_argument("--n-events", type=int, default=300); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
from pointcept.utils.config import Config
from pointcept.datasets import build_dataset
cfg = Config.fromfile(a.config)
d = cfg.data.train; d.data_list_file = os.path.abspath(a.event_list)
keep = []
for t in d.transform:
    keep.append(t)
    if t["type"] == "BiasedSphereCrop": break
d.transform = keep
d.loop = 1
ds = build_dataset(d)
rng = np.random.default_rng(a.seed); np.random.seed(a.seed)
idx = rng.choice(len(ds), size=min(a.n_events, len(ds)), replace=False)
point_max = [t for t in keep if t["type"] == "BiasedSphereCrop"][0]["point_max"]
rec = dict(n=[], whole_event=[], crop_diam=[], bbox_diag=[], view=dict())
fracs = {"global_1.0": 1.0, "global_0.7": 0.7, "global_0.4": 0.4, "local_0.4": 0.4, "local_0.25": 0.25, "local_0.1": 0.1}
for k in fracs: rec["view"][k] = []
for n, i in enumerate(idx):
    c = np.asarray(ds[int(i)]["coord"], dtype=np.float64)
    N = len(c); rec["n"].append(N); rec["whole_event"].append(bool(N < point_max))
    cen = c[rng.integers(N)]; dist = np.sort(np.linalg.norm(c - cen, axis=1))
    rec["crop_diam"].append(float(2 * np.max(np.linalg.norm(c - c.mean(0), axis=1))))
    rec["bbox_diag"].append(float(np.linalg.norm(c.max(0) - c.min(0))))
    for k, f in fracs.items():
        kk = max(1, int(f * N)); rec["view"][k].append(float(2 * dist[kk - 1]))
    if n % 50 == 0: print(n, N, rec["crop_diam"][-1], flush=True)
q = lambda v: {str(p): float(np.percentile(v, p)) for p in (5, 16, 50, 84, 95)}
summary = dict(config=a.config, event_list=a.event_list, n_events=len(idx), point_max=point_max, frac_whole_event=float(np.mean(rec["whole_event"])),
               n_points=q(rec["n"]), crop_diam_cm=q(rec["crop_diam"]), bbox_diag_cm=q(rec["bbox_diag"]), view_diam_cm={k: q(v) for k, v in rec["view"].items()}, raw=rec)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(summary, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "raw"}, indent=1))
