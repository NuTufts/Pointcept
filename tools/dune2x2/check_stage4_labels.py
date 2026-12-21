#!/usr/bin/env python3
"""Sanity check of the Stage-4 labels as the dataset emits them (true nu slices).
  python tools/dune2x2/check_stage4_labels.py <stage3 run config.py> <filelist> [n samples]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402

KP = ["nu_vertex", "track_start", "track_end", "shower", "michel", "delta"]
CLS = ["e", "gamma", "mu", "pi", "p", "other"]
cfg = default_config_parser(sys.argv[1], None)
d = dict(cfg.data.val); d.update(split="val", data_list_file=sys.argv[2], emit_keypoints=True)
ds = build_dataset(d)
N = min(int(sys.argv[3]) if len(sys.argv) > 3 else 600, len(ds.data_list))
S = ds.lf_scale
rng = np.random.default_rng(0)
cnt = np.zeros((N, 6)); snap = {t: [] for t in range(6)}; lit = np.zeros((N, 6)); nh = np.zeros(N)
P = []   # cls, has_end, has_root, length, d(start,vertex), d(end,vertex), nhits
for n, i in enumerate(sorted(rng.choice(len(ds.data_list), N, replace=False))):
    x = ds.get_data(int(i))
    t = x["mckeypoints_type"]; nh[n] = len(x["coord"])
    cnt[n] = np.bincount(t, minlength=6)
    dd = np.linalg.norm(x["mckeypoints_pos_cm"] - x["mckeypoints_truepos_cm"], axis=1)
    for k in range(6):
        snap[k] += dd[t == k].tolist()
    lit[n] = (x["kpscores"] > 0.5).sum(0)
    assert x["kpscores"].shape == (len(x["coord"]), 6) and x["kpoffsets"].shape == (len(x["coord"]), 6, 3)
    # offsets must point from the hit to the labelled keypoint in normalised coordinates
    for k in range(6):
        m = x["kpscores"][:, k] > 0.5
        if m.any():
            tgt = x["coord_norm"][m] + x["kpoffsets"][m, k]
            kp = x["mckeypoints_pos_norm"][t == k]
            assert np.abs(tgt[:, None] - kp[None]).sum(-1).min(1).max() < 1e-3, "offset/keypoint mismatch"
    v = x["nu_vertex_coord_norm"]
    for g in x["gt_instances"]:
        a, b = g["start_coord_norm"] * S, g["end_coord_norm"] * S
        dv = (np.linalg.norm(a - v[0] * S), np.linalg.norm(b - v[0] * S)) if len(v) else (np.nan, np.nan)
        P.append((g["class_id"], g["has_end"], g["has_root_hits"], np.linalg.norm(a - b), dv[0], dv[1],
                  len(g["truth_indices"])))
P = np.array(P, float)
print(f"{N} true nu slices, median {np.median(nh):.0f} hits")
print("type          per slice   slices with >=1   snap distance cm: median  p90  >3cm    hits with score>0.5 per slice")
for k in range(6):
    s = np.array(snap[k]) if snap[k] else np.zeros(1)
    print(f"{KP[k]:12s} {cnt[:, k].mean():8.2f}   {(cnt[:, k] > 0).mean():10.3f}        {np.median(s):12.2f} "
          f"{np.percentile(s, 90):5.1f}  {(s > 3).mean():.3f}   {lit[:, k].mean():14.1f}")
print("\nparticle instances: n | root has hits | has end label | median length cm | start nearer the nu vertex than end "
      "(length > 5 cm, labelled end)")
for c in range(6):
    m = P[:, 0] == c
    if not m.any():
        continue
    l = m & (P[:, 1] > 0) & (P[:, 3] > 5)
    print(f"  {CLS[c]:6s} {m.sum():5d} | {P[m, 2].mean():.3f} | {P[m, 1].mean():.3f} | {np.median(P[m, 3]):6.1f} | "
          + (f"{(P[l, 4] < P[l, 5]).mean():.3f} (n {l.sum()})" if l.any() else "n/a"))
