#!/usr/bin/env python3
"""Benchmark table across checkpoints (+ paired per-particle deltas vs a reference).
    compare_checkpoints.py results/<set>/*.json [--ref <json>] [--classes] [--readouts ridge,mlp,knn,input]"""
import argparse, glob, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--ref", default=""); ap.add_argument("--classes", action="store_true"); ap.add_argument("--readouts", default="ridge,input,mlp,knn")
a = ap.parse_args(); files = sorted(sum([glob.glob(f) for f in a.files], []))
def tag(r): m = r["meta"]; return f"{m['run'].split('-')[0]}@{int(m['img'][3:])/1e6:.2f}M"
rows = []
for f in files:
    r = json.load(open(f)); t = tag(r)
    for tn, by in r["targets"].items():
        for ro in a.readouts.split(","):
            d = by.get(ro, {}).get("test", {})
            for c, m in d.items():
                if c != "all" and not a.classes: continue
                if "rho_median" not in m: continue
                rows.append((t, tn, ro, c, m["rho_median"], m["rho_median_ci68"], m["frac_pos"], m["global_spearman"], m["n_particles"]))
    for key, ro in (("pairwise_endpoint", "features"), ("pairwise_endpoint_control", "coords")):
        for c, m in r.get(key, {}).items():
            if isinstance(m, dict) and (c == "all" or a.classes): rows.append((t, "which_end", ro, c, m["accuracy"], m["accuracy_ci68"], float("nan"), float("nan"), m["n_particles"]))
w = max(len(r[0]) for r in rows)
print(f"{'checkpoint':{w}s}  {'target':17s} {'readout':8s} {'class':9s} {'median rho / acc':18s} {'68% CI':16s} {'frac+':6s} {'global':7s} n")
for r in rows: print(f"{r[0]:{w}s}  {r[1]:17s} {r[2]:8s} {r[3]:9s} {r[4]:+.3f}{'':12s} [{r[5][0]:+.3f},{r[5][1]:+.3f}] {r[6]:6.2f} {r[7]:+7.3f} {r[8]}")
if a.ref:
    ref = np.load(a.ref.replace(".json", "_rhos.npz")); print(f"\npaired per-particle deltas vs {os.path.basename(a.ref)} (identical particles, test split):")
    for f in files:
        z = np.load(f.replace(".json", "_rhos.npz")); t = tag(json.load(open(f)))
        for k in sorted(ref.files):
            if not k.endswith("/rho") or k not in z.files: continue
            kp = k[:-4] + "/pid"; a_, b_ = ref[kp], z[kp]; common, ia, ib = np.intersect1d(a_, b_, return_indices=True)
            if len(common) < 20: continue
            d = z[k][ib] - ref[k][ia]; print(f"  {t:36s} {k[:-4]:40s} n={len(common):5d}  delta median rho = {np.median(d):+.3f}  (mean {d.mean():+.3f}, SE {d.std()/np.sqrt(len(d)):.3f})")
