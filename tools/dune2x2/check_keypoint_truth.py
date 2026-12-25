#!/usr/bin/env python3
"""Check the keypoint / particle-end truth of the converted point files before Stage 4.
  python tools/dune2x2/check_keypoint_truth.py <filelist> [max files]
For keypoints of in-LAr nu interactions: counts per type, distance from the truth position to the nearest hit of the
same particle (or interaction, for the vertex), and how far a "snap to nearest own hit" label moves. Also the
primary / secondary composition of visible particles (from the trajectory parent links)."""
import sys
import h5py
import numpy as np

KP = ["nu_vertex", "track_start", "track_end", "shower", "michel", "delta"]
CLS = ["e", "gamma", "mu", "pi", "p", "other"]
files = [l.strip() for l in open(sys.argv[1]) if l.strip()]
files = files[: int(sys.argv[2])] if len(sys.argv) > 2 else files
D = {t: [] for t in range(6)}       # distance kp -> nearest own hit (vertex: nearest interaction hit)
NH = {t: [] for t in range(6)}      # hits of the owner
OUT = {t: 0 for t in range(6)}      # kp outside the LAr bounds
n_slice, per_slice = 0, []
prim = np.zeros((6, 4), int)        # class x (primary, pi0 photon/daughter of invisible primary, secondary, unknown)
vtx_gap = []
for f in files:
    with h5py.File(f, "r") as h:
        lo, hi = h.attrs["lar_bounds"]
        S, H, K, P, T, I = (h[k][:] for k in ("spill", "hits", "kp", "part", "traj", "inter"))
    for s in S:
        hs = H[s["hit_start"]:s["hit_start"] + s["hit_count"]]
        kp = K[s["kp_start"]:s["kp_start"] + s["kp_count"]]
        pt = P[s["part_start"]:s["part_start"] + s["part_count"]]
        tr = T[s["traj_start"]:s["traj_start"] + s["traj_count"]]
        it = I[s["inter_start"]:s["inter_start"] + s["inter_count"]]
        if not len(hs) or not len(it):
            continue
        xyz = np.stack([hs["x"], hs["y"], hs["z"]], 1)
        nu = np.nonzero(it["in_lar"] & (it["n_hits"] >= 20))[0]
        for k in nu:
            n_slice += 1
            kk = kp[kp["interaction"] == k]
            per_slice.append(np.bincount(kk["type"], minlength=6))
            hi_ = xyz[hs["interaction"] == k]
            for r in kk:
                t = int(r["type"])
                own = hi_ if t == 0 else xyz[hs["particle"] == r["particle"]]
                if t in (4, 5):
                    own = xyz[hs["interaction"] == k]   # michel/delta: no instance of their own in the part table
                OUT[t] += int((r["pos"] < lo).any() or (r["pos"] > hi).any())
                NH[t].append(len(own))
                D[t].append(np.sqrt(((own - r["pos"]) ** 2).sum(1).min()) if len(own) else np.nan)
            # primaries
            for j in np.nonzero((pt["interaction"] == k) & (pt["n_hits"] >= 3))[0]:
                r = int(pt["root_traj"][j]); c = int(pt["cls"][j])
                if r < 0 or r >= len(tr):
                    prim[c, 3] += 1; continue
                p = int(tr["parent"][r])
                if p < 0:
                    prim[c, 0] += 1
                elif int(tr["parent"][p]) < 0 and abs(int(tr["pdg"][p])) in (111, 130, 310, 3122, 3212, 221):
                    prim[c, 1] += 1
                else:
                    prim[c, 2] += 1
ps = np.array(per_slice)
print(f"{len(files)} files, {n_slice} in-LAr nu slices with >= 20 hits")
print("type          per slice  outside LAr   no own hits   dist to nearest own hit (cm): median  p90   >1cm   >3cm   >10cm")
for t in range(6):
    d = np.array(D[t]); n = len(d)
    if not n:
        continue
    nohit = np.isnan(d).mean(); d = d[~np.isnan(d)]
    print(f"{KP[t]:12s}  {ps[:, t].mean():8.2f}  {OUT[t] / n:10.3f}  {nohit:11.3f}   {np.median(d):24.2f}  "
          f"{np.percentile(d, 90):5.1f}  {(d > 1).mean():5.3f}  {(d > 3).mean():5.3f}  {(d > 10).mean():5.3f}")
print("\nvisible particles (>= 3 hits) in nu slices: primary | daughter of an invisible primary (pi0, K0, ...) | secondary")
for c in range(6):
    n = prim[c].sum()
    if n:
        print(f"  {CLS[c]:6s} n {n:6d}   {prim[c, 0] / n:.3f} | {prim[c, 1] / n:.3f} | {prim[c, 2] / n:.3f}" +
              (f" | unknown {prim[c, 3] / n:.3f}" if prim[c, 3] else ""))
