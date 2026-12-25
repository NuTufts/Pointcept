#!/usr/bin/env python3
"""Charge response of two productions on the same simulated spills (shift study): pairs spills on
(file index, mc_event_id) and trajectories on traj_id, and reports hit-level and trajectory-level charge ratios.
  python tools/dune2x2/compare_charge_62_65.py <nominal filelist> <shifted filelist> [max files]"""
import re
import sys
import numpy as np
import h5py

NAMES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led", "other"]


def fidx(p):
    return int(re.findall(r"\.(\d{7})\.", p.split("/")[-1])[-1])


def load(path):
    with h5py.File(path, "r") as f:
        return f["spill"][:], f["hits"][:], f["traj"][:]


def main():
    A = {fidx(p): p for p in open(sys.argv[1]).read().split()}
    B = {fidx(p): p for p in open(sys.argv[2]).read().split()}
    keys = sorted(set(A) & set(B))[: int(sys.argv[3]) if len(sys.argv) > 3 else None]
    hq = {0: [[] for _ in NAMES], 1: [[] for _ in NAMES]}  # hit Q by class
    rows = []  # per matched trajectory: cls, nA, nB, QA, QB
    sp = []  # per paired spill: nA, nB, QA, QB
    for k in keys:
        (sa, ha, ta), (sb, hb, tb) = load(A[k]), load(B[k])
        mb = {int(m): j for j, m in enumerate(sb["mc_event_id"])}
        for i, m in enumerate(sa["mc_event_id"]):
            j = mb.get(int(m))
            if j is None:
                continue
            out = []
            for s, h, t, r in ((sa, ha, ta, i), (sb, hb, tb, j)):
                hh = h[s["hit_start"][r]: s["hit_start"][r] + s["hit_count"][r]]
                tt = t[s["traj_start"][r]: s["traj_start"][r] + s["traj_count"][r]]
                ok = hh["traj"] >= 0
                n = np.bincount(hh["traj"][ok], minlength=len(tt))
                q = np.bincount(hh["traj"][ok], weights=hh["Q"][ok] * hh["frac"][ok], minlength=len(tt))
                out.append((hh, tt, n, q))
            (hA, tA, nA, qA), (hB, tB, nB, qB) = out
            if min(len(hA), len(hB)) < 50:
                continue
            sp.append((len(hA), len(hB), hA["Q"].sum(), hB["Q"].sum()))
            for w, hh in ((0, hA), (1, hB)):
                for c in range(len(NAMES)):
                    hq[w][c].append(hh["Q"][hh["sem8"] == c])
            ib = {int(x): n for n, x in enumerate(tB["traj_id"])}
            for a_, x in enumerate(tA["traj_id"]):
                b_ = ib.get(int(x))
                if b_ is not None and nA[a_] >= 10 and nB[b_] >= 10:
                    rows.append((tA["sem8"][a_], nA[a_], nB[b_], qA[a_], qB[b_], tA["edep"][a_]))
    sp, rows = np.array(sp, float), np.array(rows, float)
    print(f"{len(keys)} file pairs, {len(sp)} paired spills, {len(rows)} matched trajectories (>=10 hits both)")
    print(f"spill: hits ratio {sp[:, 1].sum() / sp[:, 0].sum():.3f}  sumQ ratio {sp[:, 3].sum() / sp[:, 2].sum():.3f}  "
          f"Q/hit ratio {(sp[:, 3].sum() / sp[:, 1].sum()) / (sp[:, 2].sum() / sp[:, 0].sum()):.3f}")
    pc = [5, 25, 50, 75, 95]
    print("hit Q percentiles", pc, " nominal | shifted | ratio")
    for c, nm in enumerate(NAMES + ["ALL"]):
        a = np.concatenate(hq[0][c] if c < len(NAMES) else [x for l in hq[0] for x in l])
        b = np.concatenate(hq[1][c] if c < len(NAMES) else [x for l in hq[1] for x in l])
        if len(a) < 100:
            continue
        pa, pb = np.percentile(a, pc), np.percentile(b, pc)
        print(f"  {nm:9s} n {len(a):9d} {len(b):9d} | " + " ".join(f"{x:6.1f}" for x in pa) + " | "
              + " ".join(f"{x:6.1f}" for x in pb) + " | " + " ".join(f"{x:5.2f}" for x in pb / pa)
              + f" | mean {a.mean():.2f} {b.mean():.2f} ({b.mean() / a.mean():.3f})")
    print("matched trajectories: ratio shifted/nominal, median [16%, 84%] of per-trajectory ratios")
    for c, nm in enumerate(NAMES + ["ALL"]):
        r = rows[rows[:, 0] == c] if c < len(NAMES) else rows
        if len(r) < 50:
            continue
        f = lambda x: "{:.3f} [{:.3f}, {:.3f}]".format(*np.percentile(x, [50, 16, 84]))  # noqa: E731
        print(f"  {nm:9s} n {len(r):7d}  nhits {f(r[:, 2] / r[:, 1])}  sumQ {f(r[:, 4] / r[:, 3])}  "
              f"Q/hit {f((r[:, 4] / r[:, 2]) / (r[:, 3] / r[:, 1]))}  total sumQ ratio {r[:, 4].sum() / r[:, 3].sum():.3f}")


if __name__ == "__main__":
    main()
