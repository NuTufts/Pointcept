#!/usr/bin/env python3
"""Neutrino-tagging efficiency vs purity of a LArFormer slicer as a function of a cut on the nu class probability
(per-query outputs of eval_slicer_shift.py).  python scan_slicer_nu_threshold.py <dir>/<name>.npz [more.npz ...]
  efficiency: fraction of true nu slices whose matched query passes the cut
  purity (hits): of the queries passing the cut (non-empty mask), the fraction whose mask is mostly (>50%) true nu hits
  purity (any):  same, counting any overlap with a true nu slice (the training evaluator's definition)
A query passes when p(nu) > t and its mask has at least --min-hits hits. "argmax" is the default class decision."""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--nu-class", type=int, default=0)
ap.add_argument("--min-hits", type=int, default=1)
ap.add_argument("--out", default=None, help="save the curves to this .npz")
a = ap.parse_args()
T = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
out = {}
for f in a.files:
    z = np.load(f)
    p, nm, nh, gt = z["q_prob"], z["q_nmask"], z["q_nu_hits"], z["q_gt"]
    pnu = p[:, a.nu_class]
    ok = nm >= a.min_hits
    is_nu_gt = gt == a.nu_class
    n_nu = int(is_nu_gt.sum())
    n_spill = len(z["file_index"])

    def row(sel):
        s = sel & ok
        eff = (sel & is_nu_gt).sum() / max(n_nu, 1)
        n = max(int(s.sum()), 1)
        return eff, (nh[s] > 0.5 * nm[s]).sum() / n, (nh[s] > 0).sum() / n, s.sum() / n_spill

    print(f"\n{f}: {n_spill} spills, {n_nu} true nu slices")
    print("  cut        efficiency  purity(hits)  purity(any)  tagged/spill")
    e, ph, pa, r = row(p.argmax(1) == a.nu_class)
    print(f"  argmax       {e:.3f}       {ph:.3f}        {pa:.3f}       {r:.3f}")
    C = []
    for t in T:
        e, ph, pa, r = row(pnu > t)
        C.append((t, e, ph, pa, r))
        print(f"  p(nu)>{t:<5}  {e:.3f}       {ph:.3f}        {pa:.3f}       {r:.3f}")
    out[f] = np.array(C)
    fine = np.array([row(pnu > t)[:2] for t in np.linspace(0.005, 0.995, 199)])
    for target in (0.6, 0.7, 0.8, 0.9):
        i = np.where(fine[:, 0] >= target)[0]
        if len(i):
            print(f"  purity(hits) at efficiency >= {target}: {fine[i[-1], 1]:.3f}")
if a.out:
    np.savez(a.out, **{k.replace("/", "_"): v for k, v in out.items()})
