#!/usr/bin/env python3
"""Fit the 2x2 calorimetric scale (MeV per ke- of summed hit charge) per particle class on TRUE nu particles.

Uses particles whose hits and true trajectory end stay > 5 cm from the outer faces. The scale is the median of
KE / sumQ in a KE window where most of the energy is deposited by the particle itself (pions and protons above it
re-interact). Run on the TRAIN file list:

  python -m lartpc.larformer_reco.ndlar.fit_calib --list <train filelist> --max-files 200
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np

from .geometry import wall_dist
from .inputs import CLASS_NAMES, truth_slices
from .reco import CALIB

WINDOW = dict(e=(10, 300), gamma=(30, 300), mu=(30, 300), pi=(30, 100), p=(30, 200))


def one(path):
    out = []
    for S in truth_slices(path):
        t = S.truth["part"]
        ix = {r: j for j, r in enumerate(t["row"])}
        for i in S.insts:
            j = ix[i.inst_idx]
            if len(i.hits) >= 5 and wall_dist(S.pos[i.hits]).min() > 5 and wall_dist(t["traj_end"][j])[0] > 5:
                out.append((i.cls, t["ke"][j], S.q[i.hits].sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--max-files", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=CALIB)
    a = ap.parse_args()
    files = [x.strip() for x in open(a.list) if x.strip()][:a.max_files]
    with Pool(a.workers) as pool:
        r = np.array(sum(pool.map(one, files), []))
    cal, n = {}, {}
    for c, name in enumerate(CLASS_NAMES):
        if name not in WINDOW:
            continue
        lo, hi = WINDOW[name]
        m = (r[:, 0] == c) & (r[:, 1] >= lo) & (r[:, 1] < hi) & (r[:, 2] > 0)
        cal[name], n[name] = float(np.median(r[m, 1] / r[m, 2])), int(m.sum())
    cal["other"] = cal["p"]
    json.dump(dict(mev_per_ke=cal, n=n, window_mev=WINDOW, list=a.list, n_files=len(files)), open(a.out, "w"), indent=1)
    print(cal, n)


if __name__ == "__main__":
    main()
