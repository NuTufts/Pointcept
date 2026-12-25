#!/usr/bin/env python3
"""Paired comparison of frozen-probe semseg between a nominal and a shifted sample (outputs of
eval_semseg_shift.py). Spills are matched on (file index, mc_event_id): the productions share edep-sim events.
Prints mIoU / accuracy on the common spills of both samples and the paired difference with a bootstrap (over
spills) standard error.   python analyze_semseg_shift.py <dir> <nominal> <shifted> [...]"""
import sys
import numpy as np

NAMES = ["e", "mu", "pi", "p", "gamma", "michel", "delta", "led"]


def miou(c):
    c = c.sum(0).astype(np.float64)
    iou = np.diag(c) / np.maximum(c.sum(0) + c.sum(1) - np.diag(c), 1)
    return iou.mean(), np.diag(c).sum() / max(c.sum(), 1), iou


def main():
    d, nom = sys.argv[1], sys.argv[2]
    a = np.load(f"{d}/{nom}.npz")
    ka = {(f, s): i for i, (f, s) in enumerate(zip(a["file_index"], a["mc_event_id"])) if s >= 0}
    rng = np.random.default_rng(0)
    for name in sys.argv[3:]:
        b = np.load(f"{d}/{name}.npz")
        pairs = [(ka[(f, s)], j) for j, (f, s) in enumerate(zip(b["file_index"], b["mc_event_id"])) if (f, s) in ka]
        ia, ib = np.array(pairs).T
        ca, cb = a["conf"][ia], b["conf"][ib]
        ma, aa, ua = miou(ca); mb, ab, ub = miou(cb)
        boot = []
        for _ in range(300):
            r = rng.integers(0, len(ia), len(ia))
            boot.append((miou(cb[r])[0] - miou(ca[r])[0], miou(cb[r])[1] - miou(ca[r])[1]))
        se = np.std(boot, 0)
        print(f"{nom} -> {name}: {len(ia)} paired spills ({len(b['spill'])} in shifted, {len(a['spill'])} in nominal)")
        print(f"  hits with labels: {ca.sum():d} -> {cb.sum():d} ({cb.sum() / ca.sum() - 1:+.1%})")
        print(f"  mIoU {ma:.4f} -> {mb:.4f}  delta {mb - ma:+.4f} +- {se[0]:.4f}")
        print(f"  acc  {aa:.4f} -> {ab:.4f}  delta {ab - aa:+.4f} +- {se[1]:.4f}")
        print("  per-class IoU delta: " + "  ".join(f"{n} {y - x:+.3f}" for n, x, y in zip(NAMES, ua, ub)))


if __name__ == "__main__":
    main()
