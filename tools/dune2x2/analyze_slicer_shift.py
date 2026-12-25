#!/usr/bin/env python3
"""Paired comparison of slicer metrics between a nominal and a shifted sample (outputs of eval_slicer_shift.py).
Spills are matched on (file index, mc_event_id). Metrics are recomputed on the common spills, and the difference has
a bootstrap (over spills) standard error.   python analyze_slicer_shift.py <dir> <nominal> <shifted> [nu_class]"""
import sys
import numpy as np


def per_spill(z, nu):
    """Per-spill sufficient statistics, shape (N, 10)."""
    N = len(z["file_index"])
    e, iou, g, p = z["pair_event"], z["pair_iou"], z["pair_gt"], z["pair_pred"]
    isnu = g == nu
    S = np.zeros((N, 10))
    for c, w in enumerate([iou, np.ones_like(iou), iou * isnu, isnu, iou * ~isnu, ~isnu, (p == g) & isnu,
                           (p == g) & ~isnu]):
        np.add.at(S[:, c], e, w)
    S[:, 8], S[:, 9] = z["nu_q_hit"], z["nu_q"]
    return S


def metrics(S):
    s = S.sum(0)
    d = lambda a, b: a / max(b, 1e-9)  # noqa: E731
    return np.array([d(s[0], s[1]), d(s[2], s[3]), d(s[4], s[5]), d(s[6], s[3]), d(s[7], s[5]), d(s[8], s[9]),
                     d(s[6], s[9])])


NAMES = ["mask IoU (all)", "mask IoU nu", "mask IoU external", "nu class acc (efficiency)", "external class acc",
         "nu purity (evaluator)", "nu-tagged GT nu / nu queries"]


def main():
    d, a, b = sys.argv[1:4]
    nu = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    A, B = np.load(f"{d}/{a}.npz"), np.load(f"{d}/{b}.npz")
    ka = {(f, s): i for i, (f, s) in enumerate(zip(A["file_index"], A["mc_event_id"])) if s >= 0}
    pairs = np.array([(ka[(f, s)], j) for j, (f, s) in enumerate(zip(B["file_index"], B["mc_event_id"]))
                      if (f, s) in ka])
    SA, SB = per_spill(A, nu)[pairs[:, 0]], per_spill(B, nu)[pairs[:, 1]]
    ma, mb = metrics(SA), metrics(SB)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(300):
        r = rng.integers(0, len(pairs), len(pairs))
        bs.append(metrics(SB[r]) - metrics(SA[r]))
    se = np.std(bs, 0)
    print(f"{a} -> {b}: {len(pairs)} paired spills; hits {A['n_hits'][pairs[:, 0]].sum()} -> "
          f"{B['n_hits'][pairs[:, 1]].sum()}; GT slices {int(SA[:, 1].sum())} -> {int(SB[:, 1].sum())} "
          f"(nu {int(SA[:, 3].sum())} -> {int(SB[:, 3].sum())}); active queries/spill "
          f"{A['n_active'][pairs[:, 0]].mean():.2f} -> {B['n_active'][pairs[:, 1]].mean():.2f}")
    for n, x, y, s in zip(NAMES, ma, mb, se):
        print(f"  {n:30s} {x:.4f} -> {y:.4f}  delta {y - x:+.4f} +- {s:.4f}")


if __name__ == "__main__":
    main()
