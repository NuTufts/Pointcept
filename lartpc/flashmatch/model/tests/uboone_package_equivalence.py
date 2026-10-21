#!/usr/bin/env python3
"""
The pysbn_flashmodel MicroBooNE model, with the DL chain's Enhanced photon-library lookup
plugged in, must equal lartpc.flashmatch.model's (legacy-behaviour) MicroBooNE model
bit-for-bit (M3 check of docs/Standalone_Packages_Plan.md; also the M4 shim gate).

    PYTHONPATH=<repo>:<pysbn-flashmodel>/src:<pysbn-detinfo>/src \\
    PYSBN_DETINFO_PATH=/cluster/tufts/wongjiradlab/larbys/detinfo \\
    python lartpc/flashmatch/model/tests/uboone_package_equivalence.py     # last line: ALL IDENTICAL

Needs lartpc/flashmatch/data/photonlib_v6_70kV.npz (the Enhanced LUT) and the uboone
detinfo file (for the package model's geometry; its photon library is not read).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from lartpc.flashmatch import flash_chi2  # noqa: E402
from lartpc.flashmatch.model import make_flash_model as old_make  # noqa: E402
from pysbn_flashmodel import make_flash_model as new_make  # noqa: E402


def main():
    old = old_make("uboone", device="cpu")
    lookup = old.photonlib                       # legacy PhotonLibLookup (EnhancedExtraTPCVis, DL frame)
    new = new_make("uboone", frame="dl", visibility=lookup.visibility, efficiency=1.0,
                   v_drift_cm_per_us=flash_chi2.DRIFT_VELOCITY_CM_PER_US,
                   vis_dtype=lookup.vis_table.dtype, device="cpu")
    print("legacy model", type(old).__module__, type(old).__name__)
    print("legacy box", old.active_boxes[0])
    print("new box   ", [np.round(b, 6).tolist() for b in new.active_boxes[0]])
    ok = bool(np.allclose(np.asarray(old.active_boxes[0], np.float64), np.asarray(new.active_boxes[0], np.float64),
                          rtol=0, atol=1e-9))
    print("boxes equal", ok)
    rng = np.random.default_rng(1)
    pts = np.r_[rng.uniform([0, -116, 0], [256, 116, 1036], (4000, 3)),
                rng.uniform([-20, -130, -20], [280, 130, 1060], (500, 3))].astype(np.float32)
    q = rng.lognormal(5, 1, len(pts)).astype(np.float32)
    cid = rng.integers(0, 7, len(pts))
    a = None
    for t0 in (0.0, 3.2, -1.7, 400.0):
        for G in (1.0, 5.25 * 0.83):
            a = old.predict(pts, q, cid, 7, flash_t0_us=t0, light_yield=G)
            b = new.predict(pts, q, cid, 7, flash_t0_us=t0, light_yield=G)
            same = np.array_equal(a, b)
            ok &= same
            print(f"t0 {t0:6.1f} G {G:.4f}: identical {same}  max|d| {np.abs(a - b).max():.3g}  sum {a.sum():.6g}")
    obs = a[0] * 1.1 + 2
    same = old.chi2(a[0], obs, mask=(3, 9)) == new.chi2(a[0], obs, mask=(3, 9))
    ok &= same
    print("neyman identical", same)
    o1 = old.chi2_with_oob(pts, a[0], obs, 3.2, [0.1, 0.5, 1.0])
    o2 = new.chi2_with_oob(pts, a[0], obs, 3.2, [0.1, 0.5, 1.0])
    same = o1["n_oob"] == o2["n_oob"] and np.array_equal(o1["chi2"], o2["chi2"], equal_nan=True)
    ok &= same
    print("chi2_with_oob", o1["n_oob"], o2["n_oob"], same)
    print("ALL IDENTICAL" if ok else "DIFFERENCES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
