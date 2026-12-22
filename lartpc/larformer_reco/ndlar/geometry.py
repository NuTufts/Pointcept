"""DUNE 2x2 geometry helpers (cm, detector frame of the compact point files)."""
import numpy as np

HI = np.array([64.0897522, 62.07600021, 64.53800201])  # lar_bounds upper corner; the box is symmetric
GAP_X = 3.1   # |x| below this: uninstrumented gap between modules (no hits in MiniRun6.5)
GAP_Z = 2.4   # |z| below this: same, along the beam
GRID = 0.3    # hit dedup grid of all 2x2 LArFormer stages


def wall_dist(xyz):
    """Distance to the nearest OUTER face of the instrumented box (negative outside)."""
    return (HI - np.abs(np.atleast_2d(np.asarray(xyz, np.float64)))).min(1)


def in_gap(p):
    """Dead-region map for the fragment stitcher: True in the gaps between modules or outside the box."""
    a = np.abs(np.asarray(p, np.float64))
    return bool(a[0] < GAP_X or a[2] < GAP_Z or (a > HI).any())


def cell_keys(pos, grid=GRID):
    """int64 key of the dedup cell of each position (absolute grid, as NDLArLArFormerDataset)."""
    c = np.floor(np.asarray(pos, np.float32) / grid).astype(np.int64) + 1000
    return (c[:, 0] * 4000 + c[:, 1]) * 4000 + c[:, 2]
