"""Truth-free 'contained activity' selection for 2x2 spills (plan §1.3).

A hit is interior if it is > margin cm from every face of the module it sits in (the four modules meet at x=0
and z=0; the outer box is the file's lar_bounds). Hits are clustered by connectivity (link radius). A cluster with
>= min_hits hits, all interior, is contained activity; rock muons and other through-going tracks touch a face.
Only hit positions are used, so the same selection applies to real data.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MARGIN, LINK, MIN_HITS = 5.0, 1.0, 100


def contained_hit_mask(xyz, hi, margin=MARGIN, link=LINK, min_hits=MIN_HITS):
    """xyz (N,3) cm, hi = upper corner of lar_bounds. Returns bool (N,): hit is in a contained cluster."""
    n = len(xyz)
    out = np.zeros(n, bool)
    if n < min_hits:
        return out
    xyz = np.asarray(xyz, np.float64)
    ax, ay, az = np.abs(xyz[:, 0]), np.abs(xyz[:, 1]), np.abs(xyz[:, 2])
    interior = np.minimum.reduce([ax, hi[0] - ax, hi[1] - ay, az, hi[2] - az]) > margin
    if interior.sum() < min_hits:
        return out
    pairs = cKDTree(xyz).query_pairs(link, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    size = np.bincount(lab, minlength=nc)
    keep = (np.bincount(lab, weights=interior, minlength=nc) == size) & (size >= min_hits)
    return keep[lab]


def spill_score(xyz, hi, **kw):
    """(number of contained clusters is not needed downstream: returns (flag as 0/1 count proxy, n contained hits))."""
    m = contained_hit_mask(xyz, hi, **kw)
    return int(m.any()), int(m.sum())
