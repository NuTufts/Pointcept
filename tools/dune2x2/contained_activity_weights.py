"""Truth-free 'contained activity' score per spill, for the P2 re-weighting ablation (plan §1.3).

A hit is 'interior' if it is > MARGIN cm from every face of the 2x2 module it sits in (modules split at x=0 and
z=0; outer box = lar_bounds). Hits are clustered by connectivity (radius LINK cm). A cluster with >= MIN_HITS hits,
all interior, is 'contained activity' (rock muons and other through-going tracks touch a face). Uses only hit
positions, so the same selection applies to real data.

Output: .npz with file paths, spill indices, n_hits, n_contained_clusters, n_contained_hits, and (if truth exists)
n_in_lar_nu for checking the proxy.
    python3 tools/dune2x2/contained_activity_weights.py --filelist <list> --out <npz> [--workers 4]
"""
import argparse, os, numpy as np, h5py
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DATA_ROOT = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2"
MARGIN, LINK, MIN_HITS = 5.0, 1.0, 100  # 100: 14 % of spills flagged, 45 % of them with an in-LAr nu (base 20 %)


def spill_score(xyz, hi):
    ax, ay, az = np.abs(xyz[:, 0]), np.abs(xyz[:, 1]), np.abs(xyz[:, 2])
    d = np.minimum.reduce([ax, hi[0] - ax, hi[1] - ay, az, hi[2] - az])
    interior = d > MARGIN
    if len(xyz) < MIN_HITS or interior.sum() < MIN_HITS:
        return 0, 0
    pairs = cKDTree(xyz).query_pairs(LINK, output_type="ndarray")
    n = len(xyz)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    size = np.bincount(lab, minlength=nc)
    allin = np.bincount(lab, weights=interior, minlength=nc) == size
    keep = allin & (size >= MIN_HITS)
    return int(keep.sum()), int(size[keep].sum())


def one_file(path):
    p = path if os.path.isabs(path) else os.path.join(DATA_ROOT, path)
    out = []
    with h5py.File(p, "r") as g:
        hi = np.asarray(g.attrs["lar_bounds"])[1]
        sp = g["spill"][:]
        h = g["hits"]
        x, y, z = h["x"][:], h["y"][:], h["z"][:]
    for i, s in enumerate(sp):
        a, n = int(s["hit_start"]), int(s["hit_count"])
        xyz = np.stack([x[a:a + n], y[a:a + n], z[a:a + n]], 1).astype(np.float64)
        nc, nh = spill_score(xyz, hi)
        out.append((path, i, n, nc, nh, int(s["n_in_lar_nu"]) if "n_in_lar_nu" in sp.dtype.names else -1))
    return out


def main():
    global MIN_HITS, MARGIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--every", type=int, default=1, help="use every N-th file (quick checks)")
    ap.add_argument("--min-hits", type=int, default=MIN_HITS)
    ap.add_argument("--margin", type=float, default=MARGIN)
    a = ap.parse_args()
    MIN_HITS, MARGIN = a.min_hits, a.margin
    files = [l.strip() for l in open(a.filelist) if l.strip()][::a.every]
    with Pool(a.workers) as pool:
        rows = [r for rr in pool.imap(one_file, files, chunksize=2) for r in rr]
    f, s, n, nc, nh, nu = map(np.array, zip(*rows))
    np.savez(a.out, path=f, spill=s, n_hits=n, n_contained_clusters=nc, n_contained_hits=nh, n_in_lar_nu=nu,
             margin=MARGIN, link=LINK, min_hits=MIN_HITS)
    m = n >= 50
    flag = nc > 0
    print(f"spills (>=50 hits) {m.sum()}  flagged {np.sum(flag & m)} ({np.mean(flag[m]):.3f})")
    if (nu >= 0).all():
        print(f"  P(in-LAr nu | flagged) = {np.mean(nu[flag & m] > 0):.3f}   P(in-LAr nu | not) = {np.mean(nu[~flag & m] > 0):.3f}"
              f"   recall of nu spills = {np.mean(flag[m & (nu > 0)]):.3f}")


if __name__ == "__main__":
    main()
