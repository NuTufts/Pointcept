#!/usr/bin/env python3
"""
Merge split nu slices of the 2x2 slicer (post-processing of its saved queries, no retraining of the slicer).

  # fit the merge score on training files, scan the thresholds on other files
  python tools/dune2x2/merge_slices.py fit <queries.npz> [...] --scan <queries.npz> --model <merge_model.joblib>
  # slice quality before / after
  python tools/dune2x2/merge_slices.py eval <queries.npz> --model <merge_model.joblib>

Input: the queries npz of `larformer_chain.py --queries ... --queries-only`. Per spill:
  1. seeds = nu slices (p(nu) >= pnu_min, >= nmin points) without duplicates, in order of p(nu) (as the analyses do);
  2. every other query with p(no_object) < NOOBJ_MAX that adds >= NE_MIN points to a seed is a candidate piece. A
     boosted-tree score says whether those extra points belong to the seed's interaction. Its features (FEATURES) are
     sizes and overlap, class probabilities, the slicer's own mask logits of one query on the other's points, distances,
     the piece's axis relative to the seed and the walls, and the Stage 4 vertex of either (does the piece point to it);
  3. pairs are merged in order of score: above thr for pieces, above thr_seed for joining two seeds, which is the
     merge that can lose a separate interaction. A piece joins one group only.
"""
import argparse
import warnings

import numpy as np
from scipy.spatial import cKDTree

HI = np.array([64.0897522, 62.07600021, 64.53800201])
NOOBJ_MAX, NE_MIN = 0.8, 5
FEATURES = ("log_na", "log_nb", "log_ne", "ov_a", "ov_b", "pnu_a", "pnu_b", "pext_b", "pnoobj_b", "aff_ab", "aff_ba",
            "gap", "nclose", "med_dist", "linearity", "length", "wall_near", "wall_far", "impact", "modface_near",
            "impact10", "wall_min", "vmax_a", "vmax_b", "vtx_sep", "vtxa_piece", "vtxa_near", "vtxa_far", "vtxa_line",
            "vtxa_cos", "vtxb_seed", "wall_vtxa", "wall_vtxb")


def wall(p):
    return (HI - np.abs(p)).min(-1)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def spill(Q, s, qfirst):
    """(positions, true interaction, true origin, query masks, class probs, affinity) of spill s."""
    r = np.arange(qfirst[s], qfirst[s + 1])
    sl = slice(Q["sp_off"][s], Q["sp_off"][s + 1])
    n = sl.stop - sl.start
    M = np.zeros((len(r), n), bool)
    for a, q in enumerate(r):
        M[a, Q["q_mask"][Q["q_off"][q]:Q["q_off"][q + 1]]] = True
    A = Q["aff"][Q["aff_off"][s]:Q["aff_off"][s + 1]].reshape(len(r), len(r))
    return Q["pt_pos"][sl], Q["pt_inter"][sl], Q["pt_origin"][sl], M, Q["q_prob"][r], A


def seeds_of(M, P, pnu_min, nmin, max_overlap=0.5):
    """nu slices without duplicates, in order of p(nu) (same rule as ndlar.chain_io.unique_slices)."""
    N = M.sum(1)
    kept = []
    for a in np.argsort(-P[:, 0], kind="stable"):
        if P[a, 0] < pnu_min or N[a] < nmin:
            continue
        if not any((M[a] & M[b]).sum() > max_overlap * min(N[a], N[b]) for b in kept):
            kept.append(int(a))
    return kept


def pair_features(X, M, P, A, seeds, V, S):
    """(pairs [(seed, query)], feature matrix) of the candidate pieces of every seed. V, S: vertex and score
    of every query (NaN if none)."""
    N = M.sum(1)
    pairs, F = [], []
    for a in seeds:
        T = cKDTree(X[M[a]])
        d = T.query(X)[0]
        xa = X[M[a]]
        for b in range(len(M)):
            if b == a or P[b, 2] >= NOOBJ_MAX:
                continue
            e = M[b] & ~M[a]
            ne = int(e.sum())
            if ne < NE_MIN:
                continue
            ib = N[b] - ne
            xe, de = X[e], d[e]
            mu = xe.mean(0)
            x = xe - mu
            _, ev = np.linalg.eigh(x.T @ x)
            ax = ev[:, -1]
            t = x @ ax
            ends = mu + np.array([t.min(), t.max()])[:, None] * ax
            dd = T.query(ends)[0]
            near, far = ends[dd.argmin()], ends[1 - dd.argmin()]
            u = (near - far) / max(np.linalg.norm(near - far), 1e-9)
            v = xa - near
            al = v @ u
            imp = np.linalg.norm(v - al[:, None] * u, axis=1)[al > -2]  # seed points ahead of the piece's near end
            F.append((np.log(N[a]), np.log(N[b]), np.log(ne), ib / N[a], ib / N[b], P[a, 0], P[b, 0], P[b, 1], P[b, 2],
                      A[a, b], A[b, a], de.min(), (de < 3).sum(), np.median(de),
                      (t ** 2).sum() / max((x ** 2).sum(), 1e-9), np.ptp(t), wall(near), wall(far),
                      imp.min() if len(imp) else 50.0, min(abs(near[0]), abs(near[2])),
                      np.percentile(imp, 10) if len(imp) else 50.0, wall(xe).min(),
                      S[a], S[b], norm(V[a] - V[b]), np.min(norm(xe - V[a])), norm(near - V[a]), norm(far - V[a]),
                      norm((V[a] - mu) - ((V[a] - mu) @ ax) * ax), u @ (V[a] - near) / max(norm(V[a] - near), 1e-9),
                      T.query(V[b])[0] if np.isfinite(V[b]).all() else np.nan, wall(V[a]), wall(V[b])))
            pairs.append((a, b))
    return pairs, np.asarray(F, np.float32).reshape(-1, len(FEATURES))


def merge(M, P, seeds, pairs, score, thr, thr_seed=None):
    """[(mask, seed query, [merged queries])], one per group."""
    thr_seed = thr if thr_seed is None else thr_seed
    parent = {a: a for a in seeds}
    members = {a: [a] for a in seeds}
    used = {}

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for i in np.argsort(-score, kind="stable"):
        a, b = pairs[i]
        if score[i] < (thr_seed if b in parent else thr):
            continue
        ra = root(a)
        if b in parent:                 # another seed: join the two groups, the higher p(nu) one keeps its name
            rb = root(b)
            if ra != rb:
                if P[rb, 0] > P[ra, 0]:
                    ra, rb = rb, ra
                parent[rb] = ra
                members[ra] += members.pop(rb)
        elif b not in used:
            used[b] = ra
            members[ra].append(b)
    return [(M[m].any(0), a, m[1:]) for a, m in members.items()]


def majority(I, m):
    """(majority interaction of the points m, its share of the points); -1 = unlabelled."""
    c = np.bincount(I[m] + 1)
    return int(c.argmax()) - 1, c.max() / max(m.sum(), 1)


def table(Q, pnu_min, nmin):
    """Everything needed to fit and scan: per spill (seeds, pairs, features, label, extra points, seed is in-LAr nu)."""
    qf = np.searchsorted(Q["q_spill"], np.arange(len(Q["sp_file"]) + 1))
    out = []
    for s in range(len(qf) - 1):
        X, I, O, M, P, A = spill(Q, s, qf)
        sd = seeds_of(M, P, pnu_min, nmin)
        r = slice(qf[s], qf[s + 1])
        pairs, F = pair_features(X, M, P, A, sd, Q["q_vtx"][r], Q["q_vmax"][r])
        y, nu = [], []
        for a, b in pairs:
            k = majority(I, M[a])[0]
            y.append(k >= 0 and majority(I, M[b] & ~M[a])[0] == k)
            nu.append(k >= 0 and O[I == k][0] == 1)
        out.append((X, I, O, M, P, sd, pairs, F, np.array(y, bool), np.array(nu, bool)))
    return out


def quality(T, groups_of, min_pts=20):
    """Slice quality over all spills. groups_of(i, row of T) -> [(mask, seed, merged)]."""
    comp, pur, spl, lost, n_sl, n_ext, two = [], [], 0, 0, 0, 0, 0
    for i, t in enumerate(T):
        X, I, O, M, P = t[:5]
        G = groups_of(i, t)
        # group majority; exact duplicates of a larger group are dropped as downstream
        maj = [majority(I, g[0]) for g in G]
        n_sl += len(G)
        n_ext += sum(k < 0 or O[I == k][0] != 1 for k, _ in maj)
        nus = [k for k in np.unique(I[I >= 0]) if (I == k).sum() >= min_pts and O[I == k][0] == 1]
        for g in G:  # groups holding > 30 % (and >= 20 points) of two different nu interactions
            c = [((I == k) & g[0]).sum() / (I == k).sum() for k in nus if ((I == k) & g[0]).sum() >= 20]
            two += sum(x > 0.3 for x in c) >= 2
        for k in nus:
            m = [g[0] for g, (kk, _) in zip(G, maj) if kk == k]
            if not m:
                comp.append(0.0); pur.append(0.0)
                continue
            ov = [(x & (I == k)).sum() for x in m]
            j = int(np.argmax(ov))
            comp.append(ov[j] / (I == k).sum()); pur.append(ov[j] / m[j].sum())
            spl += len(m) > 1
    c, p = np.array(comp), np.array(pur)
    return (f"slices {n_sl} (external {n_ext}); nu {len(c)}: with a slice {np.mean(c > 0):.4f}, completeness mean "
            f"{c.mean():.4f}, < 0.8 {np.mean(c < .8):.4f}, < 0.95 {np.mean(c < .95):.4f}; purity (with slice) mean "
            f"{p[c > 0].mean():.4f}, < 0.8 {np.mean(p[c > 0] < .8):.4f}; both > 0.95 {np.mean((c > .95) & (p > .95)):.4f}, "
            f"both > 0.8 {np.mean((c > .8) & (p > .8)):.4f}; in 2+ slices {spl}; slices holding 2 nu {two}")


def new_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=500, max_leaf_nodes=24, learning_rate=0.05, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)


class Merger:
    """Used by larformer_chain.py. thr, thr_seed: None = the values saved with the model."""

    def __init__(self, path, thr=None, thr_seed=None):
        import joblib
        d = joblib.load(path)
        assert tuple(d["features"]) == FEATURES
        self.clf = d["clf"]
        self.thr = d["thr"] if thr is None else thr
        self.thr_seed = d["thr_seed"] if thr_seed is None else thr_seed

    def __call__(self, X, M, P, A, pnu_min, nmin, V, S):
        sd = seeds_of(M, P, pnu_min, nmin)
        pairs, F = pair_features(X, M, P, A, sd, V, S)
        sc = self.clf.predict_proba(F)[:, 1] if len(F) else np.zeros(0)
        return merge(M, P, sd, pairs, sc, self.thr, self.thr_seed)


def truth_groups(X, I, O, M, P, A, pnu_min, nmin, V, S):
    """Upper limit: the same merging with true labels as the score (pieces of true in-LAr nu seeds only)."""
    sd = seeds_of(M, P, pnu_min, nmin)
    pairs, _ = pair_features(X, M, P, A, sd, V, S)
    sc = [1.0 * ((k := majority(I, M[a])[0]) >= 0 and O[I == k][0] == 1 and majority(I, M[b] & ~M[a])[0] == k)
          for a, b in pairs]
    return merge(M, P, sd, pairs, np.array(sc), 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fit", "eval"])
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--scan", default="", help="fit: queries npz of the files the thresholds are scanned on")
    ap.add_argument("--model", required=True)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--thr-seed", type=float, default=0.9)
    ap.add_argument("--pnu-min", type=float, default=0.3)
    ap.add_argument("--nmin", type=int, default=30)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    import joblib
    if a.what == "fit":
        F, y = [], []
        for p in a.queries:
            for t in table(dict(np.load(p)), a.pnu_min, a.nmin):  # only pieces near true nu slices: what merging is for
                F.append(t[7][t[9]]); y.append(t[8][t[9]])
        F, y = np.concatenate(F), np.concatenate(y)
        print(f"fit on {len(y)} pairs, {y.sum()} of the same interaction", flush=True)
        clf = new_model().fit(F, y, sample_weight=np.exp(F[:, 2]) ** 0.5)  # weight: sqrt(extra points)
        joblib.dump(dict(clf=clf, thr=a.thr, thr_seed=a.thr_seed, features=FEATURES), a.model)
        print("saved", a.model)
        a.queries = [a.scan] if a.scan else []
        grid = [(t, u) for t in (0.4, 0.5, 0.6, 0.7, 0.8) for u in (0.5, 0.7, 0.8, 0.9)]
    else:
        d = joblib.load(a.model)
        clf, grid = d["clf"], [(d["thr"], d["thr_seed"])]
    for p in a.queries:
        T = table(dict(np.load(p)), a.pnu_min, a.nmin)
        print(f"== {p}: {len(T)} spills")
        print("no merging        :", quality(T, lambda i, t: [(t[3][k], k, []) for k in t[5]]))
        print("true-label merging:", quality(T, lambda i, t: merge(*t[3:7], (t[8] & t[9]) * 1.0, 0.5)), flush=True)
        sc = [clf.predict_proba(t[7])[:, 1] if len(t[7]) else np.zeros(0) for t in T]
        for t_, u_ in grid:
            print(f"pieces > {t_:.1f}, seeds > {u_:.1f}:", quality(T, lambda i, t: merge(*t[3:7], sc[i], t_, u_)),
                  flush=True)


if __name__ == "__main__":
    main()
