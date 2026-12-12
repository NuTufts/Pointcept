#!/usr/bin/env python3
"""Zero-shot object discovery on Sonata point features with TokenCut-style normalised cuts, per checkpoint.

TokenCut (Wang et al. 2022; the unsupervised-object-discovery evaluation of DINO / DINOv3): a graph over tokens with
edge weight 1 where the feature cosine similarity exceeds tau and eps otherwise, bipartitioned by the sign of the
Fiedler vector of the normalised Laplacian (generalised eigenproblem (D - W) x = lambda D x, second-smallest
eigenvector). Here the tokens are the ~1 cm feature cells of one LArTPC event (the resolution the heads and the
probe read; see visualize_sonata_similarity.py extract), and because an event holds several particles the cut is
applied RECURSIVELY (MaskCut style): the foreground partition becomes object k, is removed from the graph, and the
cut is repeated until --max-objects, until a partition is smaller than --min-cells, or until the normalised-cut
value exceeds --ncut-max (no clear split left). Cells never cut out form the last cluster. The DEFAULT --mode
spectral runs k-way spectral clustering on the same affinity (k-means on the first k generalised eigenvectors, k
from the eigengap): on six val events (2026-11-20) it scored ARI 0.30-0.44 against the true instances where the
recursive bipartition scored 0.1-0.3 and fragmented tracks (a track is a chain in feature space, which a single
normalised cut splits in the middle). The edge threshold is a QUANTILE of the event's pairwise similarities
(--tau 0.8 = the top 20 % of pairs; --tau-mode absolute for TokenCut's fixed 0.2), because the similarity scale
differs between checkpoints. The features take the point coordinates as input channels, so part of every affinity
is positional: random init is not a flat baseline.

Scores against the true particle instances (track ids) and classes carried in the npz: adjusted Rand index (ARI),
cluster purity (fraction of cells whose cluster's majority instance is their own) and instance completeness (for
each true instance, the fraction of its cells in its largest cluster, weighted by instance size), plus the same
purity against the class labels. No labels are used by the clustering itself.

  python3 tools/viz/tokencut_sonata_features.py --npz exp/probes/analysis/simvis/ev8.npz --out exp/probes/analysis/simvis/ev8_tokencut.png
  python3 tools/viz/tokencut_sonata_features.py --npz exp/probes/analysis/simvis/ev*.npz --summary exp/probes/analysis/simvis/tokencut_summary.json
      (several files: per-event figures only with --out-dir; the summary averages the scores per checkpoint)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from visualize_sonata_similarity import SimData, CLASS_COLORS  # noqa: E402


# ------------------------------------------------------------------------------------------------ cells
def cells_of(data):
    """Feature cells of the event (shared by all models: same voxelisation, same pooling) with per-cell majority
    class / instance (over labelled points) and centroid."""
    cell_of, cell_xyz, rep = data._cells()
    n_cells = len(rep)
    maj_cls = np.full(n_cells, -1, np.int64)
    maj_inst = np.full(n_cells, -1, np.int64)
    maj_org = np.full(n_cells, -1, np.int64)
    for c in range(n_cells):
        pts = np.where(cell_of == c)[0]
        l = data.labels[pts]; l = l[l >= 0]
        if len(l):
            maj_cls[c] = np.bincount(l).argmax()
        i = data.instances[pts]; i = i[i >= 0]
        if len(i):
            u, cnt = np.unique(i, return_counts=True)
            maj_inst[c] = u[cnt.argmax()]
        if data.origin is not None:
            maj_org[c] = np.bincount(data.origin[pts]).argmax()
    feats = {m: data.feats[m][rep] for m in data.labels_of}
    return cell_of, cell_xyz, rep, maj_cls, maj_inst, maj_org, feats


# ------------------------------------------------------------------------------------------------ cuts
def affinity(f, tau, eps, tau_mode="percentile"):
    """TokenCut affinity: 1 where cos(f_i, f_j) > threshold, eps otherwise. tau_mode 'absolute' uses tau itself
    (TokenCut: 0.2 for DINO features); 'percentile' uses the tau-quantile of the off-diagonal similarities, so every
    checkpoint gets a graph of the same edge density (the similarity scale differs a lot between checkpoints:
    DOS ep5 median 0.23, uniform 15M median 0.38 on the same event)."""
    a = f @ f.T
    if tau_mode == "percentile":
        iu = np.triu_indices(len(f), 1)
        thr = float(np.quantile(a[iu], tau)) if len(iu[0]) else 0.0
    else:
        thr = tau
    w = np.where(a > thr, 1.0, eps)
    np.fill_diagonal(w, 1.0)
    return w


def fiedler(w):
    """Second-smallest generalised eigenvector of (D - W) x = lambda D x, and its normalised-cut value."""
    from scipy.linalg import eigh
    d = w.sum(1)
    lap = np.diag(d) - w
    vals, vecs = eigh(lap, np.diag(d), subset_by_index=[0, 1])
    x = vecs[:, 1]
    return x, float(vals[1])


def ncut_value(w, part):
    """Normalised cut of the bipartition part (bool array)."""
    a, b = part, ~part
    cut = w[a][:, b].sum()
    assoc_a, assoc_b = w[a].sum(), w[b].sum()
    if assoc_a == 0 or assoc_b == 0:
        return np.inf
    return float(cut / assoc_a + cut / assoc_b)


def tokencut_recursive(f, tau=0.8, eps=1e-5, max_objects=12, min_cells=8, ncut_max=0.8, tau_mode="percentile"):
    """Recursive TokenCut on features f (n x d, L2-normalised). Returns cluster id per cell (0..k-1; the cells never
    cut out share the last id) and a log of the cuts."""
    n = len(f)
    label = np.full(n, -1, np.int64)
    remaining = np.arange(n)
    log = []
    k = 0
    while k < max_objects and len(remaining) >= 2 * min_cells:
        w = affinity(f[remaining], tau, eps, tau_mode)
        x, lam = fiedler(w)
        part = x > 0  # TokenCut bipartitions the Fiedler vector at 0 ...
        if part.sum() == 0 or (~part).sum() == 0:
            part = x > x.mean()
        # ... and the foreground is the side holding the largest |x| (the most salient token)
        fg = part if part[np.argmax(np.abs(x))] else ~part
        nc = ncut_value(w, fg)
        if nc > ncut_max or fg.sum() < min_cells or (~fg).sum() < min_cells:
            log.append(dict(step=k, ncut=nc, n_fg=int(fg.sum()), n_rest=int((~fg).sum()), accepted=False))
            break
        label[remaining[fg]] = k
        log.append(dict(step=k, ncut=nc, n_fg=int(fg.sum()), n_rest=int((~fg).sum()), accepted=True))
        remaining = remaining[~fg]
        k += 1
    if len(remaining):
        label[remaining] = k
        k += 1
    return label, log


def spectral_kway(f, tau=0.8, eps=1e-5, max_objects=12, seed=0, tau_mode="percentile"):
    """k-way spectral clustering on the same affinity: k from the largest eigengap of the normalised Laplacian
    (2..max_objects), k-means on the first k generalised eigenvectors."""
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans
    w = affinity(f, tau, eps, tau_mode)
    d = w.sum(1)
    kmax = min(max_objects, len(f) - 1)
    vals, vecs = eigh(np.diag(d) - w, np.diag(d), subset_by_index=[0, kmax])
    gaps = np.diff(vals[: kmax + 1])
    k = int(np.argmax(gaps[1:]) + 2) if kmax >= 2 else 1  # gap after eigenvalue k -> k clusters
    emb = vecs[:, :k]
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    label = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb)
    return label, [dict(k=k, eigenvalues=[float(v) for v in vals[: kmax + 1]])]


# ------------------------------------------------------------------------------------------------ scores
def contingency(a, b):
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    m = np.zeros((len(ua), len(ub)), np.int64)
    np.add.at(m, (ia, ib), 1)
    return m


def adjusted_rand(a, b):
    m = contingency(a, b)
    comb = lambda x: x * (x - 1) / 2.0
    s_ij = comb(m).sum(); s_a = comb(m.sum(1)).sum(); s_b = comb(m.sum(0)).sum(); n = comb(m.sum())
    if n == 0:
        return float("nan")
    expected = s_a * s_b / n
    mx = 0.5 * (s_a + s_b)
    return float((s_ij - expected) / (mx - expected)) if mx != expected else 1.0


def purity(pred, truth):
    """fraction of cells whose cluster's majority truth label is their own."""
    m = contingency(pred, truth)
    return float(m.max(1).sum() / m.sum())


def completeness(pred, truth):
    """for each truth label, the fraction of its cells in its largest cluster; weighted by label size."""
    m = contingency(pred, truth)
    return float(m.max(0).sum() / m.sum())


def instance_silhouette(f, inst):
    """Clustering-free coherence of the features with the TRUE instances: mean silhouette of the cells under the
    cosine distance with the instance labels as the clustering (a = mean distance to own instance, b = min mean
    distance to another instance; s = (b - a) / max(a, b); +1 = every instance a tight, separated feature group,
    0 = instances indistinguishable in feature space). Singleton instances are skipped."""
    ok = inst >= 0
    f, inst = f[ok], inst[ok]
    u, idx = np.unique(inst, return_inverse=True)
    if len(u) < 2:
        return float("nan")
    dist = 1.0 - f @ f.T
    sums = np.zeros((len(f), len(u)))
    for k in range(len(u)):
        sums[:, k] = dist[:, idx == k].sum(1)
    cnt = np.bincount(idx, minlength=len(u)).astype(float)
    own = cnt[idx]
    keep = own > 1
    if not keep.any():
        return float("nan")
    a = sums[np.arange(len(f)), idx] / np.maximum(own - 1, 1)
    other = sums / cnt[None, :]
    other[np.arange(len(f)), idx] = np.inf
    b = other.min(1)
    sil = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    return float(sil[keep].mean())


ORIGIN_CODE = dict(neutrino=1, cosmic=2)


def score(pred, maj_inst, maj_cls, f=None, keep=None):
    """keep: optional boolean mask of the cells that enter the scores (e.g. neutrino-origin cells only); the
    clustering itself is always of the cells it was run on."""
    if keep is None:
        keep = np.ones(len(pred), bool)
    ok_i = (maj_inst >= 0) & keep
    ok_c = (maj_cls >= 0) & keep
    out = dict(n_clusters=int(len(np.unique(pred))), n_cells_scored=int(keep.sum()))
    if ok_i.sum() > 1:
        out.update(ari_instance=adjusted_rand(pred[ok_i], maj_inst[ok_i]), purity_instance=purity(pred[ok_i], maj_inst[ok_i]),
                   completeness_instance=completeness(pred[ok_i], maj_inst[ok_i]), n_instances=int(len(np.unique(maj_inst[ok_i]))))
    if ok_c.sum() > 1:
        out.update(ari_class=adjusted_rand(pred[ok_c], maj_cls[ok_c]), purity_class=purity(pred[ok_c], maj_cls[ok_c]))
    if f is not None:
        inst = np.where(keep, maj_inst, -1)
        out["silhouette_instance"] = instance_silhouette(f, inst) if (inst >= 0).sum() > 1 else float("nan")
    return out


# ------------------------------------------------------------------------------------------------ driver
def run_event(path, args):
    data = SimData(path)
    models = args.models.split(",") if args.models else data.labels_of
    cell_of, cell_xyz, rep, maj_cls, maj_inst, maj_org, feats = cells_of(data)
    n_all = len(rep)
    # --cluster-origin: run the clustering on that origin's cells only (others get cluster id -1 in the figure);
    # --score-origin: score (ARI / purity / completeness / silhouette) on that origin's cells only
    sub = np.ones(n_all, bool) if args.cluster_origin == "all" else maj_org == ORIGIN_CODE[args.cluster_origin]
    keep = np.ones(n_all, bool) if args.score_origin == "all" else maj_org == ORIGIN_CODE[args.score_origin]
    if data.origin is None and (args.cluster_origin != "all" or args.score_origin != "all"):
        raise RuntimeError(f"{path}: no origin field (run visualize_sonata_similarity.py merge-fields first)")
    counts = {k: int((maj_org == v).sum()) for k, v in ORIGIN_CODE.items()}
    res = dict(npz=path, entry=data.meta.get("entry"), n_points=int(data.n), n_cells=int(n_all), n_cells_clustered=int(sub.sum()),
               n_cells_scored=int(keep.sum()), cells_by_origin=counts,
               n_instances=int(len(np.unique(maj_inst[(maj_inst >= 0) & keep]))), mode=args.mode, tau=args.tau, tau_mode=args.tau_mode,
               cluster_origin=args.cluster_origin, score_origin=args.score_origin, models={})
    preds = {}
    for m in models:
        f = feats[m][sub]
        if args.mode == "recursive":
            pred_sub, log = tokencut_recursive(f, args.tau, args.eps, args.max_objects, args.min_cells, args.ncut_max, args.tau_mode)
        else:
            pred_sub, log = spectral_kway(f, args.tau, args.eps, args.max_objects, args.seed, args.tau_mode)
        pred = np.full(n_all, -1, np.int64)
        pred[sub] = pred_sub
        preds[m] = pred
        res["models"][m] = dict(score(pred[sub], maj_inst[sub], maj_cls[sub], feats[m][sub], keep[sub]), log=log)
    return data, models, cell_of, cell_xyz, maj_cls, maj_inst, preds, res


def draw_event(data, models, cell_of, cell_xyz, maj_cls, maj_inst, preds, res, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    ax_of = {"x": 0, "y": 1, "z": 2}
    h, v = ax_of[args.projection[0]], ax_of[args.projection[1]]
    axis_name = {0: "x drift (cm)", 1: "y (cm)", 2: "z beam (cm)"}
    ncol = 2 + len(models)
    ext = data.coords.max(0) - data.coords.min(0)
    ratio = max(ext[h], 1.0) / max(ext[v], 1.0)
    pw = min(max(3.0 * ratio ** 0.5, 4.5), 7.5); ph = max(pw / ratio, 1.8) + 0.7
    fig, axes = plt.subplots(ncol, 1, figsize=(pw + 1.5, ph * ncol + 0.5), squeeze=False, constrained_layout=True)
    axes = axes[:, 0]
    tab = plt.get_cmap("tab20")

    def panel(ax, ids, title, class_colors=False):
        ok = ids >= 0
        if (~ok).any():
            ax.scatter(data.coords[~ok, h], data.coords[~ok, v], c="#dddddd", s=args.marker_size * 0.6, linewidths=0, rasterized=True)
        if class_colors:
            cmap = ListedColormap([CLASS_COLORS[c % len(CLASS_COLORS)] for c in range(len(data.class_names))])
            norm = BoundaryNorm(np.arange(len(data.class_names) + 1) - 0.5, cmap.N)
            ax.scatter(data.coords[ok, h], data.coords[ok, v], c=ids[ok], cmap=cmap, norm=norm, s=args.marker_size,
                       linewidths=0, rasterized=True)
        else:
            _, inv = np.unique(ids[ok], return_inverse=True)
            ax.scatter(data.coords[ok, h], data.coords[ok, v], c=tab(inv % 20), s=args.marker_size, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=8); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
        ax.set_ylabel(axis_name[v], fontsize=7)

    panel(axes[0], data.instances, f"true particle instances ({res['n_instances']} with labelled cells; grey = unlabelled)")
    panel(axes[1], data.labels, "true classes", class_colors=True)
    present = sorted(set(int(l) for l in np.unique(data.labels) if l >= 0))
    axes[1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c % len(CLASS_COLORS)], label=data.class_name(c))
                            for c in present], fontsize=6, loc="best", ncol=2)
    for i, m in enumerate(models):
        s = res["models"][m]
        ids = preds[m][cell_of]
        t = (f"{m}: {s['n_clusters']} clusters\nvs true instances: ARI {s.get('ari_instance', float('nan')):.2f}, "
             f"purity {s.get('purity_instance', float('nan')):.2f}, completeness {s.get('completeness_instance', float('nan')):.2f}, "
             f"silhouette {s.get('silhouette_instance', float('nan')):.2f}; class purity {s.get('purity_class', float('nan')):.2f}")
        panel(axes[2 + i], ids, t)
    axes[-1].set_xlabel(axis_name[h], fontsize=7)
    fig.suptitle(f"Zero-shot clustering ({args.mode}, tau {args.tau:g} {args.tau_mode}) of feature cells\nevent {res['entry']} "
                 f"({res['n_points']:,} points, {res['n_cells']:,} cells), {args.projection.upper()} projection", fontsize=10)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--models", default=None, help="comma-separated subset / order of model labels")
    ap.add_argument("--mode", default="spectral", choices=["recursive", "spectral"],
                    help="spectral (default): k-way spectral clustering, k from the eigengap; recursive: TokenCut's recursive bipartition")
    ap.add_argument("--tau", type=float, default=0.8, help="edge threshold: quantile of the similarities (percentile mode) or a cosine value (absolute)")
    ap.add_argument("--tau-mode", default="percentile", choices=["percentile", "absolute"])
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--max-objects", type=int, default=12)
    ap.add_argument("--min-cells", type=int, default=8)
    ap.add_argument("--ncut-max", type=float, default=0.8, help="stop recursing when the best cut's NCut value exceeds this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster-origin", default="all", choices=["all", "neutrino", "cosmic"],
                    help="cluster only the cells of this true origin (needs the origin field in the npz)")
    ap.add_argument("--score-origin", default="all", choices=["all", "neutrino", "cosmic"],
                    help="score only the cells of this true origin (clustering unchanged)")
    ap.add_argument("--projection", default="zy", choices=["zy", "zx", "xy", "yz", "xz", "yx"])
    ap.add_argument("--marker-size", type=float, default=2.5)
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--out", default=None, help="figure path (single npz)")
    ap.add_argument("--out-dir", default=None, help="per-event figures <out-dir>/<npz stem>_tokencut.png (several npz)")
    ap.add_argument("--summary", default=None, help="json with per-event scores and per-model means")
    ap.add_argument("--paired-ref", default=None, help="model label: also report paired per-event differences of every other model vs it")
    args = ap.parse_args()

    all_res = []
    for path in args.npz:
        data, models, cell_of, cell_xyz, maj_cls, maj_inst, preds, res = run_event(path, args)
        all_res.append(res)
        out = args.out if (args.out and len(args.npz) == 1) else (
            os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + "_tokencut.png") if args.out_dir else None)
        if out:
            draw_event(data, models, cell_of, cell_xyz, maj_cls, maj_inst, preds, res, args, out)
            print(f"wrote {out}")
        cb = res["cells_by_origin"]
        print(f"event {res['entry']}: {res['n_cells']:,} cells ({cb['neutrino']:,} neutrino / {cb['cosmic']:,} cosmic), "
              f"{res['n_cells_clustered']:,} clustered, {res['n_cells_scored']:,} scored, {res['n_instances']} instances")
        for m in models:
            s = res["models"][m]
            print(f"  {m:>30s}: k {s['n_clusters']:2d}  ARI {s.get('ari_instance', float('nan')):.3f}  purity {s.get('purity_instance', float('nan')):.3f}"
                  f"  completeness {s.get('completeness_instance', float('nan')):.3f}  class-purity {s.get('purity_class', float('nan')):.3f}"
                  f"  silhouette {s.get('silhouette_instance', float('nan')):.3f}")
    if len(all_res) > 1 or args.summary:
        models = []  # union of model labels, in first-seen order (a file may lack some models)
        for r in all_res:
            models += [m for m in r["models"] if m not in models]
        keys = ["n_clusters", "ari_instance", "purity_instance", "completeness_instance", "purity_class", "silhouette_instance"]
        means, sems = {}, {}
        for m in models:
            vals = {k: np.array([r["models"][m].get(k, np.nan) for r in all_res if m in r["models"]], float) for k in keys}
            means[m] = {k: float(np.nanmean(v)) for k, v in vals.items()}
            means[m]["n_events"] = int(sum(m in r["models"] for r in all_res))
            sems[m] = {k: float(np.nanstd(v, ddof=1) / np.sqrt(max((~np.isnan(v)).sum(), 1))) for k, v in vals.items()}
        print(f"\nmean over {len(all_res)} events (+- SE of the mean):")
        for m in models:
            s, e = means[m], sems[m]
            print(f"  {m:>40s}: n {s['n_events']:3d}  k {s['n_clusters']:.1f}  ARI {s['ari_instance']:.3f}+-{e['ari_instance']:.3f}"
                  f"  purity {s['purity_instance']:.3f}  completeness {s['completeness_instance']:.3f}  class-purity {s['purity_class']:.3f}"
                  f"  silhouette {s['silhouette_instance']:.3f}+-{e['silhouette_instance']:.3f}")
        paired = {}
        if args.paired_ref:
            ref = args.paired_ref
            if ref not in models:
                raise SystemExit(f"--paired-ref {ref!r} not among the models: {models}")
            print(f"\npaired differences (model - {ref!r}) over the events that have both; SE from the per-event differences:")
            for m in models:
                if m == ref:
                    continue
                paired[m] = {}
                for k in ("ari_instance", "silhouette_instance", "purity_instance", "completeness_instance"):
                    d = np.array([r["models"][m].get(k, np.nan) - r["models"][ref].get(k, np.nan) for r in all_res
                                  if m in r["models"] and ref in r["models"]], float)
                    d = d[~np.isnan(d)]
                    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
                    paired[m][k] = dict(mean=float(d.mean()) if len(d) else float("nan"), se=se, n=int(len(d)),
                                        frac_positive=float((d > 0).mean()) if len(d) else float("nan"))
                a, si = paired[m]["ari_instance"], paired[m]["silhouette_instance"]
                print(f"  {m:>40s}: n {a['n']:3d}  dARI {a['mean']:+.3f}+-{a['se']:.3f} ({100 * a['frac_positive']:.0f} % >0)"
                      f"  dsilhouette {si['mean']:+.3f}+-{si['se']:.3f} ({100 * si['frac_positive']:.0f} % >0)")
        if args.summary:
            with open(args.summary, "w") as fh:
                json.dump(dict(args=vars(args), events=all_res, means=means, sems=sems, paired=paired), fh, indent=1)
            print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
