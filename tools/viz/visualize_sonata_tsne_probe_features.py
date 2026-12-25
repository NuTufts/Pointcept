#!/usr/bin/env python3
"""t-SNE of frozen Sonata features, read from a physics-probes feature cache (the maintained extraction path).

Replaces the extraction front-ends of visualize_sonata_tsne*.py (see the note at the top of those files): the features
are the ones the linear probe reads (backbone + up_cast, whole events, cosmics kept, the probe config's input
normalisation), written by

    lartpc/pretraining_studies/physics_probes/extract_feature_cache.py --probe-dir exp/probes/<run>/img<N> ...

This script only samples, embeds and draws:

  sampling   balanced over classes (muon split by origin into muon:nu / muon:cosmic), at most --per-particle points
             of any one particle, --per-class points per class. The cache subsample is deterministic per event, so
             two checkpoints extracted on the same event list hold the SAME points: with several --features dirs the
             same rows are drawn from each (paired figures).
  features   standardised per dimension, PCA to --pca dims; metric euclidean or cosine (L2-normalised PCA scores).
  t-SNE      one embedding per (metric, perplexity); PCA init, learning rate = n / early_exaggeration (the
             "auto" rule), sklearn Barnes-Hut on CPU (cuML is used when it imports and --backend cuml is given).
  score      k-NN class purity (fraction of the k nearest neighbours of the same class, mean per class) in the PCA
             feature space and in each 2-D embedding: the number that says whether the picture reflects the features.

    python3 tools/viz/visualize_sonata_tsne_probe_features.py --features <cache dir> [<cache dir> ...] --labels a b \
        --out <stem> [--perplexity 30 100 300] [--metric euclidean cosine] [--per-class 4000] [--per-particle 20]
Outputs: <stem>_<label>_grid.png (metric x perplexity), <stem>_<label>_classes.png (one class highlighted per panel,
at --detail-perplexity / first metric), <stem>_<label>_sample.npz (sampled features + embeddings), <stem>_scores.json.
"""
import argparse, glob, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"
# display classes: the probe's 8 classes with muon split by origin. Fixed order and colours (Okabe-Ito + two greys).
CLASSES = ["electron", "gamma", "michel", "muon:nu", "muon:cosmic", "pion", "proton", "delta", "led"]
COLORS = dict(zip(CLASSES, ["#d55e00", "#cc79a7", "#e69f00", "#0072b2", "#56b4e9", "#009e73", "#7b3fa0", "#4d4d4d", "#a6a6a6"]))


def load_points(fdir, keys=("cls", "pid", "event", "origin")):
    sh = sorted(glob.glob(os.path.join(fdir, "shard_*.npz")))
    if not sh: raise RuntimeError(f"no shards in {fdir}")
    out = {k: [] for k in keys}; sizes = []
    for f in sh:
        z = np.load(f)
        for k in keys: out[k].append(z[k])
        sizes.append(len(out[keys[0]][-1]))
    meta = json.load(open(os.path.join(fdir, "meta.json"))) if os.path.exists(os.path.join(fdir, "meta.json")) else {}
    return {k: np.concatenate(v) for k, v in out.items()}, sh, np.array(sizes), meta


def load_rows(shards, sizes, rows):
    """Rows (global indices, sorted) of X from the shards, without holding the whole cache."""
    off = np.concatenate([[0], np.cumsum(sizes)]); X = []
    for i, f in enumerate(shards):
        r = rows[(rows >= off[i]) & (rows < off[i + 1])] - off[i]
        if len(r): X.append(np.load(f)["X"][r].astype(np.float32))
    return np.concatenate(X)


def display_class(cls, origin, names):
    lab = np.full(len(cls), -1, dtype=np.int64)
    for i, n in enumerate(names):
        m = cls == i
        if n == "muon":
            lab[m & (origin == 1)] = CLASSES.index("muon:nu"); lab[m & (origin != 1)] = CLASSES.index("muon:cosmic")
        elif n in CLASSES: lab[m] = CLASSES.index(n)
    return lab


def balanced_sample(lab, pid, event, per_class, per_particle, rng):
    """<= per_particle points of any (event, particle), <= per_class points per class; returns sorted row indices."""
    key = event.astype(np.int64) * 1_000_003 + pid.astype(np.int64)
    perm = rng.permutation(len(lab)); o = perm[np.argsort(key[perm], kind="stable")]
    k = key[o]; start = np.r_[0, np.flatnonzero(np.diff(k)) + 1]; rank = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    cand = o[rank < per_particle]; keep = []
    for c in range(len(CLASSES)):
        cc = cand[lab[cand] == c]
        keep.append(rng.choice(cc, per_class, replace=False) if len(cc) > per_class else cc)
    return np.sort(np.concatenate(keep))


def knn_purity(Z, lab, k=20, metric="euclidean"):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1).fit(Z)
    idx = nn.kneighbors(Z, return_distance=False)[:, 1:]
    same = (lab[idx] == lab[:, None]).mean(1)
    return {CLASSES[c]: float(same[lab == c].mean()) for c in np.unique(lab)}, float(np.mean([same[lab == c].mean() for c in np.unique(lab)]))


def natural_sample(lab, n, rng):
    """n points at the natural class frequencies of the cache (no per-particle cap); returns sorted row indices."""
    cand = np.flatnonzero(lab >= 0)
    return np.sort(rng.choice(cand, min(n, len(cand)), replace=False))


def run_tsne(Z, perplexity, metric, seed, backend, n_iter, exaggeration, lr=None):
    lr = lr or max(len(Z) / exaggeration, 200.0)
    if backend == "cuml":
        from cuml.manifold import TSNE
        return np.asarray(TSNE(n_components=2, perplexity=perplexity, learning_rate=lr, n_iter=n_iter, early_exaggeration=exaggeration,
                               metric=metric, random_state=seed, init="pca", method="fft").fit_transform(Z))
    import inspect
    from sklearn.manifold import TSNE
    kw = dict(n_components=2, perplexity=perplexity, learning_rate=lr, early_exaggeration=exaggeration, metric=metric,
              random_state=seed, init="pca", method="barnes_hut", n_jobs=-1)
    kw["max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"] = n_iter
    return TSNE(**kw).fit_transform(Z)


def scatter(ax, E, lab, rng, s=2.0, highlight=None):
    o = rng.permutation(len(E))    # random draw order: no class is painted over the others
    if highlight is None:
        ax.scatter(E[o, 0], E[o, 1], c=[COLORS[CLASSES[c]] for c in lab[o]], s=s, lw=0, alpha=0.75, rasterized=True)
    else:
        m = lab == highlight
        ax.scatter(E[~m, 0], E[~m, 1], c="#dddcd6", s=s, lw=0, alpha=0.5, rasterized=True)
        ax.scatter(E[m, 0], E[m, 1], c=COLORS[CLASSES[highlight]], s=s * 1.5, lw=0, alpha=0.8, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(GRID)


def legend_handles(present):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", ls="", ms=7, mfc=COLORS[CLASSES[c]], mec="none", label=CLASSES[c]) for c in present]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True, help="physics-probes feature cache dirs (one per checkpoint)")
    ap.add_argument("--labels", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="+", default=["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"], help="probe class names, in label order")
    ap.add_argument("--per-class", type=int, default=4000); ap.add_argument("--per-particle", type=int, default=20)
    ap.add_argument("--pca", type=int, default=50); ap.add_argument("--perplexity", type=float, nargs="+", default=[30, 100, 300])
    ap.add_argument("--metric", nargs="+", default=["euclidean", "cosine"], choices=["euclidean", "cosine"])
    ap.add_argument("--detail-perplexity", type=float, default=100); ap.add_argument("--n-iter", type=int, default=1500)
    ap.add_argument("--early-exaggeration", type=float, default=12.0); ap.add_argument("--knn", type=int, default=20)
    ap.add_argument("--backend", default="sklearn", choices=["sklearn", "cuml"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", default="standard", choices=["standard", "raw"], help="raw = control: no standardisation, no PCA, t-SNE learning rate 200 (what the old scripts did)")
    ap.add_argument("--sampling", default="balanced", choices=["balanced", "natural"], help="natural = control: the same number of points at the natural class frequencies, no per-particle cap")
    a = ap.parse_args(); assert len(a.features) == len(a.labels)
    from sklearn.decomposition import PCA
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    scores = {}; rows0 = None
    for fdir, label in zip(a.features, a.labels):
        t0 = time.time(); P, shards, sizes, meta = load_points(fdir)
        lab_all = display_class(P["cls"], P["origin"], a.names)
        if rows0 is None or len(lab_all) != n0:      # same rows for every checkpoint when the caches hold the same points
            rows0 = balanced_sample(lab_all, P["pid"], P["event"], a.per_class, a.per_particle, np.random.default_rng(a.seed)); n0 = len(lab_all)
            if a.sampling == "natural": rows0 = natural_sample(lab_all, len(rows0), np.random.default_rng(a.seed))
        rows = rows0; lab = lab_all[rows]; X = load_rows(shards, sizes, rows)
        print(f"[{label}] {fdir}\n  {n0:,} cached points -> {len(rows):,} sampled, D={X.shape[1]}: " +
              ", ".join(f"{CLASSES[c]} {int((lab == c).sum())}" for c in np.unique(lab)), flush=True)
        if a.prep == "raw": Z = X; evr = 1.0
        else:
            Xs = (X - X.mean(0)) / X.std(0).clip(min=1e-6)
            pca = PCA(n_components=min(a.pca, X.shape[1]), random_state=a.seed).fit(Xs); Z = pca.transform(Xs).astype(np.float32)
            evr = float(pca.explained_variance_ratio_.sum())
        prep = "raw features" if a.prep == "raw" else f"PCA-{Z.shape[1]}, {100 * evr:.0f}% var"
        Zm = {"euclidean": Z, "cosine": Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-9)}
        sc = {"n": int(len(rows)), "pca_dims": int(Z.shape[1]), "pca_explained_variance": evr, "feature_space": {}, "embedding": {}}
        for m in a.metric:
            per, mean = knn_purity(Zm[m], lab, a.knn); sc["feature_space"][m] = dict(mean=mean, per_class=per)
            print(f"  feature-space {a.knn}-NN class purity ({m}, {prep}): mean {mean:.3f}  " + "  ".join(f"{k} {v:.2f}" for k, v in per.items()), flush=True)
        emb = {}
        for m in a.metric:
            for p in a.perplexity:
                # cosine: Euclidean t-SNE on the L2-normalised scores (same neighbour ranking as the cosine distance)
                t1 = time.time(); E = run_tsne(Zm[m], p, "euclidean", a.seed, a.backend, a.n_iter, a.early_exaggeration, lr=200.0 if a.prep == "raw" else None); emb[(m, p)] = E
                per, mean = knn_purity(E, lab, a.knn); sc["embedding"][f"{m}_perp{p:g}"] = dict(mean=mean, per_class=per)
                print(f"  t-SNE {m} perplexity {p:g}: {time.time() - t1:.0f} s, embedding {a.knn}-NN purity {mean:.3f}", flush=True)
        scores[label] = sc; present = list(np.unique(lab)); rng = np.random.default_rng(a.seed)
        np.savez_compressed(f"{a.out}_{label}_sample.npz", rows=rows, label=lab, classes=np.array(CLASSES), pca=Z,
                            **{f"emb_{m}_perp{p:g}": E for (m, p), E in emb.items()})
        # ---- grid: metric x perplexity
        nr, nc = len(a.metric), len(a.perplexity)
        fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 5.0 * nr + 0.9), squeeze=False)
        for i, m in enumerate(a.metric):
            for j, p in enumerate(a.perplexity):
                scatter(axs[i, j], emb[(m, p)], lab, rng)
                axs[i, j].set_title(f"{m}, perplexity {p:g}   ({a.knn}-NN purity {sc['embedding'][f'{m}_perp{p:g}']['mean']:.2f})", loc="left", fontsize=10.5)
        fig.legend(handles=legend_handles(present), loc="upper left", bbox_to_anchor=(0.005, 1 - 0.55 / (5.0 * nr + 0.9)), ncol=min(len(present), 4 * nc), frameon=False, fontsize=9.5, handletextpad=0.2, columnspacing=1.2)
        fig.suptitle(f"t-SNE of frozen features, {label}: {len(rows):,} points, " + (f"<= {a.per_class} per class, <= {a.per_particle} per particle" if a.sampling == "balanced" else "natural class frequencies"), x=0.006, ha="left", fontsize=13)
        fig.text(0.006, 0.006, ("Probe features (backbone + up_cast), raw (no standardisation, no PCA), t-SNE learning rate 200. " if a.prep == "raw" else f"Probe features (backbone + up_cast), standardised, PCA-{Z.shape[1]} ({100 * evr:.0f}% of the variance); cosine = L2-normalised PCA scores. ") +
                 f"Feature-space {a.knn}-NN class purity: " + ", ".join(f"{m} {sc['feature_space'][m]['mean']:.2f}" for m in a.metric) + ".", fontsize=8, color=TEXT2)
        fig.tight_layout(rect=(0, 0.02, 1, 1 - 0.85 / (5.0 * nr + 0.9))); f = f"{a.out}_{label}_grid.png"; fig.savefig(f, dpi=130); plt.close(fig); print("  wrote", f)
        # ---- one class highlighted per panel
        m0 = a.metric[0]; p0 = a.detail_perplexity if (m0, a.detail_perplexity) in emb else a.perplexity[0]
        ncol = 5; nrow = -(-len(present) // ncol)
        fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow + 0.6), squeeze=False)
        for ax in axs.ravel()[len(present):]: ax.set_visible(False)
        fs = sc["feature_space"][m0]["per_class"]
        for ax, c in zip(axs.ravel(), present):
            scatter(ax, emb[(m0, p0)], lab, rng, s=1.5, highlight=c)
            ax.set_title(f"{CLASSES[c]}  (n {int((lab == c).sum())}, purity {fs[CLASSES[c]]:.2f})", loc="left", fontsize=9.5)
        fig.suptitle(f"t-SNE by class, {label} ({m0}, perplexity {p0:g})", x=0.006, ha="left", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (3.6 * nrow + 0.6))); f = f"{a.out}_{label}_classes.png"; fig.savefig(f, dpi=130); plt.close(fig); print("  wrote", f, f"({time.time() - t0:.0f} s)")
    json.dump(dict(args=vars(a), scores=scores), open(a.out + "_scores.json", "w"), indent=1); print("wrote", a.out + "_scores.json")


if __name__ == "__main__":
    main()
