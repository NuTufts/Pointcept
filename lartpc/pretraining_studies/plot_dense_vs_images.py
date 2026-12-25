"""Zero-shot dense readouts (instance ARI, instance silhouette) vs images seen, from a tokencut summary json.

Input: the --summary json of tools/viz/tokencut_sonata_features.py (per-event scores for every checkpoint label). Each
series below is a list of (label, images seen); the mean and the SE of the mean over the events are recomputed here
from the per-event scores. The paired per-event difference of every non-ladder point against the uncooled ladder
point named in PAIRS is printed (the per-event scatter is common to all checkpoints, so the paired SE is the one to
read for a contrast).

    python3 lartpc/pretraining_studies/plot_dense_vs_images.py --summary <json> --out <png stem>
"""
import argparse, csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"
# fixed categorical order, same hues as the probe figure (run blue, LR-cut orange, momentum-freeze green)
SERIES = [
    dict(name="wei5r70son, uncooled full-C run", color="#2a78d6", marker="o", line=True,
         pts=[("uncooled 0.42M", 0.41568), ("uncooled 1.25M", 1.24704), ("uncooled 2.08M", 2.0784), ("uncooled 3.74M", 3.74112),
              ("uncooled 5.40M", 5.40384), ("uncooled 7.48M", 7.48224), ("uncooled 11.64M", 11.63904), ("uncooled 14.96M", 14.96448)]),
    dict(name="cooled branches (cd3 / cd9 / cd18)", color="#8b5cf6", marker="*", line=False,
         pts=[("cd3 1.50M", 1.496448), ("cd9 4.49M", 4.489344), ("cd18 8.98M", 8.978688)]),
    dict(name="LR-cut branch lq9 (lr/4 from 3.74M)", color="#eb6834", marker="s", line=True,
         pts=[("lq9 4.49M", 4.489344), ("lq9 5.24M", 5.237568)]),
    dict(name="momentum-freeze branch mf9", color="#1baf7a", marker="D", line=False, pts=[("mf9 4.49M", 4.489344)]),
    dict(name="Gram restoration r36tcd3 (from 14.96M, cd3 teacher)", color="#d6336c", marker="^", line=True,
         pts=[("gram 15.38M", 15.38016), ("gram 15.80M", 15.79584), ("gram 16.21M", 16.21152)]),
]
PAIRS = [("cd3 1.50M", "uncooled 1.25M"), ("cd9 4.49M", "uncooled 3.74M"), ("cd18 8.98M", "uncooled 7.48M"),
         ("lq9 4.49M", "uncooled 3.74M"), ("lq9 5.24M", "uncooled 5.40M"), ("mf9 4.49M", "uncooled 3.74M"),
         ("uncooled 3.74M", "uncooled 1.25M"), ("uncooled 11.64M", "uncooled 3.74M"), ("uncooled 11.64M", "uncooled 1.25M"),
         ("uncooled 14.96M", "uncooled 11.64M"), ("uncooled 14.96M", "uncooled 1.25M"),
         ("gram 15.38M", "uncooled 14.96M"), ("gram 15.80M", "uncooled 14.96M"), ("gram 16.21M", "uncooled 14.96M"),
         ("gram 16.21M", "uncooled 11.64M"), ("gram 16.21M", "cd3 1.50M"), ("gram 16.21M", "uncooled 1.25M")]
PANELS = [("ari_instance", "instance ARI (spectral clustering vs true particles)", "Zero-shot instance clustering, ARI"),
          ("silhouette_instance", "instance silhouette (cosine, true particles)", "Feature coherence within particles, silhouette"),
          ("purity_class", "class purity of the clusters", "Class purity of the zero-shot clusters")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", nargs="+", required=True, help="one or more tokencut summary jsons (events are concatenated)"); ap.add_argument("--out", required=True); ap.add_argument("--title", default=None)
    a = ap.parse_args()
    ev = [r for f in a.summary for r in json.load(open(f))["events"]]
    keys = [k for k, _, _ in PANELS]
    per = {}   # label -> key -> {entry: value}
    for r in ev:
        for m, s in r["models"].items():
            for k in keys:
                v = s.get(k)
                if v is not None and np.isfinite(v):
                    per.setdefault(m, {}).setdefault(k, {})[r["entry"]] = float(v)
    stat = lambda d: (float(np.mean(list(d.values()))), float(np.std(list(d.values()), ddof=1) / np.sqrt(len(d))), len(d))

    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["series", "label", "images_seen_M"] + [f"{k}_{s}" for k in keys for s in ("mean", "se")] + ["n_events"])
        for S in SERIES:
            for lab, x in S["pts"]:
                row = [S["name"], lab, f"{x:.3f}"]
                for k in keys:
                    m, se, n = stat(per[lab][k]); row += [f"{m:.4f}", f"{se:.4f}"]
                wr.writerow(row + [n])
                print(f"{lab:>16s}  " + "  ".join(f"{k.split('_')[0]} {stat(per[lab][k])[0]:.3f}+-{stat(per[lab][k])[1]:.3f}" for k in keys) + f"  n {n}")
    print("\npaired per-event differences (a - b):")
    for x, y in PAIRS:
        out = []
        for k in keys:
            common = sorted(set(per[x][k]) & set(per[y][k]))
            d = np.array([per[x][k][e] - per[y][k][e] for e in common])
            out.append(f"{k.split('_')[0]} {d.mean():+.3f}+-{d.std(ddof=1) / np.sqrt(len(d)):.3f} ({100 * (d > 0).mean():.0f}% up)")
        print(f"  {x:>16s} - {y:<16s} " + "   ".join(out) + f"   n {len(common)}")

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2))
    for ax, (k, ylabel, title) in zip(axs, PANELS):
        for S in SERIES:
            xs = [x for _, x in S["pts"]]; st = [stat(per[lab][k]) for lab, _ in S["pts"]]
            ys = [s[0] for s in st]; es = [s[1] for s in st]
            ax.errorbar(xs, ys, yerr=es, color=S["color"], ls="-" if S["line"] else "none", lw=2, marker=S["marker"],
                        ms=11 if S["marker"] == "*" else 6, mfc=S["color"] if S["marker"] == "*" else SURFACE, mec=S["color"], mew=1.5,
                        elinewidth=1.2, capsize=2.5, label=S["name"], zorder=4 if not S["line"] else 3)
        ax.set_xscale("log"); ax.set_xlabel("images seen (millions)"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "5", "10"]); ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=5, frameon=False, fontsize=9.5)
    n = stat(per[SERIES[0]["pts"][0][0]][keys[0]])[2]
    fig.suptitle(a.title or f"Zero-shot dense readouts vs images seen ({n} val events; bars = SE of the mean)", x=0.008, ha="left", fontsize=13)
    fig.text(0.008, 0.008, "Frozen backbone features on ~1 cm cells; k-way spectral clustering (edge threshold = top 20 % of pairwise similarities, k from the eigengap). "
             "The per-event scatter is shared by all checkpoints: read contrasts from the paired differences, not from overlapping bars.",
             fontsize=7.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(a.out + ".png", dpi=140); print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()
