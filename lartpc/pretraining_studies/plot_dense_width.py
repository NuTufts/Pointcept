"""Zero-shot dense readouts (instance ARI, instance silhouette, class purity) vs images seen, one series per width.

Input: tokencut summary jsons (tools/viz/tokencut_sonata_features.py --summary) whose model labels are "<W> <x.xx>M"
(W in XL / L / M / S, or XLg = the XL Gram-anchor branch r27t2; x = images seen in millions), as written by the 2026-12-08 width scan
(exp/probes/analysis/simvis_width_{XL,XL_late,SML}/chunks/summary_*.json). Events are matched by entry, so the same
100 val events serve every width and the paired per-event differences are the contrasts to read.

    python3 lartpc/pretraining_studies/plot_dense_width.py --summary <json ...> --out <png stem> [--paired-width XL]

Prints the per-checkpoint means, and for --paired-width the paired difference of every checkpoint of that width
against its best-silhouette checkpoint (the Gram-anchor candidate) plus XL - other width at matched images.
"""
import argparse, csv, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"
# same width order, hues and dashes as the probe-vs-images figure
WIDTHS = [("XL", "XL (347.5M)", "#2a78d6", "-", "o"), ("L", "L (90.8M)", "#eb6834", "--", "s"),
          ("M", "M (22.7M)", "#1baf7a", "-.", "D"), ("S", "S (9.7M)", "#eda100", ":", "^"),
          ("XLg", "XL + Gram anchor (epoch-2 teacher, from 11.22M)", "#8b5cf6", "-", "*")]
PANELS = [("ari_instance", "instance ARI (spectral clustering vs true particles)", "Zero-shot instance clustering, ARI"),
          ("silhouette_instance", "instance silhouette (cosine, true particles)", "Feature coherence within particles, silhouette"),
          ("purity_class", "class purity of the clusters", "Class purity of the zero-shot clusters")]
LAB = re.compile(r"^(XLg|XL|L|M|S) ([0-9.]+)M$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None); ap.add_argument("--paired-width", default="XL")
    a = ap.parse_args()
    keys = [k for k, _, _ in PANELS]
    per = {}   # label -> key -> {entry: value}
    for f in a.summary:
        for r in json.load(open(f))["events"]:
            for m, s in r["models"].items():
                for k in keys:
                    v = s.get(k)
                    if v is not None and np.isfinite(v):
                        per.setdefault(m, {}).setdefault(k, {})[r["entry"]] = float(v)

    def stat(d):
        v = np.array(list(d.values()))
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, len(v)

    def paired(x, y, k):
        common = sorted(set(per[x][k]) & set(per[y][k]))
        d = np.array([per[x][k][e] - per[y][k][e] for e in common])
        return f"{k.split('_')[0]} {d.mean():+.3f}+-{d.std(ddof=1) / np.sqrt(len(d)):.3f} ({100 * (d > 0).mean():.0f}% up)"

    series = {w: sorted((float(LAB.match(m).group(2)), m) for m in per if LAB.match(m) and LAB.match(m).group(1) == w) for w, *_ in WIDTHS}
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["width", "label", "images_seen_M"] + [f"{k}_{s}" for k in keys for s in ("mean", "se")] + ["n_events"])
        for w, *_ in WIDTHS:
            for x, lab in series[w]:
                st = [stat(per[lab][k]) for k in keys]
                wr.writerow([w, lab, f"{x:.2f}"] + [f"{v:.4f}" for s in st for v in s[:2]] + [st[0][2]])
                print(f"{lab:>10s}  " + "  ".join(f"{k.split('_')[0]} {s[0]:.3f}+-{s[1]:.3f}" for k, s in zip(keys, st)) + f"  n {st[0][2]}")

    pw = series.get(a.paired_width, [])
    if pw:
        best = max(pw, key=lambda p: stat(per[p[1]]["silhouette_instance"])[0])[1]
        print(f"\npaired per-event differences, {a.paired_width} checkpoints - best-silhouette checkpoint ({best}):")
        for _, lab in pw:
            if lab != best:
                print(f"  {lab:>10s} - {best:<10s} " + "   ".join(paired(lab, best, k) for k in keys))
        print(f"\npaired per-event differences at matched images, {a.paired_width} - other width:")
        for w, *_ in WIDTHS:
            if w == a.paired_width: continue
            other = {x: lab for x, lab in series[w]}
            for x, lab in pw:
                if x in other:
                    print(f"  {lab:>10s} - {other[x]:<10s} " + "   ".join(paired(lab, other[x], k) for k in keys))

    if series.get("XLg") and series.get("XL"):   # Gram branch vs its parent's last checkpoint and vs the anchor epoch
        parent = series["XL"][-1][1]; anchor = min(series["XL"], key=lambda p: abs(p[0] - 0.83))[1]
        print("\npaired per-event differences, Gram branch - parent end / - anchor checkpoint:")
        for _, lab in series["XLg"]:
            for ref in (parent, anchor):
                print(f"  {lab:>10s} - {ref:<10s} " + "   ".join(paired(lab, ref, k) for k in keys))

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2))
    for ax, (k, ylabel, title) in zip(axs, PANELS):
        for w, name, color, ls, marker in WIDTHS:
            if not series[w]: continue
            xs = [x for x, _ in series[w]]; st = [stat(per[lab][k]) for _, lab in series[w]]
            ax.errorbar(xs, [s[0] for s in st], yerr=[s[1] for s in st], color=color, ls=ls, lw=2, marker=marker, ms=9 if marker == "*" else 5.5, mfc=SURFACE,
                        mec=color, mew=1.5, elinewidth=1.1, capsize=2.5, label=name)
            if w == "XLg" and series["XL"]:   # thin connector from the parent checkpoint the branch resumed
                x0, l0 = series["XL"][-1]; ax.plot([x0, xs[0]], [stat(per[l0][k])[0], st[0][0]], color=color, lw=1.2, ls=":", zorder=1)
        ax.set_xscale("log"); ax.set_xlabel("images seen (millions)"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "5", "10"]); ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=5, frameon=False, fontsize=9.5)
    n = max(stat(per[lab][keys[0]])[2] for w in series for _, lab in series[w])
    fig.suptitle(a.title or f"Width study, converged recipe: zero-shot dense readouts vs images seen ({n} val events; bars = SE of the mean)",
                 x=0.008, ha="left", fontsize=13)
    fig.text(0.008, 0.008, "Frozen backbone features on ~1 cm cells; k-way spectral clustering (edge threshold = top 20 % of pairwise similarities, k from the eigengap). "
             "The per-event scatter is shared by all checkpoints: read contrasts from the paired differences, not from overlapping bars.",
             fontsize=7.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(a.out + ".png", dpi=140); print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()
