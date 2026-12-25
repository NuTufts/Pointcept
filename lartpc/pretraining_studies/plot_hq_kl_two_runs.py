"""Held-out pretext-loss decomposition, loss = H(q) + KL(q||p), for a few named runs vs images seen.

Same quantities as plot_hq_kl_vs_images.py (n_points-weighted mean over mask / roll_mask / unmask of the
per-snapshot jsons from probe_orchestration/pretext_loss_by_class.py, val list, 5000 events), plus the two
prototype-occupancy readouts of the raw_hard class x prototype table (argmax of the raw teacher similarity,
the same construction for every mask / view geometry): effective prototypes exp H(prototype) and
I(class; prototype) / H(class), both point-weighted over the terms.

Each snapshot is evaluated with its OWN config (mask geometry, global-view scale, teacher temperature), so
H(q) and KL are native reads; across runs with different mask or view geometry they are NOT a like-for-like
loss comparison (standing rule) -- read the shapes (where H(q) bends, how KL moves) and the occupancy panels.

    python3 lartpc/pretraining_studies/plot_hq_kl_two_runs.py --runs <run dir> ... --labels ... --out <png stem>
"""
import argparse, csv, glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TERMS = ("mask_loss", "roll_mask_loss", "unmask_loss")
SERIES = ["#2a78d6", "#8b5cf6", "#eb6834", "#1baf7a"]   # wei5r70son blue / Sc1.lr8 purple, as in the probe figure
STYLES = ["-", "-", "--", "-."]
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"


def read_run(run):
    rows = []
    for f in glob.glob(os.path.join(run, "pretext_loss_byclass_asis_seed0_img*.json")):
        if not re.search(r"_img\d+\.json$", f):
            continue
        d = json.load(open(f)); bt = d["lists"]["val"]["by_term"]
        terms = [t for t in TERMS if t in bt]
        n = sum(bt[t]["n_points"] for t in terms)
        w = lambda g: sum(g(bt[t]) * bt[t]["n_points"] for t in terms) / n
        img = d["images_seen"] or int(re.search(r"_img(\d+)\.json$", f).group(1))
        rows.append(dict(img=int(img), H=w(lambda b: b["entropy_pointwise"]), KL=w(lambda b: b["kl_pointwise"]),
                         L=w(lambda b: b["loss_pointwise"]), tt=d["teacher_temp"],
                         effP=w(lambda b: b["prototype_tables"]["raw_hard"]["mutual_information"]["effective_prototypes"]),
                         IH=w(lambda b: b["prototype_tables"]["raw_hard"]["mutual_information"]["I_over_H_class"])))
    return sorted(rows, key=lambda r: r["img"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--title", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = [read_run(r) for r in a.runs]
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["run", "images_seen", "H_q", "KL", "loss", "effP_raw_hard", "I_over_H_class", "teacher_temp"])
        for lab, rows in zip(a.labels, data):
            print(f"{lab}: {len(rows)} snapshots")
            for r in rows:
                wr.writerow([lab, r["img"], f"{r['H']:.4f}", f"{r['KL']:.4f}", f"{r['L']:.4f}", f"{r['effP']:.1f}", f"{r['IH']:.4f}", r["tt"]])
                print(f"   {r['img']:>10,d}  H {r['H']:.3f}  KL {r['KL']:.3f}  loss {r['L']:.3f}  effP {r['effP']:7.1f}  I/H {r['IH']:.3f}")

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6), sharex=True)
    panels = [("H", "H(q)  [nats]", "Teacher target entropy H(q) (native read)"),
              ("KL", "KL(q || p)  [nats]", "Student KL to the targets (native read)"),
              ("effP", "effective prototypes  exp H(k)", "Prototype occupancy, raw teacher argmax"),
              ("IH", "I(class; prototype) / H(class)", "Class information in the prototype partition")]
    for ax, (key, ylabel, title) in zip(axs.flat, panels):
        for rows, col, lab, ls in zip(data, SERIES, a.labels, STYLES):
            if not rows:
                continue
            x = [r["img"] / 1e6 for r in rows]; y = [r[key] for r in rows]
            ax.plot(x, y, color=col, ls=ls, lw=2, marker="o", ms=5, mfc=SURFACE, mec=col, mew=1.5, label=lab, zorder=3)
            ax.annotate(f"{y[-1]:.3g}" if key != "effP" else f"{y[-1]:,.0f}", (x[-1], y[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=TEXT2)
        if key == "H":
            ax.axhline(8.318, color=TEXT2, lw=1, ls=":"); ax.annotate("ln 4096 (uniform)", (0.03, 8.318), xytext=(0, -11),
                                                                    textcoords="offset points", fontsize=8, color=TEXT2)
        ax.set_xscale("log"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=11)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    for ax in axs[1]: ax.set_xlabel("images seen (millions)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(l), frameon=False, fontsize=9.5)
    fig.suptitle(a.title or "Held-out pretext loss decomposition, loss = H(q) + KL", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.005, "val, 5000 events; each snapshot evaluated with its own config (mask, views, teacher temperature 0.07). "
             "H(q) and KL are native reads and not a like-for-like loss comparison across mask/view geometries; "
             "occupancy panels use the raw teacher argmax (same construction for both).", fontsize=7.8, color=TEXT2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(a.out + ".png", dpi=130); print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()
