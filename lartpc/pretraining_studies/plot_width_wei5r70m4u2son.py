# Width scaling on the converged recipe (wei5r70 m4u2 Sonata, constant lr 3.2e-3, 9 epochs): final probe mIoU vs backbone
# parameters at matched images seen, S / M / L / XL trunks. Reads paper_handoff/probes_all.csv (complete probes only unless
# --partial). Run from the repo root in the cuml container; writes exp/probes/analysis/width_wei5r70m4u2son_<date>.png.
import csv, sys, datetime, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
N = {"S": 9.68e6, "M": 22.71e6, "L": 90.75e6, "XL": 347.5e6}
RUN = {"S": "P5E.Sc12.lr32wei5r70m4u2son-", "M": "P5E.Mc1.lr32wei5r70m4u2son-", "L": "P5E.Lc1.lr32wei5r70m4u2son-",
       "XL": "P5E.XLc1.lr32wei5r70m4u2son-"}
partial = "--partial" in sys.argv
d = {}
for r in csv.DictReader(open("lartpc/pretraining_studies/paper_handoff/probes_all.csv")):
    for w, t in RUN.items():
        if r["run"].startswith(t) and (r["complete"] == "1" or partial):
            d.setdefault(int(r["images_seen"]), {})[w] = (float(r["final_mIoU"]), r["complete"] == "1")
imgs = [415680, 831360, 1662720, 2494080, 3741120]
imgs = [i for i in imgs if len(d.get(i, {})) == 4]
fig, ax = plt.subplots(figsize=(7.6, 5.2))
cm = plt.cm.Blues(np.linspace(0.35, 0.95, len(imgs)))
ws = ["S", "M", "L", "XL"]; x = np.array([N[w] for w in ws])
for c, i in zip(cm, imgs):
    y = np.array([d[i][w][0] for w in ws])
    ax.plot(x, y, "-", color=c, lw=2)
    for xx, w in zip(x, ws):
        ax.plot(xx, d[i][w][0], "o", color=c, ms=7, mfc=c if d[i][w][1] else "white", mew=1.5)
    slope = np.polyfit(np.log2(x), y, 1)[0]
    ax.annotate(f"{i/1e6:.2f}M images  ({slope:+.3f} / doubling)", (x[-1], y[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=8.5, color="0.2")
    print(i, " ".join(f"{d[i][w][0]:.4f}{'' if d[i][w][1] else '*'}" for w in ws), f"slope/doubling {slope:+.4f}")
ax.set_xscale("log"); ax.set_xlim(7e6, 2.6e9)
ax.set_xticks(x); ax.set_xticklabels([f"{w}\n{N[w]/1e6:.1f}M" for w in ws]); ax.minorticks_off()
ax.set_xlabel("backbone parameters"); ax.set_ylabel("linear-probe mIoU (final)")
ax.set_title("Width scaling, converged recipe: probe vs model size at matched images" + ("\n(open marker = probe still running)" if partial else ""), fontsize=10.5)
ax.grid(alpha=0.25); [ax.spines[s].set_visible(False) for s in ("top", "right")]
out = f"exp/probes/analysis/width_wei5r70m4u2son_{datetime.date.today()}.png"
fig.tight_layout(); fig.savefig(out, dpi=150); print("wrote", out)
