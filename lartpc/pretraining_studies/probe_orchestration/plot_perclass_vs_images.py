#!/usr/bin/env python3
"""Small-multiples plots (one panel per class) versus images seen, for a run and a reference run (PI 2026-11-23).
  probe : per-class linear-probe IoU (final probe epoch) from exp/probes/<run>/img*/train.log, panel 0 = mIoU
  effp  : per-class effective prototypes (exp of the entropy of the class's prototype distribution, held-out teacher mask
          head, raw_hard table) from <run>/pretext_loss_byclass_asis_seed0_img*.json, panel 0 = effective prototypes (all)
Usage: plot_perclass_vs_images.py {probe,effp} --run <run dir> --ref <run dir> [--labels A B] [--peak <images>] --out <png>
Container: PYTHONPATH=. apptainer exec --bind /cluster:/cluster <pointcept_cuml.sif> python3 ..."""
import argparse, glob, json, os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # validated categorical slots 1-4 (dataviz palette, light surface)
STYLES = ["-", "--", "-.", ":"]
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"

def probe_rows(run_dir):
    pat = os.path.join("exp/probes", os.path.basename(run_dir.rstrip("/")), "img*")
    rows = []
    for d in sorted(glob.glob(pat)):
        lg = os.path.join(d, "train.log")
        if not os.path.exists(lg): continue
        txt = open(lg).read()
        vals = re.findall(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)", txt)
        if len(vals) < 64: continue                     # complete probes only (64 epochs)
        cls = re.findall(r"Class_\d+-([a-z]+) Result: iou/accuracy ([0-9.]+)", txt)[-8:]
        row = {"img": int(re.search(r"img0*(\d+)", d).group(1)), "all": float(vals[-1])}
        row.update({n: float(v) for n, v in cls}); rows.append(row)
    return rows

def effp_rows(run_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "pretext_loss_byclass_asis_seed0_img*.json"))):
        if "_isl" in f or "_r0" in f: continue           # native geometry only
        t = json.load(open(f))["lists"]["val"]["by_term"]["mask_loss"]["prototype_tables"]["raw_hard"]
        row = {"img": int(re.search(r"img(\d+)\.json", f).group(1)), "all": t["mutual_information"]["effective_prototypes"]}
        row.update({c: t["by_class"][c]["effective_prototypes"] for c in CLASSES if c in t["by_class"]}); rows.append(row)
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["probe", "effp"])
    ap.add_argument("--run", required=True); ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None); ap.add_argument("--peak", type=float, default=None)
    ap.add_argument("--xmax", type=float, default=None); ap.add_argument("--xmin", type=float, default=0.0); ap.add_argument("--title", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--logx", action="store_true", help="log x axis (ladders spanning 24k .. 15M images)")
    a = ap.parse_args()
    load = probe_rows if a.mode == "probe" else effp_rows
    data = [sorted(load(d), key=lambda r: r["img"]) for d in [a.run] + a.ref]
    a.labels = a.labels or ["run"] + [f"reference {i+1}" for i in range(len(a.ref))]
    xmax = a.xmax or max(r["img"] for r in data[0]) * 1.03
    ylab = "linear-probe IoU (final probe epoch)" if a.mode == "probe" else "effective prototypes (held-out, teacher mask head)"
    panels = [("all", "mIoU (8 classes)" if a.mode == "probe" else "all classes (exp H of prototype usage)")] + [(c, c) for c in CLASSES]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.6), facecolor=SURFACE)
    for ax, (key, name) in zip(axes.flat, panels):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
        for rows, col, lab, ls in zip(data, SERIES, a.labels, STYLES):
            pts = [(r["img"] / 1e6, r[key]) for r in rows if key in r and a.xmin <= r["img"] <= xmax]
            if not pts: continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ls, color=col, lw=2, marker="o", ms=4, mfc=SURFACE, mew=1.5, label=lab, zorder=3)
        if a.peak:
            ax.axvline(a.peak / 1e6, color=TEXT2, lw=0.8, ls=":", zorder=1)
        # summary: run value at the peak marker and at its last point
        rows = data[0]
        if rows and key in rows[-1]:
            last = rows[-1]
            txt = f"last {last[key]:.3f}" if a.mode == "probe" else f"last {last[key]:,.0f}"
            if a.peak:
                near = min(rows, key=lambda r: abs(r["img"] - a.peak))
                d = last[key] - near[key]
                txt = (f"{near[key]:.3f} @ {near['img']/1e6:.2f}M → {last[key]:.3f} ({d:+.3f})" if a.mode == "probe"
                       else f"{near[key]:,.0f} @ {near['img']/1e6:.2f}M → {last[key]:,.0f} ({d:+,.0f})")
            ax.text(0.02, 0.04, txt, transform=ax.transAxes, fontsize=8.5, color=TEXT2, ha="left", va="bottom")
        ax.set_title(name, fontsize=10.5, color=TEXT, loc="left", pad=4)
        if a.logx:
            ax.set_xscale("log"); ax.set_xlim(max(a.xmin, 2e4) / 1e6, xmax / 1e6)
        else:
            ax.set_xlim(a.xmin / 1e6, xmax / 1e6)
    for ax in axes[-1]: ax.set_xlabel("images seen (millions)", fontsize=9, color=TEXT2)
    for ax in axes[:, 0]: ax.set_ylabel(ylab if ax is axes[1, 0] else "", fontsize=9, color=TEXT2)
    h, l = axes.flat[0].get_legend_handles_labels()
    ncol = 4 if sum(len(x) for x in l) <= 110 else 2          # long labels: two rows
    fig.legend(h, l, loc="upper left", ncol=ncol, frameon=False, fontsize=9.5, labelcolor=TEXT, bbox_to_anchor=(0.005, 0.975))
    fig.suptitle(a.title or f"{ylab} per class vs images seen", fontsize=12.5, color=TEXT, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.945 if ncol == 4 else 0.925)); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURFACE); print("wrote", a.out)
    for rows, lab in zip(data, a.labels):
        print(lab, len(rows), "points;", " ".join(f"{r['img']/1e6:.2f}M" for r in rows))

if __name__ == "__main__":
    main()
