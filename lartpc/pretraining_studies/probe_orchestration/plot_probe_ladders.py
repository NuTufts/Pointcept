#!/usr/bin/env python3
"""Probe mIoU (all classes and per class) versus images seen for pretraining runs.

Reads exp/probes/<run_id>/img<N>/train.log, takes the LAST 'Val result' line (final eval for a
complete 64-eval probe, latest eval for a running one) and the per-class IoU block that follows it.
Complete probes are drawn filled, running probes open and annotated with evals/64.
"""
import argparse, glob, json, os, re
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAL_RE = re.compile(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)/([0-9.]+)/([0-9.]+)")
CLS_RE = re.compile(r"Class_(\d+)-(\w+) Result: iou/accuracy ([0-9.]+)/([0-9.]+)")
NEVAL = 64

def read_ladder(run_glob):
    dirs = sorted(glob.glob(os.path.join("exp/probes", run_glob, "img*")))
    out = []
    for d in dirs:
        log = os.path.join(d, "train.log")
        if not os.path.exists(log):
            continue
        vals, classes, cur = [], {}, None
        for line in open(log):
            m = VAL_RE.search(line)
            if m:
                vals.append(float(m.group(1))); cur = {}; continue
            m = CLS_RE.search(line)
            if m and cur is not None:
                cur[m.group(2)] = float(m.group(3)); classes = cur
        if not vals:
            continue
        out.append(dict(images=int(os.path.basename(d)[3:]), nval=len(vals), miou=vals[-1],
                        per_class=classes, complete=len(vals) >= NEVAL, run=d.split("/")[2]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--title", default="Linear-probe mIoU vs images seen")
    ap.add_argument("--xmin", type=float, default=None, help="drop points below this many images and use a linear x axis")
    ap.add_argument("--annotate", choices=["all", "none"], default="all")
    args = ap.parse_args()

    # fixed series order and colours (colour-blind safe, assigned by entity, never cycled)
    series = [
        dict(label="DOS, batch 192, C run: constant LR, uncooled (P5E.Sc1.b192lr16m994dosw)",
             runs=["P5E.Sc1.b192lr16m994dosw-*"], color="#0072B2", marker="o", ls="-", z=5),
        dict(label="  its 20% cooldown branches (cd9, cd18, cd36)",
             runs=["P5E.Sc1.b192lr16m994dosw.cd9-*", "P5E.Sc1.b192lr16m994dosw.cd18-*",
                   "P5E.Sc1.b192lr16m994dosw.cd36-*"], color="#0072B2",
             marker="D", ls="none", z=7, cooled=True),
        dict(label="DOS, batch 48, x4 horizon, C/12 run continued to epoch 9: uncooled (P5E.Sc12.lr16m9985dosw)",
             runs=["P5E.Sc12.lr16m9985dosw-*"], color="#E69F00", marker="s", ls="-", z=4),
        dict(label="  its 20% cooldown branches (cd3, cd9)",
             runs=["P5E.Sc12.lr16m9985dosw.cd3-*", "P5E.Sc12.lr16m9985dosw.cd9-*"], color="#E69F00",
             marker="D", ls="none", z=6, cooled=True),
        dict(label="uniform Sonata, batch 48, cosine C run (P5E.Sc1.lr8), reference",
             runs=["P5E.Sc1.lr8-*"], color="#7F7F7F", marker="^", ls="--", z=3),
    ]
    data = {}
    for s in series:
        pts = []
        for g in s["runs"]:
            pts += read_ladder(g)
        pts.sort(key=lambda p: p["images"])
        if args.xmin:
            pts = [p for p in pts if p["images"] >= args.xmin]
        data[s["label"]] = pts

    class_names = ["muon", "pion", "proton", "gamma", "michel", "delta", "led"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.6), sharex=True)
    axes = axes.ravel()
    panels = [("all classes (mIoU)", None)] + [(f"{c} IoU", c) for c in class_names]
    for ax, (ttl, cls) in zip(axes, panels):
        for s in series:
            pts = data[s["label"]]
            if not pts:
                continue
            x = [p["images"] for p in pts]
            y = [p["miou"] if cls is None else p["per_class"].get(cls, float("nan")) for p in pts]
            comp = [p["complete"] for p in pts]
            if s["ls"] != "none":
                ax.plot(x, y, color=s["color"], ls=s["ls"], lw=1.6, zorder=s["z"])
            ax.scatter([xi for xi, c in zip(x, comp) if c], [yi for yi, c in zip(y, comp) if c],
                       color=s["color"], marker=s["marker"], s=46, zorder=s["z"] + 1,
                       edgecolor="white", linewidth=0.8)
            ax.scatter([xi for xi, c in zip(x, comp) if not c], [yi for yi, c in zip(y, comp) if not c],
                       facecolor="white", edgecolor=s["color"], marker=s["marker"], s=52, linewidth=1.6,
                       zorder=s["z"] + 1)
            for p, yi in zip(pts, y):
                if not p["complete"] and (cls is None or args.xmin) and args.annotate == "all":
                    ax.annotate(f"{p['nval']}/{NEVAL}", (p["images"], yi), textcoords="offset points",
                                xytext=(0, 7), ha="center", fontsize=7.5, color="#444444")
        if not args.xmin:
            ax.set_xscale("log")
        ax.set_title(ttl, fontsize=11, loc="left")
        ax.grid(True, which="major", color="#E6E6E6", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8.5)
    for ax in axes[4:]:
        ax.set_xlabel("images seen" + ("" if args.xmin else " (log scale)"), fontsize=9.5)
        if args.xmin:
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e6:g}M"))
    axes[0].set_ylabel("IoU", fontsize=9.5); axes[4].set_ylabel("IoU", fontsize=9.5)
    # all-classes panel: zoom on the saturated region for readability
    axes[0].set_ylim((0.55, 0.615) if args.xmin else (0.20, 0.63))
    handles = [plt.Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"] if s["ls"] != "none" else "none",
                          lw=1.6, markersize=6) for s in series]
    handles.append(plt.Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#444444",
                              markersize=6))
    labels = [s["label"] for s in series] + ["open marker = probe still running (evals/64 shown)"]
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.6, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(args.title, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(args.out, dpi=150)
    if args.json:
        json.dump(data, open(args.json, "w"), indent=1)
    # console table for the first series
    for s in series:
        print("==", s["label"])
        for p in data[s["label"]]:
            pc = " ".join(f"{c[:3]}={p['per_class'].get(c, float('nan')):.3f}" for c in class_names)
            print(f"{p['images']:>10,d}  {p['nval']:>2d}/{NEVAL}  mIoU={p['miou']:.4f}  {pc}")

if __name__ == "__main__":
    main()
