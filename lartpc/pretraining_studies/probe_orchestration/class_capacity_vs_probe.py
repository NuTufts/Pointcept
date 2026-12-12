#!/usr/bin/env python3
"""Per-class prototype support vs per-class probe IoU along a DOS ladder (PI question 2026-11-20: does the probe loss
of a class track the loss of its prototype support, and do Gram-restoration / cooled points fall on the parent's line?).

For every snapshot that has BOTH a by-class readout (pretext_loss_byclass_<lv>_seed<seed>_img<N>.json, table --table)
and a COMPLETE probe (exp/probes/<run_id>/img<N>/train.log with 64 'Val result' lines) it collects, per class:
  capacity  = prototypes_plurality_normalised (prototypes whose plurality class is this class; the 2026-11-02 metric)
  effP_cls  = exp(H) of the class's own prototype histogram
  iou       = final per-class probe IoU
and reports (a) the per-class change between two reference snapshots, (b) per-class Pearson r(iou, capacity) over the
parent's post-peak points, (c) a pooled fit of d(iou) on d(capacity) relative to the reference, with the branch points'
residuals, and (d) a figure. Usage:
  class_capacity_vs_probe.py --parent <run_id> [--branch LABEL=<run_id> ...] --ref-images 4156800 --late-images 14964480
                             --post-peak-images 4156800 --out <png> [--json <json>]
"""
import argparse, glob, json, os, re
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
COLORS = dict(electron="#1f77b4", muon="#7f7f7f", pion="#2ca02c", proton="#d62728", gamma="#9467bd", michel="#ff7f0e", delta="#8c564b", led="#e377c2")


def probe_final(run_id, images):
    d = os.path.join(REPO, "exp", "probes", run_id, f"img{images:09d}")
    log = os.path.join(d, "train.log")
    if not os.path.exists(log):
        return None
    txt = open(log).read()
    n = txt.count("Val result")
    if n < 64:
        return None
    per = {}
    for m in re.finditer(r"Class_(\d+) ?- ?(\w+) Result: iou/accuracy ([0-9.]+)/", txt):
        per[m.group(2)] = float(m.group(3))  # last occurrence wins = final epoch
    mi = re.findall(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)/", txt)
    return dict(miou=float(mi[-1]), per_class=per, n_val=n)


def readouts(run_id, lv, seed, term, lst, table):
    rows = []
    for f in glob.glob(os.path.join(REPO, "sonata", "p5e", run_id, f"pretext_loss_byclass_{lv}_seed{seed}_img*.json")):
        images = int(re.search(r"_img(\d+)\.json$", f).group(1))
        bt = json.load(open(f))["lists"][lst]["by_term"][term]
        if "prototype_tables" not in bt or table not in bt["prototype_tables"]:
            continue
        tab = bt["prototype_tables"][table]
        pr = probe_final(run_id, images)
        if pr is None:
            print(f"  skip {run_id.split('-')[0]} img{images}: probe incomplete / missing")
            continue
        rows.append(dict(run_id=run_id, images=images, effP=tab["mutual_information"]["effective_prototypes"], miou=pr["miou"],
                         cls={c: dict(capacity=tab["by_class"][c]["prototypes_plurality_normalised"], effP_cls=tab["by_class"][c]["effective_prototypes"],
                                      iou=pr["per_class"].get(c)) for c in CLASSES if c in tab["by_class"]}))
    rows.sort(key=lambda r: r["images"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True); ap.add_argument("--branch", action="append", default=[], help="LABEL=run_id")
    ap.add_argument("--ref-images", type=int, default=4156800); ap.add_argument("--late-images", type=int, default=14964480)
    ap.add_argument("--post-peak-images", type=int, default=4156800)
    ap.add_argument("--label-version", default="asis"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--term", default="mask_loss"); ap.add_argument("--list", default="val"); ap.add_argument("--table", default="raw_hard")
    ap.add_argument("--metric", default="capacity", choices=["capacity", "effP_cls"])
    ap.add_argument("--out", required=True); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    k = a.metric

    parent = readouts(a.parent, a.label_version, a.seed, a.term, a.list, a.table)
    branches = {}
    for spec in a.branch:
        lab, rid = spec.split("=", 1)
        branches[lab] = readouts(rid, a.label_version, a.seed, a.term, a.list, a.table)
    ref = next(r for r in parent if r["images"] == a.ref_images); late = next(r for r in parent if r["images"] == a.late_images)
    print(f"parent {a.parent.split('-')[0]}: {len(parent)} ladder points with readout + complete probe; ref {ref['images']:,} late {late['images']:,}; metric {k}")

    # (a) per-class change ref -> late
    print(f"\n(a) per-class change {ref['images']:,} -> {late['images']:,}:")
    print(f"  {'class':>9s} {'IoU ref':>8s} {'IoU late':>9s} {'dIoU':>7s} | {k+' ref':>13s} {k+' late':>13s} {'d'+k:>9s} {'rel':>6s}")
    dI, dC = [], []
    for c in CLASSES:
        r0, r1 = ref["cls"][c], late["cls"][c]
        di = r1["iou"] - r0["iou"]; dc = r1[k] - r0[k]
        dI.append(di); dC.append(dc / max(r0[k], 1))
        print(f"  {c:>9s} {r0['iou']:8.3f} {r1['iou']:9.3f} {di:+7.3f} | {r0[k]:13.0f} {r1[k]:13.0f} {dc:+9.0f} {dc / max(r0[k], 1):+6.2f}")
    dI, dC = np.array(dI), np.array(dC)
    r_ab = np.corrcoef(dI, dC)[0, 1]
    rank = lambda v: np.argsort(np.argsort(v))
    rho = np.corrcoef(rank(dI), rank(dC))[0, 1]
    print(f"  across the {len(CLASSES)} classes: Pearson r(dIoU, relative d{k}) = {r_ab:+.2f}, Spearman rho = {rho:+.2f}")

    # (b) per-class r over the parent's post-peak points, and (c) pooled normalised regression
    post = [r for r in parent if r["images"] >= a.post_peak_images]
    print(f"\n(b) per-class Pearson r(IoU, {k}) over the parent's {len(post)} post-peak points (>= {a.post_peak_images:,} images); slope = dIoU per -100 prototypes:")
    per_class = {}
    X, Y, W = [], [], []
    for c in CLASSES:
        x = np.array([r["cls"][c][k] for r in post], float); y = np.array([r["cls"][c]["iou"] for r in post], float)
        rr = np.corrcoef(x, y)[0, 1] if x.std() > 0 else float("nan")
        slope = np.polyfit(x, y, 1)[0] if x.std() > 0 else float("nan")
        per_class[c] = dict(r=float(rr), slope_per_proto=float(slope), x=x.tolist(), y=y.tolist())
        print(f"  {c:>9s}: r {rr:+.2f}  slope {-100 * slope:+.4f}  range {k} {x.min():.0f}-{x.max():.0f}, IoU {y.min():.3f}-{y.max():.3f}")
        X += ((x - ref["cls"][c][k]) / max(ref["cls"][c][k], 1)).tolist(); Y += (y - ref["cls"][c]["iou"]).tolist()
    X, Y = np.array(X), np.array(Y)
    A = np.vstack([X, np.ones_like(X)]).T
    coef, res, *_ = np.linalg.lstsq(A, Y, rcond=None)
    pred = A @ coef; rms = float(np.sqrt(np.mean((Y - pred) ** 2))); r_pool = float(np.corrcoef(X, Y)[0, 1])
    print(f"\n(c) pooled over classes x post-peak points (n {len(X)}): dIoU = {coef[0]:+.3f} * (relative d{k}) {coef[1]:+.3f};  r {r_pool:+.2f}, rms residual {rms:.3f}")
    print("    branch points (actual dIoU vs predicted from their own relative d{k}; residual = actual - predicted):".replace("{k}", k))
    branch_rows = []
    for lab, rows in branches.items():
        for r in rows:
            xs = np.array([(r["cls"][c][k] - ref["cls"][c][k]) / max(ref["cls"][c][k], 1) for c in CLASSES]); ys = np.array([r["cls"][c]["iou"] - ref["cls"][c]["iou"] for c in CLASSES])
            p = coef[0] * xs + coef[1]
            branch_rows.append(dict(label=lab, images=r["images"], miou=r["miou"], effP=r["effP"], residual_mean=float((ys - p).mean()),
                                    residual_by_class={c: float(v) for c, v in zip(CLASSES, ys - p)}))
            print(f"    {lab:>8s} {r['images']:>11,}  mIoU {r['miou']:.4f}  effP {r['effP']:5.0f}  mean residual {float((ys - p).mean()):+.4f}  (rms of parent {rms:.3f}; per class "
                  + " ".join(f"{c[:3]} {v:+.3f}" for c, v in zip(CLASSES, ys - p)) + ")")
    # the late parent point itself, as a check
    xs = np.array([(late["cls"][c][k] - ref["cls"][c][k]) / max(ref["cls"][c][k], 1) for c in CLASSES]); ys = np.array([late["cls"][c]["iou"] - ref["cls"][c]["iou"] for c in CLASSES])
    print(f"    {'parent':>8s} {late['images']:>11,}  mIoU {late['miou']:.4f}  effP {late['effP']:5.0f}  mean residual {float((ys - (coef[0] * xs + coef[1])).mean()):+.4f}")

    # (d) figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.6), constrained_layout=True)
    axes = axes.ravel()
    markers = {}
    for ax, c in zip(axes, CLASSES):
        x = [r["cls"][c][k] for r in parent]; y = [r["cls"][c]["iou"] for r in parent]
        pre = [i for i, r in enumerate(parent) if r["images"] < a.post_peak_images]; pst = [i for i, r in enumerate(parent) if r["images"] >= a.post_peak_images]
        ax.plot([x[i] for i in pre], [y[i] for i in pre], "-", color="#bbbbbb", lw=1, zorder=1)
        ax.scatter([x[i] for i in pre], [y[i] for i in pre], c="#bbbbbb", s=14, zorder=2, label="parent, pre-peak" if c == CLASSES[0] else None)
        ax.plot([x[i] for i in pst], [y[i] for i in pst], "-", color=COLORS[c], lw=1.2, zorder=3)
        sc = ax.scatter([x[i] for i in pst], [y[i] for i in pst], c=[parent[i]["images"] / 1e6 for i in pst], cmap="viridis", s=22, zorder=4,
                        vmin=a.post_peak_images / 1e6, vmax=late["images"] / 1e6, label="parent, post-peak (colour = M images)" if c == CLASSES[0] else None)
        for (lab, rows), mk in zip(branches.items(), ["s", "^", "v", "D", "P", "X", "*"]):
            for r in rows:
                ax.scatter(r["cls"][c][k], r["cls"][c]["iou"], marker=mk, s=70, facecolors="none", edgecolors="k", linewidths=1.3, zorder=5,
                           label=lab if (c == CLASSES[0] and r is rows[0]) else None)
        ax.set_title(f"{c}   r(post-peak) {per_class[c]['r']:+.2f}", fontsize=9); ax.set_xlabel(f"{k} (prototypes)", fontsize=8); ax.set_ylabel("probe IoU", fontsize=8)
        ax.grid(alpha=0.3); ax.tick_params(labelsize=7)
    ax = axes[8]
    ax.scatter(X, Y, c="#888888", s=14, label="parent post-peak, all classes")
    xx = np.linspace(X.min() - 0.05, X.max() + 0.05, 2); ax.plot(xx, coef[0] * xx + coef[1], "k-", lw=1, label=f"fit: {coef[0]:+.3f} x {coef[1]:+.3f} (r {r_pool:+.2f})")
    for (lab, rows), mk in zip(branches.items(), ["s", "^", "v", "D", "P", "X", "*"]):
        for r in rows:
            xs = [(r["cls"][c][k] - ref["cls"][c][k]) / max(ref["cls"][c][k], 1) for c in CLASSES]; ys = [r["cls"][c]["iou"] - ref["cls"][c]["iou"] for c in CLASSES]
            ax.scatter(xs, ys, marker=mk, s=40, facecolors="none", edgecolors=[COLORS[c] for c in CLASSES], linewidths=1.2)
    ax.set_title(f"pooled: dIoU vs relative d{k}, both vs {ref['images'] / 1e6:.2f}M (branches hollow, class colours)", fontsize=8.5)
    ax.set_xlabel(f"relative change of {k}", fontsize=8); ax.set_ylabel("change of probe IoU", fontsize=8); ax.grid(alpha=0.3); ax.tick_params(labelsize=7); ax.legend(fontsize=6.5)
    axes[9].axis("off")
    h, l = axes[0].get_legend_handles_labels(); axes[9].legend(h, l, fontsize=7.5, loc="center", title="markers", title_fontsize=8)
    fig.suptitle(f"{a.parent.split('-')[0]}: per-class prototype support ({k}) vs per-class probe IoU ({len(parent)} ladder points; table {a.table})", fontsize=10)
    fig.savefig(a.out, dpi=140); print(f"wrote {a.out}")
    if a.json:
        json.dump(dict(args=vars(a), parent=[dict(images=r["images"], miou=r["miou"], effP=r["effP"], cls=r["cls"]) for r in parent],
                       branches={lab: [dict(images=r["images"], miou=r["miou"], effP=r["effP"], cls=r["cls"]) for r in rows] for lab, rows in branches.items()},
                       change_ref_to_late=dict(r_pearson=float(r_ab), rho=float(rho)), per_class_post_peak=per_class,
                       pooled=dict(slope=float(coef[0]), intercept=float(coef[1]), r=r_pool, rms=rms, branch_points=branch_rows)), open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
