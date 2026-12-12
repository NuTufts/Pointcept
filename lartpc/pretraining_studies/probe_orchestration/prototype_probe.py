#!/usr/bin/env python3
"""'Prototype probe': how much class information the TEACHER'S HARD ASSIGNMENT carries, per class, along a ladder.
From the class x prototype count tables written by pretext_loss_by_class.py (<run>/pretext_loss_byclass_<lv>_seed<s>_img<N>_<list>_<term>_class_x_prototype.npz,
table 'raw_hard' = hard argmax assignment of the teacher), restricted to the probe's classes: each prototype predicts
its plurality class on the TRAIN-list table, scored as per-class IoU / mIoU on the VAL-list table (a Bayes-optimal
hard readout of the prototype id, the head-side analogue of the linear feature probe). Compared with the feature
probe's per-class finals (exp/probes/<run>/img<N>/train.log) where complete.
    prototype_probe.py --parent <run_id> [--branch LABEL=<run_id> ...] --out <png> [--json <json>]
"""
import argparse, glob, json, os, re
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
COLORS = dict(electron="#1f77b4", muon="#7f7f7f", pion="#2ca02c", proton="#d62728", gamma="#9467bd", michel="#ff7f0e", delta="#8c564b", led="#e377c2")


def probe_final(run_id, images):
    log = os.path.join(REPO, "exp", "probes", run_id, f"img{images:09d}", "train.log")
    if not os.path.exists(log):
        return None
    txt = open(log).read()
    if txt.count("Val result") < 64:
        return None
    per = {m.group(2): float(m.group(3)) for m in re.finditer(r"Class_(\d+) ?- ?(\w+) Result: iou/accuracy ([0-9.]+)/", txt)}
    return dict(miou=float(re.findall(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)/", txt)[-1]), per_class=per)


def proto_probe(train_npz, val_npz, table):
    zt, zv = np.load(train_npz), np.load(val_npz)
    names = list(zt["class_names"]); idx = [names.index(c) for c in CLASSES]
    T, V = zt[table][idx].astype(float), zv[table][idx].astype(float)  # (8, K)
    pred = T.argmax(0)  # plurality class per prototype (train list)
    used = T.sum(0) > 0
    iou = {}
    for ci, c in enumerate(CLASSES):
        sel = (pred == ci) & used
        tp = V[ci, sel].sum(); fp = V[:, sel].sum() - tp; fn = V[ci, ~sel].sum()
        iou[c] = float(tp / max(tp + fp + fn, 1))
    acc = float(sum(V[ci, (pred == ci) & used].sum() for ci in range(len(CLASSES))) / V.sum())
    return dict(accuracy=acc, miou=float(np.mean(list(iou.values()))), per_class_iou=iou, prototypes_used=int(used.sum()),
                plurality_counts={c: int(((pred == ci) & used).sum()) for ci, c in enumerate(CLASSES)})


def ladder(run_id, lv, seed, term, table):
    rows = []
    for fv in glob.glob(os.path.join(REPO, "sonata", "p5e", run_id, f"pretext_loss_byclass_{lv}_seed{seed}_img*_val_{term}_class_x_prototype.npz")):
        m = re.search(r"_img(\d+)_val_", fv)
        if not m or "_isl" in fv:  # skip the island-size diagnostic tables
            continue
        images = int(m.group(1)); ft = fv.replace(f"_val_{term}_", f"_train_{term}_")
        if not os.path.exists(ft):
            continue
        rows.append(dict(run_id=run_id, images=images, proto=proto_probe(ft, fv, table), feat=probe_final(run_id, images)))
    rows.sort(key=lambda r: r["images"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True); ap.add_argument("--branch", action="append", default=[])
    ap.add_argument("--label-version", default="asis"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--term", default="mask_loss"); ap.add_argument("--table", default="raw_hard")
    ap.add_argument("--ref-images", type=int, default=4156800); ap.add_argument("--late-images", type=int, default=14964480)
    ap.add_argument("--out", required=True); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    parent = ladder(a.parent, a.label_version, a.seed, a.term, a.table)
    branches = {s.split("=", 1)[0]: ladder(s.split("=", 1)[1], a.label_version, a.seed, a.term, a.table) for s in a.branch}
    print(f"parent {a.parent.split('-')[0]}: {len(parent)} points with class x prototype tables ({a.table}, {a.term}); feature probe complete at {sum(r['feat'] is not None for r in parent)}")
    print(f"\n{'images':>11s} {'proto mIoU':>10s} {'acc':>6s} {'used':>5s} {'feat mIoU':>9s} | per-class prototype-probe IoU: " + " ".join(f"{c[:5]:>6s}" for c in CLASSES))
    for r in parent + [x for rows in branches.values() for x in rows]:
        p = r["proto"]; f = r["feat"]
        tag = "" if r["run_id"] == a.parent else "  <- " + [k for k, v in branches.items() if r in v][0]
        print(f"{r['images']:>11,} {p['miou']:10.4f} {p['accuracy']:6.3f} {p['prototypes_used']:5d} {(f['miou'] if f else float('nan')):9.4f} | " + " ".join(f"{p['per_class_iou'][c]:6.3f}" for c in CLASSES) + tag)
    ref = next(r for r in parent if r["images"] == a.ref_images); late = next(r for r in parent if r["images"] == a.late_images)
    print(f"\nchange {ref['images']:,} -> {late['images']:,}: class  d(proto IoU)  d(feature IoU)")
    dp, df = [], []
    for c in CLASSES:
        x = late["proto"]["per_class_iou"][c] - ref["proto"]["per_class_iou"][c]; y = late["feat"]["per_class"][c] - ref["feat"]["per_class"][c]
        dp.append(x); df.append(y); print(f"  {c:>9s} {x:+13.3f} {y:+15.3f}")
    dp, df = np.array(dp), np.array(df); rank = lambda v: np.argsort(np.argsort(v))
    print(f"  across classes: Pearson r {np.corrcoef(dp, df)[0, 1]:+.2f}, Spearman {np.corrcoef(rank(dp), rank(df))[0, 1]:+.2f}")
    both = [r for r in parent if r["feat"] is not None]
    x = [r["proto"]["miou"] for r in both]; y = [r["feat"]["miou"] for r in both]
    print(f"  parent ladder ({len(both)} points): r(proto mIoU, feature mIoU) = {np.corrcoef(x, y)[0, 1]:+.3f}; post-peak only: "
          f"{np.corrcoef([v for v, r in zip(x, both) if r['images'] >= a.ref_images], [v for v, r in zip(y, both) if r['images'] >= a.ref_images])[0, 1]:+.3f}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    ax = axes[0]; im = [r["images"] / 1e6 for r in parent]
    ax.plot(im, [r["proto"]["miou"] for r in parent], "o-", ms=3, color="#333", label="prototype probe (hard assignment -> plurality class)")
    ax.plot([r["images"] / 1e6 for r in both], [r["feat"]["miou"] for r in both], "s-", ms=3, color="#1f77b4", label="feature probe (linear, trained)")
    for (lab, rows), mk in zip(branches.items(), ["s", "^", "v", "D", "P", "X"]):
        for r in rows:
            ax.scatter(r["images"] / 1e6, r["proto"]["miou"], marker=mk, s=60, facecolors="none", edgecolors="k", label=lab if r is rows[0] else None)
            if r["feat"]:
                ax.scatter(r["images"] / 1e6, r["feat"]["miou"], marker=mk, s=60, facecolors="none", edgecolors="#1f77b4")
    ax.set_xscale("log"); ax.set_xlabel("images seen (M)"); ax.set_ylabel("mIoU"); ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title("mIoU along the ladder", fontsize=9)
    ax = axes[1]
    for c in CLASSES:
        ax.plot(im, [r["proto"]["per_class_iou"][c] for r in parent], "-", color=COLORS[c], lw=1.4, label=c)
    ax.set_xscale("log"); ax.set_xlabel("images seen (M)"); ax.set_ylabel("prototype-probe IoU"); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2); ax.set_title("per-class prototype probe", fontsize=9)
    ax = axes[2]
    for c, px, fy in zip(CLASSES, dp, df):
        ax.scatter(px, fy, color=COLORS[c], s=50); ax.annotate(c, (px, fy), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="#999", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.grid(alpha=0.3)
    ax.set_xlabel(f"d prototype-probe IoU ({ref['images'] / 1e6:.2f}M -> {late['images'] / 1e6:.2f}M)"); ax.set_ylabel("d feature-probe IoU")
    ax.set_title(f"per-class change, r {np.corrcoef(dp, df)[0, 1]:+.2f}", fontsize=9)
    fig.suptitle(f"{a.parent.split('-')[0]}: class information of the teacher's hard assignment vs the feature probe", fontsize=10)
    fig.savefig(a.out, dpi=140); print(f"wrote {a.out}")
    if a.json:
        json.dump(dict(args=vars(a), parent=parent, branches=branches), open(a.json, "w"), indent=1); print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
