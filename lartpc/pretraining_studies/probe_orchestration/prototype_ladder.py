#!/usr/bin/env python3
"""Prototype occupancy by class versus images seen along one run's snapshot ladder.

Reads <run-dir>/pretext_loss_byclass_<lv>_seed<seed>_img<N>.json (written by pretext_loss_by_class.py) and plots,
per class: prototypes won by plurality (class-normalised share, raw_hard table = the head's partition of feature
space, same construction in the assignment and softmap objectives), effective prototypes, per-class held-out loss,
plus the target entropy H(q) and I(class;prototype)/H(class). Several runs overlay (fixed colours per class, line
style per run).
"""
import argparse, glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

CLASSES = ["muon", "ghost", "proton", "gamma", "pion", "delta", "michel", "led", "electron"]
COLORS = {"muon": "#0072B2", "ghost": "#000000", "proton": "#E69F00", "gamma": "#009E73", "pion": "#D55E00",
          "delta": "#CC79A7", "michel": "#56B4E9", "led": "#F0E442", "electron": "#999999"}
LS = ["-", "--", ":", "-."]

def load(run_dir, lv, seed, term, lst, table):
    rows = []
    for f in glob.glob(os.path.join(run_dir, f"pretext_loss_byclass_{lv}_seed{seed}_img*.json")):
        m = re.search(r"_img(\d+)\.json$", f)
        d = json.load(open(f))
        bt = d["lists"][lst]["by_term"][term]
        if "prototype_tables" in bt and table in bt["prototype_tables"]:
            tab = bt["prototype_tables"][table]
        else:  # jsons written before 2026-11-02 carry no prototype tables: skip the snapshot
            print(f"note: {os.path.basename(f)} has no {table} table, skipped"); continue
        rows.append(dict(images=int(m.group(1)), Hq=bt["entropy_pointwise"], loss=d["lists"][lst]["official"]["loss"],
                         I_over_H=tab["mutual_information"]["I_over_H_class"], effP=tab["mutual_information"]["effective_prototypes"],
                         by_class={c: tab["by_class"][c] for c in tab["by_class"]},
                         # softmap cells report a mass-weighted per-point loss (~0.01 nats): plot each class relative to the run's mean
                         loss_by_class={c: bt["by_class"][c]["loss"] / bt["loss_pointwise"] for c in bt["by_class"]}))
    rows.sort(key=lambda r: r["images"])
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", required=True)
    ap.add_argument("--label", action="append", default=None)
    ap.add_argument("--table", default="raw_hard")
    ap.add_argument("--term", default="mask_loss"); ap.add_argument("--list", default="val")
    ap.add_argument("--label-version", default="asis"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--title", default="")
    ap.add_argument("--vline", action="append", default=[], help="images:label, vertical marker on every panel")
    args = ap.parse_args()
    labels = args.label or [os.path.basename(r.rstrip("/")).split("-")[0] for r in args.run_dir]
    runs = [(lab, load(r, args.label_version, args.seed, args.term, args.list, args.table)) for lab, r in zip(labels, args.run_dir)]

    fig, axes = plt.subplots(2, 3, figsize=(17, 8.6))
    (ax_plur, ax_eff, ax_lossc), (ax_hq, ax_ih, ax_rare) = axes
    for ri, (lab, rows) in enumerate(runs):
        if not rows:
            print("no rows for", lab); continue
        x = [r["images"] for r in rows]
        for c in CLASSES:
            if c not in rows[0]["by_class"]:
                continue
            ax_plur.plot(x, [r["by_class"][c]["prototypes_plurality_normalised"] for r in rows], color=COLORS[c], ls=LS[ri], lw=1.6, marker="o", ms=3.5)
            ax_eff.plot(x, [r["by_class"][c]["effective_prototypes"] for r in rows], color=COLORS[c], ls=LS[ri], lw=1.6, marker="o", ms=3.5)
            ax_lossc.plot(x, [r["loss_by_class"][c] for r in rows], color=COLORS[c], ls=LS[ri], lw=1.6, marker="o", ms=3.5)
        ax_hq.plot(x, [r["Hq"] for r in rows], color="#0072B2", ls=LS[ri], lw=1.8, marker="o", ms=4, label=f"{lab}: H(q)")
        ax_hq.plot(x, [r["loss"] for r in rows], color="#D55E00", ls=LS[ri], lw=1.8, marker="s", ms=4, label=f"{lab}: held-out loss")
        ax_ih.plot(x, [r["I_over_H"] for r in rows], color="#009E73", ls=LS[ri], lw=1.8, marker="o", ms=4, label=f"{lab}: I/H(class)")
        rare = [sum(r["by_class"][c]["prototypes_plurality_normalised"] for c in ("proton", "michel", "delta", "led")) for r in rows]
        mg = [sum(r["by_class"][c]["prototypes_plurality_normalised"] for c in ("muon", "ghost")) for r in rows]
        ax_rare.plot(x, rare, color="#E69F00", ls=LS[ri], lw=1.8, marker="o", ms=4, label=f"{lab}: proton+michel+delta+led")
        ax_rare.plot(x, mg, color="#0072B2", ls=LS[ri], lw=1.8, marker="s", ms=4, label=f"{lab}: muon+ghost")
        for r in rows:
            print(f"{lab:>28s} {r['images']:>11,d}  loss {r['loss']:.3f}  H(q) {r['Hq']:.3f}  I/H {r['I_over_H']:.3f}  effP {r['effP']:.0f}  "
                  + " ".join(f"{c[:3]}={r['by_class'][c]['prototypes_plurality_normalised']}" for c in CLASSES if c in r["by_class"]))
    ax_plur.set_title(f"prototypes won by plurality (class-normalised, {args.table})", loc="left", fontsize=10.5)
    ax_eff.set_title("effective prototypes per class", loc="left", fontsize=10.5)
    ax_lossc.set_title(f"held-out {args.term} per class / run mean (unit-free)", loc="left", fontsize=10.5)
    ax_lossc.axhline(1.0, color="#BBBBBB", lw=0.8)
    ax_hq.set_title("target entropy H(q) and held-out loss (nats)", loc="left", fontsize=10.5)
    ax_ih.set_title("I(class; prototype) / H(class)", loc="left", fontsize=10.5)
    ax_rare.set_title("prototypes won: rare group vs muon+ghost", loc="left", fontsize=10.5)
    for ax in axes.ravel():
        ax.set_xscale("log"); ax.grid(True, color="#E6E6E6", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_xlabel("images seen", fontsize=9); ax.tick_params(labelsize=8.5)
    for v in args.vline:
        xv, lab = v.split(":", 1)
        for ax in axes.ravel():
            ax.axvline(float(xv), color="#888888", lw=0.9, ls=(0, (2, 3)))
        axes[0, 0].annotate(lab, (float(xv), axes[0, 0].get_ylim()[1]), fontsize=7.5, color="#666666", ha="right", va="top", rotation=90, xytext=(-2, 0), textcoords="offset points")
    hc = [plt.Line2D([], [], color=COLORS[c], lw=2) for c in CLASSES]
    hr = [plt.Line2D([], [], color="#444444", ls=LS[i], lw=1.6) for i in range(len(runs))]
    ax_plur.legend(hc + hr, CLASSES + [lab for lab, _ in runs], fontsize=7.5, ncol=2, frameon=False)
    for ax in (ax_hq, ax_ih, ax_rare): ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle(args.title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(args.out, dpi=150)

if __name__ == "__main__":
    main()
