#!/usr/bin/env python3
"""Prototype <-> class maps that are valid across the Sonata (assignment) and DOS (softmap) objectives
(PI question 2026-11-02), and their correlation with the linear probe.

Reads the <run>/pretext_loss_byclass_asis_seed0<suffix>.json written by pretext_loss_by_class.py (val list,
mask term unless --term) for the six C/12 objective cells and the fit cells, and reports per cell and table:
  raw_hard   argmax of the RAW teacher prototype similarity   (head's partition of feature space; scale-free)
  raw_soft   softmax of the raw similarity at a fixed temperature (un-balanced teacher posterior)
  loss_joint the joint the loss integrates over                (objective-side; class marginal = loss mass per class)
  counts     argmax of the balanced target                     (legacy; not interpretable in softmap mode)
with I(class; prototype)/H(class), purity, occupancy, per-class effective prototypes, next to the probe final mIoU,
the LDA proxy and the feature effective rank. Correlations are over all cells, the objective cells and the fit cells.

    analyze_prototype_class_map.py [--suffix _protomap] [--term mask_loss] [--out exp/probes/analysis/prototype_class_map_<date>]
"""
import argparse, glob, json, os, re, sys
import numpy as np

CELLS_JSON = "exp/probes/analysis/p5e_cells_2026-10-23.json"
D_END = {"c36": 415680, "c12": 1247040, "c4": 3741120, "c1": 14964480}
#        label, short id, group, width, tier
CELLS = [("uniform (Sc12.lr32)", "P5E.Sc12.lr32", "objective", "S", "c12"),
         ("zipf (assignment)", "P5E.Sc12.lr32z", "objective", "S", "c12"),
         ("noghost", "P5E.Sc12.lr32ng", "objective", "S", "c12"),
         ("visible", "P5E.Sc12.lr32v", "objective", "S", "c12"),
         ("softmap", "P5E.Sc12.lr32sm", "objective", "S", "c12"),
         ("dos", "P5E.Sc12.lr32dos", "objective", "S", "c12"),
         ("S C/36", "P5E.Sc36.lr32", "fit", "S", "c36"), ("M C/36", "P5E.Mc36.lr32", "fit", "M", "c36"), ("L C/36", "P5E.Lc36.lr32", "fit", "L", "c36"),
         ("M C/12", "P5E.Mc12.lr32", "fit", "M", "c12"), ("L C/12", "P5E.Lc12.lr32", "fit", "L", "c12"),
         ("XS C/4", "P5E.XS1", "fit", "XS", "c4"), ("S C/4", "P5E.S9", "fit", "S", "c4"), ("M C/4", "P5E.M4", "fit", "M", "c4"), ("L C/4", "P5E.L7", "fit", "L", "c4"),
         ("S C", "P5E.Sc1.lr8", "fit", "S", "c1"), ("L C (L0, untuned lr)", "P5E.L0", "fit", "L", "c1")]
TABLES = ["raw_hard", "raw_soft", "loss_joint", "counts"]
RARE = ["proton", "michel", "delta", "led", "gamma", "pion", "muon", "ghost"]
OBJ_COL = {"uniform": "#000000", "zipf": "#CC79A7", "noghost": "#999999", "visible": "#56B4E9", "softmap": "#009E73", "dos": "#D55E00"}
WCOL = {"XS": "#999999", "S": "#0072B2", "M": "#E69F00", "L": "#D55E00"}
TIER_MK = {"c36": "v", "c12": "s", "c4": "o", "c1": "D"}


def run_of(cells, short):
    m = [k for k in cells if k.startswith(short + "-")]
    assert len(m) == 1, (short, m)
    return m[0]


def feature_stats(run, D):
    """effective rank and LDA mIoU of the feature_stats json nearest (in images) to D; the C/4 cells' stats sit at the
    3,072,000 probe snapshot, not at D_END."""
    fs = glob.glob(f"exp/probes/{run}/img*/feature_stats_seed0.json") + glob.glob(f"exp/probes/_adhoc/{run}/img*/feature_stats_seed0.json")
    if not fs:
        return None, None
    f = min(fs, key=lambda f: abs(int(re.search(r"img(\d+)", f).group(1)) - D))
    j = json.load(open(f)); return j["global"]["effective_rank"], j["lda"]["miou"]


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    from scipy.stats import rankdata
    return pearson(rankdata(x), rankdata(y)) if len(x) >= 3 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_protomap")
    ap.add_argument("--term", default="mask_loss")
    ap.add_argument("--list", default="val")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()
    cells = json.load(open(CELLS_JSON))
    date = re.search(r"\d{4}-\d{2}-\d{2}", args.suffix) or None
    out = args.out or f"exp/probes/analysis/prototype_class_map{args.suffix}"
    rows = []
    for lab, short, grp, w, tier in CELLS:
        run = run_of(cells, short)
        f = f"sonata/p5e/{run}/pretext_loss_byclass_asis_seed0{args.suffix}.json"
        if not os.path.exists(f):
            print(f"  missing {f}", file=sys.stderr); continue
        j = json.load(open(f)); bt = j["lists"][args.list]["by_term"][args.term]
        D = D_END[tier] if short != "P5E.L0" else 13824000
        p = cells[run]["probes"]; probe = p.get(str(D), p[max(p, key=int)])
        rank, lda = feature_stats(run, D)
        lda = cells[run].get("lda_miou_final", lda)
        r = dict(label=lab, short=short, run=run, group=grp, width=w, tier=tier, D=D, probe=probe, lda=lda, eff_rank=rank,
                 target_mode=bt.get("target_mode"), n_points=bt["n_points"], proto_temp=bt.get("proto_temp"),
                 heldout_loss=j["lists"][args.list]["official"]["loss"], tables={})
        freq = {c: v["frac"] for c, v in bt["by_class"].items() if c != "unlabelled"}
        freq = {c: v / sum(freq.values()) for c, v in freq.items()}   # over the labelled classes, like the tables' class marginal
        for t in TABLES:
            s = bt["prototype_tables"][t]; mi = s["mutual_information"]
            r["tables"][t] = dict(I_over_H_class=mi["I_over_H_class"], I=mi["I"], purity=mi["purity"], H_proto_over_log_P=mi["H_proto_over_log_P"],
                                  occupied=s["occupied"], effective_prototypes=mi["effective_prototypes"],
                                  class_mass=mi["class_marginal"], class_mass_over_freq={c: mi["class_marginal"].get(c, 0) / freq[c] for c in freq if freq[c] > 0},
                                  eff_protos_by_class={c: v["effective_prototypes"] for c, v in s["by_class"].items()},
                                  plurality_by_class={c: v["prototypes_plurality_normalised"] for c, v in s["by_class"].items()})
        rows.append(r)
    if not rows:
        sys.exit("no inputs")
    json.dump(rows, open(out + ".json", "w"), indent=1)

    md = [f"# Prototype <-> class maps across objectives ({args.list} list, {args.term}, suffix {args.suffix})\n",
          "Tables: raw_hard = argmax of the raw teacher prototype similarity (head partition, same construction in every objective); "
          "raw_soft = softmax of the raw similarity at a fixed temperature; loss_joint = the joint the loss integrates over "
          "(assignment: q; softmap: S_T n_cloud/K); counts = argmax of the balanced target (legacy, not interpretable in softmap mode). "
          "I/H = I(class; prototype)/H(class) over labelled classes; purity = sum_k max_c P(c,k); eff.P = exp H(prototype).\n"]
    md.append("## A. Per cell\n")
    md.append("| cell | group | mode | probe | LDA | eff.rank | " + " | ".join(f"{t} I/H | {t} purity | {t} eff.P" for t in TABLES) + " |")
    md.append("|---|---|---|---|---|---|" + "---|" * (3 * len(TABLES)))
    for r in rows:
        md.append(f"| {r['label']} | {r['group']} | {r['target_mode']} | {r['probe']:.4f} | {fmt(r['lda'])} | {fmt(r['eff_rank'], 1)} | " +
                  " | ".join(f"{r['tables'][t]['I_over_H_class']:.3f} | {r['tables'][t]['purity']:.3f} | {r['tables'][t]['effective_prototypes']:.0f}" for t in TABLES) + " |")
    md.append("\n## B. Correlation with the probe (Pearson r / Spearman rho; n cells)\n")
    md.append("| quantity | all | objective cells | fit cells |")
    md.append("|---|---|---|---|")
    groups = {"all": rows, "objective": [r for r in rows if r["group"] == "objective"], "fit": [r for r in rows if r["group"] == "fit"]}
    quantities = [(f"{t} {k}", lambda r, t=t, k=k: r["tables"][t][k]) for t in TABLES for k in ("I_over_H_class", "purity")]
    quantities += [("eff.rank", lambda r: r["eff_rank"]), ("LDA", lambda r: r["lda"]), ("held-out loss", lambda r: r["heldout_loss"])]
    for name, fn in quantities:
        cells_ = []
        for g, rs in groups.items():
            xy = [(fn(r), r["probe"]) for r in rs if fn(r) is not None]
            if len(xy) < 3:
                cells_.append("-"); continue
            x, y = zip(*xy); cells_.append(f"{pearson(x, y):+.2f} / {spearman(x, y):+.2f} (n={len(x)})")
        md.append(f"| {name} | " + " | ".join(cells_) + " |")
    md.append("\n## C. Class mass of the loss joint relative to the class frequency (the objective's reweighting of the classes)\n")
    md.append("| cell | " + " | ".join(RARE) + " |"); md.append("|---|" + "---|" * len(RARE))
    for r in rows:
        if r["group"] != "objective" and r["short"] not in ("P5E.S9",):
            continue
        m = r["tables"]["loss_joint"]["class_mass_over_freq"]
        md.append(f"| {r['label']} | " + " | ".join(f"{m.get(c, float('nan')):.2f}" for c in RARE) + " |")
    md.append("\n## D. Effective prototypes per class, raw_hard table (how many head cells a class spreads over)\n")
    md.append("| cell | " + " | ".join(RARE) + " |"); md.append("|---|" + "---|" * len(RARE))
    for r in rows:
        e = r["tables"]["raw_hard"]["eff_protos_by_class"]
        md.append(f"| {r['label']} | " + " | ".join(f"{e.get(c, float('nan')):.0f}" for c in RARE) + " |")
    md.append("\n## E. Prototypes where the class has the plurality of the class-normalised share, raw_hard table\n")
    md.append("| cell | " + " | ".join(RARE) + " |"); md.append("|---|" + "---|" * len(RARE))
    for r in rows:
        e = r["tables"]["raw_hard"]["plurality_by_class"]
        md.append(f"| {r['label']} | " + " | ".join(f"{e.get(c, 0)}" for c in RARE) + " |")
    md.append("\n## F. Prototype capacity of the rare classes (raw_hard table): sum over proton+michel+delta+led of the effective prototypes, "
              "and of the plurality counts; balance = H(plurality share over classes)/ln(n classes)\n")
    md.append("| cell | probe | rare eff.P | rare plurality | balance | muon+ghost plurality |"); md.append("|---|---|---|---|---|---|")
    rare4 = ["proton", "michel", "delta", "led"]
    for r in rows:
        e = r["tables"]["raw_hard"]["eff_protos_by_class"]; pl = r["tables"]["raw_hard"]["plurality_by_class"]
        share = np.array([pl.get(c, 0) for c in RARE if c in pl], float); share = share[share > 0] / max(share.sum(), 1)
        bal = float(-(share * np.log(share)).sum() / np.log(len([c for c in RARE if c in pl]))) if len(share) > 1 else None
        r["rare_eff_protos"] = float(sum(e.get(c, 0) for c in rare4)); r["rare_plurality"] = int(sum(pl.get(c, 0) for c in rare4)); r["plurality_balance"] = bal
        md.append(f"| {r['label']} | {r['probe']:.4f} | {r['rare_eff_protos']:.0f} | {r['rare_plurality']} | {fmt(bal, 3)} | {pl.get('muon', 0) + pl.get('ghost', 0)} |")
    md.append("")
    for name, key in (("rare eff.P", "rare_eff_protos"), ("rare plurality", "rare_plurality"), ("balance", "plurality_balance")):
        cells_ = []
        for g, rs in groups.items():
            xy = [(r[key], r["probe"]) for r in rs if r[key] is not None]
            x, y = zip(*xy); cells_.append(f"{pearson(x, y):+.2f} / {spearman(x, y):+.2f} (n={len(x)})")
        md.append(f"- correlation with probe, {name}: all {cells_[0]}; objective {cells_[1]}; fit {cells_[2]}")
    json.dump(rows, open(out + ".json", "w"), indent=1)
    open(out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    if not args.no_fig:
        figure(rows, out)
    print(f"\nwrote {out}.md/.json" + ("" if args.no_fig else f"/.png"))


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "savefig.dpi": 200})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    fitr = [r for r in rows if r["group"] == "fit"]; objr = [r for r in rows if r["group"] == "objective"]

    def scatter(ax, fn, xlabel, ttl):
        for r in rows:
            x, y = fn(r), r["probe"]
            if r["group"] == "objective":
                key = r["label"].split()[0]
                ax.plot(x, y, "s", ms=8, color=OBJ_COL.get(key, "#000000"), mec="white", mew=0.6, zorder=3)
                ax.annotate(key, (x, y), xytext=(5, -3), textcoords="offset points", fontsize=7.5)
            else:
                ax.plot(x, y, TIER_MK[r["tier"]], ms=6, color=WCOL[r["width"]], mec="white", mew=0.5, zorder=2)
                ax.annotate(r["label"].replace(" (L0, untuned lr)", " (L0)"), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=6.5, color="#555555")
        ra, rf, ro = (pearson([fn(r) for r in g], [r["probe"] for r in g]) for g in (rows, fitr, objr))
        ax.set_title(f"{ttl}\nPearson r: all {fmtr(ra)}, fit cells {fmtr(rf)}, objective cells {fmtr(ro)}")
        ax.set_xlabel(xlabel); ax.set_ylabel("probe mIoU (final head, 8 classes)")

    scatter(axes[0, 0], lambda r: r["tables"]["raw_hard"]["I_over_H_class"], "I(class; prototype) / H(class)",
            "head partition (argmax of the raw teacher similarity)")
    scatter(axes[0, 1], lambda r: r["tables"]["loss_joint"]["I_over_H_class"], "I(class; prototype) / H(class)",
            "loss joint (what each objective integrates over)")
    scatter(axes[1, 0], lambda r: r["rare_plurality"], "prototypes won by proton+michel+delta+led (plurality of class-normalised share)",
            "prototype capacity given to the rare classes (head partition)")
    ax = axes[1, 1]
    cls = ["muon", "ghost", "pion", "gamma", "proton", "delta", "michel", "led"]
    xs = np.arange(len(cls)); nb = len(objr); wdt = 0.8 / max(nb, 1)
    for i, r in enumerate(objr):
        key = r["label"].split()[0]; m = r["tables"]["loss_joint"]["class_mass_over_freq"]
        ax.bar(xs + (i - (nb - 1) / 2) * wdt, [m.get(c, np.nan) for c in cls], wdt * 0.92, color=OBJ_COL.get(key, "#000000"), label=key, edgecolor="white", linewidth=0.5)
    ax.axhline(1, color="#555555", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels(cls, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("loss mass / class frequency"); ax.set_title("class reweighting by the loss joint\n(= 1 for every assignment-mode cell; only the Zipf softmap prior moves it)")
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out + ".png", bbox_inches="tight"); plt.close(fig)


def fmtr(v):
    return "-" if v is None else f"{v:+.2f}"


if __name__ == "__main__":
    main()
