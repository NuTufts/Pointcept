#!/usr/bin/env python3
"""Two investigations of the full-C bend (PI request 2026-10-31).

A. Class split of the held-out pretext loss (pretext_loss_by_class.py jsons under
   sonata/p5e/<run>/pretext_loss_byclass_asis_seed0[_img<N>].json): is the stall of the
   point-averaged loss a class-imbalance effect (muon / ghost points saturate, rare
   classes keep learning)?  Tables of per-class loss / teacher entropy / KL by tier
   (S, M, L) and along the Sc1.lr8 snapshot ladder; contribution of each class to the
   C/4 -> C change.
B. Feature-rank scan (feature_stats.py jsons under exp/probes/<run>/img<N>/): effective
   rank, participation ratio, LDA mIoU, between/within scatter vs images seen for the
   S ladders (C/36, C/12, C/4, C at three rates), M4, L7, L0, against the probe mIoU.

    python3 lartpc/pretraining_studies/analyze_bend_investigations.py [exp/probes/analysis/bend_investigations_2026-10-31]
"""
import glob, json, os, re, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "exp/probes/analysis/bend_investigations_2026-10-31"
RUNS = {  # label: (run dir name, images seen at the final checkpoint)
    "Sc36": ("P5E.Sc36.lr32-mc_lm_416k_c36_lr32-s0", 415_680),
    "Sc12": ("P5E.Sc12.lr32-mc_lm_416k_c12_lr32-s0", 1_247_040),
    "S9 (C/4)": ("P5E.S9-mc_lm_416k_c4_lr16-s0", 3_741_120),
    "Sc1.lr8": ("P5E.Sc1.lr8-mc_lm_416k_c1_lr8-s0", 14_964_480),
    "Sc1.lr4": ("P5E.Sc1.lr4-mc_lm_416k_c1_lr4-s0", 14_964_480),
    "Sc1.lr16": ("P5E.Sc1.lr16-mc_lm_416k_c1_lr16-s0", 14_964_480),
    "XS1 (C/4)": ("P5E.XS1-mc_lm_416k_c4_mup-s0", 3_741_120),
    "Mc36": ("P5E.Mc36.lr32-mc_lm_416k_c36_mup_lr32-s0", 415_680),
    "Mc12": ("P5E.Mc12.lr32-mc_lm_416k_c12_mup_lr32-s0", 1_247_040),
    "M4 (C/4)": ("P5E.M4-mc_lm_416k_c4_mup-s0", 3_741_120),
    "Lc36": ("P5E.Lc36.lr32-mc_lm_416k_c36_mup_lr32-s0", 415_680),
    "Lc12": ("P5E.Lc12.lr32-mc_lm_416k_c12_mup_lr32-s0", 1_247_040),
    "L7 (C/4)": ("P5E.L7-mc_lm_416k_c4_mup_hd8-s0", 3_741_120),
    "L0 (C, lr2, old)": ("P5E.L0-mc_lm_416k-s0", 14_964_480),
}
S_TIERS = ["Sc36", "Sc12", "S9 (C/4)", "Sc1.lr8"]
CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led", "ghost"]
TERMS = ["mask_loss", "roll_mask_loss", "unmask_loss"]
W = {"mask_loss": 2 / 8, "roll_mask_loss": 2 / 8, "unmask_loss": 4 / 8}
COL = {"Sc36": "#9aa0a6", "Sc12": "#6c8ebf", "S9 (C/4)": "#1f5fbf", "Sc1.lr8": "#0b2e73", "Sc1.lr4": "#5aa9e6", "Sc1.lr16": "#9bd1ff",
       "XS1 (C/4)": "#555555", "Mc36": "#f3c58a", "Mc12": "#e8963e", "M4 (C/4)": "#b85c00",
       "Lc36": "#f2a0a0", "Lc12": "#e05252", "L7 (C/4)": "#9e1b1b", "L0 (C, lr2, old)": "#5c0a0a"}
CCOL = {"electron": "#1f77b4", "muon": "#d62728", "pion": "#2ca02c", "proton": "#ff7f0e", "gamma": "#9467bd", "michel": "#8c564b",
        "delta": "#e377c2", "led": "#7f7f7f", "ghost": "#000000"}


def load_byclass():
    rows = {}
    for lab, (run, dfin) in RUNS.items():
        for f in glob.glob(f"sonata/p5e/{run}/pretext_loss_byclass_asis_seed0*.json"):
            j = json.load(open(f)); m = re.search(r"_img(\d+)\.json$", f)
            d = int(m.group(1)) if m else dfin
            rows[(lab, d)] = j
    return rows


def combined(bt, cls=None, key="loss"):
    """weighted sum over terms of the per-class (or pointwise) value, with the training loss weights."""
    tot = 0.0
    for t in TERMS:
        if t not in bt: return None
        if cls is None:
            tot += W[t] * bt[t][f"{key}_pointwise"]
        else:
            if cls not in bt[t]["by_class"]: return None
            tot += W[t] * bt[t]["by_class"][cls][key]
    return tot


def fmt(v, nd=3):
    return "" if v is None else f"{v:.{nd}f}"


def section_a(md, fig_axes):
    rows = load_byclass()
    if not rows:
        md.append("No per-class jsons found yet.\n"); return
    md.append("## A. Per-class held-out pretext loss (val list; loss = per-point cross-entropy to the teacher target; KL = loss - H(teacher target))\n")
    md.append("Each term is split by the ssnet class of the matched TEACHER-side point; 'ghost' = larmatch ghost points kept in the pretraining inputs "
              "(include_ghosts=True; ~half the points after the 90% cosmic/ghost drop). Pointwise = point-weighted mean over all matched points "
              "(the official loss averages per view first; both are listed).\n")
    for lst in ("val", "train"):
        have = [(k, v) for k, v in rows.items() if lst in v["lists"]]
        if not have: continue
        md.append(f"\n### {lst} list: combined loss (2/8 mask + 2/8 roll_mask + 4/8 unmask) by class\n")
        hdr = "| cell | images | official | pointwise | H(q) | KL | " + " | ".join(CLASSES) + " |"
        md.append(hdr); md.append("|" + "---|" * (6 + len(CLASSES)))
        order = sorted(have, key=lambda kv: (list(RUNS).index(kv[0][0]), kv[0][1]))
        for (lab, d), j in order:
            L = j["lists"][lst]; bt = L["by_term"]
            md.append(f"| {lab} | {d/1e6:.2f}M | {L['official']['loss']:.4f} | {fmt(combined(bt), 4)} | {fmt(combined(bt, key='entropy'), 4)} | {fmt(combined(bt, key='kl'), 4)} | "
                      + " | ".join(fmt(combined(bt, c)) for c in CLASSES) + " |")
        # class fractions (from the mask term)
        (lab0, d0), j0 = order[0]
        fr = j0["lists"][lst]["by_term"]["mask_loss"]["by_class"]
        md.append("\nmask-term point fractions (" + lab0 + "): " + ", ".join(f"{c} {fr[c]['frac']:.3f}" for c in CLASSES if c in fr) + "\n")
        # per term, per class, S tiers
        for t in TERMS:
            md.append(f"\n### {lst} list: {t} by class (loss | KL)\n")
            md.append("| cell | images | pointwise | H(q) | " + " | ".join(CLASSES) + " |"); md.append("|" + "---|" * (4 + len(CLASSES)))
            for (lab, d), j in order:
                bt = j["lists"][lst]["by_term"]
                if t not in bt: continue
                bc = bt[t]["by_class"]
                md.append(f"| {lab} | {d/1e6:.2f}M | {bt[t]['loss_pointwise']:.3f} | {bt[t]['entropy_pointwise']:.3f} | "
                          + " | ".join((f"{bc[c]['loss']:.3f} \\| {bc[c]['kl']:.3f}" if c in bc else "") for c in CLASSES) + " |")
        # C/4 -> C change and class contributions (S width, val)
        k4, k1 = ("S9 (C/4)", 3_741_120), ("Sc1.lr8", 14_964_480)
        if k4 in rows and k1 in rows and lst in rows[k4]["lists"] and lst in rows[k1]["lists"]:
            b4, b1 = rows[k4]["lists"][lst]["by_term"], rows[k1]["lists"][lst]["by_term"]
            md.append(f"\n### {lst} list: S width, C/4 (S9) -> C (Sc1.lr8): change by class, combined loss\n")
            md.append("| class | frac | loss C/4 | loss C | d loss | KL C/4 | KL C | d KL | H(q) C/4 | H(q) C | frac x d loss |"); md.append("|" + "---|" * 11)
            tot = 0.0
            for c in CLASSES:
                l4, l1 = combined(b4, c), combined(b1, c); q4, q1 = combined(b4, c, "kl"), combined(b1, c, "kl"); h4, h1 = combined(b4, c, "entropy"), combined(b1, c, "entropy")
                if None in (l4, l1): continue
                frac = b1["mask_loss"]["by_class"][c]["frac"]; tot += frac * (l1 - l4)
                md.append(f"| {c} | {frac:.3f} | {l4:.3f} | {l1:.3f} | {l1-l4:+.3f} | {q4:.3f} | {q1:.3f} | {q1-q4:+.3f} | {h4:.3f} | {h1:.3f} | {frac*(l1-l4):+.4f} |")
            md.append(f"| all (pointwise) | 1 | {combined(b4):.3f} | {combined(b1):.3f} | {combined(b1)-combined(b4):+.3f} | {combined(b4,key='kl'):.3f} | {combined(b1,key='kl'):.3f} | "
                      f"{combined(b1,key='kl')-combined(b4,key='kl'):+.3f} | {combined(b4,key='entropy'):.3f} | {combined(b1,key='entropy'):.3f} | {tot:+.4f} |")
    # figure: per-class combined loss and KL vs images seen, S tiers (finals) + Sc1.lr8 ladder; val list
    ax_loss, ax_kl, ax_h = fig_axes
    for c in CLASSES:
        xs, ys, ks, hs = [], [], [], []
        for lab in S_TIERS:
            k = (lab, RUNS[lab][1])
            if k in rows and "val" in rows[k]["lists"]:
                bt = rows[k]["lists"]["val"]["by_term"]; v = combined(bt, c)
                if v is not None: xs.append(k[1]); ys.append(v); ks.append(combined(bt, c, "kl")); hs.append(combined(bt, c, "entropy"))
        ax_loss.plot(xs, ys, "-o", color=CCOL[c], label=c, ms=4); ax_kl.plot(xs, ks, "-o", color=CCOL[c], ms=4); ax_h.plot(xs, hs, "-o", color=CCOL[c], ms=4)
        lad = sorted([(d, j) for (lab, d), j in rows.items() if lab == "Sc1.lr8" and "val" in j["lists"]])
        if len(lad) > 1:
            xs = [d for d, _ in lad]; ys = [combined(j["lists"]["val"]["by_term"], c) for _, j in lad]; ks = [combined(j["lists"]["val"]["by_term"], c, "kl") for _, j in lad]
            hs = [combined(j["lists"]["val"]["by_term"], c, "entropy") for _, j in lad]
            ax_loss.plot(xs, ys, ":", color=CCOL[c], lw=1); ax_kl.plot(xs, ks, ":", color=CCOL[c], lw=1); ax_h.plot(xs, hs, ":", color=CCOL[c], lw=1)
    for a, t in zip(fig_axes, ("combined held-out loss by class (val)", "KL(q || p) by class", "teacher-target entropy H(q) by class")):
        a.set_xscale("log"); a.set_xlabel("images seen"); a.set_title(t, fontsize=10); a.grid(alpha=0.3)
    ax_loss.legend(fontsize=7, ncol=3)
    ax_loss.text(0.02, 0.02, "solid: S tier finals (C/36, C/12, C/4, C lr8)\ndotted: Sc1.lr8 snapshot ladder (mid-schedule)", transform=ax_loss.transAxes, fontsize=7, va="bottom")


def load_features():
    rows = {}
    for lab, (run, dfin) in RUNS.items():
        for f in glob.glob(f"exp/probes/{run}/img*/feature_stats_seed0.json"):
            d = int(re.search(r"img(\d+)", f).group(1)); rows[(lab, d)] = json.load(open(f))
    return rows


def load_probes():
    p = json.load(open("exp/probes/analysis/p5e_cells_2026-10-23.json"))
    out = {}
    for lab, (run, _) in RUNS.items():
        if run in p: out[lab] = {int(k): v for k, v in p[run].get("probes", {}).items()}
    return out


def section_b(md, axes):
    rows = load_features(); probes = load_probes()
    if not rows:
        md.append("No feature-stats jsons found yet.\n"); return
    md.append("\n## B. Feature geometry vs images seen (probe val set, frozen teacher backbone + up-cast features, seed 0)\n")
    md.append("| run | images | eff. rank | PR | dims 90% | Sb/Sw | mean sep | LDA mIoU | LDA acc | probe mIoU |"); md.append("|" + "---|" * 10)
    for (lab, d) in sorted(rows, key=lambda k: (list(RUNS).index(k[0]), k[1])):
        j = rows[(lab, d)]; g = j["global"]; pr = probes.get(lab, {}).get(d)
        md.append(f"| {lab} | {d/1e6:.3f}M | {g['effective_rank']:.1f} | {g['participation_ratio']:.1f} | {g['dims_for_90pct']} | {j['trace_Sb_over_trace_Sw']:.4f} | "
                  f"{j['mean_pairwise_separability']:.3f} | {j['lda']['miou']:.4f} | {j['lda']['accuracy']:.4f} | {fmt(pr, 4)} |")
    keys = [("effective_rank", "effective rank"), ("participation_ratio", "participation ratio"), ("lda_miou", "LDA mIoU (closed-form probe)"), ("sbsw", "tr(Sb)/tr(Sw)")]
    for a, (k, t) in zip(axes[:4], keys):
        for lab in RUNS:
            pts = sorted([(d, j) for (l, d), j in rows.items() if l == lab])
            if not pts: continue
            ys = [j["global"][k] if k in j["global"] else (j["lda"]["miou"] if k == "lda_miou" else j["trace_Sb_over_trace_Sw"]) for _, j in pts]
            a.plot([d for d, _ in pts], ys, "-o", color=COL[lab], label=lab, ms=3, lw=1.2)
        a.set_xscale("log"); a.set_title(t, fontsize=10); a.set_xlabel("images seen"); a.grid(alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2)
    # probe mIoU vs effective rank scatter
    a = axes[4]
    for lab in RUNS:
        xs, ys = [], []
        for (l, d), j in rows.items():
            if l == lab and d in probes.get(lab, {}): xs.append(j["global"]["effective_rank"]); ys.append(probes[lab][d])
        if xs: a.scatter(xs, ys, color=COL[lab], label=lab, s=14)
    a.set_xlabel("effective rank"); a.set_ylabel("probe mIoU (same snapshot)"); a.set_title("probe vs effective rank, all snapshots", fontsize=10); a.grid(alpha=0.3)
    # probe mIoU vs LDA mIoU
    a = axes[5]
    for lab in RUNS:
        xs, ys = [], []
        for (l, d), j in rows.items():
            if l == lab and d in probes.get(lab, {}): xs.append(j["lda"]["miou"]); ys.append(probes[lab][d])
        if xs: a.scatter(xs, ys, color=COL[lab], s=14)
    a.set_xlabel("LDA mIoU"); a.set_ylabel("probe mIoU"); a.set_title("trained probe vs closed-form LDA readout", fontsize=10); a.grid(alpha=0.3)
    # correlations within the Sc1.lr8 ladder and across all snapshots
    allx, ally, lx, ly = [], [], [], []
    for (l, d), j in rows.items():
        if d in probes.get(l, {}):
            allx.append(j["global"]["effective_rank"]); ally.append(probes[l][d])
            if l == "Sc1.lr8": lx.append(j["global"]["effective_rank"]); ly.append(probes[l][d])
    if len(allx) > 2: md.append(f"\nr(probe, effective rank): all snapshots {np.corrcoef(allx, ally)[0,1]:+.3f} (n={len(allx)})" + (f"; Sc1.lr8 ladder {np.corrcoef(lx, ly)[0,1]:+.3f} (n={len(lx)})" if len(lx) > 2 else "") + "\n")


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    md = [f"# Full-C bend investigations ({os.path.basename(OUT)})\n"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6)); section_a(md, ax); fig.tight_layout(); fig.savefig(OUT + "_byclass.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(16, 9)); section_b(md, ax.ravel()); fig.tight_layout(); fig.savefig(OUT + "_features.png", dpi=130); plt.close(fig)
    open(OUT + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md)); print("wrote", OUT + ".md / _byclass.png / _features.png")


if __name__ == "__main__":
    main()
