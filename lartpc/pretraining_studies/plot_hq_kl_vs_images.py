"""Target entropy H(q) and student KL(q||p) vs images seen, per cell (PI request 2026-11-10).

Reads the per-snapshot held-out decompositions written by probe_orchestration/pretext_loss_by_class.py
(sonata/p5e/<run>/pretext_loss_byclass_asis_seed0_img<N>.json, val list, 5000 events) and plots, side by side,
the n_points-weighted mean over the three loss terms (mask / roll_mask / unmask) of
  * entropy_pointwise  = H(q), the entropy of the teacher's Sinkhorn targets (the objective's floor), and
  * kl_pointwise       = KL(q||p), the part of the loss the student can still remove,
against images seen (log axis). One line per cell: colour = width, marker = compute tier; the 0.04/0.057
temperature cells are evaluated at the common teacher temperature 0.07 (dashed, hollow markers).
Run inside the pointcept container (matplotlib):  python3 lartpc/pretraining_studies/plot_hq_kl_vs_images.py
Writes exp/probes/analysis/hq_kl_vs_images_<date>.png and .csv.
"""
import csv, glob, json, os, re, sys, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = "sonata/p5e"
# (label, run dir, width, tier, kind)  kind: std = own temperature (0.07), tt07 = 0.04/0.057 cell read at 0.07
CELLS = [
    ("XS at C/4", "P5E.XS1-mc_lm_416k_c4_mup-s0", "XS", "C/4", "std"),
    ("S at C/36", "P5E.Sc36.lr32-mc_lm_416k_c36_lr32-s0", "S", "C/36", "std"),
    ("S at C/12", "P5E.Sc12.lr32-mc_lm_416k_c12_lr32-s0", "S", "C/12", "std"),
    ("S at C/4", "P5E.S9-mc_lm_416k_c4_lr16-s0", "S", "C/4", "std"),
    ("S at C", "P5E.Sc1.lr8-mc_lm_416k_c1_lr8-s0", "S", "C", "std"),
    ("M at C/36", "P5E.Mc36.lr32-mc_lm_416k_c36_mup_lr32-s0", "M", "C/36", "std"),
    ("M at C/12", "P5E.Mc12.lr32-mc_lm_416k_c12_mup_lr32-s0", "M", "C/12", "std"),
    ("M at C/4", "P5E.M4-mc_lm_416k_c4_mup-s0", "M", "C/4", "std"),
    ("L at C/36", "P5E.Lc36.lr32-mc_lm_416k_c36_mup_lr32-s0", "L", "C/36", "std"),
    ("L at C/12", "P5E.Lc12.lr32-mc_lm_416k_c12_mup_lr32-s0", "L", "C/12", "std"),
    ("L at C/4", "P5E.L7-mc_lm_416k_c4_mup_hd8-s0", "L", "C/4", "std"),
    ("L at C", "P5E.Lc1.lr8-mc_lm_416k_c1_mup_lr8-s0", "L", "C", "std"),
    ("S at C/12, 0.04/0.057", "P5E.Sc12.lr32tt04s057-mc_lm_416k_c12_lr32_tt04s057-s0", "S", "C/12", "tt07"),
    ("S at C/4, 0.04/0.057", "P5E.Sc4.lr16tt04s057-mc_lm_416k_c4_lr16_tt04s057-s0", "S", "C/4", "tt07"),
    ("S at C, 0.04/0.057 (running)", "P5E.Sc1.lr8tt04s057-mc_lm_416k_c1_lr8_tt04s057-s0", "S", "C", "tt07"),
    # the same cells at their TRAINING teacher temperature 0.04 (PI 2026-11-10: the entropy is not comparable
    # across training temperatures, so show the native read too; default output name = native temperature)
    ("S at C/12, 0.04/0.057 @0.04", "P5E.Sc12.lr32tt04s057-mc_lm_416k_c12_lr32_tt04s057-s0", "S", "C/12", "tt04"),
    ("S at C/4, 0.04/0.057 @0.04", "P5E.Sc4.lr16tt04s057-mc_lm_416k_c4_lr16_tt04s057-s0", "S", "C/4", "tt04"),
    ("S at C, 0.04/0.057 @0.04 (running)", "P5E.Sc1.lr8tt04s057-mc_lm_416k_c1_lr8_tt04s057-s0", "S", "C", "tt04"),
    # WSD schedule test (PI 2026-11-10): S at C/2, constant LR 0.8e-3 / momentum 0.994 until 5.95M images, then a
    # 32k-step cooldown; read at its own temperature 0.07 (default output name)
    ("S at C/2, WSD (cooled end 7.48M)", "P5E.Sc2.lr8wsd-mc_lm_416k_c2_lr8_wsd-s0", "S", "C/2", "wsd"),
    ("WSD branch, cooled to 4.57M", "P5E.Sc2.lr8wsd.cd7-mc_lm_416k_c2_lr8_wsd_cd7-s0", "S", "C/2", "wsdcd"),
]
WIDTH_COLOR = {"XS": "#2a78d6", "S": "#eb6834", "M": "#1baf7a", "L": "#eda100"}   # validated categorical slots 1-4
TIER_MARKER = {"C/36": "o", "C/12": "s", "C/4": "^", "C/2": "p", "C": "D"}
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
TERMS = ("mask_loss", "roll_mask_loss", "unmask_loss")


def read_cell(run, kind):
    pat = "pretext_loss_byclass_asis_seed0_evaltt07_img*.json" if kind == "tt07" else "pretext_loss_byclass_asis_seed0_img*.json"
    rows = []
    for f in glob.glob(os.path.join(ROOT, run, pat)):
        d = json.load(open(f))
        bt = d["lists"]["val"]["by_term"]
        n = sum(bt[t]["n_points"] for t in TERMS)
        H = sum(bt[t]["entropy_pointwise"] * bt[t]["n_points"] for t in TERMS) / n
        KL = sum(bt[t]["kl_pointwise"] * bt[t]["n_points"] for t in TERMS) / n
        L = sum(bt[t]["loss_pointwise"] * bt[t]["n_points"] for t in TERMS) / n
        img = d["images_seen"]
        if img is None:   # decompositions of model_last.pth (no images_seen in the checkpoint) carry it in the filename (2026-11-13)
            img = int(re.search(r"_img(\d+)\.json$", f).group(1))
        rows.append((int(img), H, KL, L, d["teacher_temp"]))
    return sorted(rows)


def main():
    date = datetime.date.today().isoformat()
    os.makedirs("exp/probes/analysis", exist_ok=True)
    out = f"exp/probes/analysis/hq_kl_vs_images_{date}"
    data = []
    for label, run, w, tier, kind in CELLS:
        rows = read_cell(run, kind)
        if rows:
            data.append((label, w, tier, kind, rows))
        print(f"{label:32s} {len(rows):2d} snapshots" + (f"  last: img {rows[-1][0]:>9d} H {rows[-1][1]:.3f} KL {rows[-1][2]:.3f}" if rows else ""))
    with open(out + ".csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["cell", "width", "tier", "eval_teacher_temp", "images_seen", "H_q", "KL", "loss"])
        for label, w, tier, kind, rows in data:
            for img, H, KL, L, tt in rows:
                wr.writerow([label, w, tier, tt, img, f"{H:.4f}", f"{KL:.4f}", f"{L:.4f}"])

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, (axH, axK) = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, idx, ylabel, title in ((axH, 1, "H(q)  [nats]", "Target entropy of the teacher's prototype assignments"),
                                   (axK, 2, "KL(q || p)  [nats]", "Student KL to the targets")):
        for label, w, tier, kind, rows in data:
            x = [r[0] for r in rows]; y = [r[idx] for r in rows]
            c = WIDTH_COLOR[w]
            if kind == "std":
                ax.plot(x, y, color=c, marker=TIER_MARKER[tier], ms=5.5, lw=1.8, ls="-", mfc=c, mec=SURFACE, mew=0.8, zorder=3)
            elif kind == "tt07":
                ax.plot(x, y, color=c, marker=TIER_MARKER[tier], ms=5.5, lw=1.4, ls="--", mfc=SURFACE, mec=c, mew=1.2, zorder=2)
            elif kind == "wsd":  # constant-LR schedule, dotted, filled pentagons
                ax.plot(x, y, color=c, marker=TIER_MARKER[tier], ms=6.5, lw=1.6, ls=(0, (1.5, 1.5)), mfc=c, mec=SURFACE, mew=0.8, zorder=4)
            elif kind == "wsdcd":  # cooldown branch off the WSD run: dotted, hollow pentagons
                ax.plot(x, y, color=c, marker=TIER_MARKER[tier], ms=7, lw=1.6, ls=(0, (1.5, 1.5)), mfc=SURFACE, mec=c, mew=1.3, zorder=5)
            else:  # tt04: native training temperature, dash-dot, hollow markers
                ax.plot(x, y, color=c, marker=TIER_MARKER[tier], ms=5.5, lw=1.4, ls=(0, (4, 1.5, 1, 1.5)), mfc=SURFACE, mec=c, mew=1.2, zorder=2)
        ax.set_xscale("log"); ax.set_xlabel("images seen (crops)"); ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.grid(True, which="major", color=GRID, lw=0.8); ax.grid(False, which="minor")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        # direct labels at the end of the full-C cells (relief for the contrast warning on aqua / yellow)
        for label, w, tier, kind, rows in data:
            if (tier == "C" and kind in ("std", "tt04") or (kind in ("wsd", "wsdcd") and idx == 1)) and rows:
                short = label if kind in ("std", "wsd", "wsdcd") else "S at C, 0.04/0.057 @0.04"
                dy = {"wsd": 9, "wsdcd": -9}.get(kind, 0)   # keep the two WSD labels off "S at C"
                ax.annotate(short, (rows[-1][0], rows[-1][idx]), xytext=(6, dy), textcoords="offset points",
                            va="center", fontsize=8.5, color=TEXT2)
    axH.axhline(8.318, color=GRID, lw=1, ls=":"); axH.annotate("ln 4096 (uniform)", (3e4, 8.318), xytext=(0, 3),
                                                                textcoords="offset points", fontsize=8, color=TEXT2)
    h_w = [Line2D([], [], color=WIDTH_COLOR[w], lw=2.5, label=f"width {w}") for w in ("XS", "S", "M", "L")]
    h_t = [Line2D([], [], color=TEXT2, marker=TIER_MARKER[t], ls="", ms=6, label=f"tier {t}") for t in ("C/36", "C/12", "C/4", "C/2", "C")]
    h_k = [Line2D([], [], color=TEXT2, lw=1.4, ls="--", marker="s", mfc=SURFACE, mec=TEXT2, ms=6, label="0.04/0.057 cells, read at 0.07"),
           Line2D([], [], color=TEXT2, lw=1.4, ls=(0, (4, 1.5, 1, 1.5)), marker="s", mfc=SURFACE, mec=TEXT2, ms=6, label="0.04/0.057 cells, read at 0.04 (training temp)"),
           Line2D([], [], color=TEXT2, lw=1.6, ls=(0, (1.5, 1.5)), marker="p", mfc=TEXT2, mec=SURFACE, ms=7, label="S at C/2, WSD schedule (constant LR to 5.95M)"),
           Line2D([], [], color=TEXT2, lw=1.6, ls=(0, (1.5, 1.5)), marker="p", mfc=SURFACE, mec=TEXT2, ms=7, label="WSD cooldown branch (2.91M -> 4.57M)")]
    fig.legend(handles=h_w + h_t + h_k, loc="lower center", frameon=False, fontsize=8.5, ncol=7, labelcolor=TEXT2,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.5, columnspacing=1.2)
    fig.suptitle(f"Held-out pretext loss decomposition vs images seen, loss = H(q) + KL  (val, 5000 events; {date})",
                 x=0.01, ha="left", fontsize=11.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(out + ".png", dpi=160, facecolor=SURFACE)
    print("wrote", out + ".png", out + ".csv")


if __name__ == "__main__":
    main()
