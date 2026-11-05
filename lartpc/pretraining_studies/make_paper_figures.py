#!/usr/bin/env python3
"""Candidate figures for the scaling-law paper (PAPER_FINDINGS_2026-11-02.md, section D).

Run inside the analysis container from the repo root (matplotlib is not in the login env):
  apptainer exec -B /cluster:/cluster /cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif \
      python3 lartpc/pretraining_studies/make_paper_figures.py [outdir]
Default outdir: exp/probes/analysis/paper_figs/ (PNG + PDF per figure, plus README.md with the data sources).

Inputs (all existing result files, nothing is recomputed on GPU):
  exp/probes/analysis/p5e_cells_2026-10-23.json          probes per snapshot, train-log losses, tiers
  sonata/p5e/<run>/pretext_loss_asis_seed0.json           held-out eval-mode loss (val/train subsets, per term)
  sonata/p5e/<run>/pretext_loss_byclass_asis_seed0.json   per-class H(q)/KL decomposition, prototype occupancy
  sonata/p5e/<run>/..._val_mask_loss_class_x_prototype.npz class x prototype counts (teacher argmax, assignment mode)
  exp/probes/<run>/img*/feature_stats_seed0.json          effective rank, separability, LDA per snapshot
  exp/probes/<run>/img*/train.log                         per-class probe IoU (final eval line)
  plot_probe_per_class.py                                 per-class probe table of the 10 fit cells + L0, supervised ceiling
"""
import glob, itertools, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_probe_per_class import ROWS as PC_ROWS, L0 as PC_L0, SUPERVISED, CLS as PC_CLS, fits as pc_fits

ROOT = os.getcwd()
CELLS = json.load(open("exp/probes/analysis/p5e_cells_2026-10-23.json"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "exp/probes/analysis/paper_figs"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.dpi": 200})
# Okabe-Ito (colourblind-safe); colour follows the entity (width or objective), never its rank
WCOL = {"XS": "#999999", "S": "#0072B2", "M": "#E69F00", "L": "#D55E00"}
TIER_LS = {"c36": ":", "c12": "-.", "c4": "--", "c1": "-"}
TIER_MK = {"c36": "v", "c12": "s", "c4": "o", "c1": "D"}
TIER_NAME = {"c36": "C/36 (1 ep)", "c12": "C/12 (3 ep)", "c4": "C/4 (9 ep)", "c1": "C (36 ep)"}
OBJ = [("uniform", "P5E.Sc12.lr32-mc_lm_416k_c12_lr32-s0", "#000000", "uniform Sonata"),
       ("zipf", "P5E.Sc12.lr32z-mc_lm_416k_c12_lr32_zipf13-s0", "#CC79A7", "Zipf prior (assignment)"),
       ("noghost", "P5E.Sc12.lr32ng-mc_lm_416k_c12_lr32_noghost-s0", "#999999", "ghost-free inputs"),
       ("visible", "P5E.Sc12.lr32v-mc_lm_416k_c12_lr32_visible-s0", "#56B4E9", "visible-only student"),
       ("softmap", "P5E.Sc12.lr32sm-mc_lm_416k_c12_lr32_softmap-s0", "#009E73", "softmap target"),
       ("dos", "P5E.Sc12.lr32dos-mc_lm_416k_c12_lr32_dos-s0", "#D55E00", "DOS (visible+softmap+Zipf)")]
CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
NPAR = {"XS": 2.43e6, "S": 9.68e6, "M": 22.7e6, "L": 90.8e6}
D_END = {"c36": 415680, "c12": 1247040, "c4": 3741120, "c1": 14964480}
D_PROBE = {"c36": 415680, "c12": 1247040, "c4": 3072000, "c1": 14964480}

def run_of(short):
    m = [k for k in CELLS if k.startswith(short + "-")]
    assert len(m) == 1, (short, m)
    return m[0]

def heldout(short, key="loss", lst="val"):
    # resolve the run dir on disk (the cells-json key of Lc1.lr8 lacks the "_mup" of its run dir)
    dirs = glob.glob(f"sonata/p5e/{short}-*/pretext_loss_asis_seed0.json")
    if not dirs:
        return None
    f = dirs[0]
    return json.load(open(f))["lists"][lst][key]

def trainlog(short):
    v = CELLS[run_of(short)]
    return v.get("final_loss_last_ninth", v["epochs"][-1])

def probe_final(short, D=None):
    p = CELLS[run_of(short)]["probes"]
    if D is not None and str(D) in p:
        return p[str(D)]
    return p[max(p, key=int)]

def ladder(short):
    p = CELLS[run_of(short)]["probes"]
    xs = sorted(int(k) for k in p)
    return np.array(xs), np.array([p[str(x)] for x in xs])

def per_class_from_log(run, img="img001247040"):
    logs = glob.glob(f"exp/probes/{run}/{img}/train.log")
    if not logs:
        return None
    txt = open(logs[0]).read()
    idx = txt.rfind("Val result")
    vals = re.findall(r"Class_\d-(\w+) Result: iou/accuracy ([0-9.]+)", txt[idx:])
    return {c: float(v) for c, v in vals}

def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")

# ---------------------------------------------------------------- fit cells (12): every tier incl. full C
# PI 2026-11-05: the repeated-data penalty is part of the law; the full-C cells are fit points, not tests.
FIT = {  # tier -> width -> short id
    "c36": {"S": "P5E.Sc36.lr32", "M": "P5E.Mc36.lr32", "L": "P5E.Lc36.lr32"},
    "c12": {"S": "P5E.Sc12.lr32", "M": "P5E.Mc12.lr32", "L": "P5E.Lc12.lr32"},
    "c4": {"XS": "P5E.XS1", "S": "P5E.S9", "M": "P5E.M4", "L": "P5E.L7"},
    "c1": {"S": "P5E.Sc1.lr8", "L": "P5E.Lc1.lr8"},
}
HELDOUT_CELL = {"P5E.Sc1.lr8": "P5E.Sc1.lr4"}   # held-out axis: the S optimum at C is the lr4 cell (as in fit_compute_surface.py)
REF = {"L0": ("L", "P5E.L0", 13824000)}      # untuned rate, old inputs: reference only
U_EVENTS = 415680                            # unique events in the training list; D = U * epochs
from scipy.optimize import least_squares

def deff(D, Rs):
    """Muennighoff et al. 2023 effective data: U + U R* (1 - exp(-R/R*)), R = epochs - 1."""
    R = D / U_EVENTS - 1.0
    return U_EVENTS + U_EVENTS * Rs * (1.0 - np.exp(-R / Rs))

def law(X, E, lA, a, lB, b, lRs):
    N, D = X
    return E + np.exp(lA) * N ** (-a) + np.exp(lB) * deff(D, np.exp(lRs)) ** (-b)

def heldout_cell(short):
    alt = HELDOUT_CELL.get(short)
    return alt if alt and heldout(alt) is not None else short

def fit_law(axis):
    N, D, y = [], [], []
    for tier, cells in FIT.items():
        for w, s in cells.items():
            N.append(NPAR[w]); D.append(D_END[tier])
            y.append(trainlog(s) if axis == "trainlog" else heldout(heldout_cell(s)))
    N, D, y = map(np.array, (N, D, y))
    best = None
    for a0, b0, lRs0 in itertools.product([0.2, 0.4], [0.1, 0.3, 0.6], [np.log(3), np.log(8), np.log(25)]):
        r = least_squares(lambda p: law((N, D), *p) - y, [y.min(), 4, a0, 5, b0, lRs0],
                          bounds=([0, -20, 0.01, -20, 0.05, np.log(0.5)], [10, 30, 3, 40, 3, np.log(200)]), max_nfev=40000)
        if best is None or r.cost < best.cost: best = r
    rms = np.sqrt(np.mean(best.fun ** 2))
    return best.x, rms

def probe_law(X, c, u, v, lRs):
    N, D = X
    return c + u * np.log10(N) + v * np.log10(deff(D, np.exp(lRs)))

def fit_probe_law():
    N, D, y = [], [], []
    for tier, cells in FIT.items():
        for w, s in cells.items():
            N.append(NPAR[w]); D.append(D_PROBE[tier]); y.append(probe_final(s, D_PROBE[tier]))
    N, D, y = map(np.array, (N, D, y))
    X0 = np.c_[np.ones(len(y)), np.log10(N), np.log10(D)]
    c0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    best = None
    for lRs0 in (np.log(3), np.log(8), np.log(25), np.log(80)):
        r = least_squares(lambda p: probe_law((N, D), *p) - y, [c0[0], c0[1], c0[2], lRs0],
                          bounds=([-10, -5, -5, np.log(0.5)], [10, 5, 5, np.log(200)]), max_nfev=40000)
        if best is None or r.cost < best.cost: best = r
    return best.x, best.fun

# ================================================================ Fig 1: compute surface
def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    dd = np.logspace(np.log10(3.5e5), np.log10(1.7e7), 100)
    fits = {}
    for ax, axis, ylab in ((axes[0], "trainlog", "pretext loss, train-log tail"),
                           (axes[1], "heldout", "pretext loss, held-out (eval mode)")):
        popt, rms = fit_law(axis); fits[axis] = (popt, rms)
        for w in ("XS", "S", "M", "L"):
            ax.plot(dd, law((NPAR[w], dd), *popt), color=WCOL[w], lw=1.2, alpha=0.6, ls="-" if w != "XS" else ":")
        for tier, cells in FIT.items():
            for w, s in cells.items():
                yv = trainlog(s) if axis == "trainlog" else heldout(heldout_cell(s))
                ax.plot(D_END[tier], yv, TIER_MK[tier], color=WCOL[w], ms=6, mec="white", mew=0.6)
        w, s, Dl0 = REF["L0"]
        yv = trainlog(s) if axis == "trainlog" else heldout(s)
        ax.plot(Dl0, yv, "x", color=WCOL[w], ms=7, mew=1.5)
        ax.annotate("L0 (untuned rate, old inputs)", (Dl0, yv), xytext=(-8, -9), textcoords="offset points",
                    ha="right", va="top", fontsize=7, color=WCOL[w])
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.08 * (hi - lo), hi)
        E, lA, a, lB, b, lRs = popt
        ax.set_title(ylab, fontsize=9)
        ax.text(0.03, 0.04, f"E + A/N^α + B/D_eff^β\nα {a:.2f}  β {b:.2f}  R* {np.exp(lRs):.1f} ep  E {E:.2f}\nrms {rms:.3f}",
                transform=ax.transAxes, fontsize=7, color="#444", va="bottom")
        ax.set_xscale("log"); ax.set_xlabel("images seen D (crops)"); ax.set_ylabel("loss (nats)")
    # probe panel
    ax = axes[2]; coef, res = fit_probe_law()
    for w in ("XS", "S", "M", "L"):
        ax.plot(dd, probe_law((NPAR[w], dd), *coef), color=WCOL[w], lw=1.2, alpha=0.6, ls="-" if w != "XS" else ":")
    for tier, cells in FIT.items():
        for w, s in cells.items():
            ax.plot(D_PROBE[tier], probe_final(s, D_PROBE[tier]), TIER_MK[tier], color=WCOL[w], ms=6, mec="white", mew=0.6)
    w, s, Dl0 = REF["L0"]; yv = probe_final(s, Dl0)
    ax.plot(Dl0, yv, "x", color=WCOL[w], ms=7, mew=1.5)
    ax.annotate(f"L0 {yv:.3f} (law {probe_law((NPAR['L'], Dl0), *coef):.3f})", (Dl0, yv),
                xytext=(-8, -4), textcoords="offset points", ha="right", va="top", fontsize=7, color=WCOL[w])
    ax.set_xscale("log"); ax.set_xlabel("images seen D (crops)"); ax.set_ylabel("linear-probe mIoU (8 classes)")
    ax.set_title("frozen linear probe", fontsize=9)
    ax.text(0.97, 0.04, f"{coef[0]:.2f} + {coef[1]:.3f} log₁₀N + {coef[2]:.3f} log₁₀D_eff\nR* {np.exp(coef[3]):.1f} ep  rms {np.sqrt(np.mean(res**2)):.4f}",
            transform=ax.transAxes, fontsize=7, color="#444", va="bottom", ha="right")
    handles = [Line2D([], [], color=WCOL[w], lw=2, label=f"{w} ({NPAR[w]/1e6:.3g}M enc. params)") for w in ("XS", "S", "M", "L")]
    handles += [Line2D([], [], marker=TIER_MK[t], color="#444", ls="", label=TIER_NAME[t]) for t in ("c36", "c12", "c4", "c1")]
    handles += [Line2D([], [], marker="x", color="#444", ls="", label="reference, not fitted")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.suptitle("Fig. 1  Compute surface over width (N) and images seen (D) with the repeated-data penalty "
                 "D_eff = U + U·R*(1 − e^{−(epochs−1)/R*}), U = 415,680 events; all 12 cells fitted", y=1.02)
    savefig(fig, "fig1_compute_surface")
    return fits, coef

# ================================================================ Fig 2: LR sweeps per tier + muP transfer
S_SWEEP = {  # tier -> [(lr, short)]
    "c36": [(0.8e-3, "P5E.Sc36.lr8"), (1.6e-3, "P5E.Sc36.lr16"), (3.2e-3, "P5E.Sc36.lr32"), (6.4e-3, "P5E.Sc36.lr64")],
    "c12": [(0.8e-3, "P5E.Sc12.lr8"), (1.6e-3, "P5E.Sc12.lr16"), (3.2e-3, "P5E.Sc12.lr32"), (6.4e-3, "P5E.Sc12.lr64")],
    "c4": [(1e-4, "P5E.S6"), (2e-4, "P5E.S5"), (4e-4, "P5E.S7"), (8e-4, "P5E.S8"), (1.6e-3, "P5E.S9"), (3.2e-3, "P5E.S10"), (6.4e-3, "P5E.S11")],
    "c1": [(0.4e-3, "P5E.Sc1.lr4"), (0.8e-3, "P5E.Sc1.lr8"), (1.6e-3, "P5E.Sc1.lr16")],
}
OLD_INPUTS = {"P5E.S5", "P5E.S6", "P5E.S7"}  # Isambard-era inputs: train-log loss ~0.06 lower, not comparable
MUP = [  # label, width, tier, [(lr/lr_transferred, short)]
    ("M at C/4", "M", "c4", [(0.5, "P5E.M5"), (1, "P5E.M4"), (2, "P5E.M6")]),
    ("L at C/4 (hd8 family)", "L", "c4", [(0.5, "P5E.L8"), (1, "P5E.L7"), (2, "P5E.L9")]),
    ("L at C/36", "L", "c36", [(0.5, "P5E.Lc36.lr16"), (1, "P5E.Lc36.lr32"), (2, "P5E.Lc36.lr64")]),
]
TIER_COL = {"c36": "#56B4E9", "c12": "#009E73", "c4": "#E69F00", "c1": "#D55E00"}  # sequential-ish in compute

def fig2():
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, axis, ylab in ((axes[0, 0], "trainlog", "Δ train-log loss (to tier min)"),
                           (axes[0, 1], "heldout", "Δ held-out loss (to tier min)"),
                           (axes[0, 2], "probe", "Δ probe mIoU (to tier max)")):
        for tier, pts in S_SWEEP.items():
            lrs = np.array([p[0] for p in pts])
            if axis == "trainlog":
                ys = np.array([trainlog(s) for _, s in pts]); ys = ys - ys.min()
            elif axis == "heldout":
                ys = np.array([heldout(s) for _, s in pts]); ys = ys - ys.min()
            else:
                ys = np.array([probe_final(s, D_PROBE[tier]) for _, s in pts]); ys = ys - ys.max()
            ax.plot(lrs, ys, "-", color=TIER_COL[tier], lw=1.4, marker=TIER_MK[tier], ms=5, label=TIER_NAME[tier])
            if tier == "c4" and axis == "trainlog":
                for lr, s in pts:
                    if s in OLD_INPUTS:
                        ax.plot(lr, trainlog(s) - min(trainlog(x) for _, x in pts), TIER_MK[tier], mfc="white", mec=TIER_COL[tier], ms=6)
        ax.set_xscale("log"); ax.set_xlabel("peak learning rate (S width, SP = muP base)"); ax.set_ylabel(ylab)
        if axis == "probe":
            ax.axhline(-0.005, color="#999", lw=0.8, ls=":"); ax.text(1.1e-4, -0.005, " ±0.005 neighbour scatter", fontsize=7, va="bottom", color="#666")
    axes[0, 0].set_title("S width: train-log axis (open = Isambard-era inputs, −0.06 offset)", fontsize=8.5)
    axes[0, 1].set_title("S width: held-out axis (common inputs)", fontsize=8.5)
    axes[0, 2].set_title("S width: probe axis", fontsize=8.5)
    axes[0, 0].legend(frameon=False)
    # optimum vs D
    ax = axes[1, 0]
    opt = {"c36": (3.2e-3, 2.9e-3, 3.2e-3), "c12": (3.8e-3, 3.8e-3, 1.6e-3), "c4": (1.6e-3, 1.6e-3, 1.6e-3), "c1": (0.6e-3, 0.4e-3, 0.86e-3)}
    for i, (lab, mk) in enumerate((("train-log parabola", "o"), ("held-out parabola / bracket", "s"), ("probe", "^"))):
        ax.plot([D_END[t] for t in opt], [opt[t][i] for t in opt], mk, ms=[9, 7, 5][i], label=lab,
                color=["#000000", "#0072B2", "#009E73"][i], mec="white")
    dd = np.logspace(np.log10(3e5), np.log10(2e7), 50)
    ax.plot(dd, 1.6e-3 * (dd / D_END["c4"]) ** -0.5, "--", color="#999", lw=1, label="∝ D^-0.5 through C/4")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("images seen at end of schedule D"); ax.set_ylabel("optimal peak lr (S width)")
    ax.set_title("the optimal rate falls with schedule length", fontsize=8.5); ax.legend(frameon=False, fontsize=7)
    # muP transfer brackets
    ax = axes[1, 1]
    for lab, w, tier, pts in MUP:
        xs = [p[0] for p in pts]; ys = np.array([trainlog(s) for _, s in pts]); ys = ys - ys[1]
        ax.plot(xs, ys, color=WCOL[w], ls=TIER_LS[tier], marker=TIER_MK[tier], ms=5, lw=1.4, label=lab)
    ax.axvline(1, color="#999", lw=0.8, ls=":")
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2]); ax.set_xticklabels(["½×", "transferred", "2×"])
    ax.set_xlabel("lr relative to the S-tuned rate (muP, S base)"); ax.set_ylabel("Δ train-log loss (to transferred)")
    ax.set_title("muP transfer: minimum interior at the S rate for M and L", fontsize=8.5); ax.legend(frameon=False, fontsize=7)
    ax = axes[1, 2]
    for lab, w, tier, pts in MUP:
        xs = [p[0] for p in pts]; ys = np.array([probe_final(s, D_PROBE[tier]) for _, s in pts]); ys = ys - ys[1]
        ax.plot(xs, ys, color=WCOL[w], ls=TIER_LS[tier], marker=TIER_MK[tier], ms=5, lw=1.4, label=lab)
    ax.axvline(1, color="#999", lw=0.8, ls=":")
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2]); ax.set_xticklabels(["½×", "transferred", "2×"])
    ax.set_xlabel("lr relative to the S-tuned rate"); ax.set_ylabel("Δ probe mIoU (to transferred)")
    ax.set_title("same brackets on the probe axis", fontsize=8.5); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Fig. 2  Learning-rate sweeps per compute tier (S) and muP rate transfer to M and L", y=1.0)
    fig.tight_layout()
    savefig(fig, "fig2_lr_sweeps_mup")

# ================================================================ Fig 3: loss vs probe scatter
def width_of(short):
    m = re.match(r"P5E\.(XS|S|M|L)", short)
    return m.group(1)

def tier_of(run):
    v = CELLS[run]
    if v.get("tier") in TIER_LS:
        return v["tier"]
    n = len(v.get("epochs", []))
    return {9: "c4", 36: "c1", 144: "c1", 576: "c1", 2304: "c1"}.get(n)

def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = []
    for run, v in CELLS.items():
        short = run.split("-")[0]
        if short.startswith("P5E.Sc12.lr32") and short != "P5E.Sc12.lr32":
            continue  # objective ablations: Fig 7
        if not v.get("probes"):
            continue
        ho = heldout(short); tier = tier_of(run)
        if ho is None or tier is None:
            continue
        D = D_PROBE[tier] if tier != "c1" else max(int(k) for k in v["probes"])
        rows.append((short, width_of(short), tier, trainlog(short), ho, probe_final(short, D)))
    for ax, col, xlab in ((axes[0], 4, "held-out pretext loss (eval mode, common inputs)"), (axes[1], 3, "train-log tail loss (own inputs; Isambard cells read ~0.06 low)")):
        for r in rows:
            ax.plot(r[col], r[5], TIER_MK[r[2]], color=WCOL[r[1]], ms=6, mec="white", mew=0.5, alpha=0.9)
        xs = np.array([r[col] for r in rows]); ys = np.array([r[5] for r in rows])
        rr = np.corrcoef(xs, ys)[0, 1]
        ax.set_xlabel(xlab); ax.set_ylabel("linear-probe mIoU at the cell's final snapshot")
        ax.set_title(f"all {len(rows)} cells, r = {rr:.2f}", fontsize=8.5)
        ax.invert_xaxis()
    # L-bracket inset on the held-out panel
    ax = axes[0]
    ins = ax.inset_axes([0.08, 0.55, 0.42, 0.42])
    lb = [r for r in rows if r[1] == "L" and r[2] == "c4"]
    for r in lb:
        ins.plot(r[4], r[5], "o", color=WCOL["L"], ms=5, mec="white")
        ins.annotate(r[0].replace("P5E.", ""), (r[4], r[5]), xytext=(3, 2), textcoords="offset points", fontsize=6.5)
    ins.invert_xaxis(); ins.set_title("L cells at C/4 (rate / geometry bracket)", fontsize=7); ins.tick_params(labelsize=6)
    ins.grid(True)
    handles = [Line2D([], [], marker="o", color=WCOL[w], ls="", label=w) for w in ("XS", "S", "M", "L")]
    handles += [Line2D([], [], marker=TIER_MK[t], color="#444", ls="", label=TIER_NAME[t]) for t in TIER_MK]
    fig.legend(handles=handles, loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle("Fig. 3  Pretext loss vs frozen-probe mIoU across all cells: lower loss does not imply a better representation within a width", y=1.0)
    fig.tight_layout()
    savefig(fig, "fig3_loss_vs_probe")

# ================================================================ Fig 4: H(q) + KL decomposition and components
TERM_W = {"mask_loss": 2 / 8, "roll_mask_loss": 2 / 8, "unmask_loss": 4 / 8}
BYCLASS_CELLS = {"S": [("c36", "P5E.Sc36.lr32"), ("c12", "P5E.Sc12.lr32"), ("c4", "P5E.S9"), ("c1", "P5E.Sc1.lr8")],
                 "M": [("c36", "P5E.Mc36.lr32"), ("c12", "P5E.Mc12.lr32"), ("c4", "P5E.M4")],
                 "L": [("c36", "P5E.Lc36.lr32"), ("c12", "P5E.Lc12.lr32"), ("c4", "P5E.L7"), ("c1", "P5E.L0")]}

def byclass(short):
    f = f"sonata/p5e/{run_of(short)}/pretext_loss_byclass_asis_seed0.json"
    return json.load(open(f))["lists"]["val"]["by_term"] if os.path.exists(f) else None

def combined(bt, key, cls=None):
    tot = 0.0
    for t, w in TERM_W.items():
        tot += w * (bt[t][key] if cls is None else bt[t]["by_class"][cls][{"loss_pointwise": "loss", "entropy_pointwise": "entropy", "kl_pointwise": "kl"}[key]])
    return tot

def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    for w, cells in BYCLASS_CELLS.items():
        xs, H, K = [], [], []
        for tier, s in cells:
            bt = byclass(s)
            if bt is None:
                continue
            xs.append(D_END[tier]); H.append(combined(bt, "entropy_pointwise")); K.append(combined(bt, "kl_pointwise"))
        xs, H, K = map(np.array, (xs, H, K))
        ax.plot(xs, H + K, "-", color=WCOL[w], marker="o", ms=5, lw=1.4, label=f"{w}: loss = H(q) + KL")
        ax.plot(xs, H, "--", color=WCOL[w], marker="s", ms=4, lw=1.1, label=f"{w}: H(q) teacher-target entropy")
        ax.plot(xs, K, ":", color=WCOL[w], marker="^", ms=4, lw=1.1, label=f"{w}: KL(q‖p) student fit")
    ax.set_xscale("log"); ax.set_xlabel("images seen D"); ax.set_ylabel("nats per point (held-out val)")
    ax.set_title("the loss decrease is target sharpening: H(q) falls, KL rises", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, ncol=1, loc="center left", bbox_to_anchor=(0.0, 0.42))
    # per-class change C/4 -> C for S
    ax = axes[1]
    b4, b1 = byclass("P5E.S9"), byclass("P5E.Sc1.lr8")
    cls = CLASSES + ["ghost"]
    x = np.arange(len(cls)); wd = 0.27
    for i, (key, lab, col) in enumerate((("loss_pointwise", "Δ loss", "#000000"), ("entropy_pointwise", "Δ H(q)", "#0072B2"), ("kl_pointwise", "Δ KL", "#D55E00"))):
        d = [combined(b1, key, c) - combined(b4, key, c) for c in cls]
        ax.bar(x + (i - 1) * wd, d, wd, color=col, label=lab)
    frac = [b1["mask_loss"]["by_class"][c]["frac"] for c in cls]
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{f*100:.1f}%" if f < 0.01 else f"{c}\n{f*100:.0f}%" for c, f in zip(cls, frac)], fontsize=7)
    ax.axhline(0, color="#444", lw=0.8); ax.set_ylabel("change C/4 → C (nats per point)")
    ax.set_title("S width, C/4 → C by class (label = share of pretraining points)", fontsize=8.5); ax.legend(frameon=False)
    # components held-out vs tier per width
    ax = axes[2]
    for w, cells in BYCLASS_CELLS.items():
        for term, ls, mk in (("mask_loss", "-", "o"), ("roll_mask_loss", "--", "s"), ("unmask_loss", ":", "^")):
            xs, ys = [], []
            for tier, s in cells:
                v = heldout(s, term)
                if v is None:
                    continue
                xs.append(D_END[tier]); ys.append(v)
            ax.plot(xs, ys, ls, color=WCOL[w], marker=mk, ms=4, lw=1.1)
    ax.set_xscale("log"); ax.set_xlabel("images seen D"); ax.set_ylabel("held-out loss by term (nats)")
    ax.set_title("components: S masked terms regress at C, L's keep falling", fontsize=8.5)
    handles = [Line2D([], [], color=WCOL[w], lw=2, label=w) for w in ("S", "M", "L")]
    handles += [Line2D([], [], color="#444", ls=ls, marker=mk, label=lab) for lab, ls, mk in (("mask", "-", "o"), ("roll-mask", "--", "s"), ("unmask (view consistency)", ":", "^"))]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Fig. 4  What the pretext loss measures: entropy/KL decomposition by tier and class, and the per-term bend at C", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig4_loss_decomposition")

# ================================================================ Fig 5: feature geometry along training
FEAT_LADDERS = [("S", "c36", "P5E.Sc36.lr32"), ("S", "c12", "P5E.Sc12.lr32"), ("S", "c4", "P5E.S9"), ("S", "c1", "P5E.Sc1.lr8"),
                ("M", "c4", "P5E.M4"), ("L", "c4", "P5E.L7"), ("L", "c1", "P5E.L0")]

def feat_ladder(short):
    run = run_of(short); out = []
    for f in glob.glob(f"exp/probes/{run}/img*/feature_stats_seed0.json"):
        j = json.load(open(f)); img = int(re.search(r"img(\d+)", f).group(1))
        out.append((img, j["global"]["effective_rank"], j["trace_Sb_over_trace_Sw"], j["lda"]["miou"]))
    return np.array(sorted(out))

def fig5():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for w, tier, s in FEAT_LADDERS:
        a = feat_ladder(s)
        if len(a) < 5:
            continue
        lab = f"{w} {TIER_NAME[tier].split()[0]}" + (" (untuned lr)" if s == "P5E.L0" else "")
        for ax, col in zip(axes, (1, 2, 3)):
            ax.plot(a[:, 0], a[:, col], TIER_LS[tier], color=WCOL[w], marker=TIER_MK[tier], ms=3.5, lw=1.2, label=lab)
    axes[0].set_ylabel("effective rank exp(H) of feature covariance"); axes[0].set_title("rank: transient collapse, width-set peak, fall in the anneal", fontsize=8.5)
    axes[1].set_ylabel("class separability tr(S_b)/tr(S_w)"); axes[1].set_title("separability keeps rising through the anneal", fontsize=8.5)
    axes[2].set_ylabel("closed-form LDA mIoU (≈ probe)"); axes[2].set_title("LDA readout = probe proxy (r 0.999)", fontsize=8.5)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("images seen")
    axes[0].legend(frameon=False, fontsize=7); axes[1].set_xlim(left=2.5e5)
    axes[1].set_title("separability from 0.3M images on: rises through the anneal", fontsize=8.5)
    fig.suptitle("Fig. 5  Frozen teacher-feature geometry vs images seen (probe val set), by width and schedule", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig5_feature_geometry")

# ================================================================ Fig 6: per-class probe scaling
S_AT_C = ("S", 14964480, [0.6061, 0.7014, 0.9131, 0.3360, 0.7843, 0.4993, 0.5104, 0.5755, 0.5296])  # Sc1.lr8 final; report "Full-C S PROBES DONE" item 4

def fig6():
    F = pc_fits()
    fig, axes = plt.subplots(3, 3, figsize=(12, 9.5)); dd = np.logspace(np.log10(3e5), np.log10(1.7e7), 50)
    for ax, (j, c) in zip(axes.flat, enumerate(PC_CLS)):
        f = F[c]
        for w in ("XS", "S", "M", "L"):
            ax.plot(dd, f["c"] + f["per_decade_N"] * np.log10(NPAR[w]) + f["per_decade_D"] * np.log10(dd), color=WCOL[w], lw=1.1, alpha=0.6,
                    ls="-" if w != "XS" else ":")
        for name, (w, D, vals) in PC_ROWS.items():
            tier = "c36" if D == 415680 else "c12" if D == 1247040 else "c4"
            ax.plot(D, vals[j], TIER_MK[tier], color=WCOL[w], ms=5.5, mec="white", mew=0.5)
        ax.plot(PC_L0[1], PC_L0[2][j], "x", color=WCOL["L"], ms=7, mew=1.5)
        ax.plot(S_AT_C[1], S_AT_C[2][j], "D", mfc="white", mec=WCOL["S"], ms=6, mew=1.3)
        ax.axhline(SUPERVISED[c], color="#0b0b0b", lw=0.8, ls=":")
        ax.text(3.2e5, SUPERVISED[c], f" supervised {SUPERVISED[c]:.3f}", fontsize=7, va="top")
        ax.set_xscale("log"); ax.set_title(f"{c}: {f['per_decade_N']:+.3f}/dec N, {f['per_decade_D']:+.3f}/dec D", fontsize=8.5)
        ax.set_ylabel("IoU" if c != "mIoU" else "mIoU")
    for ax in axes[-1]:
        ax.set_xlabel("images seen D")
    handles = [Line2D([], [], color=WCOL[w], lw=2, label=w) for w in ("XS", "S", "M", "L")]
    handles += [Line2D([], [], marker=TIER_MK[t], color="#444", ls="", label=TIER_NAME[t]) for t in ("c36", "c12", "c4")]
    handles += [Line2D([], [], marker="D", mfc="white", mec=WCOL["S"], ls="", label="S at C (out of sample)"),
                Line2D([], [], marker="x", color=WCOL["L"], ls="", label="L0 (reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=9, bbox_to_anchor=(0.5, -0.03), frameon=False)
    fig.suptitle("Fig. 6  Per-class linear-probe IoU vs images seen; lines = linear-in-logs fit on the 10 tier cells; dotted = supervised ceiling", y=1.0)
    fig.tight_layout()
    savefig(fig, "fig6_per_class_scaling")

# ================================================================ Fig 7: objective ablation at C/12
def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    for key, run, col, lab in OBJ:
        x, y = ladder(run.split("-")[0])
        ax.plot(x, y, "-", color=col, marker="o", ms=4, lw=1.6 if key in ("uniform", "dos") else 1.1, label=f"{lab}  {y[-1]:.3f}")
    u = CELLS[OBJ[0][1]]["probes"]["1247040"]
    ax.axhline(u, color="#000", lw=0.7, ls=":")
    # context: other uniform cells at C/12 and S at C/4
    for s, lab, w in (("P5E.Mc12.lr32", "M, C/12", "M"), ("P5E.Lc12.lr32", "L, C/12", "L")):
        ax.plot(1247040, probe_final(s), "_", color=WCOL[w], ms=14, mew=2)
        ax.annotate(f"uniform {lab}", (1247040, probe_final(s)), xytext=(5, -3), textcoords="offset points", fontsize=6.5, color=WCOL[w])
    ax.plot(3072000, probe_final("P5E.S9", 3072000), "_", color=WCOL["S"], ms=14, mew=2)
    ax.annotate("uniform S, C/4", (3072000, probe_final("P5E.S9", 3072000)), xytext=(5, -3), textcoords="offset points", fontsize=6.5, color=WCOL["S"])
    ax.set_xscale("log"); ax.set_xlabel("images seen"); ax.set_ylabel("linear-probe mIoU")
    ax.set_title("S width, C/12 budget: probe ladders by objective", fontsize=8.5); ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax = axes[1]
    x = np.arange(len(CLASSES)); n = len(OBJ); wd = 0.8 / n
    for i, (key, run, col, lab) in enumerate(OBJ):
        pc = per_class_from_log(run)
        if pc is None:
            continue
        ax.bar(x + (i - (n - 1) / 2) * wd, [pc[c] for c in CLASSES], wd, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, fontsize=8); ax.set_ylabel("probe IoU at 1.25M images")
    ax.set_title("per-class IoU at the final snapshot", fontsize=8.5); ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Fig. 7  Objective ablation at fixed width and compute (S, C/12, lr 3.2e-3): the target definition moves the probe more than width or 3× compute", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig7_objective_ablation")

# ================================================================ Fig 8: prototype occupancy (assignment-mode cells)
OCC_CELLS = [("S9", "S", "c4", "P5E.S9"), ("Sc1.lr8", "S", "c1", "P5E.Sc1.lr8"), ("L7", "L", "c4", "P5E.L7"), ("L0", "L", "c1", "P5E.L0"),
             ("Sc12.lr32z (Zipf, assignment)", "S", "c12", "P5E.Sc12.lr32z")]

def occupancy(short):
    f = f"sonata/p5e/{run_of(short)}/pretext_loss_byclass_asis_seed0_val_mask_loss_class_x_prototype.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f); return z["counts"].astype(float), list(z["class_names"])

def entropy(p):
    p = p[p > 0]; p = p / p.sum(); return float(-(p * np.log(p)).sum())

def fig8():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]; mi_rows = []
    for lab, w, tier, s in OCC_CELLS:
        o = occupancy(s)
        if o is None:
            continue
        counts, names = o
        tot = counts.sum(1); frac = tot / tot.sum()
        col = "#CC79A7" if "z" in s.split(".")[-1] else WCOL[w]
        for i, c in enumerate(names):
            if c in CLASSES + ["ghost"] and tot[i] > 0:
                ax.plot(frac[i], np.exp(entropy(counts[i])), TIER_MK[tier], color=col, ms=6, mec="white", mew=0.5)
                if lab == "S9":
                    ax.annotate(c, (frac[i], np.exp(entropy(counts[i]))), xytext=(4, 3), textcoords="offset points", fontsize=7)
        # mutual information fraction
        P = counts / counts.sum(); pc = P.sum(1); pk = P.sum(0)
        nz = P > 0
        MI = float((P[nz] * np.log(P[nz] / (pc[:, None] * pk[None, :])[nz])).sum())
        Hc = entropy(pc); occ = int((pk > 0).sum()); mi_rows.append((lab, w, tier, MI / Hc, occ, np.exp(entropy(pk))))
    ax.axhline(4096, color="#444", lw=0.8, ls=":"); ax.text(0.03, 4096, "all 4096 prototypes", fontsize=7, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("class share of pretraining points (val, mask term)")
    ax.set_ylabel("effective number of prototypes used by the class, exp(H)")
    ax.set_title("uniform prior: dominant classes spread over ~the whole vocabulary", fontsize=8.5)
    handles = [Line2D([], [], marker=TIER_MK[t], color=WCOL[w], ls="", label=lab) for lab, w, t, s in OCC_CELLS if occupancy(s) is not None]
    handles[-1] = Line2D([], [], marker="s", color="#CC79A7", ls="", label=OCC_CELLS[-1][0]) if any("z" in r[0] for r in mi_rows) else handles[-1]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left")
    ax = axes[1]
    x = np.arange(len(mi_rows))
    ax.bar(x, [r[3] for r in mi_rows], color=["#CC79A7" if "Zipf" in r[0] else WCOL[r[1]] for r in mi_rows])
    for i, r in enumerate(mi_rows):
        ax.text(i, r[3] + 0.005, f"{r[4]} used\n{r[5]:.0f} eff.", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in mi_rows], fontsize=7.5, rotation=15)
    ax.set_ylabel("I(class; prototype) / H(class)"); ax.set_ylim(0, max(r[3] for r in mi_rows) * 1.35)
    ax.set_title("the assignment carries 13–27% of the class entropy", fontsize=8.5)
    fig.suptitle("Fig. 8  Prototype occupancy of the teacher's argmax target (assignment-mode cells; softmap/DOS cells have no per-point assignment)", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig8_prototype_occupancy")
    return mi_rows

if __name__ == "__main__":
    fits, coef = fig1()
    fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); mi = fig8()
    with open(f"{OUT}/README.md", "w") as f:
        f.write("# Candidate paper figures (generated by lartpc/pretraining_studies/make_paper_figures.py)\n\n")
        for ax_, (popt, rms) in fits.items():
            E, lA, a, lB, b, lRs = popt
            f.write(f"- fig1 {ax_} repeat-penalised law (12 cells): E {E:.3f} A {np.exp(lA):.3g} alpha {a:.3f} B {np.exp(lB):.3g} beta {b:.3f} R* {np.exp(lRs):.2f} epochs rms {rms:.4f}\n")
        f.write(f"- fig1 probe linear in log N, log D_eff (12 cells): c {coef[0]:.3f} per-decade N {coef[1]:.4f} per-decade D_eff {coef[2]:.4f} R* {np.exp(coef[3]):.2f} epochs\n")
        f.write("- D convention: loss and probe fit points sit at the schedule's end D (415,680 / 1,247,040 / 3,741,120) as in fit_compute_surface.py; the C/4 probe values are the 3,072,000 snapshot (82% of the schedule). Fig 6 (per plot_probe_per_class.py) places the C/4 probe points at 3,072,000 instead, hence its slightly different per-decade slopes.\n")
        f.write("- fig8 I(class;proto)/H(class): " + ", ".join(f"{r[0]} {r[3]:.3f} ({r[4]} used, {r[5]:.0f} eff.)" for r in mi) + "\n\n")
        f.write(open(__file__).read().split('"""')[1])
    print("done")
