"""Per-class Chinchilla-with-floor vs saturating D_eff(R*) fits (PI request 2026-11-13).

Per-class held-out pretext loss (val, 5000 events, teacher temp 0.07, n_points-weighted over the three loss terms) at the
END of each of the 12 fit cells, from the pretext_loss_by_class.py JSONs. S at C = Sc1.lr8 (the only decomposed S@C cell).
Fits both forms per class with the same code as the total-loss comparison (chinchilla_vs_saturation.py); log-log panels.
"""
import sys, os, json, glob, numpy as np, matplotlib
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "lartpc/pretraining_studies")
import fit_compute_surface as F
from chinchilla_vs_saturation import chin_fit, sat_fit

RUNS = {("XS","c4"): "P5E.XS1-mc_lm_416k_c4_mup-s0",
        ("S","c36"): "P5E.Sc36.lr32-mc_lm_416k_c36_lr32-s0", ("M","c36"): "P5E.Mc36.lr32-mc_lm_416k_c36_mup_lr32-s0", ("L","c36"): "P5E.Lc36.lr32-mc_lm_416k_c36_mup_lr32-s0",
        ("S","c12"): "P5E.Sc12.lr32-mc_lm_416k_c12_lr32-s0", ("M","c12"): "P5E.Mc12.lr32-mc_lm_416k_c12_mup_lr32-s0", ("L","c12"): "P5E.Lc12.lr32-mc_lm_416k_c12_mup_lr32-s0",
        ("S","c4"): "P5E.S9-mc_lm_416k_c4_lr16-s0", ("M","c4"): "P5E.M4-mc_lm_416k_c4_mup-s0", ("L","c4"): "P5E.L7-mc_lm_416k_c4_mup_hd8-s0",
        ("S","c1"): "P5E.Sc1.lr8-mc_lm_416k_c1_lr8-s0", ("L","c1"): "P5E.Lc1.lr8-mc_lm_416k_c1_mup_lr8-s0"}
TERMS = ("mask_loss", "roll_mask_loss", "unmask_loss")
CLASSES = ["all", "ghost", "muon", "electron", "gamma", "proton", "pion", "delta", "led", "michel"]
COL = {"XS": "#8c8c8c", "S": "#1f77b4", "M": "#2ca02c", "L": "#d62728"}

def per_class(path):
    d = json.load(open(path)); v = d["lists"]["val"]["by_term"]; agg = {}
    for t in TERMS:
        for c, x in v[t]["by_class"].items():
            a = agg.setdefault(c, [0, 0.0]); a[0] += x["n"]; a[1] += x["loss"] * x["n"]
    out = {c: a[1] / a[0] for c, a in agg.items() if a[0] > 0}
    n = sum(v[t]["n_points"] for t in TERMS)
    out["all"] = sum(v[t]["loss_pointwise"] * v[t]["n_points"] for t in TERMS) / n
    return out

def load():
    cells = {}
    for key, run in RUNS.items():
        p = f"sonata/p5e/{run}/pretext_loss_byclass_asis_seed0_img{F.D[key[1]]}.json"
        if os.path.exists(p): cells[key] = per_class(p)
        else: print("missing", key, p, file=sys.stderr)
    return cells

def main():
    cells = load(); keys = list(cells)
    n = np.array([F.N[k[0]] for k in keys], float); d = np.array([F.D[k[1]] for k in keys], float)
    print(f"{len(keys)} cells: " + " ".join(f"{k[0]}@{k[1]}" for k in keys))
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.6)); axes = axes.ravel()
    dd = np.logspace(np.log10(3e5), np.log10(6.5e7), 300)
    rows = []
    for ax, cls in zip(axes, CLASSES):
        y = np.array([cells[k][cls] for k in keys])
        pc, rc = chin_fit(n, d, y, Emin=0.0); ps, rs, fs = sat_fit(n, d, y)   # floor bounded at 0 like the saturating form
        # S successive drops (floor-independent beta test), where all four S tiers exist
        S = {k[1]: cells[k][cls] for k in keys if k[0] == "S"}
        drops = [S[a] - S[b] for a, b in (("c36", "c12"), ("c12", "c4"), ("c4", "c1")) if a in S and b in S]
        rows.append((cls, pc, rc, ps, rs, drops))
        for w in ("XS", "S", "M", "L"):
            nn = F.N[w]
            ax.plot(dd, F.model(pc, nn, dd), ls="--", lw=1.4, color=COL[w], alpha=0.9)
            ax.plot(dd, fs(ps, nn, dd), ls="-", lw=1.6, color=COL[w], alpha=0.9)
            ks = [k for k in keys if k[0] == w]
            ax.scatter([F.D[k[1]] for k in ks], [cells[k][cls] for k in ks], s=40, color=COL[w], edgecolor="white", lw=0.8, zorder=5, label=f"{w}")
        for t, lab in (("c36", "C/36"), ("c12", "C/12"), ("c4", "C/4"), ("c1", "C")):
            ax.axvline(F.D[t], color="0.88", lw=0.8, zorder=0)
            ax.text(F.D[t], 0.99, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.45")
        lo, hi = y.min(), y.max(); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(lo / 1.16, hi * 1.03)
        yt = np.arange(np.floor(lo / 1.16 * 10) / 10, hi * 1.03 + 0.1, 0.2 if hi - lo > 0.8 else 0.1)
        ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
        ax.set_title(cls if cls != "all" else "all points (total loss)", fontsize=11, loc="left")
        ax.grid(axis="y", color="0.92", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        txt = (f"chin(E>=0): E {pc[0]:.2f} α {pc[2]:.2f} β {pc[4]:.2f} rms {np.sqrt(np.mean(rc**2)):.3f}\n"
               f"sat:  α {ps[2]:.2f} β {ps[4]:.2f} R* {np.exp(ps[5]):.1f} ep rms {np.sqrt(np.mean(rs**2)):.3f}")
        ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=7.8, va="bottom", family="monospace", bbox=dict(fc="white", ec="0.8", alpha=0.9))
    for ax in axes[5:]: ax.set_xlabel("images seen")
    for ax in axes[::5]: ax.set_ylabel("held-out loss (nats, log)")
    axes[0].legend(title="width", fontsize=8, title_fontsize=8, loc="upper right", frameon=False)
    fig.suptitle("Per-class held-out pretext loss at the end of each fit cell (teacher temp 0.07): Chinchilla + floor (dashed) vs saturating D_eff(R*) (solid); log-log", fontsize=12)
    fig.tight_layout()
    out = "exp/probes/analysis/perclass_chinchilla_vs_saturation_2026-11-13.png"; fig.savefig(out, dpi=140); print(out)
    print(f"\n{'class':9s} {'E':>5s} {'α':>5s} {'β':>5s} {'rms':>6s} | {'α':>5s} {'β':>5s} {'R*':>5s} {'rms':>6s} | S drops C/36>C/12>C/4>C | per-doubling")
    for cls, pc, rc, ps, rs, drops in rows:
        pd_ = [drops[i] / np.log2(F.D[b] / F.D[a]) for i, (a, b) in enumerate((("c36", "c12"), ("c12", "c4"), ("c4", "c1")))] if len(drops) == 3 else []
        print(f"{cls:9s} {pc[0]:5.2f} {pc[2]:5.2f} {pc[4]:5.2f} {np.sqrt(np.mean(rc**2)):6.3f} | {ps[2]:5.2f} {ps[4]:5.2f} {np.exp(ps[5]):5.1f} {np.sqrt(np.mean(rs**2)):6.3f} | "
              + " ".join(f"{x:6.3f}" for x in drops) + " | " + " ".join(f"{x:6.3f}" for x in pd_))

if __name__ == "__main__":
    main()
