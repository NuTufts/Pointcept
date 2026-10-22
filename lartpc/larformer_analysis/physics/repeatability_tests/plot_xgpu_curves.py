#!/usr/bin/env python3
"""Plot the paired cross-GPU photon curves saved by xgpu_photon_curves.py (one or more .npz) as a PNG."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C_A, C_B, INK, MUTED = "#2a78d6", "#eb6834", "#1f2328", "#6b7280"
files = sys.argv[1:-1]; out = sys.argv[-1]
import matplotlib.gridspec as gridspec
nf = len(files)
fig = plt.figure(figsize=(11, 4.6 * nf), dpi=150)
gs = gridspec.GridSpec(3 * nf - 1, 2, figure=fig, height_ratios=[3, 1.3, 0.55] * (nf - 1) + [3, 1.3], hspace=0.08, wspace=0.25)
axes = np.array([[fig.add_subplot(gs[3 * r + k, c]) for c in range(2)] for r in range(nf) for k in range(2)]).reshape(2 * nf, 2)
for r, f in enumerate(files):
    z = np.load(f, allow_pickle=True); EB = z["EB"]; S = z["S"]; la, lb = str(z["label_a"]), str(z["label_b"])
    x = np.array([(EB[i] + EB[i + 1]) / 2 if np.isfinite(EB[i + 1]) else EB[i] + 100 for i in range(EB.size - 1)])
    w = np.array([(EB[i + 1] - EB[i]) / 2 if np.isfinite(EB[i + 1]) else 100 for i in range(EB.size - 1)])
    title = f.split("xgpu_curves_")[-1].replace(".npz", "").replace("_", " ")
    for c, (yA, yB, nA, nB, lo, hi, ylab, xlab, p) in enumerate((
            (z["effA"], z["effB"], S[1], S[3], z["lo"][0], z["hi"][0], "photon efficiency\n(matched, IoU ≥ 0.5, class γ)", "true photon energy [MeV]", z["pperm"][0]),
            (z["purA"], z["purB"], S[5], S[7], z["lo"][1], z["hi"][1], "photon purity\n(pred. γ instances ≥ 50 % true γ)", "reco photon energy [MeV] (calibrated proxy)", z["pperm"][1]))):
        ax, axd = axes[2 * r, c], axes[2 * r + 1, c]
        for y, nn, col, lab, dx in ((yA, nA, C_A, la, -6), (yB, nB, C_B, lb, 6)):
            err = np.sqrt(np.clip(y * (1 - y), 0, None) / np.clip(nn, 1, None))
            ax.errorbar(x + dx, y, yerr=err, color=col, lw=2, marker="o", ms=5, capsize=0, label=lab)
        d = yB - yA
        axd.axhline(0, color=MUTED, lw=1); axd.fill_between(x, lo, hi, color=MUTED, alpha=0.18, step=None, lw=0)
        axd.plot(x, d, color=INK, lw=2, marker="o", ms=5)
        ax.set_ylabel(ylab, color=INK); ax.set_ylim(0, 1.02); ax.set_xlim(0, 1180); axd.set_xlim(0, 1180)
        axd.set_ylabel(f"{lb} − {la}", color=INK); axd.set_xlabel(xlab, color=INK)
        m = np.nanmax(np.abs(np.concatenate([lo, hi, d])[np.isfinite(np.concatenate([lo, hi, d]))])) if np.isfinite(d).any() else 0.1
        axd.set_ylim(-1.15 * m, 1.15 * m)
        ax.tick_params(labelbottom=False)
        if r < nf - 1: axd.tick_params(labelbottom=False); axd.set_xlabel("")
        ax.set_title(f"{title} — whole-curve paired permutation p = {p:.2f}", fontsize=10, color=INK, loc="left")
        for a in (ax, axd):
            a.grid(True, color="#e5e7eb", lw=0.8); a.set_axisbelow(True)
            for s in ("top", "right"): a.spines[s].set_visible(False)
            a.tick_params(colors=MUTED, labelsize=8)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        for xi, nn in zip(x, nA):
            ax.text(xi, 0.02, f"{int(nn)}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
fig.savefig(out, bbox_inches="tight"); print("wrote", out)
