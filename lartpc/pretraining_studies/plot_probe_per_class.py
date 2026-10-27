#!/usr/bin/env python3
"""Per-class linear-probe IoU vs images seen, by width (2026-10-27).

Points: final-snapshot probe of each tier cell (C/36 at 415,680; C/12 at 1,247,040; C/4 at the
3,072,000 snapshot) plus L0 (full C, untuned SP rate, Isambard inputs; reference only, not fitted).
Per class: linear-in-logs fit IoU = c + u log10 N + v log10 D on the 10 protocol cells.
Run inside the analysis container from the repo root:
  python3 lartpc/pretraining_studies/plot_probe_per_class.py exp/probes/analysis/probe_per_class_2026-10-27.png
Also writes <out>_vsN.png: the same data with encoder parameters on the x-axis, one line per data tier.
"""
import sys, json, numpy as np
N = {"XS": 2.43e6, "S": 9.68e6, "M": 22.7e6, "L": 90.8e6}
CLS = ["mIoU", "electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
# cell: (width, D, [mIoU, e, mu, pi, p, gamma, michel, delta, led])
ROWS = {
 "Sc36.lr32": ("S", 415680,  [0.4239,0.6154,0.8228,0.1587,0.3503,0.3573,0.1527,0.4318,0.5025]),
 "Mc36.lr32": ("M", 415680,  [0.4368,0.6243,0.8384,0.1815,0.3737,0.3656,0.1613,0.4381,0.5118]),
 "Lc36.lr32": ("L", 415680,  [0.4598,0.6344,0.8486,0.1924,0.4253,0.3878,0.1924,0.4617,0.5358]),
 "Sc12.lr32": ("S", 1247040, [0.4823,0.6499,0.8616,0.2150,0.4954,0.4050,0.2143,0.4897,0.5274]),
 "Mc12.lr32": ("M", 1247040, [0.4996,0.6522,0.8749,0.2365,0.5600,0.4123,0.2295,0.4991,0.5320]),
 "Lc12.lr32": ("L", 1247040, [0.5244,0.6628,0.8858,0.2600,0.6118,0.4370,0.2645,0.5239,0.5497]),
 "XS1":       ("XS",3072000, [0.5208,0.6452,0.8868,0.2517,0.6441,0.4221,0.2678,0.5038,0.5447]),
 "S9":        ("S", 3072000, [0.5562,0.6757,0.8994,0.2864,0.7011,0.4627,0.3316,0.5543,0.5388]),
 "M4":        ("M", 3072000, [0.5678,0.6797,0.9042,0.2996,0.7163,0.4664,0.3674,0.5651,0.5439]),
 "L7":        ("L", 3072000, [0.5915,0.6978,0.9114,0.3190,0.7446,0.4947,0.4111,0.5897,0.5635]),
}
L0 = ("L", 13824000, [0.6672,0.7264,0.9307,0.3953,0.8587,0.5467,0.6591,0.6454,0.5750])
SUPERVISED = {"mIoU": 0.8576, "electron": 0.9472, "muon": 0.9749, "pion": 0.7727, "proton": 0.9328, "gamma": 0.9089, "michel": 0.8175, "delta": 0.8163, "led": 0.6906}  # P05A.1 supervised ceiling (val, Isambard log 5646245)
COL = {"XS": "#6b7280", "S": "#2563eb", "M": "#d97706", "L": "#dc2626"}

def fits():
    n = np.array([N[v[0]] for v in ROWS.values()]); d = np.array([v[1] for v in ROWS.values()])
    X = np.c_[np.ones(len(n)), np.log10(n), np.log10(d)]; out = {}
    for j, c in enumerate(CLS):
        y = np.array([v[2][j] for v in ROWS.values()]); coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef; pred_L0 = coef @ [1, np.log10(N["L"]), np.log10(L0[1])]
        out[c] = {"c": coef[0], "per_decade_N": coef[1], "per_decade_D": coef[2], "rms": float(np.sqrt(np.mean(r**2))),
                  "pred_L_at_L0_D": float(pred_L0), "L0_actual": L0[2][j], "ratio_D_to_N": float(coef[2] / coef[1]) if coef[1] else None}
    return out

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "exp/probes/analysis/probe_per_class_2026-10-27.png"
    F = fits(); json.dump(F, open(out.replace(".png", ".json"), "w"), indent=1)
    print("%-9s %7s %7s %7s %6s %8s %8s" % ("class", "c", "/decN", "/decD", "rms", "predL0", "L0"))
    for c, f in F.items(): print("%-9s %7.3f %7.3f %7.3f %6.3f %8.3f %8.3f" % (c, f["c"], f["per_decade_N"], f["per_decade_D"], f["rms"], f["pred_L_at_L0_D"], f["L0_actual"]))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(14, 11)); dd = np.logspace(np.log10(3e5), np.log10(1.6e7), 50)
    for ax, (j, c) in zip(axes.flat, enumerate(CLS)):
        f = F[c]
        for w in ("XS", "S", "M", "L"):
            pts = [(v[1], v[2][j]) for v in ROWS.values() if v[0] == w]
            ax.plot(dd, f["c"] + f["per_decade_N"] * np.log10(N[w]) + f["per_decade_D"] * np.log10(dd), color=COL[w], lw=1.3, alpha=0.8)
            ax.plot(*zip(*pts), "o", color=COL[w], ms=6, label=w if j == 0 else None)
            ax.annotate(w, (1.6e7, f["c"] + f["per_decade_N"] * np.log10(N[w]) + f["per_decade_D"] * np.log10(1.6e7)), color=COL[w], fontsize=8, va="center", xytext=(3, 0), textcoords="offset points")
        ax.plot(L0[1], L0[2][j], "s", mfc="none", mec=COL["L"], ms=8, label="L0 (full C, untuned)" if j == 0 else None)
        if c in SUPERVISED:
            ax.axhline(SUPERVISED[c], color="#0b0b0b", lw=0.8, ls=":"); ax.text(3.2e5, SUPERVISED[c], f" supervised {SUPERVISED[c]:.3f}", fontsize=8, va="top", color="#0b0b0b")
        ax.set_xscale("log"); ax.set_title(c, fontsize=10, loc="left"); ax.set_facecolor("#fcfcfb"); ax.grid(True, color="#e4e3df", lw=0.8)
        [s.set_color("#c3c2b7") for s in ax.spines.values()]
        ax.text(0.98, 0.04, f"+{f['per_decade_N']:.3f}/dec N  +{f['per_decade_D']:.3f}/dec D  rms {f['rms']:.3f}", transform=ax.transAxes, fontsize=7.5, ha="right", color="#52514e")
        if j >= 6: ax.set_xlabel("images seen D")
        if j % 3 == 0: ax.set_ylabel("IoU")
    axes.flat[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("P5E linear-probe IoU per class vs images seen (final snapshots; C/36, C/12, C/4 tier cells; L0 reference)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out, dpi=120); print("wrote", out)

    # ---- second view: x = model width (encoder params), one line per data tier
    TIERS = [("C/36", 415680, "#9ca3af"), ("C/12", 1247040, "#0e9f6e"), ("C/4", 3072000, "#7c3aed"), ("L0 (full C)", 13824000, "#dc2626")]
    nn = np.logspace(np.log10(1.5e6), np.log10(5e8), 50)
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for ax, (j, c) in zip(axes.flat, enumerate(CLS)):
        f = F[c]
        for name, Dt, col in TIERS:
            pts = [(N[v[0]], v[2][j]) for v in ROWS.values() if v[1] == Dt]
            if pts:
                ax.plot(nn, f["c"] + f["per_decade_N"] * np.log10(nn) + f["per_decade_D"] * np.log10(Dt), color=col, lw=1.3, alpha=0.8)
                ax.plot(*zip(*pts), "o", color=col, ms=6, label=name if j == 0 else None)
                ax.annotate(name, (5e8, f["c"] + f["per_decade_N"] * np.log10(5e8) + f["per_decade_D"] * np.log10(Dt)), color=col, fontsize=8, va="center", xytext=(3, 0), textcoords="offset points")
            else:  # L0: single reference point, with the law's prediction at its D as a dashed line
                ax.plot(nn, f["c"] + f["per_decade_N"] * np.log10(nn) + f["per_decade_D"] * np.log10(Dt), color=col, lw=1.0, ls="--", alpha=0.6)
                ax.plot(N["L"], L0[2][j], "s", mfc="none", mec=col, ms=8, label=name + " point, dashed = law at 13.8M" if j == 0 else None)
        if c in SUPERVISED:
            ax.axhline(SUPERVISED[c], color="#0b0b0b", lw=0.8, ls=":"); ax.text(1.6e6, SUPERVISED[c], f" supervised {SUPERVISED[c]:.3f}", fontsize=8, va="top", color="#0b0b0b")
        for w, nw in N.items(): ax.axvline(nw, color="#e4e3df", lw=0.6)
        ax.set_xscale("log"); ax.set_title(c, fontsize=10, loc="left"); ax.set_facecolor("#fcfcfb"); ax.grid(True, color="#e4e3df", lw=0.8)
        [sp.set_color("#c3c2b7") for sp in ax.spines.values()]
        ax.set_xticks([N["XS"], N["S"], N["M"], N["L"], 363e6]); ax.set_xticklabels(["XS\n2.4M", "S\n9.7M", "M\n23M", "L\n91M", "XL\n363M"], fontsize=8); ax.minorticks_off()
        ax.text(0.98, 0.04, f"+{f['per_decade_N']:.3f}/dec N  +{f['per_decade_D']:.3f}/dec D  rms {f['rms']:.3f}", transform=ax.transAxes, fontsize=7.5, ha="right", color="#52514e")
        if j >= 6: ax.set_xlabel("encoder parameters N")
        if j % 3 == 0: ax.set_ylabel("IoU")
    axes.flat[0].legend(fontsize=8, frameon=False, loc="center left")
    fig.suptitle("P5E linear-probe IoU per class vs model width (final snapshots; one line per data tier; L0 reference)", fontsize=11, x=0.01, ha="left")
    out2 = out.replace(".png", "_vsN.png"); fig.tight_layout(); fig.savefig(out2, dpi=120); print("wrote", out2)
