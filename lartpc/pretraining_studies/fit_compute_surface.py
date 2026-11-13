#!/usr/bin/env python3
"""Compute-tier x width surface fit: C/36, C/12, C/4 (2026-10-27) + the full-C S point (Sc1.lr8, 2026-10-30).

C = 36 epochs of the same 415,680-event list = 14,964,480 images seen (the 2026-10-27 json used 11,223,360 = 27
epochs for the "@C" predictions by mistake; fixed 2026-10-30). The full-C S point lands 0.19 ABOVE the 10-cell
separable law (train-log 4.106 vs 3.913): the data axis saturates once the same events are repeated. repeat() fits
the data-constrained form of Muennighoff et al. 2023, D_eff = U + U R* (1 - exp(-R/R*)) with R = epochs - 1,
U = 415,680 unique events, in place of D.

Fits L(N, D) = E + A / N^alpha + B / D^beta (Chinchilla form) to one point per
cell: the end of each cell's own annealed run at its tier-tuned learning rate.
Axes: held-out eval-mode loss (pretext_val_loss.py, 5k val events) and the
train-log tail (last-ninth mean for the tier cells, last-epoch mean at C/4).
Probe (final-snapshot linear-probe mIoU) gets a saturating form P_inf - a/N^a - b/D^b
and a linear-in-logs fallback.

Run from the repo root inside the analysis container:
  apptainer exec --bind /cluster:/cluster \
    /cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif \
    python3 lartpc/pretraining_studies/fit_compute_surface.py exp/probes/analysis/compute_surface_2026-10-27
Writes <out>.png and <out>.json.
"""
import json, sys, itertools
import numpy as np
from scipy.optimize import least_squares

N = {"XS": 2.43e6, "S": 9.68e6, "M": 22.7e6, "L": 90.8e6}        # encoder params
D = {"c36": 415_680, "c12": 1_247_040, "c4": 3_741_120, "c1": 14_964_480}   # images seen (1 / 3 / 9 / 36 epochs)
U = 415_680                                                        # unique events in the list
FIT_TIERS = {"c36", "c12", "c4"}   # the 10-cell fit of 2026-10-27; c1 cells are added as an out-of-sample test
CELL = {("S","c36"):"Sc36.lr32", ("M","c36"):"Mc36.lr32", ("L","c36"):"Lc36.lr32",
        ("S","c12"):"Sc12.lr32", ("M","c12"):"Mc12.lr32", ("L","c12"):"Lc12.lr32",
        ("XS","c4"):"XS1", ("S","c4"):"S9", ("M","c4"):"M4", ("L","c4"):"L7",
        ("S","c1"):"Sc1.lr8", ("L","c1"):"Lc1.lr8"}
CELL_AXIS = {"heldout": {("S","c1"): "Sc1.lr4"}}   # per-axis override: the held-out optimum at C is the lr4 cell
def cell(axis, k): return CELL_AXIS.get(axis, {}).get(k, CELL[k])
AXES = {
 "heldout":  {("S","c36"):5.312, ("M","c36"):5.256, ("L","c36"):5.191,
              ("S","c12"):4.955, ("M","c12"):4.874, ("L","c12"):4.783,
              ("XS","c4"):4.779, ("S","c4"):4.615, ("M","c4"):4.527, ("L","c4"):4.418,
              ("S","c1"):4.4971,    # Sc1.lr4 (lr8 4.5232, lr16 4.5841); held-out optimum at C is at/below lr4
              ("L","c1"):4.2857},   # Lc1.lr8 model_last (train-subset 4.2749), job 6869597, 2026-11-04
 "trainlog": {("S","c36"):4.9858, ("M","c36"):4.9120, ("L","c36"):4.8402,
              ("S","c12"):4.4872, ("M","c12"):4.4472, ("L","c12"):4.3760,
              ("XS","c4"):4.339, ("S","c4"):4.1832, ("M","c4"):4.1118, ("L","c4"):4.0435,
              ("S","c1"):4.1057,    # last-ninth (last 4 epochs); epoch-36 mean 4.0976
              ("L","c1"):3.9174},   # Lc1.lr8 last-ninth (epoch-36 mean 3.9141), DONE 2026-11-04
 "probe":    {("S","c36"):0.4239, ("M","c36"):0.4368, ("L","c36"):0.4598,
              ("S","c12"):0.4823, ("M","c12"):0.4996, ("L","c12"):0.5244,
              ("XS","c4"):0.5208, ("S","c4"):0.5562, ("M","c4"):0.5678, ("L","c4"):0.5915,
              ("S","c1"):0.6061,    # Sc1.lr8 final snapshot (lr4 0.5880, lr16 0.5942): probe axis brackets lr8 at C
              ("L","c1"):0.6390},   # Lc1.lr8 final snapshot 14964k (plateau 0.639-0.640 from 10752k), 2026-11-04
}
NOISE = {"heldout": 0.02, "trainlog": 0.02, "probe": 0.004}  # per-point noise used for the Monte Carlo; loss 0.02 = measured seed SD 2026-11-13 (S lr32, n=4 each: held-out 0.016 at C/36, 0.027 at C/12; train-log 0.021 / 0.007)

def arrays(axis, keys=None):
    keys = keys or [k for k in AXES[axis] if k[1] in FIT_TIERS]
    n = np.array([N[w] for w, t in keys]); d = np.array([D[t] for w, t in keys])
    y = np.array([AXES[axis][k] for k in keys]); return keys, n, d, y

def model(p, n, d, sign=+1):
    E, lA, a, lB, b = p
    return E + sign * (np.exp(lA) * n ** (-a) + np.exp(lB) * d ** (-b))

def fit(n, d, y, sign=+1, starts=None):
    best = None
    grid = starts or itertools.product([0.2, 0.4, 0.7], [0.2, 0.4, 0.7], [1, 3, 6], [3, 6, 10])
    for a0, b0, lA0, lB0 in grid:
        E0 = (y.min() if sign > 0 else y.max())
        p0 = [E0, lA0, a0, lB0, b0]
        try:
            r = least_squares(lambda p: model(p, n, d, sign) - y, p0,
                              bounds=([-10, -20, 0.01, -20, 0.01], [20, 30, 3, 40, 3]), max_nfev=20000)
        except Exception:
            continue
        if best is None or r.cost < best.cost: best = r
    return best.x, best.fun

def report(axis, sign=+1):
    keys, n, d, y = arrays(axis)
    p, res = fit(n, d, y, sign)
    E, lA, a, lB, b = p
    out = {"params": {"E": E, "A": float(np.exp(lA)), "alpha": a, "B": float(np.exp(lB)), "beta": b},
           "rms_resid": float(np.sqrt(np.mean(res ** 2))), "max_abs_resid": float(np.abs(res).max()),
           "residuals": {cell(axis, k): float(r) for k, r in zip(keys, res)}}
    # leave-one-out
    loo = {}
    for i, k in enumerate(keys):
        m = np.ones(len(keys), bool); m[i] = False
        pi, _ = fit(n[m], d[m], y[m], sign)
        loo[cell(axis, k)] = {"alpha": pi[2], "beta": pi[4], "E": pi[0], "pred_heldout_point": float(model(pi, n[i], d[i], sign)) - y[i]}
    out["leave_one_out"] = loo
    # Monte Carlo on the per-point noise
    rng = np.random.default_rng(0); al, be, Es = [], [], []
    for _ in range(200):
        pj, _ = fit(n, d, y + rng.normal(0, NOISE[axis], len(y)), sign,
                    starts=[(a, b, lA, lB)])
        al.append(pj[2]); be.append(pj[4]); Es.append(pj[0])
    q = lambda v: [float(np.percentile(v, 16)), float(np.percentile(v, 84))]
    out["mc_68pct"] = {"alpha": q(al), "beta": q(be), "E": q(Es), "noise": NOISE[axis]}
    # predictions
    pred = {}
    for w, nn in list(N.items()) + [("LL", 155e6), ("XL", 363e6)]:
        for t, dd in D.items():
            pred[f"{w}@{t}"] = float(model(p, nn, dd, sign))
    pred["note"] = "c1 = full C = 36 epochs = 14,964,480 images (the 2026-10-27 json used 27 epochs here)"
    out["pred"] = pred
    # out-of-sample: cells outside FIT_TIERS
    oos = {cell(axis, k): {"measured": AXES[axis][k], "pred_10cell": float(model(p, N[k[0]], D[k[1]], sign))}
           for k in AXES[axis] if k[1] not in FIT_TIERS}
    for v in oos.values(): v["resid"] = v["measured"] - v["pred_10cell"]
    out["out_of_sample"] = oos
    # compute-optimal allocation: at fixed C = N*D, N* ∝ C^(beta/(alpha+beta))
    out["N_opt_exponent_in_C"] = b / (a + b)
    return out

def kaplan(n, d, y, sign=+1):
    """Kaplan form with a floor: E + [ (Nc/N)^(aN/aD) + Dc/D ]^aD  (interaction allowed)."""
    def f(p): E, lNc, aN, lDc, aD = p; return E + sign * ((np.exp(lNc) / n) ** (aN / aD) + np.exp(lDc) / d) ** aD
    best = None
    for aN, aD, lNc, lDc in itertools.product([0.1, 0.3, 0.7], [0.1, 0.3, 0.7], [10, 15, 20], [10, 14, 18]):
        try:
            r = least_squares(lambda p: f(p) - y, [y.min() if sign > 0 else y.max(), lNc, aN, lDc, aD],
                              bounds=([-10, 0, 0.01, 0, 0.01], [20, 40, 3, 40, 3]), max_nfev=20000)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    E, lNc, aN, lDc, aD = best.x
    return {"E": E, "Nc": float(np.exp(lNc)), "alpha_N": aN, "Dc": float(np.exp(lDc)), "alpha_D": aD,
            "rms_resid": float(np.sqrt(np.mean(best.fun ** 2))), "max_abs_resid": float(np.abs(best.fun).max()),
            "pred": {f"{w}@{t}": float(f(best.x) if False else E + sign * ((np.exp(lNc) / nn) ** (aN / aD) + np.exp(lDc) / dd) ** aD)
                     for w, nn in list(N.items()) + [("XL", 363e6)] for t, dd in D.items()}}

def deff(d, Rs):
    R = d / U - 1.0
    return U + U * Rs * (1.0 - np.exp(-R / Rs))

def repeat(axis, sign=+1, exclude=()):
    """All cells incl. c1. Separable law vs the same law in D_eff(R*) (repeated-data penalty, one extra parameter)."""
    keys, n, d, y = arrays(axis, [k for k in AXES[axis] if k not in exclude])
    psep, rsep = fit(n, d, y, sign)
    def f(p, n_, d_):
        E, lA, a, lB, b, lRs = p
        return E + sign * (np.exp(lA) * n_ ** (-a) + np.exp(lB) * deff(d_, np.exp(lRs)) ** (-b))
    best = None
    for a0, b0, lRs0 in itertools.product([0.2, 0.4, 0.7], [0.2, 0.4, 0.7], [np.log(2), np.log(6), np.log(20)]):
        try:
            r = least_squares(lambda p: f(p, n, d) - y, [y.min() if sign > 0 else y.max(), 4, a0, 5, b0, lRs0],
                              bounds=([0, -20, 0.01, -20, 0.05, np.log(0.5)], [10, 30, 3, 40, 3, np.log(200)]), max_nfev=40000)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    E, lA, a, lB, b, lRs = best.x; Rs = float(np.exp(lRs))
    pred = {f"{w}@{t}": float(f(best.x, nn, dd)) for w, nn in list(N.items()) + [("XL", 363e6)] for t, dd in D.items()}
    return {"n_cells": len(keys),
            "separable_all": {"E": psep[0], "alpha": psep[2], "beta": psep[4], "rms_resid": float(np.sqrt(np.mean(rsep ** 2))),
                              "pred": {f"{w}@{t}": float(model(psep, nn, dd, sign)) for w, nn in list(N.items()) + [("XL", 363e6)] for t, dd in D.items()}},
            "repeat_penalised": {"E": E, "A": float(np.exp(lA)), "alpha": a, "B": float(np.exp(lB)), "beta": b, "R_star_epochs": Rs,
                                 "rms_resid": float(np.sqrt(np.mean(best.fun ** 2))),
                                 "residuals": {cell(axis, k): float(r) for k, r in zip(keys, best.fun)},
                                 "D_eff_at_C_epochs": float(deff(D["c1"], Rs) / U), "pred": pred}}

def repeat_probe(exclude=()):
    """Probe axis, all cells incl. c1: P = c + u log10 N + v log10 D_eff(D, R*) (linear-in-logs form with the repeated-data penalty)."""
    keys, n, d, y = arrays("probe", [k for k in AXES["probe"] if k not in exclude])
    X = np.c_[np.ones(len(y)), np.log10(n), np.log10(d)]
    c0, *_ = np.linalg.lstsq(X, y, rcond=None); r0 = y - X @ c0
    def f(p, n_, d_):
        c, u, v, lRs = p
        return c + u * np.log10(n_) + v * np.log10(deff(d_, np.exp(lRs)))
    best = None
    for lRs0 in (np.log(2), np.log(6), np.log(20), np.log(60)):
        r = least_squares(lambda p: f(p, n, d) - y, [c0[0], c0[1], c0[2], lRs0],
                          bounds=([-10, -5, -5, np.log(0.5)], [10, 5, 5, np.log(200)]), max_nfev=40000)
        if best is None or r.cost < best.cost: best = r
    c, u, v, lRs = best.x; Rs = float(np.exp(lRs))
    pred = {f"{w}@{t}": float(f(best.x, nn, dd)) for w, nn in list(N.items()) + [("XL", 363e6)] for t, dd in D.items()}
    return {"n_cells": len(keys),
            "linear_all": {"c": float(c0[0]), "per_decade_N": float(c0[1]), "per_decade_D": float(c0[2]), "rms_resid": float(np.sqrt(np.mean(r0 ** 2)))},
            "repeat_penalised": {"c": float(c), "per_decade_N": float(u), "per_decade_Deff": float(v), "R_star_epochs": Rs,
                                 "rms_resid": float(np.sqrt(np.mean(best.fun ** 2))),
                                 "residuals": {cell("probe", k): float(r) for k, r in zip(keys, best.fun)},
                                 "D_eff_at_C_epochs": float(deff(D["c1"], Rs) / U), "pred": pred}}

def additivity(axis):
    """Interaction test: do the width gaps depend on the tier?"""
    g = {}
    for t in D:
        s, m, l = (AXES[axis].get((w, t)) for w in ("S", "M", "L"))
        if None in (s, m, l): continue
        g[t] = {"S-M": round(s - m, 4), "M-L": round(m - l, 4)}
    return g

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "exp/probes/analysis/compute_surface_2026-10-27"
    R = {}
    for axis in ("heldout", "trainlog"):
        R[axis] = report(axis, +1); R[axis]["width_gaps_by_tier"] = additivity(axis)
    R["probe"] = report("probe", -1); R["probe"]["width_gaps_by_tier"] = additivity("probe")
    for axis in ("heldout", "trainlog"):
        keys, n, d, y = arrays(axis); R[axis]["kaplan"] = kaplan(n, d, y)
        k = R[axis]["kaplan"]; print(f"[{axis} Kaplan+E] E {k['E']:.3f} aN {k['alpha_N']:.3f} aD {k['alpha_D']:.3f} Nc {k['Nc']:.3g} Dc {k['Dc']:.3g} rms {k['rms_resid']:.4f} max {k['max_abs_resid']:.4f} pred L@C {k['pred']['L@c1']:.3f} XL@C {k['pred']['XL@c1']:.3f}")
    # probe linear-in-logs fallback: P = c + u log10 N + v log10 D
    keys, n, d, y = arrays("probe")
    X = np.c_[np.ones(len(y)), np.log10(n), np.log10(d)]
    c, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ c
    R["probe"]["linear_in_logs"] = {"c": float(c[0]), "per_decade_N": float(c[1]), "per_decade_D": float(c[2]),
                                    "rms_resid": float(np.sqrt(np.mean(r ** 2))),
                                    "pred_S@C": float(c[0] + c[1] * np.log10(N["S"]) + c[2] * np.log10(D["c1"])),
                                    "pred_M@C": float(c[0] + c[1] * np.log10(N["M"]) + c[2] * np.log10(D["c1"])),
                                    "pred_L@C": float(c[0] + c[1] * np.log10(N["L"]) + c[2] * np.log10(D["c1"])),
                                    "pred_XL@C": float(c[0] + c[1] * np.log10(363e6) + c[2] * np.log10(D["c1"]))}
    json.dump(R, open(out + ".json", "w"), indent=1)
    for axis in ("heldout", "trainlog", "probe"):
        p = R[axis]["params"]; print(f"[{axis}] E {p['E']:.3f}  A {p['A']:.3g} alpha {p['alpha']:.3f} [{R[axis]['mc_68pct']['alpha'][0]:.2f},{R[axis]['mc_68pct']['alpha'][1]:.2f}]"
              f"  B {p['B']:.3g} beta {p['beta']:.3f} [{R[axis]['mc_68pct']['beta'][0]:.2f},{R[axis]['mc_68pct']['beta'][1]:.2f}]"
              f"  rms {R[axis]['rms_resid']:.4f} max {R[axis]['max_abs_resid']:.4f}  N*~C^{R[axis]['N_opt_exponent_in_C']:.2f}")
        print("   resid:", {k: round(v, 4) for k, v in R[axis]["residuals"].items()})
        print("   gaps by tier:", R[axis]["width_gaps_by_tier"])
        print("   pred L@C %.3f  XL@C %.3f  XL@c4 %.3f" % (R[axis]["pred"]["L@c1"], R[axis]["pred"]["XL@c1"], R[axis]["pred"]["XL@c4"]))
        print("   LOO alpha range %.2f..%.2f beta %.2f..%.2f" % tuple(f(v[k] for v in R[axis]["leave_one_out"].values()) for k in ("alpha", "beta") for f in (min, max)))
    if ("S", "c1") in AXES["probe"]:
        R["probe"]["linear_in_logs"]["out_of_sample_S@C"] = {"measured": AXES["probe"][("S", "c1")],
            "resid_vs_linear": AXES["probe"][("S", "c1")] - R["probe"]["linear_in_logs"]["pred_S@C"]}
    print("[probe linear-in-logs]", R["probe"]["linear_in_logs"])
    if any(k[1] not in FIT_TIERS for k in AXES["probe"]):
        print("[probe out-of-sample]", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in R["probe"]["out_of_sample"].items()})
    for axis in ("heldout", "trainlog"):
        if not any(k[1] not in FIT_TIERS for k in AXES[axis]): continue
        print(f"[{axis} vs the 10-cell law]", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in R[axis]["out_of_sample"].items()})
        R[axis]["all_cells"] = repeat(axis, +1); rp = R[axis]["all_cells"]["repeat_penalised"]; sa = R[axis]["all_cells"]["separable_all"]
        print(f"[{axis} all {R[axis]['all_cells']['n_cells']} cells] separable rms {sa['rms_resid']:.4f} (alpha {sa['alpha']:.2f} beta {sa['beta']:.2f}) | "
              f"repeat-penalised rms {rp['rms_resid']:.4f}: E {rp['E']:.3f} alpha {rp['alpha']:.2f} beta {rp['beta']:.2f} R* {rp['R_star_epochs']:.1f} ep, "
              f"36 ep -> {rp['D_eff_at_C_epochs']:.1f} effective; pred S/M/L/XL@C {rp['pred']['S@c1']:.3f}/{rp['pred']['M@c1']:.3f}/{rp['pred']['L@c1']:.3f}/{rp['pred']['XL@c1']:.3f}")
    R["probe"]["all_cells"] = repeat_probe(); rp = R["probe"]["all_cells"]["repeat_penalised"]
    print(f"[probe all {R['probe']['all_cells']['n_cells']} cells] linear-in-logs rms {R['probe']['all_cells']['linear_all']['rms_resid']:.4f} | "
          f"repeat-penalised rms {rp['rms_resid']:.4f}: +{rp['per_decade_N']:.3f}/dec N, +{rp['per_decade_Deff']:.3f}/dec D_eff, R* {rp['R_star_epochs']:.1f} ep, "
          f"36 ep -> {rp['D_eff_at_C_epochs']:.1f} effective; pred S/M/L/XL@C {rp['pred']['S@c1']:.3f}/{rp['pred']['M@c1']:.3f}/{rp['pred']['L@c1']:.3f}/{rp['pred']['XL@c1']:.3f}")
    print("   resid:", {k: round(v, 4) for k, v in rp["residuals"].items()})
    R["law"] = {"form": "loss: E + A/N^alpha + B/D_eff^beta; probe: c + u log10 N + v log10 D_eff; D_eff = U + U R* (1 - exp(-(D/U - 1)/R*)), U = 415,680 unique events",
                "fitted_on": "all cells incl. the full-C points (2026-11-05: the full-C cells are part of the fit, not a test)",
                **{ax: R[ax]["all_cells"]["repeat_penalised"] for ax in ("heldout", "trainlog", "probe") if "all_cells" in R[ax]}}
    # ---- out-of-sample test of the penalised law: refit WITHOUT L@C (11 cells: lower tiers + S@C fix R*), predict L@C
    TEST = ("L", "c1")
    if all(TEST in AXES[ax] for ax in ("heldout", "trainlog", "probe")):
        R["test_LatC"] = {"fitted_on": "11 cells: C/36, C/12, C/4 and S@C; L@C held out"}
        for ax in ("heldout", "trainlog", "probe"):
            rp = (repeat_probe(exclude=[TEST]) if ax == "probe" else repeat(ax, +1, exclude=[TEST]))["repeat_penalised"]
            pred = rp["pred"]["L@c1"]; meas = AXES[ax][TEST]
            R["test_LatC"][ax] = {"fit": rp, "pred_LatC": pred, "measured_LatC": meas, "resid": meas - pred}
            lab = (f"R* {rp['R_star_epochs']:.1f} ep, +{rp['per_decade_N']:.3f}/dec N +{rp['per_decade_Deff']:.3f}/dec D_eff" if ax == "probe"
                   else f"alpha {rp['alpha']:.2f} beta {rp['beta']:.2f} R* {rp['R_star_epochs']:.1f} ep")
            print(f"[test L@C, {ax}] 11-cell penalised law ({lab}, rms {rp['rms_resid']:.4f}) predicts L@C {pred:.4f}; measured {meas:.4f}; resid {meas - pred:+.4f}")
    json.dump(R, open(out + ".json", "w"), indent=1)

    # ---- figure: loss vs D per width. SOLID = the law with the repeated-data penalty (full-C points filled when fitted);
    #      faint dotted = the separable 10-cell law without the penalty (C/36, C/12, C/4 only), for reference.
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    COL = {"XS": "#6b7280", "S": "#2563eb", "M": "#d97706", "L": "#dc2626"}
    def law_curve(axis, n_, d_, fits=None):
        rp = (fits or {ax: R[ax]["all_cells"]["repeat_penalised"] for ax in R if "all_cells" in R[ax]})[axis]
        if axis == "probe":
            return rp["c"] + rp["per_decade_N"] * np.log10(n_) + rp["per_decade_Deff"] * np.log10(deff(d_, rp["R_star_epochs"]))
        return rp["E"] + rp["A"] * n_ ** -rp["alpha"] + rp["B"] * deff(d_, rp["R_star_epochs"]) ** -rp["beta"]
    def nopen_curve(axis, n_, d_):
        if axis == "probe":
            lin = R["probe"]["linear_in_logs"]; return lin["c"] + lin["per_decade_N"] * np.log10(n_) + lin["per_decade_D"] * np.log10(d_)
        p = R[axis]["params"]; return model([p["E"], np.log(p["A"]), p["alpha"], np.log(p["B"]), p["beta"]], n_, d_, +1)
    def law_label(axis, fits=None, ncell=None):
        rp = (fits or {ax: R[ax]["all_cells"]["repeat_penalised"] for ax in R if "all_cells" in R[ax]})[axis]
        n_ = ncell or R[axis]["all_cells"]["n_cells"]
        if axis == "probe":
            return f"+{rp['per_decade_N']:.3f}/dec N  +{rp['per_decade_Deff']:.3f}/dec D_eff  R* {rp['R_star_epochs']:.1f} ep  rms {rp['rms_resid']:.4f}  ({n_} cells)"
        return f"E {rp['E']:.2f}  α {rp['alpha']:.2f}  β {rp['beta']:.2f}  R* {rp['R_star_epochs']:.1f} ep  rms {rp['rms_resid']:.3f}  ({n_} cells)"
    def draw_vsD(fname, fits=None, open_keys=(), ncell=None, title=""):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        for a_, axis, ttl in zip(ax, ("heldout", "trainlog", "probe"), ("held-out eval loss", "train-log tail loss", "linear-probe mIoU (final snapshot)")):
            dd = np.logspace(np.log10(3e5), np.log10(1.8e7), 100)
            for w in ("XS", "S", "M", "L"):
                ks = [k for k in AXES[axis] if k[0] == w and k not in open_keys]; ko = [k for k in AXES[axis] if k[0] == w and k in open_keys]
                a_.plot(dd, nopen_curve(axis, N[w], dd), color=COL[w], lw=1.0, ls=":", alpha=0.45)
                a_.plot(dd, law_curve(axis, N[w], dd, fits), color=COL[w], lw=1.6, alpha=0.9)
                a_.plot([D[k[1]] for k in ks], [AXES[axis][k] for k in ks], "o", color=COL[w], ms=6, label=f"{w} ({N[w]/1e6:.3g}M)")
                for k in ko:
                    pred = law_curve(axis, N[w], D[k[1]], fits); meas = AXES[axis][k]
                    a_.plot([D[k[1]]], [meas], "D", mfc="white", mec=COL[w], mew=1.6, ms=8)
                    a_.annotate(f"{w} at C: measured {meas:.3f}\nlaw {pred:.3f} ({meas - pred:+.3f})", (D[k[1]], meas),
                                xytext=(-12, -36 if axis != "probe" else -62), textcoords="offset points", ha="right", fontsize=8, color=COL[w])
                a_.annotate(w, (1.8e7, law_curve(axis, N[w], 1.8e7, fits)), color=COL[w], fontsize=9, va="center", xytext=(3, 0), textcoords="offset points")
            a_.axvline(D["c1"], color="#c3c2b7", lw=0.8, ls="--"); a_.text(D["c1"], a_.get_ylim()[1], " C", color="#52514e", fontsize=8, va="top")
            a_.set_xscale("log"); a_.set_xlabel("images seen D"); a_.set_title(ttl, fontsize=10, loc="left")
            a_.set_facecolor("#fcfcfb"); a_.grid(True, color="#e4e3df", lw=0.8); [s_.set_color("#c3c2b7") for s_ in a_.spines.values()]
            a_.text(0.02, 0.04 if axis != "probe" else 0.96, law_label(axis, fits, ncell), transform=a_.transAxes, fontsize=8, color="#52514e", va="bottom" if axis != "probe" else "top")
        h, l = ax[0].get_legend_handles_labels()
        h += [Line2D([], [], color="#52514e", lw=1.6), Line2D([], [], color="#52514e", lw=1.0, ls=":", alpha=0.6)]
        l += ["law with D_eff(R*)", "separable law, C/36-C/4 only"]
        if open_keys: h.append(Line2D([], [], marker="D", mfc="white", mec="#52514e", ls="", ms=7)); l.append("held out of the fit (test)")
        ax[0].legend(h, l, fontsize=8, frameon=False, loc="upper right"); ax[0].set_ylabel("loss"); ax[2].set_ylabel("mIoU")
        fig.suptitle(title, fontsize=9.5, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(fname, dpi=130); print("wrote", fname)
    draw_vsD(out + ".png", title="P5E compute surface with the repeated-data penalty D_eff = U + U·R*(1 − e^{−(epochs−1)/R*}): loss = E + A/N^α + B/D_eff^β, "
             "probe = c + u·log N + v·log D_eff.  Solid = fitted on all 12 cells (full C included); dotted = separable law, no penalty")
    print("wrote", out + ".json")
    if "test_LatC" in R:
        draw_vsD(out + "_testLatC.png", fits={ax: R["test_LatC"][ax]["fit"] for ax in ("heldout", "trainlog", "probe")}, open_keys=[TEST], ncell=11,
                 title="Out-of-sample test of the penalised law: fitted on 11 cells (C/36, C/12, C/4 and S at C, which sets R*); "
                       "L at C (open diamond) held out and predicted")

    # ---- second view: x = model width, one solid curve per data tier (incl. C) from the same penalised law
    TIERS = [("c36", "C/36", "#9ca3af"), ("c12", "C/12", "#0e9f6e"), ("c4", "C/4", "#7c3aed"), ("c1", "C", "#dc2626")]
    nn = np.logspace(np.log10(1.5e6), np.log10(5e8), 100)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a_, axis, ttl in zip(ax, ("heldout", "trainlog", "probe"), ("held-out eval loss", "train-log tail loss", "linear-probe mIoU (final snapshot)")):
        for t, name, col in TIERS:
            ks = [k for k in AXES[axis] if k[1] == t]
            a_.plot(nn, law_curve(axis, nn, D[t]), color=col, lw=1.6, alpha=0.9)
            a_.plot([N[k[0]] for k in ks], [AXES[axis][k] for k in ks], "o", color=col, ms=6, label=name)
            a_.annotate(name, (5e8, law_curve(axis, 5e8, D[t])), color=col, fontsize=9, va="center", xytext=(3, 0), textcoords="offset points")
        a_.set_xscale("log"); a_.set_xticks([N["XS"], N["S"], N["M"], N["L"], 363e6]); a_.set_xticklabels(["XS\n2.4M", "S\n9.7M", "M\n23M", "L\n91M", "XL\n363M"], fontsize=8); a_.minorticks_off()
        a_.set_xlabel("encoder parameters N"); a_.set_title(ttl, fontsize=10, loc="left")
        a_.set_facecolor("#fcfcfb"); a_.grid(True, color="#e4e3df", lw=0.8); [s_.set_color("#c3c2b7") for s_ in a_.spines.values()]
        a_.text(0.02, 0.04 if axis != "probe" else 0.96, law_label(axis), transform=a_.transAxes, fontsize=8, color="#52514e", va="bottom" if axis != "probe" else "top")
    ax[0].legend(fontsize=8, frameon=False, loc="upper right"); ax[0].set_ylabel("loss"); ax[2].set_ylabel("mIoU")
    fig.suptitle("P5E compute surface vs model width: the penalised law (fitted on every cell), one curve per data tier incl. full C", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out + "_vsN.png", dpi=130); print("wrote", out + "_vsN.png")
