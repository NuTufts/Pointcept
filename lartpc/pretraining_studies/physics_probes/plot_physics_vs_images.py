"""Physics-probe readouts vs images seen (PI 2026-11-28): within-particle Spearman per class and track-length bin.

Inputs (results/<set>/): the per-particle test-split rhos of run_readouts.py class fits (<stem>_rhos.npz, keys
<target>/<readout>@<class>/{pid,rho}), the particle truth table (particle_truth.npz: length) and the windowed
end-distance test of endpoint_window.py (<stem>_window.json). The same test particles are scored at every checkpoint.

Figure 1 (<out>_rho_<target>.png): one panel per class, x = images seen of the uncooled run, one line per particle-size
  bin; y = Fisher-z mean of the within-particle rho of the feature readout, or (--y excess, default) that minus the same
  mean for the input control (coordinates + strength) on the same particles. Bars = particle-bootstrap SE.
Figure 2 (<out>_horizon.png): long tracks only (endpoint_window.py). Top: median within-particle rho of log(1 + d_end)
  inside windows of the true distance to the end, per window, vs images. Bottom: the horizon = distance at which that
  windowed rho falls through --horizon-rho (log-interpolated between window centres), all series incl. the branches.
Text (<out>_<target>.txt / .csv): every series point, plus paired per-particle differences branch - parent (PAIRS).

    python3 plot_physics_vs_images.py --results results/val5k --out results/val5k/wC_series [--target s] [--readout ridge]
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"
W = "P5E.Sc12.lr32wei5r70son"
SERIES = [
    dict(name="wei5r70son, uncooled full-C run", color="#2a78d6", marker="o", line=True,
         pts=[(f"{W}_img000415680", 0.41568), (f"{W}_img001247040", 1.24704), (f"{W}_img002078400", 2.0784), (f"{W}_img003741120", 3.74112),
              (f"{W}_img005403840", 5.40384), (f"{W}_img007482240", 7.48224), (f"{W}_img011639040", 11.63904), (f"{W}_img014964480", 14.96448)]),
    dict(name="cooled branches (cd3 / cd9 / cd18)", color="#8b5cf6", marker="*", line=False,
         pts=[(f"{W}.cd3_img001496448", 1.496448), (f"{W}.cd9_img004489344", 4.489344), (f"{W}.cd18_img008978688", 8.978688)]),
    dict(name="LR-cut branch lq9 (lr/4 from 3.74M)", color="#eb6834", marker="s", line=True,
         pts=[(f"{W}.lq9_img004489344", 4.489344), (f"{W}.lq9_img005237568", 5.237568)]),
    dict(name="momentum-freeze branch mf9", color="#1baf7a", marker="D", line=False, pts=[(f"{W}.mf9_img004489344", 4.489344)]),
    dict(name="Gram restoration r36tcd3 (from 14.96M)", color="#d6336c", marker="^", line=True,
         pts=[(f"{W}.r36tcd3_img015380160", 15.38016), (f"{W}.r36tcd3_img015795840", 15.79584), (f"{W}.r36tcd3_img016211520", 16.21152)]),
]
PAIRS = [(f"{W}.cd3_img001496448", f"{W}_img001247040"), (f"{W}.cd9_img004489344", f"{W}_img003741120"), (f"{W}.cd18_img008978688", f"{W}_img007482240"),
         (f"{W}.lq9_img004489344", f"{W}_img003741120"), (f"{W}.lq9_img005237568", f"{W}_img005403840"), (f"{W}.mf9_img004489344", f"{W}_img003741120"),
         (f"{W}_img003741120", f"{W}_img001247040"), (f"{W}_img014964480", f"{W}_img003741120"), (f"{W}_img014964480", f"{W}_img001247040"),
         (f"{W}.r36tcd3_img016211520", f"{W}_img014964480")]
SHOWER = {"michel", "gamma", "electron"}
BIN_COLORS = ["#b8d4f1", "#7fb0e6", "#4a8bd8", "#1f62b5", "#0f3d7a", "#061f44"]   # one hue, light -> dark = short -> long
WIN_COLORS = BIN_COLORS


def fz(r): return np.arctanh(np.clip(r, -0.999, 0.999))


def boot_se(fn, n, rng, nb=200):
    if n < 8: return np.nan
    v = [fn(rng.integers(0, n, n)) for _ in range(nb)]
    return float(np.std(v, ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="s", help="s | logdstart | logdend"); ap.add_argument("--readout", default="ridge")
    ap.add_argument("--y", default="excess", choices=["excess", "raw", "abs"])
    ap.add_argument("--classes", default="proton,pion,muon:nu,muon:cosmic,michel,gamma,electron")
    ap.add_argument("--len-bins", default="0,20,40,80,160,1e9"); ap.add_argument("--min-particles", type=int, default=30)
    ap.add_argument("--horizon-rho", type=float, default=0.5)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    T = np.load(os.path.join(a.results, "particle_truth.npz")); order = np.argsort(T["pid"]); tp = T["pid"][order]; tl = T["length"][order]

    def length_of(pids):
        j = np.clip(np.searchsorted(tp, pids), 0, len(tp) - 1)
        return np.where(tp[j] == pids, tl[j], np.nan)
    lb = np.array([float(x) for x in a.len_bins.split(",")]); nbin = len(lb) - 1
    blab = [f"{lb[b]:.0f}-{lb[b + 1]:.0f} cm" if lb[b + 1] < 1e8 else f"> {lb[b]:.0f} cm" for b in range(nbin)]
    classes = a.classes.split(",")
    tkey = lambda c: f"{a.target}_{'shower' if c.split(':')[0] in SHOWER else 'track'}"
    cache = {}

    def rhos(stem):
        if stem not in cache:
            f = os.path.join(a.results, stem + "_rhos.npz"); cache[stem] = dict(np.load(f)) if os.path.exists(f) else None
        return cache[stem]

    def table(stem, cls):
        """pid -> (rho feature, rho input control), with the particle length."""
        Z = rhos(stem)
        if Z is None: return None
        kf, ki = f"{tkey(cls)}/{a.readout}@{cls}", f"{tkey(cls)}/input@{cls}"
        if kf + "/rho" not in Z or ki + "/rho" not in Z: return None
        pf, rf, pi_, ri = Z[kf + "/pid"], Z[kf + "/rho"], Z[ki + "/pid"], Z[ki + "/rho"]
        common, i1, i2 = np.intersect1d(pf, pi_, return_indices=True)
        rf, ri = rf[i1], ri[i2]; ok = np.isfinite(rf) & np.isfinite(ri)
        return dict(pid=common[ok], f=rf[ok], i=ri[ok], length=length_of(common[ok]))

    def point(stem, cls, b):
        t = table(stem, cls)
        if t is None: return None
        m = (t["length"] >= lb[b]) & (t["length"] < lb[b + 1]); n = int(m.sum())
        if n < a.min_particles: return None
        zf, zi = fz(t["f"][m]), fz(t["i"][m])
        raw, ctl = float(np.tanh(zf.mean())), float(np.tanh(zi.mean()))
        if a.y in ("raw", "abs"): val, se = raw, boot_se(lambda k: np.tanh(zf[k].mean()), n, rng)
        else: val, se = raw - ctl, boot_se(lambda k: np.tanh(zf[k].mean()) - np.tanh(zi[k].mean()), n, rng)
        return dict(val=val, se=se, raw=raw, ctl=ctl, n=n)

    have = [(S, [(st, x) for st, x in S["pts"] if rhos(st) is not None]) for S in SERIES]
    missing = [st for S in SERIES for st, _ in S["pts"] if rhos(st) is None]
    if missing: print("no results yet for:", ", ".join(missing))
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})

    # ---------------- figure 1 + table
    rows = []
    fig, axs = plt.subplots(2, 4, figsize=(17.5, 8.2)); axs = axs.ravel()
    S0, pts0 = have[0]
    for ax, cls in zip(axs, classes):
        for b in range(nbin):
            xs, ys, es, cs = [], [], [], []
            for st, x in pts0:
                p = point(st, cls, b)
                if p: xs.append(x); ys.append(p["val"]); es.append(p["se"]); cs.append(p["ctl"])
            if len(xs) >= 1:
                if a.y == "abs":   # input control (coordinates + strength) of the same particles: dashed, same colour
                    ax.plot(xs, cs, color=BIN_COLORS[b], lw=1.6, ls="--", zorder=2)
                ax.errorbar(xs, ys, yerr=es, color=BIN_COLORS[b], lw=2, marker="o", ms=5, mfc=SURFACE, mec=BIN_COLORS[b], mew=1.5,
                            elinewidth=1, capsize=2, label=blab[b], zorder=3)
        for S, pts in have:
            for st, x in pts:
                for b in range(nbin):
                    p = point(st, cls, b)
                    if p: rows.append([S["name"], st, f"{x:.3f}", cls, blab[b], p["n"], f"{p['raw']:.4f}", f"{p['ctl']:.4f}", f"{p['raw'] - p['ctl']:.4f}", f"{p['se']:.4f}"])
        ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "5", "10"]); ax.minorticks_off()
        ax.set_title(f"{cls}  ({tkey(cls)})", loc="left", fontsize=11); ax.set_xlabel("images seen (millions)")
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.axhline(0, color=TEXT2, lw=0.8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("feature rho - input-control rho" if a.y == "excess" else "within-particle Spearman rho"); axs[4].set_ylabel(axs[0].get_ylabel())
    axs[-1].axis("off"); h, l = [], []
    for ax in axs[:-1]:
        if len(ax.lines) <= 1: ax.set_visible(False)   # target not defined for this class (track-only targets on showers)
    for ax in axs[:-1]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    o = sorted(range(len(l)), key=lambda i: blab.index(l[i]))
    if a.y == "abs":
        from matplotlib.lines import Line2D
        h = [h[i] for i in o] + [Line2D([], [], color=TEXT2, lw=2), Line2D([], [], color=TEXT2, lw=1.6, ls="--")]
        l = [l[i] for i in o] + ["features (ridge readout)", "input control (coordinates + strength)"]; o = list(range(len(l)))
    axs[-1].legend([h[i] for i in o], [l[i] for i in o], loc="center left", frameon=False, title="particle size (track: start-end path; shower: extent from start)", title_fontsize=9)
    ylab = "excess over the input control (coordinates + strength)" if a.y == "excess" else "absolute; dashed = input control, same colour" if a.y == "abs" else "raw"
    fig.suptitle(f"Physics-probe readout of '{a.target}' vs images seen, uncooled wei5r70son run: within-particle Spearman by class and size ({ylab})", x=0.008, ha="left", fontsize=13)
    fig.text(0.008, 0.008, f"Frozen features, per-class {a.readout} readout fitted on the fit split, scored on the same test-split particles at every checkpoint (val 5000 events). "
             f"Fisher-z mean over particles; bars = particle-bootstrap SE; bins with < {a.min_particles} particles dropped.", fontsize=7.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95)); f1 = f"{a.out}_rho_{a.target}_{a.y}.png"; fig.savefig(f1, dpi=130); plt.close(fig); print("wrote", f1)
    with open(f"{a.out}_{a.target}.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["series", "checkpoint", "images_seen_M", "class", "size_bin", "n_particles", "rho_feature", "rho_input_control", "excess", "se"]); wr.writerows(rows)

    # ---------------- paired differences (same particles)
    lines = [f"paired per-particle differences of the {a.readout} rho for '{a.target}' (a - b), Fisher-z mean difference +- SE, by class and size bin"]
    for x, y in PAIRS:
        if rhos(x) is None or rhos(y) is None: continue
        lines.append(f"\n{x}  -  {y}")
        for cls in classes:
            ta, tb = table(x, cls), table(y, cls)
            if ta is None or tb is None: continue
            common, i1, i2 = np.intersect1d(ta["pid"], tb["pid"], return_indices=True); out = []
            for b in range(nbin):
                m = (ta["length"][i1] >= lb[b]) & (ta["length"][i1] < lb[b + 1])
                if m.sum() < a.min_particles: out.append(f"{blab[b]}: --"); continue
                d = fz(ta["f"][i1][m]) - fz(tb["f"][i2][m])
                out.append(f"{blab[b]}: {d.mean():+.3f}+-{d.std(ddof=1) / np.sqrt(len(d)):.3f} (n {len(d)})")
            lines.append(f"  {cls:12s} " + "   ".join(out))
    open(f"{a.out}_{a.target}.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

    # ---------------- figure 2: windowed end-distance test and the horizon
    def window(stem):
        f = os.path.join(a.results, stem + "_window.json")
        return json.load(open(f)) if os.path.exists(f) else None

    def win_rows(stem, cls):
        Wd = window(stem)
        try: return Wd["classes"][cls]["targets"]["logdend"][a.readout]["windows"]
        except (TypeError, KeyError): return None

    def horizon(stem, cls):
        r = win_rows(stem, cls)
        if not r: return np.nan
        cen = [np.sqrt(max(w["window"][0], 5.0) * (w["window"][1] if w["window"][1] < 1e8 else 2 * w["window"][0])) for w in r]
        val = [w["within_median"] for w in r]
        for k in range(len(r) - 1):
            v0, v1 = val[k], val[k + 1]
            if v0 is None or v1 is None or not np.isfinite(v0) or not np.isfinite(v1): continue
            if v0 >= a.horizon_rho > v1:
                t = (v0 - a.horizon_rho) / (v0 - v1)
                return float(np.exp(np.log(cen[k]) + t * (np.log(cen[k + 1]) - np.log(cen[k]))))
        return np.nan
    wcls = ["muon:nu", "muon:cosmic", "pion", "proton"]
    fig, axs = plt.subplots(2, 4, figsize=(17.5, 8.4))
    for j, cls in enumerate(wcls):
        ax = axs[0, j]; r0 = next((win_rows(st, cls) for st, _ in pts0 if win_rows(st, cls)), None)
        for k in range(len(r0) if r0 else 0):
            xs, ys = [], []
            for st, x in pts0:
                r = win_rows(st, cls)
                if r and r[k]["n_particles"] >= 10 and r[k]["within_median"] is not None and np.isfinite(r[k]["within_median"]): xs.append(x); ys.append(r[k]["within_median"])
            w0, w1 = r0[k]["window"]
            if xs: ax.plot(xs, ys, color=WIN_COLORS[k % len(WIN_COLORS)], lw=2, marker="o", ms=5, mfc=SURFACE, mew=1.5, label=f"{w0:.0f}-{w1:.0f} cm" if w1 < 1e8 else f"> {w0:.0f} cm")
        ax.axhline(a.horizon_rho, color=TEXT2, lw=0.8, ls=":"); ax.set_title(f"{cls}: windowed rho of distance-to-end", loc="left", fontsize=10.5)
        ax = axs[1, j]
        for S, pts in have:
            xs = [x for st, x in pts]; ys = [horizon(st, cls) for st, _ in pts]
            ax.plot(xs, ys, color=S["color"], ls="-" if S["line"] else "none", lw=2, marker=S["marker"], ms=11 if S["marker"] == "*" else 6,
                    mfc=S["color"] if S["marker"] == "*" else SURFACE, mec=S["color"], mew=1.5, label=S["name"], zorder=4 if not S["line"] else 3)
        ax.set_title(f"{cls}: horizon (windowed rho = {a.horizon_rho:g})", loc="left", fontsize=10.5)
        for ax in axs[:, j]:
            ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "5", "10"]); ax.minorticks_off()
            ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xlabel("images seen (millions)")
            for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0, 0].set_ylabel("median within-particle rho in the window"); axs[1, 0].set_ylabel("horizon [cm]")
    axs[0, 0].legend(frameon=False, fontsize=8.5, title="true distance to the track end", title_fontsize=8.5)
    axs[1, 0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("How far from a track end do the features resolve the distance to that end? Long tracks, uncooled wei5r70son run and branches", x=0.008, ha="left", fontsize=13)
    fig.text(0.008, 0.008, f"endpoint_window.py: per-class {a.readout} readout of log(1 + d_end), test-split tracks (muons >= 150 cm, pions >= 40 cm, protons >= 30 cm); windows with < 10 particles dropped. "
             "Horizon: log-interpolated between window centres; no marker = the windowed rho never crosses the threshold.", fontsize=7.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95)); f2 = f"{a.out}_horizon.png"; fig.savefig(f2, dpi=130); plt.close(fig); print("wrote", f2)
    print("\nhorizon [cm] (windowed rho of log d_end = %g):" % a.horizon_rho)
    for S, pts in have:
        for st, x in pts: print(f"  {st:44s} {x:6.2f}M  " + "  ".join(f"{c} {horizon(st, c):6.1f}" for c in wcls))


if __name__ == "__main__":
    main()
