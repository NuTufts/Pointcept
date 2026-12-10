"""Physics-probe readouts across widths (converged recipe wei5r70 m4u2, PI 2026-12-09): S / M / L / XL at a few checkpoints.

Same inputs as plot_physics_vs_images.py (results/<set>/<stem>_rhos.npz, _window.json, <stem>.json, particle_truth.npz); the
same test particles are scored for every width and checkpoint, so differences between widths are paired per particle.

Figure 1 (<out>_rho_<target>.png): one panel per class, x = images seen, one line per width; y = Fisher-z mean over the test
  particles of the within-particle Spearman rho of the feature readout. Grey dashed = the input control (coordinates +
  strength) on the same particles. Bars = particle-bootstrap SE.
Figure 2 (<out>_endpoint.png): top = pairwise end-point ordering accuracy (which end is the start) per class, features vs the
  coordinate control; bottom = horizon of the windowed distance-to-end test (endpoint_window.py).
Text: <out>_<target>.csv (every point, also by particle-size bin), <out>_<target>.txt (paired differences between widths at
  matched images seen, and Gram branch - parent).

    python3 plot_physics_width.py --results results/val5k --out results/val5k/width_m4u2 [--target s] [--readout ridge]
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e6e5e0"
R = "lr32wei5r70m4u2son"
IMGS = [831360, 3741120, 7482240, 11223360, 14964480]
SERIES = [   # same colours / markers as plot_dense_width.py
    dict(key="XL", name="XL (347.5M)", stem=f"P5E.XLc1.{R}", color="#2a78d6", ls="-", marker="o", imgs=IMGS),
    dict(key="L", name="L (90.8M)", stem=f"P5E.Lc1.{R}", color="#eb6834", ls="--", marker="s", imgs=IMGS),
    dict(key="M", name="M (22.7M)", stem=f"P5E.Mc1.{R}", color="#1baf7a", ls="-.", marker="D", imgs=IMGS),
    dict(key="S", name="S (9.7M)", stem=f"P5E.Sc12.{R}", color="#eda100", ls=":", marker="^", imgs=IMGS),
    dict(key="XLg", name="XL + Gram anchor (epoch-2 teacher, from 11.22M)", stem=f"P5E.XLc1.{R}.r27t2", color="#8b5cf6", ls="-", marker="*", imgs=[12470400]),
]
SHOWER = {"michel", "gamma", "electron"}


def fz(r): return np.arctanh(np.clip(r, -0.999, 0.999))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="s", help="s | logdstart | logdend"); ap.add_argument("--readout", default="ridge")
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
    stem = lambda S, n: f"{S['stem']}_img{n:09d}"
    cache = {}

    def rhos(st):
        if st not in cache:
            f = os.path.join(a.results, st + "_rhos.npz"); cache[st] = dict(np.load(f)) if os.path.exists(f) else None
        return cache[st]

    def table(st, cls):
        Z = rhos(st)
        if Z is None: return None
        kf, ki = f"{tkey(cls)}/{a.readout}@{cls}", f"{tkey(cls)}/input@{cls}"
        if kf + "/rho" not in Z or ki + "/rho" not in Z: return None
        common, i1, i2 = np.intersect1d(Z[kf + "/pid"], Z[ki + "/pid"], return_indices=True)
        rf, ri = Z[kf + "/rho"][i1], Z[ki + "/rho"][i2]; ok = np.isfinite(rf) & np.isfinite(ri)
        return dict(pid=common[ok], f=rf[ok], i=ri[ok], length=length_of(common[ok]))

    def point(st, cls, b=None):
        t = table(st, cls)
        if t is None: return None
        m = np.ones(len(t["pid"]), bool) if b is None else (t["length"] >= lb[b]) & (t["length"] < lb[b + 1]); n = int(m.sum())
        if n < a.min_particles: return None
        zf, zi = fz(t["f"][m]), fz(t["i"][m])
        se = float(np.std([np.tanh(zf[k].mean()) for k in (rng.integers(0, n, n) for _ in range(200))], ddof=1))
        return dict(raw=float(np.tanh(zf.mean())), ctl=float(np.tanh(zi.mean())), se=se, n=n)

    have = [(S, [n for n in S["imgs"] if rhos(stem(S, n)) is not None]) for S in SERIES]
    print("points:", "; ".join(f"{S['key']} " + ",".join(f"{n / 1e6:.2f}M" for n in ns) for S, ns in have))
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})

    def style(ax):
        ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 15]); ax.set_xticklabels(["1", "2", "4", "8", "15"]); ax.minorticks_off(); ax.set_xlim(0.7, 17)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xlabel("images seen (millions)")
        for s in ("top", "right"): ax.spines[s].set_visible(False)

    def draw(ax, S, xs, ys, es=None):
        star = S["marker"] == "*"
        ax.errorbar(xs, ys, yerr=es, color=S["color"], ls=S["ls"], lw=2, marker=S["marker"], ms=12 if star else 6, mfc=S["color"] if star else SURFACE,
                    mec=S["color"], mew=1.5, elinewidth=1, capsize=2, label=S["name"], zorder=5 if star else 3)

    # ---------------- figure 1 + csv
    rows = []; fig, axs = plt.subplots(2, 4, figsize=(17.5, 8.2)); axs = axs.ravel()
    for ax, cls in zip(axs, classes):
        ctl = []
        for S, ns in have:
            xs, ys, es = [], [], []
            for n in ns:
                p = point(stem(S, n), cls)
                if p: xs.append(n / 1e6); ys.append(p["raw"]); es.append(p["se"]); ctl.append(p["ctl"])
                for b in [None] + list(range(nbin)):
                    q = point(stem(S, n), cls, b)
                    if q: rows.append([S["key"], stem(S, n), f"{n / 1e6:.3f}", cls, "all" if b is None else blab[b], q["n"], f"{q['raw']:.4f}", f"{q['ctl']:.4f}", f"{q['raw'] - q['ctl']:.4f}", f"{q['se']:.4f}"])
            if xs: draw(ax, S, xs, ys, es)
        if ctl: ax.axhline(float(np.mean(ctl)), color=TEXT2, lw=1.4, ls="--", label="input control (coordinates + strength)")
        else: ax.set_visible(False)
        ax.set_title(f"{cls}  ({tkey(cls)})", loc="left", fontsize=11); style(ax)
    axs[0].set_ylabel("within-particle Spearman rho"); axs[4].set_ylabel("within-particle Spearman rho")
    axs[-1].axis("off"); h, l = next(ax for ax in axs if ax.get_visible() and ax.lines).get_legend_handles_labels()
    axs[-1].legend(h, l, loc="center left", frameon=False)
    fig.suptitle(f"Physics-probe readout of '{a.target}' across widths, converged recipe: within-particle Spearman by class, all particle sizes", x=0.008, ha="left", fontsize=13)
    fig.text(0.008, 0.008, f"Frozen features, per-class {a.readout} readout fitted on the fit split, scored on the same test-split particles for every width and checkpoint (val 5000 events). "
             "Fisher-z mean over particles; bars = particle-bootstrap SE.", fontsize=7.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95)); f1 = f"{a.out}_rho_{a.target}.png"; fig.savefig(f1, dpi=130); plt.close(fig); print("wrote", f1)
    with open(f"{a.out}_{a.target}.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["width", "checkpoint", "images_seen_M", "class", "size_bin", "n_particles", "rho_feature", "rho_input_control", "excess", "se"]); wr.writerows(rows)

    # ---------------- paired differences on the same particles
    K = {S["key"]: S for S in SERIES}; hv = {S["key"]: ns for S, ns in have}
    pairs = [(stem(K[x], n), stem(K[y], n), f"{x} - {y} at {n / 1e6:.2f}M") for n in IMGS for x, y in (("XL", "S"), ("XL", "L"), ("L", "M"), ("M", "S")) if n in hv[x] and n in hv[y]]
    pairs += [(stem(K[k], hv[k][-1]), stem(K[k], hv[k][0]), f"{k} {hv[k][-1] / 1e6:.2f}M - {k} {hv[k][0] / 1e6:.2f}M") for k in ("XL", "L", "M", "S") if len(hv[k]) > 1]
    if hv["XLg"] and 11223360 in hv["XL"]: pairs.append((stem(K["XLg"], hv["XLg"][0]), stem(K["XL"], 11223360), "XL Gram 12.47M - XL parent 11.22M"))
    lines = [f"paired per-particle differences of the {a.readout} rho for '{a.target}' (a - b): Fisher-z mean difference +- SE (n particles), all sizes"]
    for x, y, lab in pairs:
        out = []
        for cls in classes:
            ta, tb = table(x, cls), table(y, cls)
            if ta is None or tb is None: continue
            _, i1, i2 = np.intersect1d(ta["pid"], tb["pid"], return_indices=True)
            if len(i1) < a.min_particles: continue
            d = fz(ta["f"][i1]) - fz(tb["f"][i2]); out.append(f"{cls} {d.mean():+.3f}+-{d.std(ddof=1) / np.sqrt(len(d)):.3f}")
        lines.append(f"{lab:36s} " + "  ".join(out))
    open(f"{a.out}_{a.target}.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

    # ---------------- figure 2: end-point ordering accuracy and the horizon
    def js(st, suffix):
        f = os.path.join(a.results, st + suffix)
        return json.load(open(f)) if os.path.exists(f) else None

    def horizon(st, cls):
        try: r = js(st, "_window.json")["classes"][cls]["targets"]["logdend"][a.readout]["windows"]
        except (TypeError, KeyError): return np.nan
        cen = [np.sqrt(max(w["window"][0], 5.0) * (w["window"][1] if w["window"][1] < 1e8 else 2 * w["window"][0])) for w in r]
        val = [w["within_median"] for w in r]
        for k in range(len(r) - 1):
            v0, v1 = val[k], val[k + 1]
            if v0 is None or v1 is None or not np.isfinite(v0) or not np.isfinite(v1): continue
            if v0 >= a.horizon_rho > v1:
                t = (v0 - a.horizon_rho) / (v0 - v1)
                return float(np.exp(np.log(cen[k]) + t * (np.log(cen[k + 1]) - np.log(cen[k]))))
        return np.nan

    def acc(st, cls, mode):
        try: d = js(st, ".json")["pairwise_class_fit"][cls][mode]; return d["accuracy"], d["accuracy_ci68"]
        except (TypeError, KeyError): return None
    wcls = ["muon:nu", "muon:cosmic", "pion", "proton"]; fig, axs = plt.subplots(2, 4, figsize=(17.5, 8.4)); tab = []
    for j, cls in enumerate(wcls):
        ax = axs[0, j]; ctl = []
        for S, ns in have:
            xs, ys, lo, hi = [], [], [], []
            for n in ns:
                r = acc(stem(S, n), cls, "features"); c = acc(stem(S, n), cls, "coords")
                if r: xs.append(n / 1e6); ys.append(r[0]); lo.append(r[0] - r[1][0]); hi.append(r[1][1] - r[0])
                if c: ctl.append(c[0])
                tab.append(f"  {S['key']:4s} {n / 1e6:6.2f}M  {cls:12s} accuracy {r[0] if r else float('nan'):.4f}  coords {c[0] if c else float('nan'):.4f}  horizon {horizon(stem(S, n), cls):6.1f} cm")
            if xs: draw(ax, S, xs, ys, [lo, hi])
        if ctl: ax.axhline(float(np.mean(ctl)), color=TEXT2, lw=1.4, ls="--", label="coordinate control")
        ax.set_title(f"{cls}: which end is the start (accuracy)", loc="left", fontsize=10.5); style(ax)
        ax = axs[1, j]
        for S, ns in have:
            if ns: draw(ax, S, [n / 1e6 for n in ns], [horizon(stem(S, n), cls) for n in ns])
        ax.set_title(f"{cls}: distance-to-end horizon (rho = {a.horizon_rho:g})", loc="left", fontsize=10.5); style(ax)
    axs[0, 0].set_ylabel("test accuracy"); axs[1, 0].set_ylabel("horizon [cm]"); axs[1, 3].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Track direction and end-distance horizon across widths, converged recipe", x=0.008, ha="left", fontsize=13)
    fig.text(0.008, 0.008, f"Top: per-class ridge on end-point feature pairs, tracks >= 10 cm, bars = 68 % interval; dashed = the same fit on coordinates.\nBottom: endpoint_window.py, per-class {a.readout} readout of "
             "log(1 + d_end) on long test tracks; horizon log-interpolated between window centres, no marker = the windowed rho never crosses the threshold.", fontsize=7.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); f2 = f"{a.out}_endpoint.png"; fig.savefig(f2, dpi=130); plt.close(fig); print("wrote", f2)
    open(f"{a.out}_endpoint.txt", "w").write("\n".join(tab) + "\n"); print("\n".join(tab))


if __name__ == "__main__":
    main()
