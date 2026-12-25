"""Within-particle correlation vs particle size: does the readout quality break at the pretraining crop scale?

Joins the per-particle test-split Spearman rhos stored by run_readouts.py (``<run>_rhos.npz``, class fits
``<target>/<readout>@<class>``) with the particle truth table (particle_truth_table.py: KE, length) and draws, per
class, 2-D histograms of rho vs log10 KE and vs log10 length with a binned median profile. Vertical lines mark the
empirical global/local view diameters of the pretraining pipeline (crop_extent.py).

    python3 rho_vs_scale.py --rhos results/val5k/P5E.Sc1.lr8_img014964480_rhos.npz [more npz ...] \
        --truth results/val5k/particle_truth.npz --crop results/val5k/crop_extent.json --out results/val5k/rho_vs_scale
"""
import argparse, json, os, re, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

p = argparse.ArgumentParser()
p.add_argument("--rhos", nargs="+", required=True); p.add_argument("--truth", required=True); p.add_argument("--crop", default=None)
p.add_argument("--out", required=True); p.add_argument("--readouts", default="ridge,mlp,input")
p.add_argument("--classes", default="proton,pion,muon:nu,muon:cosmic,michel,gamma,electron")
p.add_argument("--target", default="s", help="s | logdstart | logdend (track/shower suffix added per class)")
p.add_argument("--len-bins", default="0,5,10,20,40,80,160,1e9")
a = p.parse_args()
SHOWER = {"michel", "gamma", "electron"}
classes = a.classes.split(","); readouts = a.readouts.split(",")
T = np.load(a.truth); tpid = T["pid"]; order = np.argsort(tpid); tpid_s = tpid[order]
def lookup(pids):
    j = np.searchsorted(tpid_s, pids); j = np.clip(j, 0, len(tpid_s) - 1); ok = tpid_s[j] == pids
    jj = order[j]
    return ok, {k: np.where(ok, T[k][jj], np.nan) for k in ("ke_mev", "length", "max_dstart", "n_points")}
crop = json.load(open(a.crop)) if a.crop else None
vlines = {}
if crop:
    v = crop["view_diam_cm"]
    vlines = {"global view (full crop)": v["global_1.0"]["50"], "global view 0.4": v["global_0.4"]["50"], "local view 0.1": v["local_0.1"]["50"]}
run_name = lambda f: re.sub(r"_rhos\.npz$", "", os.path.basename(f))
lb = np.array([float(x) for x in a.len_bins.split(",")])

def tkey(cls): return f"{a.target}_{'shower' if cls.split(':')[0] in SHOWER else 'track'}"

def profile(x, y, nb=12, lo=None, hi=None):
    ok = np.isfinite(x) & np.isfinite(y); x = x[ok]; y = y[ok]
    if len(x) < 10: return None
    edges = np.linspace(lo if lo is not None else np.percentile(x, 1), hi if hi is not None else np.percentile(x, 99), nb + 1)
    c = 0.5 * (edges[1:] + edges[:-1]); med = np.full(nb, np.nan); q16 = med.copy(); q84 = med.copy(); n = np.zeros(nb, int)
    k = np.digitize(x, edges) - 1
    for b in range(nb):
        m = k == b; n[b] = m.sum()
        if n[b] >= 8: med[b], q16[b], q84[b] = np.percentile(y[m], [50, 16, 84])
    return c, med, q16, q84, n

def hist_panel(ax, x, y, title, xlabel, vl=None):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10: ax.set_title(title + " (n<10)"); return
    lo, hi = np.percentile(x[ok], [0.5, 99.5])
    ax.hist2d(x[ok], y[ok], bins=[np.linspace(lo, hi, 31), np.linspace(-1, 1, 41)], cmap="Blues", norm=LogNorm())
    pr = profile(x, y, 12, lo, hi)
    if pr: ax.plot(pr[0], pr[1], color="#c0392b", lw=1.5); ax.plot(pr[0], pr[2], color="#c0392b", lw=0.8, ls=":"); ax.plot(pr[0], pr[3], color="#c0392b", lw=0.8, ls=":")
    if vl:
        for i, (lab, val) in enumerate(vl.items()):
            if np.isfinite(val) and lo < np.log10(val) < hi: ax.axvline(np.log10(val), color="k", lw=0.8, ls=["-", "--", "-."][i % 3], label=lab)
    ax.set_title(f"{title}  n={ok.sum()}", fontsize=10); ax.set_xlabel(xlabel); ax.set_ylim(-1, 1); ax.axhline(0, color="gray", lw=0.5)

# ---- figures A (KE) and B (length) for the primary checkpoint, per readout
primary = a.rhos[0]; Z = np.load(primary)
table = {}
for ro in readouts:
    for xv, xlab, fname in (("ke", "log10 KE [MeV]", "ke"), ("len", "log10 size [cm]", "length")):
        fig, axs = plt.subplots(2, 4, figsize=(18, 8)); axs = axs.ravel()
        for i, cls in enumerate(classes):
            key = f"{tkey(cls)}/{ro}@{cls}"
            if key + "/rho" not in Z: axs[i].set_title(f"{cls}: no {key}"); continue
            pid = Z[key + "/pid"]; rho = Z[key + "/rho"]; ok, tr = lookup(pid)
            x = np.log10(np.clip(tr["ke_mev"], 1e-3, None)) if xv == "ke" else np.log10(np.clip(tr["length"], 1e-2, None))
            hist_panel(axs[i], x, rho, f"{cls} / {tkey(cls)} / {ro}", xlab, vlines if xv == "len" else None)
            if xv == "len":
                kb = np.digitize(np.where(np.isfinite(tr["length"]), tr["length"], -1), lb) - 1
                row = []
                for b in range(len(lb) - 1):
                    m = (kb == b) & np.isfinite(rho); row.append((int(m.sum()), float(np.median(rho[m])) if m.sum() >= 8 else np.nan))
                table[(cls, ro)] = row
        axs[-1].axis("off")
        h, l = axs[0].get_legend_handles_labels()
        if h: axs[-1].legend(h, l, loc="center", title="pretraining view diameter (median)")
        fig.suptitle(f"{run_name(primary)}: within-particle Spearman (test split, per-class {ro} fit) vs {'kinetic energy (truth tree)' if xv == 'ke' else 'particle size (track: start-end geodesic; shower: max geodesic from start)'}", fontsize=12)
        fig.tight_layout(); fig.savefig(f"{a.out}_{a.target}_{ro}_{fname}.png", dpi=120); plt.close(fig)

# ---- figure C: profiles vs length for every checkpoint (ridge + mlp)
fig, axs = plt.subplots(2, 4, figsize=(18, 8)); axs = axs.ravel()
cols = plt.cm.viridis(np.linspace(0, 0.9, len(a.rhos)))
for i, cls in enumerate(classes):
    ax = axs[i]
    for ci, f in enumerate(a.rhos):
        Zc = np.load(f)
        for ro, ls in (("ridge", "-"), ("mlp", "--")):
            key = f"{tkey(cls)}/{ro}@{cls}"
            if key + "/rho" not in Zc: continue
            ok, tr = lookup(Zc[key + "/pid"]); x = np.log10(np.clip(tr["length"], 1e-2, None)); pr = profile(x, Zc[key + "/rho"], 12)
            if pr: ax.plot(pr[0], pr[1], color=cols[ci], ls=ls, lw=1.3, label=f"{run_name(f)} {ro}" if i == 0 else None)
    key = f"{tkey(cls)}/input@{cls}"
    if key + "/rho" in Z:
        ok, tr = lookup(Z[key + "/pid"]); pr = profile(np.log10(np.clip(tr["length"], 1e-2, None)), Z[key + "/rho"], 12)
        if pr: ax.plot(pr[0], pr[1], color="#c0392b", lw=1.2, ls=":", label="input control" if i == 0 else None)
    for j, (lab, val) in enumerate(vlines.items()): ax.axvline(np.log10(val), color="k", lw=0.8, ls=["-", "--", "-."][j % 3], label=lab if i == 0 else None)
    ax.set_title(f"{cls} / {tkey(cls)}", fontsize=10); ax.set_ylim(-0.2, 1); ax.set_xlabel("log10 size [cm]"); ax.axhline(0, color="gray", lw=0.5)
axs[-1].axis("off"); h, l = axs[0].get_legend_handles_labels(); axs[-1].legend(h, l, loc="center", fontsize=7)
fig.suptitle(f"median within-particle Spearman vs particle size, all checkpoints (solid ridge, dashed MLP; dotted red = input control of {run_name(primary)})", fontsize=11)
fig.tight_layout(); fig.savefig(f"{a.out}_{a.target}_profiles_length.png", dpi=120); plt.close(fig)

# ---- text table
print(f"median within-particle Spearman ({a.target}) by particle size, {run_name(primary)}; size bins [cm]: {a.len_bins}")
hdr = "class/readout".ljust(22) + "".join(f"{lb[b]:>5.0f}-{lb[b+1]:<5.0f}" for b in range(len(lb) - 1) if lb[b+1] < 1e8) + f"{lb[-2]:>5.0f}+     "
print(hdr)
for (cls, ro), row in table.items():
    print(f"{cls}/{ro}".ljust(22) + "".join((f"{m:5.2f}({n:4d})" if np.isfinite(m) else f"   --({n:4d})") for n, m in row))
if crop: print("view diameters [cm], median (16-84%):", {k: f"{v['50']:.0f} ({v['16']:.0f}-{v['84']:.0f})" for k, v in crop["view_diam_cm"].items()}, "whole-event fraction", round(crop["frac_whole_event"], 3))
