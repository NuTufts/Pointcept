"""Position-resolved readout test: how far from a track end do the features still resolve the distance to that end?

Fits the per-class ridge / MLP readouts of log(1 + d_end) and log(1 + d_start) exactly as run_readouts.py does (fit split,
lambda on the select split), then scores TEST-split points of long tracks (length >= --min-length) inside windows of the
TRUE distance: pooled Spearman(pred, true) over all points in the window, and the median within-particle Spearman over
particles with >= --min-window-points points in the window. The per-point cache keeps <= 60 points per particle, so the
windows are wide. The input control (coordinates + strength) is scored the same way.

    python3 endpoint_window.py --features-dir <cache>/features/<run>/img<N> --out results/<set>/<run>_img<N>_window.json
"""
import argparse, json, os, sys, numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readouts import load_cache, splits, particle_weights, ridge_readout, mlp_readout, input_features, class_mask

ap = argparse.ArgumentParser()
ap.add_argument("--features-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--classes", default="muon:nu,muon:cosmic,pion,proton"); ap.add_argument("--min-length", default="150,150,40,30", help="per class, cm")
ap.add_argument("--windows", default="0,10,20,40,80,160,1e9"); ap.add_argument("--min-window-points", type=int, default=6)
ap.add_argument("--readouts", default="ridge,mlp,input"); ap.add_argument("--max-points", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
C, P, meta = load_cache(a.features_dir, a.max_points); names = meta.get("names", [])
pid = C["pid"]; cls = C["cls"]; origin = C["origin"] if "origin" in C else None; ev = C["event"]; kind = C["kind"]
fitm, selm, testm = splits(ev); w = particle_weights(pid)
edges = np.array([float(x) for x in a.windows.split(",")])
# particle length from the cached per-point targets (median of d_start + d_end per particle)
ds = C["phys_dstart"].astype(np.float64); de = C["phys_dend"].astype(np.float64)
up, inv = np.unique(pid, return_inverse=True); plen = np.full(len(up), np.nan)
tot = np.nan_to_num(ds + de, nan=np.nan)
order = np.argsort(inv, kind="stable"); cuts = np.flatnonzero(np.diff(inv[order])) + 1
for grp in np.split(order, cuts): plen[inv[grp[0]]] = np.nanmedian(tot[grp])
length = plen[inv]
def groups(idx):
    """Index arrays of ``idx`` grouped by particle (sorted once; no per-particle full-array masks)."""
    o = idx[np.argsort(pid[idx], kind="stable")]; cuts = np.flatnonzero(np.diff(pid[o])) + 1
    return np.split(o, cuts) if len(o) else []
Xin = input_features(C) if "input" in a.readouts else None
res = dict(features_dir=a.features_dir, classes={}, windows=edges.tolist(), min_window_points=a.min_window_points)
for spec, ml in zip(a.classes.split(","), [float(x) for x in a.min_length.split(",")]):
    cm = (kind == 1) & class_mask(spec, cls, origin, names)
    longm = cm & (length >= ml)
    out = dict(min_length=ml, n_fit_points=int((cm & fitm).sum()), n_long_test_particles=int(len(np.unique(pid[longm & testm]))), targets={})
    print(spec, "fit points", out["n_fit_points"], "long test particles", out["n_long_test_particles"], flush=True)
    if (cm & fitm).sum() < 1000 or out["n_long_test_particles"] < 5: res["classes"][spec] = out; continue
    for tname, key in (("logdend", "phys_dend"), ("logdstart", "phys_dstart")):
        y = np.log1p(np.clip(C[key].astype(np.float64), 0, None)); ok = np.isfinite(y); true_d = C[key].astype(np.float64)
        fm = cm & fitm & ok; sm = cm & selm & ok; tm = longm & testm & ok
        preds = {}
        for ro in a.readouts.split(","):
            if ro == "ridge": preds[ro] = ridge_readout(C["X"], y, w, fm, sm, dev)[0]
            elif ro == "mlp": preds[ro] = mlp_readout(C["X"], y, w, fm, sm, dev)
            elif ro == "input": preds[ro] = ridge_readout(Xin, y, w, fm, sm, dev)[0]
        tt = dict()
        for ro, pred in preds.items():
            rows = []
            for b in range(len(edges) - 1):
                wm = tm & (true_d >= edges[b]) & (true_d < edges[b + 1])
                pooled = float(spearmanr(pred[wm], true_d[wm]).correlation) if wm.sum() >= 30 else np.nan
                wp = []
                for grp in groups(np.flatnonzero(wm)):
                    if len(grp) >= a.min_window_points:
                        r = spearmanr(pred[grp], true_d[grp]).correlation
                        if np.isfinite(r): wp.append(r)
                rows.append(dict(window=[edges[b], edges[b + 1]], n_points=int(wm.sum()), pooled_rho=pooled, n_particles=len(wp),
                                 within_median=float(np.median(wp)) if wp else np.nan, within_frac_pos=float(np.mean(np.array(wp) > 0)) if wp else np.nan))
            # whole-track within-particle rho on the long tracks (reference)
            wl = []
            for grp in groups(np.flatnonzero(tm)):
                if len(grp) >= 20: wl.append(spearmanr(pred[grp], true_d[grp]).correlation)
            tt[ro] = dict(windows=rows, long_track_within_median=float(np.nanmedian(wl)) if wl else np.nan, n_long=len(wl))
            print(f"  {tname}/{ro}: long-track within rho {tt[ro]['long_track_within_median']:.3f} (n {len(wl)}) | pooled per window:",
                  " ".join(f"[{r['window'][0]:.0f},{r['window'][1]:.0f}) {r['pooled_rho']:.2f}/{r['within_median']:.2f}(n{r['n_particles']})" for r in rows), flush=True)
        out["targets"][tname] = tt
    res["classes"][spec] = out
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=1); print("wrote", a.out)
