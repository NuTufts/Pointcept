#!/usr/bin/env python3
"""Run the readouts of one feature cache -> results JSON (+ per-particle rho npz for paired comparisons).
    run_readouts.py --features-dir <cache-root>/features/<run>/img<N> --out results/<set>/<run>_img<N>.json
                    [--readouts ridge,mlp,knn,pairwise,input] [--targets s_track,...] [--max-points 15000000]"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readouts import TARGETS, load_cache, splits, particle_weights, ridge_readout, mlp_readout, knn_readout, input_features, evaluate, pairwise_endpoint
ap = argparse.ArgumentParser()
ap.add_argument("--features-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--readouts", default="ridge,input,mlp,knn,pairwise"); ap.add_argument("--targets", default=",".join(TARGETS))
ap.add_argument("--max-points", type=int, default=15_000_000); ap.add_argument("--mlp-epochs", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); log = lambda s: print(s, flush=True); t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C, P, meta = load_cache(a.features_dir, a.max_points); names = meta.get("names", [])
X = C["X"]; pid = C["pid"]; cls = C["cls"].astype(np.int64); ev = C["event"]; kind = C["kind"]
fit, sel, test = splits(ev); w = particle_weights(pid)
log(f"[{meta.get('run')}/{meta.get('img')}] {len(X)} points, {len(np.unique(pid))} particles, {meta.get('n_events')} events; fit/sel/test = {fit.sum()}/{sel.sum()}/{test.sum()}; device {dev}")
readouts = a.readouts.split(","); Xin = input_features(C) if "input" in readouts else None
results = dict(meta=meta, readouts=readouts, targets={}); rho_store = {}
for tname in a.targets.split(","):
    key, kd, tf, min_range = TARGETS[tname]; y = C[key].astype(np.float64)
    if tf == "log1p": y = np.log1p(np.clip(y, 0, None))
    km = (kind == kd) & np.isfinite(y)
    if (km & fit).sum() < 1000: log(f"  {tname}: too few points ({(km & fit).sum()}), skipped"); continue
    yz = np.nan_to_num(y).astype(np.float32); results["targets"][tname] = {}
    for ro in readouts:
        if ro == "pairwise": continue
        t1 = time.time()
        M = Xin if ro == "input" else X
        if ro in ("ridge", "input"): pred, lam = ridge_readout(M, yz, w, km & fit, km & sel, dev)
        elif ro == "mlp": pred, lam = mlp_readout(M, yz, w, km & fit, km & sel, dev, epochs=a.mlp_epochs, seed=a.seed), None
        elif ro == "knn":
            if dev.type != "cuda": log("  knn needs a GPU, skipped"); continue
            pred, lam = knn_readout(M, yz, w, km & fit, km & sel, dev, seed=a.seed), None
        else: continue
        r = {"lambda": lam}
        for sname, sm in (("test", km & test), ("fit", km & fit)):
            e = evaluate(pred[sm], y[sm], pid[sm], cls[sm], ev[sm], names, min_range)
            if sname == "test":
                for cname, blk in e.items():
                    if "_rhos" in blk: rho_store[f"{tname}/{ro}/{cname}/pid"] = blk["_pids"]; rho_store[f"{tname}/{ro}/{cname}/rho"] = blk["_rhos"]
            r[sname] = {c: {k: v for k, v in blk.items() if not k.startswith("_")} for c, blk in e.items()}
        results["targets"][tname][ro] = r
        top = r.get("test", {}).get("all", {})
        log(f"  {tname:18s} {ro:8s} rho_med={top.get('rho_median', float('nan')):+.3f} ci={[round(c, 3) for c in top.get('rho_median_ci68', [])]} frac+={top.get('frac_pos', float('nan')):.2f} glob={top.get('global_spearman', float('nan')):+.3f} n={top.get('n_particles', 0)} ({time.time()-t1:.0f}s)")
if "pairwise" in readouts and P is not None:
    pw = pairwise_endpoint(P, names, dev); results["pairwise_endpoint"] = pw
    log(f"  pairwise which-end (features): " + ", ".join(f"{c} {v['accuracy']:.3f} (n={v['n_particles']})" for c, v in pw.items() if isinstance(v, dict)))
    pc = pairwise_endpoint(P, names, dev, control=True); results["pairwise_endpoint_control"] = pc
    if pc: log(f"  pairwise which-end (coordinates): " + ", ".join(f"{c} {v['accuracy']:.3f}" for c, v in pc.items() if isinstance(v, dict)))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(results, open(a.out, "w"), indent=1); np.savez_compressed(a.out.replace(".json", "_rhos.npz"), **rho_store)
log(f"wrote {a.out} ({time.time()-t0:.0f}s)")
