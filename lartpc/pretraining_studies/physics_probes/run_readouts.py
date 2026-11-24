#!/usr/bin/env python3
"""Run the readouts of one feature cache -> results JSON (+ per-particle rho npz for paired comparisons).
    run_readouts.py --features-dir <cache-root>/features/<run>/img<N> --out results/<set>/<run>_img<N>.json
                    [--readouts ridge,mlp,knn,pairwise,input] [--targets s_track,...] [--max-points 15000000]
                    [--global 1] [--class-fit proton,pion,muon:nu,muon:cosmic,michel,gamma,electron] [--pairwise-classes ...]
Pooled ("global") readouts fit one head on every particle (per-particle equal weight); class fits fit and score the head on
one class (optionally one origin, 'muon:nu'), which is the physics read for tracks since cosmic muons dominate the pool."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readouts import TARGETS, load_cache, load_particles, splits, particle_weights, ridge_readout, mlp_readout, knn_readout, input_features, evaluate, pairwise_endpoint, class_mask
ap = argparse.ArgumentParser()
ap.add_argument("--features-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--readouts", default="ridge,input,mlp,knn,pairwise"); ap.add_argument("--targets", default=",".join(TARGETS))
ap.add_argument("--max-points", type=int, default=15_000_000); ap.add_argument("--mlp-epochs", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--global", dest="do_global", type=int, default=1, help="run the pooled (all-particle) readouts")
ap.add_argument("--class-fit", default="proton,pion,muon:nu,muon:cosmic,michel,gamma,electron", help="class[:nu|:cosmic] specs fitted and scored on their own; '' = none")
ap.add_argument("--class-fit-readouts", default="ridge,input,mlp,knn"); ap.add_argument("--min-class-points", type=int, default=3000)
ap.add_argument("--pairwise-classes", default="muon,muon:nu,muon:cosmic,pion,proton,all:nu")
ap.add_argument("--pairwise-min-length", type=float, default=10.0, help="cm; tracks shorter than this have overlapping end caps and are excluded from the which-end test")
ap.add_argument("--particles-only", type=int, default=0, help="load only the particle tables (pairwise test), skip the per-point shards")
ap.add_argument("--update", type=int, default=0, help="merge into an existing --out JSON instead of overwriting it")
a = ap.parse_args(); log = lambda s: print(s, flush=True); t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if a.particles_only:
    P, meta = load_particles(a.features_dir); names = meta.get("names", [])
    C = {k: np.zeros(0, dtype=np.int64) for k in ("X", "pid", "cls", "event", "kind")}; a.targets = ""; a.do_global = 0; a.class_fit = ""
else:
    C, P, meta = load_cache(a.features_dir, a.max_points); names = meta.get("names", [])
X = C["X"]; pid = C["pid"]; cls = C["cls"].astype(np.int64); ev = C["event"]; kind = C["kind"]; origin = C.get("origin")
if origin is None and not a.particles_only: log("  cache has no origin -> ':nu'/':cosmic' specs fall back to the whole class")
fit, sel, test = splits(ev); w = particle_weights(pid)
log(f"[{meta.get('run')}/{meta.get('img')}] {len(X)} points, {len(np.unique(pid))} particles, {meta.get('n_events')} events; fit/sel/test = {fit.sum()}/{sel.sum()}/{test.sum()}; device {dev}")
readouts = a.readouts.split(","); cf_readouts = [r for r in a.class_fit_readouts.split(",") if r]; class_specs = [s for s in a.class_fit.split(",") if s]
Xin = input_features(C) if ("input" in readouts or "input" in cf_readouts) and not a.particles_only else None
results = dict(meta=meta, readouts=readouts, targets={}, class_fit={}, input_has_strength=bool("instr" in C)); rho_store = {}


def run_one(ro, M, yz, fmask, smask):
    if ro in ("ridge", "input"): return ridge_readout(M, yz, w, fmask, smask, dev)
    if ro == "mlp": return mlp_readout(M, yz, w, fmask, smask, dev, epochs=a.mlp_epochs, seed=a.seed), None
    if ro == "knn":
        if dev.type != "cuda": return None, None
        return knn_readout(M, yz, w, fmask, smask, dev, seed=a.seed), None
    return None, None


for tname in [t for t in a.targets.split(",") if t]:
    key, kd, tf, min_range = TARGETS[tname]; y = C[key].astype(np.float64)
    if tf == "log1p": y = np.log1p(np.clip(y, 0, None))
    km = (kind == kd) & np.isfinite(y)
    if (km & fit).sum() < 1000: log(f"  {tname}: too few points ({(km & fit).sum()}), skipped"); continue
    yz = np.nan_to_num(y).astype(np.float32); results["targets"][tname] = {}
    # ---- pooled fits
    for ro in (readouts if a.do_global else []):
        if ro == "pairwise": continue
        t1 = time.time(); M = Xin if ro == "input" else X
        pred, lam = run_one(ro, M, yz, km & fit, km & sel)
        if pred is None: log(f"  {tname} {ro}: skipped"); continue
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
    # ---- class-restricted fits: fit AND score inside one class (optionally one origin)
    for spec in class_specs:
        cm = km & class_mask(spec, cls, origin, names)
        if (cm & fit).sum() < a.min_class_points or (cm & test).sum() < 500: continue
        results["class_fit"].setdefault(spec, {})[tname] = {}
        for ro in cf_readouts:
            t1 = time.time(); M = Xin if ro == "input" else X
            pred, lam = run_one(ro, M, yz, cm & fit, cm & sel)
            if pred is None: continue
            r = {"lambda": lam}
            for sname, sm in (("test", cm & test), ("fit", cm & fit)):
                e = evaluate(pred[sm], y[sm], pid[sm], cls[sm], ev[sm], [], min_range); blk = e.get("all", {})
                if sname == "test" and "_rhos" in blk: rho_store[f"{tname}/{ro}@{spec}/pid"] = blk["_pids"]; rho_store[f"{tname}/{ro}@{spec}/rho"] = blk["_rhos"]
                r[sname] = {k: v for k, v in blk.items() if not k.startswith("_")}
            results["class_fit"][spec][tname][ro] = r; top = r["test"]
            log(f"  {tname:18s} {ro:6s}@{spec:12s} rho_med={top.get('rho_median', float('nan')):+.3f} frac+={top.get('frac_pos', float('nan')):.2f} n={top.get('n_particles', 0)} fit_pts={(cm & fit).sum()} ({time.time()-t1:.0f}s)")
if "pairwise" in readouts and P is not None:
    porg = P.get("origin")
    ML = a.pairwise_min_length; results["pairwise_min_length"] = ML
    pw = pairwise_endpoint(P, names, dev, min_length=ML); results["pairwise_endpoint"] = pw
    log(f"  pairwise which-end pooled fit (features): " + ", ".join(f"{c} {v['accuracy']:.3f} (n={v['n_particles']})" for c, v in pw.items() if isinstance(v, dict)))
    pc = pairwise_endpoint(P, names, dev, mode="coords", min_length=ML); results["pairwise_endpoint_control"] = pc
    if pc: log(f"  pairwise which-end pooled fit (coordinates): " + ", ".join(f"{c} {v['accuracy']:.3f}" for c, v in pc.items() if isinstance(v, dict)))
    ps = pairwise_endpoint(P, names, dev, mode="strength", min_length=ML); results["pairwise_endpoint_strength"] = ps
    if ps: log(f"  pairwise which-end pooled fit (strength): " + ", ".join(f"{c} {v['accuracy']:.3f}" for c, v in ps.items() if isinstance(v, dict)))
    results["pairwise_class_fit"] = {}
    for spec in [s for s in a.pairwise_classes.split(",") if s]:
        rm = class_mask(spec, P["cls"].astype(np.int64), porg, names); blk = {}
        for mode in ("features", "coords", "strength"):
            o = pairwise_endpoint(P, names, dev, mode=mode, restrict=rm, min_length=ML)
            if o.get("all"): blk[mode] = dict(o["all"], lambda_=o["lambda"], fit_accuracy=o["_fit_accuracy"])
        if blk:
            results["pairwise_class_fit"][spec] = blk
            log(f"  pairwise which-end fit on {spec:12s}: " + ", ".join(f"{m} {v['accuracy']:.3f}" for m, v in blk.items()) + f" (n={blk['features']['n_particles'] if 'features' in blk else '?'})")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
if a.update and os.path.exists(a.out):
    old = json.load(open(a.out))
    for k, v in results.items():
        if k in ("targets", "class_fit") and isinstance(v, dict) and not v: continue  # nothing new -> keep the old block
        old[k] = v
    results = old
    npz = a.out.replace(".json", "_rhos.npz")
    if os.path.exists(npz): rho_store = {**dict(np.load(npz)), **rho_store}
json.dump(results, open(a.out, "w"), indent=1); np.savez_compressed(a.out.replace(".json", "_rhos.npz"), **rho_store)
log(f"wrote {a.out} ({time.time()-t0:.0f}s)")
