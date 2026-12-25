#!/usr/bin/env python3
"""CPU stage of the physics-probes benchmark: per-event target cache (checkpoint-independent).
    build_target_cache.py --probe-config <any probe config.py> --event-list <h5 list> --cache-root <dir>
                          [--aux-root <sidecar dir>] [--shard i --nshards n]
Writes <cache-root>/targets/<h5 basename>.npz with the TARGET_KEYS arrays + _n/_checksum for alignment checks."""
import argparse, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--probe-config", required=True); ap.add_argument("--event-list", required=True); ap.add_argument("--cache-root", required=True)
ap.add_argument("--aux-root", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--min-points", type=int, default=20); ap.add_argument("--knn", type=int, default=10); ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pointcept.utils.config import Config
from pointcept.datasets import build_dataset
from targets import canonical_data_cfg, compute_event_targets, cache_path, TARGET_KEYS
cfg = Config.fromfile(a.probe_config); d = canonical_data_cfg(cfg.data.val, a.event_list)
ds = build_dataset(d); os.makedirs(os.path.join(a.cache_root, "targets"), exist_ok=True)
idxs = list(range(a.shard, len(ds.data_list), a.nshards)); t0 = time.time(); done = skipped = 0
for i in idxs:
    path = ds.data_list[i]; cp = cache_path(a.cache_root, path)
    if os.path.exists(cp) and not a.overwrite: continue
    dd = ds.get_data(i)
    if dd.get("name") and os.path.basename(path).replace(".h5", "") != str(dd["name"]).replace(".h5", ""):
        skipped += 1; continue  # the loader substituted another event (too few true points): leave no cache
    tg = compute_event_targets(dd, path, i, a.aux_root or None, a.min_points, a.knn)
    np.savez(cp, **tg); done += 1
    if done % 20 == 0: print(f"[shard {a.shard}] {done}/{len(idxs)} {time.time()-t0:.0f}s", flush=True)
print(f"[shard {a.shard}] wrote {done}, skipped {skipped}, {time.time()-t0:.0f}s")
