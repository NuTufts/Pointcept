#!/usr/bin/env python3
"""Tabulate arrow_of_time_probe.py JSONs: per checkpoint and target, within-particle Spearman (median), fraction of
particles ordered the right way, global Spearman and R^2 for the frozen features vs the input-only quadratic baseline.
    summarize_aot_results.py results/*.json [--split test_train|test_val] [--classes]"""
import argparse, glob, json, os
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--split", default="test_train"); ap.add_argument("--classes", action="store_true")
a = ap.parse_args()
rows = []
for f in sorted(sum([glob.glob(x) for x in a.files], [])):
    r = json.load(open(f)); tag = f"{r['run'].split('-')[0]}@{int(r['img'][3:])/1e6:.2f}M"
    for tname, by in r["targets"].items():
        for feat in ("features", "input_quadratic"):
            d = by.get(feat, {}).get(a.split, {})
            if not d: continue
            if tname == "end_half_track":
                rows.append((tag, tname, feat, "all", f"acc={d['accuracy']:.3f}", d["n_points"])); continue
            for cls, m in d.items():
                if cls != "all" and not a.classes: continue
                if "rho_median" not in m: continue
                rows.append((tag, tname, feat, cls, f"rho_med={m['rho_median']:+.3f} frac+={m['frac_pos']:.2f} glob={m['global_spearman']:+.3f}" + (f" R2={m['r2']:.3f}" if "r2" in m else ""), m["n_particles"]))
w = max(len(r[0]) for r in rows) if rows else 10
print(f"{'checkpoint':{w}s}  {'target':18s} {'readout':16s} {'class':9s} {'metrics ('+a.split+')':52s} n")
for r in rows: print(f"{r[0]:{w}s}  {r[1]:18s} {r[2]:16s} {r[3]:9s} {r[4]:52s} {r[5]}")
