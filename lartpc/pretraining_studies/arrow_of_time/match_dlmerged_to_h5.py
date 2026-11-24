#!/usr/bin/env python3
"""Pair every event in the surviving dlmerged ROOT files with its training/val HDF5 file by (run, subrun, event).
Writes <out>: TSV  sample  root_path  entry  run  subrun  event  split  h5_path   (one line per matched event)."""
import argparse, glob, os, re, sys, uproot, h5py
ap = argparse.ArgumentParser()
ap.add_argument("--root-dir", default="/cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts/dlmerged_scratch")
ap.add_argument("--h5-lists", nargs="+", required=True, help="split=path pairs, e.g. val=lartpc/filelists/....txt")
ap.add_argument("--out", required=True)
ap.add_argument("--max-root", type=int, default=0)
a = ap.parse_args()
# h5 index: sample -> fileno -> list of (split, path); sample name normalised (prod2 / set2_prod2 both -> bnb_nu_corsika)
def norm(s): return re.sub(r"(_set2)?_prod2$", "", s)
h5idx = {}
for spec in a.h5_lists:
    split, lst = spec.split("=", 1)
    for line in open(lst):
        p = line.strip()
        if not p: continue
        m = re.search(r"/v3_larmatch/([^/]+)/.*fileno0*(\d+)_entry\d+\.h5$", p)
        if not m: continue
        h5idx.setdefault(norm(m.group(1)), {}).setdefault(int(m.group(2)), []).append((split, p))
roots = sorted(glob.glob(os.path.join(a.root_dir, "*", "*", "*", "*.root")))
if a.max_root: roots = roots[: a.max_root]
n_ev = n_match = 0; attr_cache = {}
def rse_of_h5(p):
    if p not in attr_cache:
        try:
            with h5py.File(p, "r") as f:
                at = f["entry_0"].attrs; attr_cache[p] = (int(at["run"]), int(at["subrun"]), int(at["event"]))
        except Exception as e:
            attr_cache[p] = None
    return attr_cache[p]
with open(a.out, "w") as out:
    for i, rp in enumerate(roots):
        sample = norm(rp.split("/dlmerged_scratch/")[1].split("/")[0])
        fileno = int(re.search(r"fileno0*(\d+)\.root$", rp).group(1))
        cands = h5idx.get(sample, {}).get(fileno, [])
        try:
            t = uproot.open(rp)["larlite_id_tree"]
            run, sub, ev = (t[k].array(library="np") for k in ("_run_id", "_subrun_id", "_event_id"))
        except Exception as e:
            print(f"SKIP {rp}: {e}", file=sys.stderr); continue
        byrse = {}
        for split, p in cands:
            r = rse_of_h5(p)
            if r: byrse[r] = (split, p)
        for k in range(len(run)):
            n_ev += 1
            hit = byrse.get((int(run[k]), int(sub[k]), int(ev[k])))
            if hit:
                n_match += 1
                out.write(f"{sample}\t{rp}\t{k}\t{run[k]}\t{sub[k]}\t{ev[k]}\t{hit[0]}\t{hit[1]}\n")
        if i % 50 == 0: print(f"[{i}/{len(roots)}] events {n_ev} matched {n_match}", flush=True)
print(f"done: root files {len(roots)}, events {n_ev}, matched {n_match} -> {a.out}")
