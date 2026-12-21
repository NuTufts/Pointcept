#!/usr/bin/env python3
"""
Convert DUNE 2x2 ndlar_flow FLOW.hdf5 files into compact per-spill point files.

One output .h5 per input file. Every spill (charge/events row) is kept, including
empty ones; filtering (min hits) is the dataset's job. Truth tables and labels
come from pointcept/datasets/ndlar_truth.py. Format:
docs/reference/DUNE2x2_Points_Format.md.

Usage (inside the cu124 container, CPU only):
  PYTHONPATH=$PWD python tools/dune2x2/convert_flow_to_points.py \
      --input <FLOW.hdf5> [<FLOW.hdf5> ...] --outdir <dir> \
      [--hit-dset charge/calib_final_hits] [--overwrite]
  or --filelist <txt> --task-id N --files-per-task K   (Slurm arrays)
"""

import argparse
import json
import os
import subprocess
import sys
import time

import h5py
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from pointcept.datasets.ndlar_flow_reader import NDLArFlowReader  # noqa: E402
from pointcept.datasets import ndlar_truth as nt  # noqa: E402

CONVERTER_VERSION = "1.1"  # 1.1: visible start/end and keypoints ordered by true time (t0), not drift time

HIT_DTYPE = np.dtype([
    ("x", "f4"), ("y", "f4"), ("z", "f4"), ("Q", "f4"), ("E", "f4"), ("t_drift", "f4"),
    ("io_group", "u1"), ("is_disabled", "?"), ("hit_row", "u4"),
    ("traj", "i4"), ("frac", "f4"), ("n_contrib", "u1"), ("sem8", "i1"),
    ("particle", "i4"), ("interaction", "i4"), ("origin", "i1"),
])
SPILL_DTYPE = np.dtype([
    ("event_row", "i4"), ("mc_event_id", "i8"), ("unix_ts", "i8"),
    ("hit_start", "i8"), ("hit_count", "i4"), ("traj_start", "i8"), ("traj_count", "i4"),
    ("inter_start", "i8"), ("inter_count", "i4"), ("part_start", "i8"), ("part_count", "i4"),
    ("kp_start", "i8"), ("kp_count", "i4"), ("n_in_lar_nu", "i4"), ("n_truth_hits", "i4"),
])


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def group_rows(values):
    """dict value -> sorted array of rows with that value."""
    order = np.argsort(values, kind="stable")
    v = values[order]
    cuts = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
    return {int(v[cuts[i]]): order[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)}


def convert(path, out_path, hit_dset, params=None):
    t0 = time.time()
    r = NDLArFlowReader(path, hit_dset=hit_dset)
    f = r.f
    hits_all = f[hit_dset + "/data"][:]
    n_all = len(hits_all)
    is_mc = r.is_mc and (r.backtrack_dset in f)
    geom = r.geometry()
    n_ev = len(r)
    ev_data = f["charge/events/data"][:]

    if is_mc:
        truth = r.hit_truth(np.arange(n_all))
        traj_all = f["mc_truth/trajectories/data"][:]
        segs_all = f["mc_truth/segments/data"][:]
        inter_all = f["mc_truth/interactions/data"][:]
        seg_traj_row = r.traj_rows_from_file_traj_ids(segs_all["file_traj_id"])
        traj_by_ev = group_rows(traj_all["event_id"].astype(np.int64))
        seg_by_ev = group_rows(segs_all["event_id"].astype(np.int64))
        inter_by_ev = group_rows(inter_all["event_id"].astype(np.int64))

    out = dict(hits=[], spill=np.zeros(n_ev, SPILL_DTYPE), traj=[], inter=[], part=[], kp=[])
    cnt = dict(hits=0, traj=0, inter=0, part=0, kp=0)
    empty = np.zeros(0, np.int64)
    for ev in range(n_ev):
        rows = r.event_hit_rows(ev)
        h = hits_all[rows] if len(rows) else hits_all[0:0]
        H = np.zeros(len(rows), HIT_DTYPE)
        for k in ("x", "y", "z", "Q", "E", "t_drift", "io_group", "is_disabled"):
            if k in h.dtype.names:  # MiniRun6-era files have no is_disabled
                H[k] = h[k]
        H["hit_row"] = rows
        H["traj"] = -1; H["particle"] = -1; H["interaction"] = -1; H["sem8"] = -1
        S = out["spill"][ev]
        S["event_row"] = ev
        S["mc_event_id"] = -1
        if "unix_ts" in ev_data.dtype.names:
            S["unix_ts"] = ev_data["unix_ts"][ev]
        T = I = P = K = None
        if is_mc:
            sub = {k: v[rows] for k, v in truth.items()}
            mc_ev = r.event_mc_event_id(ev, sub)
            S["mc_event_id"] = mc_ev
            trows = traj_by_ev.get(mc_ev, empty)
            srows = seg_by_ev.get(mc_ev, empty)
            irows = inter_by_ev.get(mc_ev, empty)
            # global trajectory row -> spill-local index
            pos = np.searchsorted(trows, sub["traj_row"])
            pos_c = np.clip(pos, 0, max(len(trows) - 1, 0))
            hit_local = np.where((len(trows) > 0) & (sub["traj_row"] >= 0) &
                                 (trows[pos_c] == sub["traj_row"]) if len(trows) else False,
                                 pos_c, -1).astype(np.int32)
            spos = np.searchsorted(trows, seg_traj_row[srows])
            spos_c = np.clip(spos, 0, max(len(trows) - 1, 0))
            seg_local = np.where((seg_traj_row[srows] >= 0) & (trows[spos_c] == seg_traj_row[srows])
                                 if len(trows) else False, spos_c, -1).astype(np.int32)
            res = nt.build_spill_truth(traj_all[trows], segs_all[srows], seg_local,
                                       inter_all[irows], geom["lar_bounds"], hit_local,
                                       H["Q"], params)
            H["traj"] = hit_local
            H["frac"] = sub["seg_frac"]
            H["n_contrib"] = np.clip(sub["n_contrib"], 0, 255)
            for k in ("sem8", "particle", "interaction", "origin"):
                H[k] = res["hit"][k]
            T, I, P, K = res["traj"], res["inter"], res["part"], res["kp"]
            S["n_in_lar_nu"] = int((I["in_lar"] & (I["n_hits"] > 0)).sum())
            S["n_truth_hits"] = int((hit_local >= 0).sum())
        for name, arr in (("hits", H), ("traj", T), ("inter", I), ("part", P), ("kp", K)):
            n = 0 if arr is None else len(arr)
            key = "hit" if name == "hits" else name
            S[key + "_start"] = cnt[name]
            S[key + "_count"] = n
            if n:
                out[name].append(arr)
            cnt[name] += n

    dtypes = dict(hits=HIT_DTYPE, traj=nt.TRAJ_DTYPE, inter=nt.INTER_DTYPE,
                  part=nt.PART_DTYPE, kp=nt.KP_DTYPE)
    tmp = out_path + ".tmp"
    with h5py.File(tmp, "w") as g:
        g.create_dataset("spill", data=out["spill"])
        for name in ("hits", "traj", "inter", "part", "kp"):
            arr = np.concatenate(out[name]) if out[name] else np.zeros(0, dtypes[name])
            g.create_dataset(name, data=arr, compression="gzip", compression_opts=4,
                             shuffle=True, chunks=True if len(arr) else None)
        p = dict(nt.LABEL_DEFAULTS); p.update(params or {})
        a = g.attrs
        a["source"] = os.path.abspath(path)
        a["hit_dset"] = hit_dset
        a["is_mc"] = bool(is_mc)
        a["converter_version"] = CONVERTER_VERSION
        a["git_commit"] = git_commit()
        a["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        a["label_params"] = json.dumps({k: (v if not isinstance(v, (set, tuple)) else list(v))
                                        for k, v in p.items()})
        a["sem8_names"] = json.dumps(nt.SEM8_NAMES)
        a["part_class_names"] = json.dumps(nt.PART_CLASS_NAMES)
        a["kp_names"] = json.dumps(nt.KP_NAMES)
        a["lar_bounds"] = geom["lar_bounds"]
        a["n_spills"] = n_ev
        a["n_hits_source"] = n_all
    os.replace(tmp, out_path)
    r.close()
    return dict(file=os.path.basename(path), spills=n_ev, hits=cnt["hits"], hits_source=n_all,
                traj=cnt["traj"], part=cnt["part"], kp=cnt["kp"],
                in_lar_nu=int(out["spill"]["n_in_lar_nu"].sum()), sec=round(time.time() - t0, 1))


def out_name(path, outdir):
    return os.path.join(outdir, os.path.basename(path).replace(".FLOW.hdf5", ".points.h5"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="*", default=[])
    ap.add_argument("--filelist")
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--files-per-task", type=int, default=1)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--hit-dset", default="charge/calib_final_hits")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    files = list(args.input)
    if args.filelist:
        with open(args.filelist) as fl:
            files += [l.strip() for l in fl if l.strip() and not l.startswith("#")]
    if args.task_id is not None:
        files = files[args.task_id * args.files_per_task:(args.task_id + 1) * args.files_per_task]
    os.makedirs(args.outdir, exist_ok=True)
    for path in files:
        op = out_name(path, args.outdir)
        if os.path.exists(op) and not args.overwrite:
            print(json.dumps(dict(file=os.path.basename(path), skipped="exists")), flush=True)
            continue
        print(json.dumps(convert(path, op, args.hit_dset)), flush=True)


if __name__ == "__main__":
    main()
