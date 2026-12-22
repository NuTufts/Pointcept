#!/usr/bin/env python3
"""2x2 nu-interaction reco driver (CPU).

  # upper limit: true slices, masks, vertices and end points
  python -m lartpc.larformer_reco.ndlar.run_reco --truth-list <points filelist> --out <reco.h5>
  # chain output (slicer -> Stage 3 -> Stage 4)
  python -m lartpc.larformer_reco.ndlar.run_reco --chain <chain.npz> --out <reco.h5>

Writes flat tables (README.md): slices, interactions, vertices, particles, track polylines and particle hits. With MC
it also prints the truth comparison and saves it to <out>.eval.npz.
"""
import argparse
import time
from dataclasses import fields
from multiprocessing import Pool

import h5py
import numpy as np

from .evaluate import end_to_end, interaction_efficiency, match, report, table, true_interactions
from .inputs import truth_slices
from .reco import Reco, RecoParams

V3 = ("<f4", (3,))
DT = dict(
    slices=[("file", "<i4"), ("spill", "<i4"), ("slice_id", "<i4"), ("p_nu", "<f4"), ("n_hits", "<i4"),
            ("n_interactions", "<i4"), ("n_particles", "<i4"), ("true_inter", "<i4")],
    interactions=[("slice", "<i4"), ("interaction", "<i4"), ("vertex", *V3), ("score", "<f4"), ("n_tracks", "<i4"),
                  ("n_showers", "<i4"), ("n_primary", "<i4"), ("e_vis", "<f4"), ("any_exit", "?")],
    vertices=[("slice", "<i4"), ("interaction", "<i4"), ("pos", *V3), ("depth", "<i4"), ("parent_inst", "<i4")],
    particles=[("slice", "<i4"), ("interaction", "<i4"), ("inst_idx", "<i4"), ("kind", "i1"), ("cls", "i1"),
               ("vertex", "<i4"), ("depth", "<i4"), ("gap", "<f4"), ("start", *V3), ("end", *V3), ("direction", *V3),
               ("length", "<f4"), ("n_hits", "<i4"), ("sumQ", "<f4"), ("ke", "<f4"), ("ke_range", "<f4"),
               ("ke_calo", "<f4"), ("method", "i1"), ("exits", "?"), ("p4", "<f4", (4,)), ("kp_start", *V3),
               ("flipped", "?"), ("poly_start", "<i8"), ("poly_count", "<i4"), ("hit_start", "<i8"),
               ("hit_count", "<i4")])

_R = None


def _init(params):
    global _R
    _R = Reco(params)


def _one(S):
    out = _R(S)
    recs, s = match(S, out)
    return dict(file=S.file, spill=S.spill, slice_id=S.slice_id, p_nu=S.p_nu, n_hits=len(S.pos),
                true_inter=S.truth.get("inter", -1)), out, recs, s


def _truth_file(path):
    return [_one(S) for S in truth_slices(path)]


def _row(dt, d):
    return tuple(d[f[0]] for f in dt)


def write(path, results, params, source):
    files = sorted({r[0]["file"] for r in results})
    fi = {f: i for i, f in enumerate(files)}
    T = {k: [] for k in DT}
    poly, hits, npoly, nhit = [], [], 0, 0
    for si, (m, out, _, _) in enumerate(results):
        v0 = len(T["vertices"])
        T["slices"].append(_row(DT["slices"], dict(m, file=fi[m["file"]], n_interactions=len(out["interactions"]),
                                                   n_particles=len(out["particles"]))))
        for ii, I in enumerate(out["interactions"]):
            T["interactions"].append(_row(DT["interactions"], dict(I, slice=si, interaction=ii)))
        for v in out["vertices"]:
            T["vertices"].append(_row(DT["vertices"], dict(v, slice=si)))
        for p in out["particles"]:
            T["particles"].append(_row(DT["particles"], dict(
                p, slice=si, vertex=p["vertex"] + v0 if p["vertex"] >= 0 else -1, poly_start=npoly,
                poly_count=len(p["poly"]), hit_start=nhit, hit_count=len(p["hits"]))))
            poly.append(p["poly"]); hits.append(p["hits"])
            npoly += len(p["poly"]); nhit += len(p["hits"])
    with h5py.File(path, "w") as g:
        for k, dt in DT.items():
            g.create_dataset(k, data=np.array(T[k], dtype=dt), compression="gzip")
        g.create_dataset("poly_cm", data=np.concatenate(poly + [np.zeros((0, 3))]).astype("<f4"), compression="gzip")
        g.create_dataset("particle_hits", data=np.concatenate(hits + [np.zeros(0)]).astype("<i4"), compression="gzip")
        g.create_dataset("files", data=np.array(files, dtype=h5py.string_dtype()))
        g.attrs["source"] = source
        for f in fields(params):
            g.attrs["param_" + f.name] = getattr(params, f.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--truth-list")
    src.add_argument("--chain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--file-range", default="", help="a:b, use only these files of the input list")
    ap.add_argument("--truth-eval", default="", help=".eval.npz of a --truth-list run on the same files: adds "
                                                     "efficiencies per true particle")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", nargs="*", default=[], help="reco parameters, e.g. d_vertex=8 snap=0")
    a = ap.parse_args()
    typ = {f.name: type(f.default) for f in fields(RecoParams)}
    kv = dict(x.split("=", 1) for x in a.set)
    params = RecoParams(**{k: (bool(int(v)) if typ[k] is bool else typ[k](v)) for k, v in kv.items()})
    fr = [int(x) for x in a.file_range.split(":")] if a.file_range else None
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(params,)) as pool:
        if a.truth_list:
            files = [x.strip() for x in open(a.truth_list) if x.strip()]
            files = files[fr[0]:fr[1]] if fr else files
            files = files[:a.max_files] if a.max_files else files
            results = sum(pool.map(_truth_file, files, chunksize=1), [])
        else:
            from .chain_io import chain_slices
            files = [str(x) for x in np.load(a.chain, allow_pickle=True)["files"]]
            files = files[fr[0]:fr[1]] if fr else files
            results = list(pool.imap(_one, chain_slices(a.chain, fr), chunksize=8))
    write(a.out, results, params, a.truth_list or a.chain)
    print(f"{len(results)} slices in {time.time() - t0:.0f} s -> {a.out}")
    P = table(sum((r[2] for r in results), []))
    S = table([r[3] for r in results if r[3] is not None])
    if P and S:
        np.savez_compressed(a.out + ".eval.npz", **{"p_" + k: v for k, v in P.items()},
                            **{"s_" + k: v for k, v in S.items()})
        print(interaction_efficiency(S, true_interactions(files)))
        print(report(P, S))
        if a.truth_eval:
            z = np.load(a.truth_eval, allow_pickle=True)
            print(end_to_end(P, {k[2:]: z[k] for k in z.files if k.startswith("p_")}))


if __name__ == "__main__":
    main()
