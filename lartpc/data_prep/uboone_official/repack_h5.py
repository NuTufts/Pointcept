"""Repack per-event LArFormer HDF5 files (merged_sp / training h5) in place.

Two policies:

* default (label mode, 2026-08): reclaim dead HDF5 extents left by in-place
  label completion. LABEL datasets gzip-compressed, every other dataset
  keeps the production file's own filters (training read path untouched).

* ``--columnar`` (2026-10-26 disk study): rewrite EVERY non-empty dataset
  with gzip-4 and one chunk per column, i.e. chunks=(N, 1, ...). The
  production files store pos/pixval/triplet_imgpix_index as gzip'd
  (10000, 3) chunks, which interleaves x,y,z before the codec sees them,
  and the converter's Python fold-in leaves lm_score / pid / trackid
  (constant arrays) uncompressed. Column chunks compress 3-4x better on
  those arrays; measured file ratios 0.20 (EXT/data) to 0.45 (MC overlay)
  with no change in whole-array read time (every reader in the repo reads
  whole arrays). The shuffle filter makes it WORSE here, so it is off.
  The root attr ``repack_columnar`` is set and files carrying it are
  skipped (idempotent re-runs).

Mechanics (both policies): copy every group/dataset/attr to a temp file in
the same directory, verify (same tree, same shapes/dtypes, bitwise-equal
data and attrs), then atomically os.replace() over the original. The
original is never modified until the verified replace; failures leave it
intact and are reported per file.

    python3 repack_h5.py [--columnar] [--gzip-level 4] --h5 f1.h5 [f2.h5 ...]
"""
import argparse
import os

import h5py
import numpy as np

COMPRESS_SUFFIXES = ("trackid", "pid", "origin", "hasmatch",
                     "trackid_precomplete", "pid_precomplete",
                     "origin_precomplete", "hasmatch_precomplete",
                     "label_completed")

COLUMNAR_ATTR = "repack_columnar"


def _label_policy(name, obj, level):
    if name in COMPRESS_SUFFIXES and obj.ndim >= 1 and obj.shape[0] > 0:
        return dict(compression="gzip", compression_opts=level)
    if obj.compression is not None:
        # preserve the production file's own filters (everything is gzip'd
        # at source -- decompressing would GROW files)
        return dict(compression=obj.compression,
                    compression_opts=obj.compression_opts,
                    chunks=obj.chunks, shuffle=obj.shuffle)
    return {}


def _columnar_policy(name, obj, level):
    if obj.ndim >= 1 and obj.shape[0] > 0 and obj.dtype.kind in "iufb":
        return dict(compression="gzip", compression_opts=level,
                    shuffle=False,
                    chunks=(obj.shape[0],) + (1,) * (obj.ndim - 1))
    return {}


def _copy(src_grp, dst_grp, policy, level):
    for k, v in src_grp.attrs.items():
        dst_grp.attrs[k] = v
    for name, obj in src_grp.items():
        if isinstance(obj, h5py.Group):
            _copy(obj, dst_grp.create_group(name), policy, level)
        else:
            kw = policy(name, obj, level)
            d = dst_grp.create_dataset(name, data=obj[()], **kw)
            for k, v in obj.attrs.items():
                d.attrs[k] = v


def _cmp(gi, go, pre=""):
    ai, ao = dict(gi.attrs), dict(go.attrs)
    assert set(ai) == set(ao), f"attr keys {pre}"
    for k in ai:
        assert np.array_equal(np.asarray(ai[k]), np.asarray(ao[k])), \
            f"attr {pre}{k}"
    for k, oi in gi.items():
        oo = go[k]
        if isinstance(oi, h5py.Group):
            _cmp(oi, oo, pre + k + "/")
        else:
            assert oi.shape == oo.shape and oi.dtype == oo.dtype, \
                f"ds meta {pre}{k}"
            if oi.dtype.kind == "f":
                assert np.array_equal(oi[()], oo[()], equal_nan=True), \
                    f"ds data {pre}{k}"
            else:
                assert np.array_equal(oi[()], oo[()]), f"ds data {pre}{k}"


def repack(path, columnar=False, level=4):
    """Returns (old_bytes, new_bytes); (old, old) if skipped as already done."""
    policy = _columnar_policy if columnar else _label_policy
    tmp = path + ".repack_tmp"
    try:
        with h5py.File(path, "r") as fin:
            if columnar and fin.attrs.get(COLUMNAR_ATTR, 0):
                old = os.path.getsize(path)
                return old, old
            with h5py.File(tmp, "w") as fout:
                _copy(fin, fout, policy, level)
                if columnar:
                    fout.attrs[COLUMNAR_ATTR] = np.int32(1)
        # verify: same dataset tree, same shapes/dtypes, bitwise-equal data
        # and attrs (2026-09-05 campaign hardening: EVERY dataset)
        with h5py.File(path, "r") as fin, h5py.File(tmp, "r") as fout:
            names_in, names_out = [], []
            fin.visit(names_in.append)
            fout.visit(names_out.append)
            assert names_in == names_out, "tree mismatch"
            if columnar:
                # root attrs differ only by the marker we just added
                assert set(fout.attrs) == set(fin.attrs) | {COLUMNAR_ATTR}, \
                    "root attr keys"
                for k in fin.attrs:
                    assert np.array_equal(np.asarray(fin.attrs[k]),
                                          np.asarray(fout.attrs[k])), \
                        f"root attr {k}"
                for k, oi in fin.items():
                    oo = fout[k]
                    if isinstance(oi, h5py.Group):
                        _cmp(oi, oo, k + "/")
                    else:
                        assert oi.shape == oo.shape and oi.dtype == oo.dtype
                        assert np.array_equal(oi[()], oo[()], equal_nan=True)
            else:
                _cmp(fin, fout)
        old = os.path.getsize(path)
        new = os.path.getsize(tmp)
        os.replace(tmp, path)
        return old, new
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5", nargs="+", required=True)
    ap.add_argument("--columnar", action="store_true",
                    help="gzip every dataset with one chunk per column "
                         "(see module doc); idempotent via root attr")
    ap.add_argument("--gzip-level", type=int, default=4)
    args = ap.parse_args()
    saved = 0
    n_err = 0
    n_skip = 0
    for p in args.h5:
        try:
            old, new = repack(p, columnar=args.columnar,
                              level=args.gzip_level)
            if old == new and args.columnar:
                n_skip += 1
            saved += old - new
        except Exception as e:
            n_err += 1
            print(f"ERROR {os.path.basename(p)}: {e!r}")
    mode = "columnar" if args.columnar else "label"
    print(f"[repack:{mode}] {len(args.h5) - n_err}/{len(args.h5)} ok "
          f"({n_skip} already done), reclaimed {saved / 1e9:.2f} GB")
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
