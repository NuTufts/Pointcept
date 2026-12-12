#!/usr/bin/env python3
"""
Post-reprocessing integrity check of the MC h5 files (2026-08-19 label
completion rewrote the v3_larmatch tree in place; see
STATUS_AND_HANDOFF.md section 3c).

For every file in the input list, performs what the trainer's dataloader
needs to succeed, plus a truncation probe:
  1. h5py.File(path, 'r') opens (catches superblock/eof truncation);
  2. required /entry_0/triplet_data keys exist;
  3. reads the FIRST and LAST element of pos and pixval -- a file
     truncated mid-dataset can open fine but fails only when trailing
     chunks are read;
  4. (recorded, not a failure) whether the new `label_completed` key is
     present -- a completeness cross-check of the reprocessing itself.

Outputs:
  <out-prefix>_broken.txt    one path per line (feed to Isambard retrieval)
  <out-prefix>_report.txt    summary + per-file error detail + counts

Run via check_h5_integrity.sbatch (16-way multiprocessing, ~1 h for the
421,680-file MC list).
"""
import argparse
import multiprocessing as mp
import os
import time

REQUIRED = ("pos", "pixval", "edep", "tick", "hasmatch", "origin",
            "ssnet_label", "uwire", "vwire", "ywire")
TD = "/entry_0/triplet_data"


def check_one(path):
    """Return (path, error_or_None, has_label_completed)."""
    import h5py
    try:
        with h5py.File(path, "r") as f:
            if TD not in f:
                return path, f"missing group {TD}", False
            td = f[TD]
            missing = [k for k in REQUIRED if k not in td]
            if missing:
                return path, f"missing keys {missing}", "label_completed" in td
            for k in ("pos", "pixval"):
                d = td[k]
                if d.shape[0] == 0:
                    return path, f"empty dataset {k}", "label_completed" in td
                _ = d[0]
                _ = d[-1]  # forces a read of the trailing chunk
            return path, None, "label_completed" in td
    except Exception as e:  # noqa: BLE001
        return path, repr(e)[:200], False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", required=True, help="filelist to check")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    with open(args.list) as f:
        paths = [ln.strip() for ln in f if ln.strip()]
    print(f"[check] {len(paths)} files, {args.workers} workers", flush=True)

    t0 = time.time()
    broken, n_completed_key = [], 0
    with mp.Pool(args.workers) as pool:
        for i, (path, err, has_lc) in enumerate(
                pool.imap_unordered(check_one, paths, chunksize=64)):
            if err is not None:
                broken.append((path, err))
                print(f"  BROKEN: {path}\n    {err}", flush=True)
            if has_lc:
                n_completed_key += 1
            if (i + 1) % 20000 == 0:
                dt = time.time() - t0
                print(f"  [{i + 1}/{len(paths)}] {dt:.0f}s "
                      f"({(i + 1) / dt:.0f} files/s) "
                      f"broken so far: {len(broken)}", flush=True)

    broken.sort()
    with open(f"{args.out_prefix}_broken.txt", "w") as f:
        f.write("\n".join(p for p, _ in broken) + ("\n" if broken else ""))
    with open(f"{args.out_prefix}_report.txt", "w") as f:
        f.write(f"list: {args.list}\n"
                f"checked: {len(paths)}\n"
                f"broken: {len(broken)}\n"
                f"with label_completed key: {n_completed_key} "
                f"({100.0 * n_completed_key / max(len(paths), 1):.2f}%)\n"
                f"elapsed_s: {time.time() - t0:.0f}\n\n")
        for p, e in broken:
            f.write(f"{p}\n    {e}\n")
    print(f"[done] broken={len(broken)} "
          f"label_completed={n_completed_key}/{len(paths)} -> "
          f"{args.out_prefix}_broken.txt / _report.txt "
          f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
