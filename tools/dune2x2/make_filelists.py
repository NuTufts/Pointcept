#!/usr/bin/env python3
"""
Write the file-index splits for a 2x2 production (plan §1.1).

The split is defined on the FILE INDEX (the 7-digit number in the file name),
because index N is the same edep-sim events in every production (CV, detsys,
BadThresholds, MiniRun6). Default: train 0-799, val 800-899, test 900-999.
Indices passed with --paired-test are removed from train/val and written to a
separate 'pairedtest' list (for the detector-systematics study).
A 'diag' list holds a fixed subset of val files (first --n-diag val indices).

Usage:
  python tools/dune2x2/make_filelists.py --dir <dir with files> --pattern '*.points.h5' \
      --tag MiniRun6.5_1E19_RHC.final --outdir data/2x2/filelists [--paired-test 0-94]
"""
import argparse, glob, hashlib, os, re


def parse_ranges(s):
    out = set()
    for part in (s or "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", default="*.points.h5")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--train", default="0-799")
    ap.add_argument("--val", default="800-899")
    ap.add_argument("--test", default="900-999")
    ap.add_argument("--paired-test", default="")
    ap.add_argument("--n-diag", type=int, default=10)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "**", a.pattern), recursive=True))
    idx = {}
    for f in files:
        m = re.search(r"\.(\d{7})\.", os.path.basename(f))
        if m:
            idx[int(m.group(1))] = os.path.abspath(f)
    paired = parse_ranges(a.paired_test)
    splits = {k: sorted(i for i in parse_ranges(getattr(a, k)) if i in idx and i not in paired)
              for k in ("train", "val", "test")}
    if paired:
        splits["pairedtest"] = sorted(i for i in paired if i in idx)
    splits["diag"] = splits["val"][:a.n_diag]
    os.makedirs(a.outdir, exist_ok=True)
    for k, ids in splits.items():
        p = os.path.join(a.outdir, f"{a.tag}.{k}.txt")
        txt = "".join(idx[i] + "\n" for i in ids)
        with open(p, "w") as fo:
            fo.write(txt)
        print(f"{k:10s} {len(ids):5d} files  md5 {hashlib.md5(txt.encode()).hexdigest()}  {p}")
    missing = sorted(set(range(1000)) - set(idx))
    if missing:
        print(f"note: {len(missing)} indices in 0-999 have no file (first: {missing[:10]})")


if __name__ == "__main__":
    main()
