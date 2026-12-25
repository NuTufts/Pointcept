#!/usr/bin/env python3
"""
Clean up the Stage 3 instances of a chain file (tools/dune2x2/larformer_chain.py) before the CC selection.

  python tools/dune2x2/fix_instances.py <chain.npz> <out.npz> [--dedup 0.5] [--rescue 0.1] [--rescue-min-len 0]

--dedup F   per slice, keep instances in order of their class probability and drop one if more than F of the smaller
            mask is in an instance already kept (0: off)
--rescue P  in a slice without an attached muon (muon instance that starts < 20 cm from the vertex, starts nearer to it
            than it ends, starts > 5 cm from a module face), relabel the best candidate as the muon: attached in the
            same way, called pi, p or other, reaches within 5 cm of an outer face, p(mu) >= P, longest first
            (negative: off). The relabelled instance has its muon and top probabilities swapped.
"""
import argparse

import numpy as np

from ana_cc_cutflow import MU, M, wmod, wout


def drop_instances(C, keep):
    n = np.diff(C["in_mask_off"])
    ni = len(keep)
    C["in_mask"] = C["in_mask"][np.repeat(keep, n)]
    for k in list(C):
        if k.startswith("in_") and k not in ("in_mask", "in_mask_off"):
            assert len(C[k]) == ni, k
            C[k] = C[k][keep]
    C["in_mask_off"] = np.concatenate([[0], np.cumsum(n[keep])])


def dedup(C, frac):
    mo, first = C["in_mask_off"], np.searchsorted(C["in_slice"], np.arange(len(C["sl_file"]) + 1))
    keep = np.ones(len(C["in_slice"]), bool)
    score = C["in_prob"][:, :-1].max(1)
    for s in range(len(first) - 1):
        ii = np.arange(first[s], first[s + 1])
        kept = []
        for i in ii[np.argsort(-score[ii], kind="stable")]:
            m = C["in_mask"][mo[i]:mo[i + 1]]
            if any(len(np.intersect1d(m, q)) > frac * min(len(m), len(q)) for q in kept):
                keep[i] = False
            else:
                kept.append(m)
    drop_instances(C, keep)
    return int((~keep).sum())


def rescue(C, pmin, min_len, dv=20.0):
    mo, ho = C["in_mask_off"], C["sl_hit_off"]
    first = np.searchsorted(C["in_slice"], np.arange(len(C["sl_file"]) + 1))
    cls = C["in_prob"].argmax(1)
    vtx = C["sl_vtx"][C["in_slice"]]
    ds, de = np.linalg.norm(C["in_start"] - vtx, axis=1), np.linalg.norm(C["in_end"] - vtx, axis=1)
    att = (ds < dv) & (ds < de) & (wmod(C["in_start"]) > M)
    length = np.linalg.norm(C["in_end"] - C["in_start"], axis=1)
    cand = att & (cls > MU) & (C["in_prob"][:, MU] >= pmin) & (length >= min_len)
    done = []
    for s in np.unique(C["in_slice"][cand]):
        ii = np.arange(first[s], first[s + 1])
        if (att[ii] & (cls[ii] == MU)).any():
            continue
        pos = C["sl_pos"][ho[s]:ho[s + 1]]
        ii = [i for i in ii[cand[ii]] if wout(pos[C["in_mask"][mo[i]:mo[i + 1]]]).min() <= M]
        if ii:
            i = max(ii, key=lambda i: length[i])
            C["in_prob"][i, [MU, cls[i]]] = C["in_prob"][i, [cls[i], MU]]
            done.append(i)
    return len(done)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chain"); ap.add_argument("out")
    ap.add_argument("--dedup", type=float, default=0.5)
    ap.add_argument("--rescue", type=float, default=-1.0)
    ap.add_argument("--rescue-min-len", type=float, default=0.0)
    a = ap.parse_args()
    C = dict(np.load(a.chain))
    n = len(C["in_slice"])
    nd = dedup(C, a.dedup) if a.dedup > 0 else 0
    nr = rescue(C, a.rescue, a.rescue_min_len) if a.rescue >= 0 else 0
    np.savez(a.out, **C)
    print(f"{a.chain}: {n} instances, {nd} duplicates dropped, {nr} relabelled as muon")


if __name__ == "__main__":
    main()
