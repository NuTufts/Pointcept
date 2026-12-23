#!/usr/bin/env python3
"""
Which cuts of the CC contained-hadron selection remove true signal, and why (outer faces, 5 cm margin).

  python tools/dune2x2/ana_cc_stage4_selection.py <chain.npz> <truth.npz> --save <sel.npz>
  python tools/dune2x2/ana_cc_cutflow.py <chain.npz> <truth.npz> <sel.npz>

Per true signal event the slice that passes, else the matched slice with the most of its points, is followed through
the cuts. "first" = the event is lost at this cut in order, "only" = this is the only cut it fails (what removing the
cut alone would recover), "fails" = it fails this cut at all.
"""
import argparse
from collections import Counter

import h5py
import numpy as np
from scipy.spatial import cKDTree

MU, M = 2, 5.0
CLS = ["e", "gamma", "mu", "pi", "p", "other"]
HI = np.array([64.0897522, 62.07600021, 64.53800201])
CUTS = ("matched slice", "p(nu) >= 0.5", ">= 30 points", "vertex score >= 0.3", "vertex > 5 cm outer",
        "vertex > 5 cm inner", "muon found", "muon starts at vertex", "muon direction", "muon start > 5 cm mod",
        "other tracks contained", "EM near face <= 10 MeV", "isolation")


def wout(x):
    return (HI - np.abs(x)).min(-1)


def wmod(x):
    return np.minimum(wout(x), np.minimum(np.abs(x[..., 0]), np.abs(x[..., 2])))


class Data:
    def __init__(self, chain, truth, sel):
        self.C, self.T, self.Z = dict(np.load(chain)), dict(np.load(truth)), dict(np.load(sel))
        C = self.C
        self.ho, self.mo = C["sl_hit_off"], C["in_mask_off"]
        self.first = np.searchsorted(C["in_slice"], np.arange(len(C["sl_file"]) + 1))
        self.cls = C["in_prob"].argmax(1)                 # 6 = no object
        self.trk = C["in_prob"][:, :-1].argmax(1) >= 2
        self.h5 = {}

    def spill(self, s):
        f = str(self.C["files"][self.C["sl_file"][s]])
        if f not in self.h5:
            self.h5[f] = h5py.File(f, "r")
        g = self.h5[f]
        sp = g["spill"][self.C["sl_spill"][s]]
        t = lambda n, d: g[d][sp[n + "_start"]:sp[n + "_start"] + sp[n + "_count"]]  # noqa: E731
        return t("hit", "hits"), t("part", "part"), t("inter", "inter")

    def evaluate(self, s, pnu_min=0.5, dv=20.0, iso=5, em=10.0, blip=0.0):
        """dict cut -> pass for slice s, plus the muon instance and the uncontained instances. blip: track-like instances
        with at most this energy (MeV) are not tracks; their hits count in the EM sum instead."""
        C, Z = self.C, self.Z
        a, b = self.ho[s], self.ho[s + 1]
        pos, v = C["sl_pos"][a:b], C["sl_vtx"][s]
        ii = np.arange(self.first[s], self.first[s + 1])
        w = wout(pos)
        masks = {i: C["in_mask"][self.mo[i]:self.mo[i + 1]] for i in ii}
        e = Z["hit_e"][a:b]
        real = [i for i in ii if self.trk[i] and (blip <= 0 or e[masks[i]].sum() > blip)]
        soft = np.ones(b - a, bool)
        for i in real:
            soft[masks[i]] = False
        r = {"matched slice": True, "p(nu) >= 0.5": Z["pnu"][s] >= pnu_min, ">= 30 points": C["sl_npts"][s] >= 30,
             "vertex score >= 0.3": C["sl_vtx_max"][s] >= 0.3, "vertex > 5 cm outer": wout(v) > M,
             "vertex > 5 cm inner": min(abs(v[0]), abs(v[2])) > M,
             "EM near face <= 10 MeV": Z["hit_e"][a:b][soft & (w <= M)].sum() <= em,
             "isolation": 0 <= Z["niso"][s] <= iso}
        mu = ii[self.cls[ii] == MU]
        ds = np.linalg.norm(C["in_start"][mu] - v, axis=1)
        de = np.linalg.norm(C["in_end"][mu] - v, axis=1)
        near, dirn, inner = ds < dv, ds < de, wmod(C["in_start"][mu]) > M
        # each muon cut is judged on the muons left by the previous ones
        r["muon found"] = len(mu) > 0
        r["muon starts at vertex"] = bool(near.any())
        r["muon direction"] = bool((near & dirn).any())
        r["muon start > 5 cm mod"] = bool((near & dirn & inner).any())
        n = np.diff(self.mo)
        pool = next((mu[x] for x in (near & dirn & inner, near & dirn, near, near | True) if x.any()), mu)
        c = pool[n[pool].argmax()] if len(pool) else -1
        out = [i for i in real if i != c and w[masks[i]].min() <= M]
        r["other tracks contained"] = not out
        return r, c, out


def hit_kind(H, P, k):
    """Truth label of each hit relative to interaction k."""
    c = np.where(H["particle"] >= 0, P["cls"][np.maximum(H["particle"], 0)] if len(P) else -1, -1)
    had = np.isin(H["sem8"], (1, 2, 3, 8))
    return np.where(H["interaction"] != k, "other interaction",
                    np.where(c == MU, "its muon", np.where(had, "its hadrons", "its EM")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chain"); ap.add_argument("truth"); ap.add_argument("sel")
    a = ap.parse_args()
    D = Data(a.chain, a.truth, a.sel)
    C, T, Z = D.C, D.T, D.Z
    sig = np.nonzero(Z["sig_v"])[0]
    cand = np.nonzero(Z["uniq"] & Z["smaj"] & (Z["srow"] >= 0))[0]
    by = {}
    for s in cand:
        by.setdefault(int(Z["srow"][s]), []).append(s)
    first, only, fails, why = Counter(), Counter(), Counter(), {}
    npass, lost_mult = 0, Counter()
    note = lambda cut, x: why.setdefault(cut, Counter()).update([x])  # noqa: E731
    for t in sig:
        ss = by.get(int(t), [])
        if not ss:
            first["matched slice"] += 1; only["matched slice"] += 1; fails["matched slice"] += 1
            n = T["n_hits"][t]
            note("matched slice", "event has < 60 hits" if n < 60 else "60-200 hits" if n < 200 else "> 200 hits")
            continue
        ev = [(s,) + D.evaluate(s, blip=float(Z["blip"])) for s in ss]
        ok = [e for e in ev if all(e[1].values())]
        s, r, c, out = ok[0] if ok else max(ev, key=lambda e: C["sl_nkmaj"][e[0]])
        if ok:
            assert Z["good"][s], s
            npass += 1
            continue
        bad = [x for x in CUTS if not r[x]]
        first[bad[0]] += 1
        fails.update(bad)
        lost_mult[len(bad)] += 1
        if len(bad) == 1:
            only[bad[0]] += 1
        H, P, I = D.spill(s)
        k = int(C["sl_kmaj"][s])
        kind = hit_kind(H, P, k)
        hits = C["sl_hits"][D.ho[s]:D.ho[s + 1]]
        verr = np.linalg.norm(C["sl_vtx"][s] - I["xyz"][k])
        vq = "vertex right (< 3 cm)" if verr < 3 else "vertex off 3-10 cm" if verr < 10 else "vertex wrong (> 10 cm)"
        for x in bad:
            if x.startswith("vertex"):
                note(x, vq)
            elif x in ("muon starts at vertex", "muon direction", "muon start > 5 cm mod"):
                note(x, vq)
            elif x == "muon found":
                tm = np.nonzero((P["interaction"] == k) & (P["cls"] == MU))[0]
                nh = max((int((H["particle"][hits] == q).sum()) for q in tm), default=0)
                ii = np.arange(D.first[s], D.first[s + 1])
                got = [CLS[D.cls[i]] for i in ii if D.cls[i] < 6 and C["in_match_part"][i] in tm]
                note(x, f"true muon called {got[0]}" if got else "true muon < 10 hits in slice" if nh < 10
                     else "true muon not segmented")
            elif x == "other tracks contained":
                pos = C["sl_pos"][D.ho[s]:D.ho[s + 1]]
                for i in out[:1]:
                    m = C["in_mask"][D.mo[i]:D.mo[i + 1]]
                    q = m[wout(pos[m]) <= M]
                    note(x, f"{CLS[C['in_prob'][i][:-1].argmax()]} instance on " + Counter(kind[hits[q]]).most_common(1)[0][0])
            elif x == "isolation":
                X = np.stack([H["x"], H["y"], H["z"]], 1)
                cell = np.floor(X / 0.3).astype(np.int64)
                ck = {tuple(q) for q in cell[hits].tolist()}
                mine = np.array([tuple(q) in ck for q in cell.tolist()])
                d = cKDTree(X[mine]).query(X[~mine], distance_upper_bound=3.0)[0] < 3.0
                note(x, Counter(kind[~mine][d]).most_common(1)[0][0] if d.any() else "slice < 30 points")
            elif x == "EM near face <= 10 MeV":
                pos = C["sl_pos"][D.ho[s]:D.ho[s + 1]]
                q = wout(pos) <= M
                e = Counter()
                for kk, ee in zip(kind[hits[q]], Z["hit_e"][D.ho[s]:D.ho[s + 1]][q]):
                    e[kk] += ee
                note(x, "mostly " + e.most_common(1)[0][0])
    n = len(sig)
    print(f"{a.chain}: blip {float(Z['blip']):g} MeV, signal {n}, selected {npass} ({npass / n:.3f}), good slices in the selection {Z['good'].sum()}")
    print(f"{'cut':26s} {'first':>6s} {'only':>6s} {'fails':>6s}   cause of the failures")
    for x in CUTS:
        print(f"{x:26s} {first[x]:6d} {only[x]:6d} {fails[x]:6d}   " +
              ", ".join(f"{b} {q}" for q, b in why.get(x, Counter()).most_common(5)))
    print("number of cuts failed per lost event (with a slice):", dict(sorted(lost_mult.items())))


if __name__ == "__main__":
    main()
