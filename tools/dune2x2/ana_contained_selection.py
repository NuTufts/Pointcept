#!/usr/bin/env python3
"""
Purity / efficiency of the contained no-muon nu selection on validation MC.

  python tools/dune2x2/ana_contained_selection.py <selection.npz> <truth.npz> [--max-files N]

selection.npz from eval_contained_selection.py, truth.npz from truth_contained_nomuon.py (same file list order).
Truth signal at margin m (geometry g = mod: module faces are walls, out: outer faces only): in-LAr nu with >= 20 hits,
no visible muon, every hit > m from a face and every visible track end > m from a face.
A selected slice is signal-matched if its majority interaction is signal and supplies >= 50 % of the slice points.
"""
import argparse
import numpy as np

MU, NU = 2, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sel")
    ap.add_argument("truth")
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    S = dict(np.load(a.sel))
    T = dict(np.load(a.truth))
    if a.max_files:
        keep = T["file_index"] < a.max_files
        T = {k: v[keep] for k, v in T.items()}
    tkey = {(int(f), int(s), int(k)): i for i, (f, s, k) in enumerate(zip(T["file_index"], T["spill"], T["inter"]))}
    nomu = T["n_mu"] == 0

    # per query: truth row of the majority interaction
    qf, qs = S["s_file"][S["q_sample"]], S["s_spill"][S["q_sample"]]
    qrow = np.array([tkey.get((int(f), int(s), int(k)), -1) for f, s, k in zip(qf, qs, S["q_kmaj"])])
    qmaj = S["q_nkmaj"] >= 0.5 * S["q_nmask"]
    pnu = S["q_prob"][:, NU]
    # Stage 3 muon score per query (max p(mu) over active instances; queries without Stage 3 get +inf = never pass)
    pmu_c = np.zeros(len(S["c_q"]))
    nmu_c = np.zeros(len(S["c_q"]), int)
    if len(S["i_c"]):
        np.maximum.at(pmu_c, S["i_c"], S["i_prob"][:, MU])
        np.add.at(nmu_c, S["i_c"], S["i_prob"].argmax(1) == MU)
    qpmu = np.full(len(pnu), np.inf)
    qpmu[S["c_q"]] = pmu_c
    qnmu = np.full(len(pnu), 99)
    qnmu[S["c_q"]] = nmu_c

    # oracle Stage 3: muon score per true nu slice
    okey = {(int(f), int(s), int(k)): i for i, (f, s, k) in enumerate(zip(S["o_file"], S["o_spill"], S["o_inter"]))}
    opmu = np.zeros(len(S["o_file"]))
    onmu = np.zeros(len(S["o_file"]), int)
    if len(S["oi_o"]):
        np.maximum.at(opmu, S["oi_o"], S["oi_prob"][:, MU])
        np.add.at(onmu, S["oi_o"], S["oi_prob"].argmax(1) == MU)

    print(f"truth nu interactions {len(nomu)}, no visible muon {nomu.sum()}; slicer queries {len(pnu)}, "
          f"Stage-3 candidates {len(S['c_q'])}")

    def truth_sig(m, g):
        return nomu & (T[f"hit_d_{g}"] > m) & (T[f"end_d_{g}"] > m)

    def evaluate(m, g, t, nmin, veto, verbose=False):
        sig = truth_sig(m, g)
        dq = S[f"q_dmin_{g}"]
        sel = (pnu >= t) & (S["q_nmask"] >= nmin) & (dq > m)
        if veto == "argmax":
            sel &= qnmu == 0
        elif veto is not None:
            sel &= qpmu < veto
        good = sel & qmaj & (qrow >= 0) & np.where(qrow >= 0, sig[np.maximum(qrow, 0)], False)
        n_sel = sel.sum()
        found = np.zeros(len(sig), bool)
        found[qrow[good]] = True
        eff = found[sig].sum() / max(sig.sum(), 1)
        pur = good.sum() / max(n_sel, 1)
        out = dict(n_sig=int(sig.sum()), n_sel=int(n_sel), n_good=int(good.sum()), eff=eff, pur=pur)
        if verbose:
            bad = sel & ~good
            r = qrow[bad]
            ext = r < 0
            withmu = ~ext & ~nomu[np.maximum(r, 0)]
            notcont = ~ext & ~withmu & ~sig[np.maximum(r, 0)]
            minority = ~ext & ~withmu & ~notcont
            out.update(bkg_external_or_unmatched=int(ext.sum()), bkg_nu_with_muon=int(withmu.sum()),
                       bkg_nu_not_contained=int(notcont.sum()), bkg_signal_but_minor_share=int(minority.sum()))
        return out

    for g in ("mod", "out"):
        for m in (2, 5, 10):
            print(f"\n=== geometry {g}, margin {m} cm: truth signal {truth_sig(m, g).sum()}")
            sig = truth_sig(m, g)
            # oracle chain: true slice + Stage 3 argmax veto
            orow = [okey.get((int(f), int(s), int(k))) for f, s, k in
                    zip(T["file_index"][sig], T["spill"][sig], T["inter"][sig])]
            ok = np.array([o is not None and onmu[o] == 0 for o in orow])
            print(f"  oracle slice, Stage-3 argmax muon veto keeps {ok.mean() if len(ok) else 0:.3f} of signal")
            # muon-veto rejection on oracle slices of contained-at-m nu WITH a muon (usually none exist)
            for t in (0.3, 0.5, 0.8, 0.95):
                for nmin in (10, 30):
                    for veto in (None, "argmax", 0.2):
                        r = evaluate(m, g, t, nmin, veto)
                        print(f"  pnu>={t:.2f} nmin {nmin:3d} veto {str(veto):6s}: sel {r['n_sel']:5d} good {r['n_good']:4d} "
                              f"eff {r['eff']:.3f} pur {r['pur']:.3f}")
            print("  background composition (pnu>=0.5, nmin 30, argmax veto):", evaluate(m, g, 0.5, 30, "argmax", True))
    # oracle muon veto on all no-muon vs with-muon slices (Stage 3 classification power)
    trow_o = np.array([tkey.get((int(f), int(s), int(k)), -1) for f, s, k in zip(S["o_file"], S["o_spill"], S["o_inter"])])
    v = trow_o >= 0
    hm = ~nomu[trow_o[v]]
    print(f"\noracle Stage 3 argmax: muon found in {np.mean(onmu[v][hm] > 0):.3f} of slices with a true muon, "
          f"in {np.mean(onmu[v][~hm] > 0):.3f} of slices without one")


if __name__ == "__main__":
    main()
