#!/usr/bin/env python3
"""
Purity / efficiency of the CC selection "muon (may exit) + every other particle contained" on validation MC.

  python tools/dune2x2/ana_cc_contained_selection.py <selection.npz> <truth.npz> [--max-files N]

selection.npz from eval_contained_selection.py run with --dmin-min -1 (no slice containment pre-cut);
truth.npz from truth_contained_nomuon.py.
Truth signal at margin m, geometry g (mod: module faces are walls; out: outer faces only): in-LAr nu with >= 20 hits,
>= 1 visible muon, vertex > m from a face, every hit not in a muon instance > m from a face, every non-muon visible
track ends > m from a face. "hadronic" = signal with >= 1 visible non-muon particle.
Reco: slice p(nu) >= t and >= nmin points; Stage 3 finds a muon (argmax); one end of the muon instance (principal-axis
extreme) > m from a face (vertex proxy, rejects through-going muons); every other active instance > m from a face;
optionally the points in no instance too. Signal-matched: majority interaction is signal and supplies >= 50 % of points.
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
    mu_t = T["n_mu"] > 0
    nhad = T["n_p"] + T["n_pi"] + T["n_e"] + T["n_g"] + T["n_oth"]

    q = S["c_q"]
    nc = len(q)
    qs = S["q_sample"][q]
    crow = np.array([tkey.get((int(f), int(s), int(k)), -1) for f, s, k in
                     zip(S["s_file"][qs], S["s_spill"][qs], S["q_kmaj"][q])])
    cmaj = S["q_nkmaj"][q] >= 0.5 * S["q_nmask"][q]
    pnu = S["q_prob"][q, NU]
    npts = S["q_nmask"][q]
    ic, ip, geo = S["i_c"], S["i_prob"], S["i_geo"]
    is_mu = ip.argmax(1) == MU
    print(f"truth nu {len(mu_t)}, with muon {mu_t.sum()}; Stage-3 candidates {nc}, instances {len(ic)}")

    def truth_sig(m, g):
        dn = T["dmin_nonmu"] if g == "mod" else T["dmin_nonmu_out"]
        return mu_t & (T[f"vtx_d_{g}"] > m) & (dn > m) & (T[f"end_nonmu_{g}"] > m)

    def reco(m, g, require_free):
        gi = 0 if g == "mod" else 1
        ends = geo[:, 2:4] if g == "mod" else geo[:, 4:6]
        has_mu = np.zeros(nc, bool)
        mu_start_in = np.zeros(nc, bool)
        other_ok = np.ones(nc, bool)
        np.logical_or.at(has_mu, ic[is_mu], True)
        np.logical_or.at(mu_start_in, ic[is_mu], ends[is_mu].max(1) > m)
        bad_other = ~is_mu & (geo[:, gi] <= m)
        other_ok[np.unique(ic[bad_other])] = False
        ok = has_mu & mu_start_in & other_ok
        if require_free:
            ok &= S["c_free_dmin"][:, gi] > m
        return ok

    def evaluate(m, g, t, nmin, require_free, hadronic=False, verbose=False):
        sig = truth_sig(m, g)
        if hadronic:
            sig = sig & (nhad > 0)
        sel = (pnu >= t) & (npts >= nmin) & reco(m, g, require_free)
        good = sel & cmaj & (crow >= 0) & np.where(crow >= 0, sig[np.maximum(crow, 0)], False)
        found = np.zeros(len(sig), bool)
        found[crow[good]] = True
        out = dict(n_sig=int(sig.sum()), n_sel=int(sel.sum()), n_good=int(good.sum()),
                   eff=found[sig].sum() / max(sig.sum(), 1), pur=good.sum() / max(sel.sum(), 1))
        if verbose:
            bad = sel & ~good
            r = crow[bad]
            ext = r < 0
            rr = np.maximum(r, 0)
            nomu = ~ext & ~mu_t[rr]
            esc = ~ext & mu_t[rr] & ~truth_sig(m, g)[rr]
            other = ~ext & ~nomu & ~esc
            out.update(bkg_external_or_small=int(ext.sum()), bkg_nu_without_muon=int(nomu.sum()),
                       bkg_cc_hadrons_escape=int(esc.sum()), bkg_other=int(other.sum()))
        return out

    for g in ("mod", "out"):
        for m in (2, 5, 10):
            s = truth_sig(m, g)
            print(f"\n=== geometry {g}, margin {m} cm: truth signal {s.sum()} (with >= 1 visible hadron {(s & (nhad > 0)).sum()})")
            for t in (0.3, 0.5, 0.8, 0.95):
                for nmin in (30, 100):
                    for fr in (False, True):
                        r = evaluate(m, g, t, nmin, fr)
                        h = evaluate(m, g, t, nmin, fr, hadronic=True)
                        print(f"  pnu>={t:.2f} nmin {nmin:3d} free-pts-cut {int(fr)}: sel {r['n_sel']:5d} good {r['n_good']:4d} "
                              f"eff {r['eff']:.3f} pur {r['pur']:.3f} | hadronic: eff {h['eff']:.3f} pur {h['pur']:.3f}")
            print("  background (pnu>=0.5, nmin 30, free cut):", evaluate(m, g, 0.5, 30, True, verbose=True))


if __name__ == "__main__":
    main()
