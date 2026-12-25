#!/usr/bin/env python3
"""
CC contained-hadron selection on the LArFormer chain output (tools/dune2x2/larformer_chain.py), using Stage 4.

  python tools/dune2x2/ana_cc_stage4_selection.py <chain.npz> <truth.npz> [--em-tol 10] [--reco-tol 10]

Truth signal at margin m (--em-tol E): in-LAr nu, >= 20 hits, >= 1 visible muon, vertex > m from a face, every hit made
by a hadron track > m from a face, every visible non-muon track ends > m from a face (neutron end points are ignored), and the EM hits outside the muon
(photons, electrons, low-energy blips) within m of a face sum to at most E MeV. --em-tol -1 --reco-tol 0 gives the first,
strict definition and cuts:
Strict truth signal (as in ana_cc_contained_selection.py) at margin m, geometry g (mod: module faces are walls; out: outer
faces only): in-LAr nu, >= 20 hits, >= 1 visible muon, vertex > m from a face, every hit outside muon instances > m from
a face, every other visible track ends > m from a face.
Reco cuts, applied cumulatively (each row adds one):
  base     slice p(nu) >= t, >= 30 points; a Stage 3 muon instance with one principal-axis end > m from a face; every
           other instance and every unclaimed slice hit > m from a face (the previous selection, on the new chain)
  +vtx     Stage 4 vertex (sl_vtx) > m from a face and its max score >= 0.3
  +mustart a muon instance whose Stage 4 START is within DV cm of the vertex; that muon is "the" muon, any other
           muon-labelled instance must be contained like a hadron (replaces the principal-axis end test)
  +dir     the attached muon's START is closer to the vertex than its END (direction check against entering muons)
  +iso     "touching" = spill hits outside the slice within ISO cm of a slice hit. At most ISO_NV touching hits lie
           within ISO_RV cm of the vertex (rock activity continues past its false vertex), and the outside objects they
           belong to (hits linked within ISO cm) deposit at most ISO_EF MeV within m of a face (escaping hadrons that the
           slicer split off). --iso count: the first version, at most ISO_MAX touching hits anywhere, which also fired
           when another interaction crossed the muon far from the vertex
  +modvtx  the vertex and the attached muon's START are > max(m, 5 cm) from every module face, including the inner
           faces at x = 0 and z = 0 (rock muons crossing from one module into the next look like a muon starting there)
--reco-tol E applies the same idea to the reco containment cut: slice hits within m of a face are allowed if they are in
no mu / pi / p / other instance and sum to at most E MeV (0: no such hit allowed). --blip B: instances of these classes
with at most B MeV are not counted as tracks there (0: off).
Signal-matched: majority interaction is signal and supplies >= 50 % of the slice points. Duplicate slices (several
slicer queries on the same hits) are removed before the cuts. Efficiency counts true interactions with a selected
slice; purity counts selected slices.
"""
import argparse
import numpy as np

MU = 2
import os
DV = float(os.environ.get("DV", 20.0))  # cm: muon START to vertex for "attached"
ISO_RV, ISO_NV, ISO_EF = 10.0, 2, 10.0  # +iso, see above
ISO, ISO_MAX = 3.0, 5  # --iso count +iso: at most ISO_MAX spill hits outside the slice within ISO cm of it
MODVTX = 5.0  # cm from any module face for the vertex and the muon start (+modvtx)
HI = np.array([64.0897522, 62.07600021, 64.53800201])


def wall(xyz, g):
    ax, ay, az = np.abs(xyz[..., 0]), np.abs(xyz[..., 1]), np.abs(xyz[..., 2])
    d = np.minimum.reduce([HI[0] - ax, HI[1] - ay, HI[2] - az])
    return np.minimum.reduce([d, ax, az]) if g == "mod" else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chain")
    ap.add_argument("truth")
    ap.add_argument("--em-tol", type=float, default=10.0, help="MeV of EM hits near a face the truth signal may have; -1 strict")
    ap.add_argument("--neutron-ends", action="store_true",
                    help="relaxed signal: also require the (invisible) end point of neutrons to be contained")
    ap.add_argument("--reco-tol", type=float, default=10.0, help="MeV of non-track hits near a face the reco cut allows")
    ap.add_argument("--blip", type=float, default=10.0, help="MeV: with --reco-tol, mu / pi / p / other instances up to "
                    "this energy are not tracks, their hits near a face count in the energy sum (0: off)")
    ap.add_argument("--iso", default="vertex", choices=["vertex", "count"], help="isolation rule, see above")
    ap.add_argument("--save", default="", help="npz with the +iso selection at outer faces, 5 cm, p(nu) >= 0.5")
    a = ap.parse_args()
    C = dict(np.load(a.chain))
    T = dict(np.load(a.truth))
    nf = len(C["files"])
    keep = T["file_index"] < nf
    T = {k: v[keep] for k, v in T.items()}
    tkey = {(int(f), int(s), int(k)): i for i, (f, s, k) in enumerate(zip(T["file_index"], T["spill"], T["inter"]))}
    mu_t = T["n_mu"] > 0
    nhad = T["n_p"] + T["n_pi"] + T["n_e"] + T["n_g"] + T["n_oth"]
    ns = len(C["sl_file"])
    srow = np.array([tkey.get((int(f), int(s), int(k)), -1) for f, s, k in zip(C["sl_file"], C["sl_spill"], C["sl_kmaj"])])
    smaj = C["sl_nkmaj"] >= 0.5 * np.maximum(C["sl_nmask_slicer"], 1) if (C["sl_nmask_slicer"] >= 0).all() else \
        C["sl_nkmaj"] >= 0.5 * C["sl_npts"]
    pnu = C["sl_prob"][:, 0] if str(C["mode"]) == "slicer" else np.ones(ns)  # true slices: no slicer score
    ho, mo = C["sl_hit_off"], C["in_mask_off"]
    isl = C["in_slice"]
    ismu = C["in_prob"].argmax(1) == MU
    print(f"chain slices {ns}, instances {len(isl)}; truth nu {len(mu_t)} (with muon {mu_t.sum()})")

    # per-instance geometry (both geometries): min wall distance, principal-axis end distances
    geo = {}
    trk = C["in_prob"][:, :-1].argmax(1) >= 2
    soft = np.ones(len(C["sl_hits"]), bool)  # slice hits in no track-like instance
    for i in np.nonzero(trk)[0]:
        soft[ho[isl[i]] + C["in_mask"][mo[i]:mo[i + 1]]] = False
    hit_e = np.zeros(len(C["sl_hits"]))      # MeV per slice hit, filled with the isolation below
    for g in ("mod", "out"):
        dmin = np.zeros(len(isl)); emax = np.zeros(len(isl))
        free = np.full(ns, 99.0)
        for s in range(ns):
            pos = C["sl_pos"][ho[s]:ho[s + 1]]
            dw = wall(pos, g)
            claimed = np.zeros(len(pos), bool)
            for i in np.nonzero(isl == s)[0]:
                m = C["in_mask"][mo[i]:mo[i + 1]]
                claimed[m] = True
                dmin[i] = dw[m].min()
                x = pos[m] - pos[m].mean(0)
                ax = np.linalg.svd(x, full_matrices=False)[2][0] if len(m) >= 2 else np.zeros(3)
                t = x @ ax
                emax[i] = max(dw[m][t.argmin()], dw[m][t.argmax()])
            if (~claimed).any():
                free[s] = dw[~claimed].min()
        geo[g] = (dmin, emax, free)

    dvs = np.linalg.norm(C["in_start"] - C["sl_vtx"][isl], axis=1)
    dve = np.linalg.norm(C["in_end"] - C["sl_vtx"][isl], axis=1)

    # duplicate slices: several slicer queries can claim the same hits. Per spill, keep slices in order of p(nu) and drop
    # one sharing more than half of the smaller slice's hits with a slice already kept. Cuts apply to kept slices only.
    uniq = np.ones(ns, bool)
    if str(C["mode"]) == "slicer":
        spill_key = C["sl_file"].astype(np.int64) * 100000 + C["sl_spill"]
        for sk in np.unique(spill_key):
            rows = np.nonzero(spill_key == sk)[0]
            if len(rows) < 2:
                continue
            kept = []
            for r in rows[np.argsort(-pnu[rows], kind="stable")]:
                h = C["sl_hits"][ho[r]:ho[r + 1]]
                dup = any(len(np.intersect1d(h, hk)) > 0.5 * min(len(h), len(hk)) for hk in kept)
                if dup:
                    uniq[r] = False
                else:
                    kept.append(h)
    print(f"unique slices {uniq.sum()} of {ns}")

    def truth_sig(m, g):
        if a.em_tol >= 0:
            end = "end_nonmu" if a.neutron_ends else "end_vis"
            e = T[f"enear_em_{g}"][:, (2, 5, 10).index(m)]
            return mu_t & (T[f"vtx_d_{g}"] > m) & (T[f"dmin_had_{g}"] > m) & (T[f"{end}_{g}"] > m) & (e <= a.em_tol)
        dn = T["dmin_nonmu"] if g == "mod" else T["dmin_nonmu_out"]
        return mu_t & (T[f"vtx_d_{g}"] > m) & (dn > m) & (T[f"end_nonmu_{g}"] > m)

    def select(m, g, t, level):
        dmin, emax, free = geo[g]
        ok = uniq & (pnu >= t) & (C["sl_npts"] >= 30)
        if a.reco_tol > 0:
            near = soft & (wall(C["sl_pos"], g) <= m)
            ok &= np.bincount(sl_of[near], hit_e[near], minlength=ns) <= a.reco_tol
            dmin = np.where(trk, dmin, 99.0)  # e / gamma instances are covered by the energy sum
        else:
            ok &= free > m
        if level == "base":
            mu_ok = ismu & (emax > m)
            hasmu = np.zeros(ns, bool); np.logical_or.at(hasmu, isl[mu_ok], True)
            bad = np.zeros(ns, bool); np.logical_or.at(bad, isl[~ismu & (dmin <= m)], True)
            return ok & hasmu & ~bad
        ok &= (wall(C["sl_vtx"], g) > m) & (C["sl_vtx_max"] >= 0.3)
        if level == "+vtx":
            mu_ok = ismu & (emax > m)
            hasmu = np.zeros(ns, bool); np.logical_or.at(hasmu, isl[mu_ok], True)
            bad = np.zeros(ns, bool); np.logical_or.at(bad, isl[~ismu & (dmin <= m)], True)
            return ok & hasmu & ~bad
        att = ismu & (dvs < DV)
        if level in ("+dir", "+modvtx", "+iso"):
            att &= dvs < dve
        if level == "+iso":
            ok &= (niso >= 0) & ((niso <= ISO_MAX) if a.iso == "count" else
                                 (niso_v <= ISO_NV) & (iso_ef[g][:, (2, 5, 10).index(m)] <= ISO_EF))
        if level in ("+modvtx", "+iso"):  # vertex and muon start away from the INNER module faces too (entering muons cross them)
            ok &= wall(C["sl_vtx"], "mod") > max(m, MODVTX)
            att &= wall(C["in_start"], "mod") > max(m, MODVTX)
        # the attached muon = the attached muon instance with the most points; everything else must be contained
        npt = np.diff(mo)
        chosen = np.full(ns, -1)
        for i in np.nonzero(att)[0]:
            if chosen[isl[i]] < 0 or npt[i] > npt[chosen[isl[i]]]:
                chosen[isl[i]] = i
        is_chosen = np.zeros(len(isl), bool)
        is_chosen[chosen[chosen >= 0]] = True
        bad = np.zeros(ns, bool); np.logical_or.at(bad, isl[~is_chosen & (dmin <= m)], True)
        return ok & (chosen >= 0) & ~bad

    def score(sel, sig):
        good = sel & smaj & (srow >= 0) & np.where(srow >= 0, sig[np.maximum(srow, 0)], False)
        found = np.zeros(len(sig), bool)
        found[srow[good]] = True
        return found[sig].sum() / max(sig.sum(), 1), good.sum() / max(sel.sum(), 1), int(sel.sum()), good

    def background(sel, good, sig, m, g):
        bad = sel & ~good
        r = srow[bad]
        ext = r < 0
        rr = np.maximum(r, 0)
        nomu = ~ext & ~mu_t[rr]
        esc = ~ext & ~nomu & ~sig[rr]
        return dict(external=int(ext.sum()), nu_without_muon=int(nomu.sum()), cc_escaping=int(esc.sum()),
                    signal_minor_share=int((~ext & ~nomu & ~esc).sum()))

    # isolation: spill hits outside the slice within ISO cm of a slice hit (slicer splits that hide an escape)
    import h5py
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pre = (pnu >= 0.3) & (C["sl_npts"] >= 30)
    niso, niso_v = np.full(ns, -1), np.zeros(ns, int)     # touching hits: all, near the vertex
    iso_ef = {g: np.zeros((ns, 3)) for g in ("out", "mod")}  # MeV near a face (2, 5, 10 cm) of the touching objects
    sl_of = np.repeat(np.arange(ns), np.diff(ho))
    H = {}
    for s_ in np.nonzero(pre)[0]:
        f = str(C["files"][C["sl_file"][s_]])
        if f not in H:
            H[f] = h5py.File(f, "r")
        sp = H[f]["spill"][C["sl_spill"][s_]]
        h = H[f]["hits"][sp["hit_start"]:sp["hit_start"] + sp["hit_count"]]
        allpos = np.stack([h["x"], h["y"], h["z"]], 1)
        mine = np.zeros(len(allpos), bool)
        mine[C["sl_hits"][ho[s_]:ho[s_ + 1]]] = True
        # all hits in the slice's 0.3 cm cells count as the slice (the chain keeps one hit per cell)
        cell = lambda x: np.floor(x / 0.3).astype(np.int64)  # noqa: E731
        ck = {tuple(c): j for j, c in enumerate(cell(allpos[C["sl_hits"][ho[s_]:ho[s_ + 1]]]).tolist())}
        j = np.array([ck.get(tuple(c), -1) for c in cell(allpos).tolist()])
        mine = j >= 0
        hit_e[ho[s_]:ho[s_ + 1]] = np.bincount(j[mine], h["E"][mine], minlength=ho[s_ + 1] - ho[s_])
        other = allpos[~mine]
        touch = cKDTree(allpos[mine]).query(other, distance_upper_bound=ISO)[0] < ISO if len(other) else np.zeros(0, bool)
        niso[s_] = touch.sum()
        if touch.any():
            niso_v[s_] = (np.linalg.norm(other[touch] - C["sl_vtx"][s_], axis=1) < ISO_RV).sum()
            pr = cKDTree(other).query_pairs(ISO, output_type="ndarray")
            lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(other),) * 2),
                                       directed=False)[1]
            obj = np.isin(lab, lab[touch])
            for g in iso_ef:
                dw = wall(other[obj], g)
                iso_ef[g][s_] = [h["E"][~mine][obj][dw <= x].sum() for x in (2, 5, 10)]

    # Stage 3 often calls isolated low-energy EM deposits p: small instances are blips, not tracks
    if a.blip > 0 and a.reco_tol > 0:
        for i in np.nonzero(trk)[0]:
            if hit_e[ho[isl[i]] + C["in_mask"][mo[i]:mo[i + 1]]].sum() <= a.blip:
                trk[i] = False
        soft[:] = True
        for i in np.nonzero(trk)[0]:
            soft[ho[isl[i]] + C["in_mask"][mo[i]:mo[i + 1]]] = False

    if a.save:
        sig_v = truth_sig(5, "out") & (T["vtx_d_mod"] > MODVTX)
        sel = select(5, "out", 0.5, "+iso")
        np.savez(a.save, sel=sel, good=score(sel, sig_v)[3], srow=srow, sig_v=sig_v,
                 uniq=uniq, smaj=smaj, pnu=pnu, niso=niso, hit_e=hit_e, blip=a.blip,
                 iso_ok=(niso >= 0) & ((niso <= ISO_MAX) if a.iso == "count" else
                                       (niso_v <= ISO_NV) & (iso_ef["out"][:, 1] <= ISO_EF)))  # rest: for ana_cc_cutflow.py
    print(f"truth signal: {'strict' if a.em_tol < 0 else f'EM near a face <= {a.em_tol:g} MeV'}; reco tolerance {a.reco_tol:g} MeV")
    levels = ("base", "+vtx", "+mustart", "+dir", "+modvtx", "+iso")
    for g in ("out", "mod"):
        for m in (2, 5, 10):
            sig = truth_sig(m, g)
            had = sig & (nhad > 0)
            print(f"\n=== geometry {g}, margin {m} cm: truth signal {sig.sum()} (>= 1 visible hadron {had.sum()})")
            sig_v = sig & (T["vtx_d_mod"] > max(m, MODVTX))
            print(f"    (signal with the true vertex also > {max(m, MODVTX):g} cm from module faces: {sig_v.sum()}; "
                  f"used for +modvtx and +iso)")
            for t in (0.3, 0.5, 0.8, 0.95):
                row = []
                for lv in levels:
                    e, p, n, _ = score(select(m, g, t, lv), sig_v if lv in ("+modvtx", "+iso") else sig)
                    row.append(f"{lv:8s} {n:4d} {e:.2f}/{p:.2f}")
                print(f"  pnu>={t:.2f}  sel eff/pur: " + " | ".join(row))
            for lv in ("+modvtx", "+iso"):
                sel = select(m, g, 0.5, lv)
                e, p, n, good = score(sel, sig_v)
                print(f"  background at pnu>=0.5, {lv}:", background(sel, good, sig_v, m, g))
            if g == "out" and m == 5:  # what the selected external slices look like
                ext = sel & (srow < 0)
                for nm_, ss in (("signal", good), ("external", ext)):
                    ii = [i for i in np.nonzero(ismu)[0] if ss[isl[i]] and dvs[i] < DV]
                    ii = np.array(ii, int)
                    print(f"    {nm_}: slices {ss.sum()}, attached muons {len(ii)}; median slice points "
                          f"{np.median(C['sl_npts'][ss]):.0f}, instances {np.median(np.bincount(isl, minlength=ns)[ss]):.0f}; "
                          f"muon points {np.median(np.diff(mo)[ii]):.0f}, muon start-end {np.median(np.linalg.norm(C['in_start'][ii] - C['in_end'][ii], axis=1)):.1f} cm, "
                          f"muon end wall {np.median(wall(C['in_end'][ii], g)):.1f} cm (<2 cm: {(wall(C['in_end'][ii], g) < 2).mean():.2f}), "
                          f"vertex max score {np.median(C['sl_vtx_max'][ss]):.2f}, p_mu {np.median(C['in_prob'][ii, MU]):.2f}")
            sel = select(m, g, 0.5, "base")
            e, p, n, good = score(sel, sig)
            print("  background at pnu>=0.5, base:", background(sel, good, sig, m, g))


if __name__ == "__main__":
    main()
