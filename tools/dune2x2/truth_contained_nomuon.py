"""Truth-level yield study for the contained no-muon nu selection (2x2, points files).

Per in-LAr nu interaction with >= MIN_HITS hits: visible particle content (part table), the minimum distance of its
hits to the nearest module face (modules meet at x=0 and z=0; outer box = lar_bounds), and whether every visible
track-like particle's true end point lies inside the active volume at that margin. Writes one npz row per interaction.
For the relaxed CC signal, non-muon hits are split by the trajectory that made them: hadron tracks (dmin_had_*: distance
of the closest hit) and EM activity (enear_em_*: summed hit energy in MeV within MARGINS cm of a face, one column per
margin). end_vis_*: as end_nonmu_* but without particles whose root is a neutron, whose own end point is not visible.
Usage: python truth_contained_nomuon.py <filelist> <out.npz>
"""
import sys, json
import numpy as np
import h5py

MIN_HITS = 20
MARGINS = (2, 5, 10)
TRACK_SEM8 = (1, 2, 3, 8)  # muon, pion, proton, other; the rest of sem8 is EM (e, gamma, michel, delta, low-energy)
import os
MODULE_FACES = os.environ.get("MODULE_FACES", "1") == "1"  # per-hit category distances: module faces too, or outer box only


def wall_dist(xyz, hi, module_faces=True):
    ax, ay, az = np.abs(xyz[..., 0]), np.abs(xyz[..., 1]), np.abs(xyz[..., 2])
    d = np.minimum.reduce([hi[0] - ax, hi[1] - ay, hi[2] - az])
    if module_faces:
        d = np.minimum.reduce([d, ax, az])
    return d


def main(flist, out):
    files = [l.strip() for l in open(flist) if l.strip()]
    R = {k: [] for k in ["file_index", "spill", "inter", "isCC", "nu_pdg", "Enu", "lep_pdg", "reaction", "n_hits",
                         "vtx_d_mod", "vtx_d_out", "hit_d_mod", "hit_d_out", "end_d_mod", "end_d_out",
                         "n_mu", "n_p", "n_pi", "n_e", "n_g", "n_oth", "mu_hits", "dmin_prim_trk", "dmin_sec_trk", "dmin_shower", "dmin_nolabel",
                         "n_prim_p", "n_prim_pi", "n_sec_trk", "nhit_sec", "nhit_shower", "n_pi0g", "dmin_nonmu", "dmin_nonmu_out", "end_nonmu_mod", "end_nonmu_out",
                         "dmin_had_mod", "dmin_had_out", "enear_em_mod", "enear_em_out", "end_vis_mod", "end_vis_out"]}
    for fi, fn in enumerate(files):
        with h5py.File(fn, "r") as f:
            hi = np.asarray(f.attrs["lar_bounds"])[1]
            sp, hits, inter, part, traj = f["spill"][:], f["hits"], f["inter"][:], f["part"][:], f["traj"]
            hx = hits.fields(["x", "y", "z", "interaction", "particle", "E", "sem8"])[:]
            tend = traj.fields(["xyz_end"])[:]["xyz_end"] if hasattr(traj, "fields") else traj["xyz_end"][:]
            for s in range(len(sp)):
                r = sp[s]
                I = inter[r["inter_start"]:r["inter_start"] + r["inter_count"]]
                H = hx[r["hit_start"]:r["hit_start"] + r["hit_count"]]
                P = part[r["part_start"]:r["part_start"] + r["part_count"]]
                for k in np.nonzero(I["in_lar"])[0]:
                    m = H["interaction"] == k
                    if m.sum() < MIN_HITS:
                        continue
                    xyz = np.stack([H["x"][m], H["y"][m], H["z"][m]], 1)
                    pk = P[P["interaction"] == k]
                    cls = pk["cls"]
                    trk = np.isin(cls, (2, 3, 4, 5))
                    ends = tend[r["traj_start"] + pk["root_traj"][trk]] if trk.any() else np.zeros((0, 3))
                    R["file_index"].append(fi); R["spill"].append(s); R["inter"].append(k)
                    for a in ("isCC", "nu_pdg", "Enu", "lep_pdg", "reaction"):
                        R[a].append(I[a][k])
                    R["n_hits"].append(int(m.sum()))
                    v = I["xyz"][k]
                    R["vtx_d_mod"].append(wall_dist(v, hi)); R["vtx_d_out"].append(wall_dist(v, hi, False))
                    R["hit_d_mod"].append(wall_dist(xyz, hi).min()); R["hit_d_out"].append(wall_dist(xyz, hi, False).min())
                    R["end_d_mod"].append(wall_dist(ends, hi).min() if len(ends) else 99.)
                    R["end_d_out"].append(wall_dist(ends, hi, False).min() if len(ends) else 99.)
                    for name, c in (("n_e", 0), ("n_g", 1), ("n_mu", 2), ("n_pi", 3), ("n_p", 4), ("n_oth", 5)):
                        R[name].append(int((cls == c).sum()))
                    R["mu_hits"].append(int(pk["n_hits"][cls == 2].sum()))
                    # primary = visible particle starting within 3 cm of the vertex and not neutron-born
                    pidx = np.nonzero(P["interaction"] == k)[0]
                    prim = (np.linalg.norm(pk["start_pos"] - v, axis=1) < 3.0) & (np.abs(pk["pdg_raw"]) != 2112)
                    dh = wall_dist(xyz, hi, MODULE_FACES)
                    hp = H["particle"][m]
                    def dmin(sel_parts):
                        mm = np.isin(hp, pidx[sel_parts])
                        return (dh[mm].min() if mm.any() else 99.), int(mm.sum())
                    a, _ = dmin(trk & prim); R["dmin_prim_trk"].append(a)
                    a, n = dmin(trk & ~prim); R["dmin_sec_trk"].append(a); R["nhit_sec"].append(n)
                    a, n = dmin(~trk); R["dmin_shower"].append(a); R["nhit_shower"].append(n)
                    nm = ~np.isin(hp, pidx[cls == 2])  # every hit not in a muon instance
                    R["dmin_nonmu"].append(wall_dist(xyz[nm], hi).min() if nm.any() else 99.)
                    R["dmin_nonmu_out"].append(wall_dist(xyz[nm], hi, False).min() if nm.any() else 99.)
                    tn = trk & (cls != 2)
                    en = tend[r["traj_start"] + pk["root_traj"][tn]] if tn.any() else np.zeros((0, 3))
                    R["end_nonmu_mod"].append(wall_dist(en, hi).min() if len(en) else 99.)
                    R["end_nonmu_out"].append(wall_dist(en, hi, False).min() if len(en) else 99.)
                    had = nm & np.isin(H["sem8"][m], TRACK_SEM8)
                    em, e = nm & ~had, H["E"][m]
                    tv = tn & (np.abs(pk["pdg_raw"]) != 2112)
                    ev = tend[r["traj_start"] + pk["root_traj"][tv]] if tv.any() else np.zeros((0, 3))
                    for g, mf in (("mod", True), ("out", False)):
                        dg = wall_dist(xyz, hi, mf)
                        R[f"dmin_had_{g}"].append(dg[had].min() if had.any() else 99.)
                        R[f"enear_em_{g}"].append([float(e[em & (dg <= x)].sum()) for x in MARGINS])
                        R[f"end_vis_{g}"].append(wall_dist(ev, hi, mf).min() if len(ev) else 99.)
                    mm = hp < 0; R["dmin_nolabel"].append(dh[mm].min() if mm.any() else 99.)
                    R["n_prim_p"].append(int((prim & (cls == 4)).sum())); R["n_prim_pi"].append(int((prim & (cls == 3)).sum()))
                    R["n_sec_trk"].append(int((trk & ~prim).sum())); R["n_pi0g"].append(int((cls == 1).sum()))
        print(fi, fn.split("/")[-1], len(R["file_index"]), flush=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in R.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
