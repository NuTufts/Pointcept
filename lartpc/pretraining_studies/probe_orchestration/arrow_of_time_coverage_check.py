"""Is the track-start keypoint really the earlier end?  And what fraction of true points
would receive an along-trajectory target?"""
import sys, h5py, numpy as np
files = [l.strip() for l in open(sys.argv[1]) if l.strip()][: int(sys.argv[2])]
MINPTS = 30
res = {"mu_start_closer_to_gen": [], "mu_start_higher_y": [], "nu_track_start_near_vtx_cm": [],
       "nu_track_end_near_vtx_cm": []}
tot_true = 0; cov = {"track_both_kp": 0, "shower_kp": 0, "none": 0}
cls_cov = {}
for path in files:
    with h5py.File(path, "r") as f:
        td = f["/entry_0/triplet_data"]; mc = f["/entry_0/mc_particle_tree"]; kp = f["/entry_0/mckeypoints"]
        pos = td["pos"][:].astype(np.float64); tid = td["trackid"][:]; pid = td["pid"][:]; ssn = td["ssnet_label"][:]
        hm = td["hasmatch"][:] == 1; orig = td["origin"][:]
        mtid = mc["trackid"][:]; msp = mc["start_pos_sce"][:].astype(np.float64); morig = mc["origin"][:]
        nuv = mc["nu_vertices"][:].astype(np.float64)
        ktid = kp["trackid"][:]; ktyp = kp["kptype"][:]; kpos = kp["pos"][:].astype(np.float64)
        mcmap = {t: i for i, t in enumerate(mtid)}
        ks = {t: kpos[i] for i, t in enumerate(ktid) if ktyp[i] == 1}
        ke = {t: kpos[i] for i, t in enumerate(ktid) if ktyp[i] == 2}
        ksh = {t: kpos[i] for i, t in enumerate(ktid) if ktyp[i] in (3, 4, 5)}
        nuvtx_kp = kpos[ktyp == 0]
        tot_true += hm.sum()
        for t in np.unique(tid[hm]):
            m = hm & (tid == t); n = m.sum()
            ap = abs(int(pid[m][0])); cls = {13: "muon", 211: "pion", 2212: "proton", 11: "electron", 22: "gamma"}.get(ap, "other")
            d = cls_cov.setdefault(cls, {"pts": 0, "track_both_kp": 0, "shower_kp": 0})
            d["pts"] += n
            if t in ks and t in ke:
                cov["track_both_kp"] += n; d["track_both_kp"] += n
            elif t in ksh:
                cov["shower_kp"] += n; d["shower_kp"] += n
            else:
                cov["none"] += n
            if n < MINPTS or t not in mcmap or not (t in ks and t in ke): continue
            a, b, g = ks[t], ke[t], msp[mcmap[t]]
            if ap == 13 and morig[mcmap[t]] == 2:  # cosmic muon: generation point far outside
                res["mu_start_closer_to_gen"].append(np.linalg.norm(a - g) < np.linalg.norm(b - g))
                res["mu_start_higher_y"].append(a[1] > b[1])
            if morig[mcmap[t]] == 1 and len(nuvtx_kp):
                v = nuvtx_kp[0]
                res["nu_track_start_near_vtx_cm"].append(np.linalg.norm(a - v))
                res["nu_track_end_near_vtx_cm"].append(np.linalg.norm(b - v))
print(f"files={len(files)} true points={tot_true}")
for k, v in cov.items(): print(f"  coverage {k:14s} {v/tot_true:.3f}")
for c, d in sorted(cls_cov.items()):
    print(f"  [{c:8s}] pts={d['pts']:8d}  frac_track_both_kp={d['track_both_kp']/d['pts']:.3f}  frac_shower_kp={d['shower_kp']/d['pts']:.3f}")
for k, v in res.items():
    v = np.asarray(v, float)
    if k.endswith("cm"): print(f"  {k:28s} median={np.median(v):.2f} p90={np.percentile(v,90):.2f} n={len(v)}")
    else: print(f"  {k:28s} frac={v.mean():.3f} n={len(v)}")
