"""Can an 'arrow of time' (relative position along a particle's trajectory) target be
built from the training HDF5 files?  Joins per-point trackid -> mc_particle_tree start
point and mckeypoints track-start/track-end, per particle class."""
import sys, h5py, numpy as np
from collections import defaultdict
files = [l.strip() for l in open(sys.argv[1]) if l.strip()][: int(sys.argv[2])]
MINPTS = 30
agg = defaultdict(list)
cnt = defaultdict(int)
for path in files:
    with h5py.File(path, "r") as f:
        td = f["/entry_0/triplet_data"]; mc = f["/entry_0/mc_particle_tree"]; kp = f["/entry_0/mckeypoints"]
        pos = td["pos"][:].astype(np.float64); tid = td["trackid"][:]; pid = td["pid"][:]
        hm = td["hasmatch"][:] == 1; orig = td["origin"][:]
        mtid = mc["trackid"][:]; mpid = mc["pid"][:]; msp = mc["start_pos_sce"][:].astype(np.float64); msp0 = mc["start_pos"][:].astype(np.float64)
        ktid = kp["trackid"][:]; ktyp = kp["kptype"][:]; kpos = kp["pos"][:].astype(np.float64)
        mcmap = {t: i for i, t in enumerate(mtid)}
        kstart = {t: kpos[i] for i, t in enumerate(ktid) if ktyp[i] == 1}
        kend = {t: kpos[i] for i, t in enumerate(ktid) if ktyp[i] == 2}
        kshw = {t: kpos[i] for i, t in enumerate(ktid) if ktyp[i] in (3, 4, 5)}
        sel = hm  # true points only (the pretraining pipeline's true_points_only)
        cnt["points_true"] += sel.sum(); cnt["points_all"] += len(sel)
        in_tree = np.array([t in mcmap for t in tid])
        cnt["true_pts_tid_in_tree"] += (sel & in_tree).sum()
        cnt["true_pts_tid0"] += (sel & (tid == 0)).sum()
        for t in np.unique(tid[sel]):
            m = sel & (tid == t)
            if m.sum() < MINPTS or t not in mcmap: continue
            P = pos[m]; ap = abs(int(mpid[mcmap[t]]))
            cls = {13: "muon", 211: "pion", 2212: "proton", 11: "electron", 22: "gamma"}.get(ap, f"pdg{ap}")
            sp = msp[mcmap[t]]
            d0 = np.linalg.norm(P - sp, axis=1)
            # extent along principal axis
            c = P - P.mean(0); u = np.linalg.svd(c, full_matrices=False)[2][0]; proj = c @ u
            L = proj.max() - proj.min()
            agg[(cls, "n_particles")].append(1)
            agg[(cls, "npts")].append(m.sum())
            agg[(cls, "d_start_nearest_cm")].append(d0.min())
            agg[(cls, "extent_cm")].append(L)
            agg[(cls, "has_kp_start")].append(t in kstart); agg[(cls, "has_kp_end")].append(t in kend)
            agg[(cls, "has_kp_shower")].append(t in kshw)
            if t in kshw:
                agg[(cls, "d_kpshower_to_mcstart_cm")].append(np.linalg.norm(kshw[t] - sp))
                agg[(cls, "d_kpshower_nearest_pt_cm")].append(np.linalg.norm(P - kshw[t], axis=1).min())
            if t in kstart and t in kend:
                a, b = kstart[t], kend[t]; ax = b - a; n2 = ax @ ax
                if n2 > 1:
                    s = ((P - a) @ ax) / n2
                    agg[(cls, "s_frac_in_[-0.1,1.1]")].append(((s > -0.1) & (s < 1.1)).mean())
                    agg[(cls, "s_spread")].append(s.max() - s.min())
                    agg[(cls, "d_kpstart_to_mcstart_cm")].append(np.linalg.norm(a - sp))
                    agg[(cls, "kp_len_cm")].append(np.sqrt(n2))
print(f"files={len(files)}  points all={cnt['points_all']}  true(hasmatch)={cnt['points_true']}  "
      f"true pts with trackid in mc tree={cnt['true_pts_tid_in_tree']}  true pts trackid==0={cnt['true_pts_tid0']}")
for cls in ["muon", "pion", "proton", "electron", "gamma"] + sorted({k[0] for k in agg} - {"muon","pion","proton","electron","gamma"}):
    keys = [k for k in agg if k[0] == cls]
    if not keys: continue
    print(f"\n[{cls}] particles(>= {MINPTS} pts) = {len(agg[(cls,'n_particles')])}")
    for k in sorted(keys):
        if k[1] == "n_particles": continue
        v = np.asarray(agg[k], dtype=float)
        if k[1].startswith("has_") or k[1].startswith("s_frac"):
            print(f"   {k[1]:28s} mean={v.mean():.3f}  n={len(v)}")
        else:
            print(f"   {k[1]:28s} median={np.median(v):8.2f}  p10={np.percentile(v,10):8.2f}  p90={np.percentile(v,90):8.2f}  n={len(v)}")
