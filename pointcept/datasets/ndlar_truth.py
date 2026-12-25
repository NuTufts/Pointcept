"""
Per-spill truth tables and labels for DUNE 2x2 / ND-LAr ndlar_flow files.

Pure numpy (no torch, no h5py). Used by ``tools/dune2x2/convert_flow_to_points.py``
to write the compact point files read by ``NDLArPointsDataset``. All label
definitions live here so every stage (SSL probes, slicer, particle, keypoint)
uses the same truth. Format of the output: docs/reference/DUNE2x2_Points_Format.md.

Inputs are whole-file numpy structured arrays (trajectories, segments,
interactions) plus, per spill, the per-hit trajectory row of the dominant
segment (see NDLArFlowReader.hit_truth).

Definitions (defaults in LABEL_DEFAULTS, written into the output attrs):

* Trajectory key inside a spill: (vertex_id, traj_id); ``parent_id`` refers to
  ``traj_id`` of the same vertex. ``parent`` below is a spill-local index.
* KE = E_start - m, m = sqrt(E_start^2 - |p_start|^2) (works for productions
  without the KE_start field).
* EM root: walk up while the trajectory AND its parent are e+-/gamma. A shower
  is everything below its EM root.
* sem8 (MicroBooNE ssnet-like taxonomy, per trajectory, applied to its hits):
    0 electron, 1 muon, 2 pion, 3 proton (incl. neutron), 4 gamma, 5 michel,
    6 delta, 7 led (low-energy deposit), 8 other (kaons, nuclei, hyperons, ...)
  For e+-/gamma the class comes from the EM root r:
    michel  r is e+-, parent is mu+-, and r was created by decay
            (G4 process type 6) or, if the process code is invalid, starts
            within ``michel_max_dist_cm`` of the muon end point;
    delta   r is e+-, parent is not EM, created by ionisation (type 2, sub 2);
    led     KE(r) < ``led_ke_MeV``;
    gamma / electron by the pdg of r.
* Particle instances (Stage-3 style, for every interaction, not only nu):
  a trajectory is *visible* if |pdg| is not in NEVER_VISIBLE, KE >= the
  per-pdg threshold (same table as MicroBooNE, lartpc/data_prep/labels/
  slice_labels.py) and it is not an EM daughter of an EM parent. A
  non-visible trajectory joins its nearest visible ancestor; with none it
  gets -1. Neutron instances are relabelled to proton (as on MicroBooNE).
* Keypoint types (lartpc/data_prep/labels/keypoint_labels.py):
    0 nu_vertex (in-LAr vertex with >= 1 hit), 1 track_start, 2 track_end
    (track-class instances, root trajectory's first / last segment),
    3 shower (e/gamma instances, earliest segment of the instance),
    4 michel, 5 delta (earliest segment of the EM group, with >= 1 hit).
"""

import numpy as np

EM_PDGS = (11, 22)
SEM8_NAMES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led", "other"]
PART_CLASS_NAMES = ["electron", "gamma", "muon", "pion", "proton", "other_track"]
PART_CLASS_MAP = {11: 0, 22: 1, 13: 2, 211: 3, 2212: 4}
PART_OTHER_CLASS = 5
TRACK_CLASSES = (2, 3, 4, 5)
SHOWER_CLASSES = (0, 1)
KP_NAMES = ["nu_vertex", "track_start", "track_end", "shower", "michel", "delta"]

# Same visibility thresholds as the MicroBooNE Stage-3 labels (copied, not
# imported, so this module stays importable without the lartpc package).
PARTICLE_KE_THRESH_MeV = {11: 10.0, 22: 10.0, 13: 30.0, 211: 30.0, 2212: 60.0,
                          2112: 60.0, 321: 60.0}
PARTICLE_OTHER_KE_THRESH_MeV = 60.0
NEVER_VISIBLE_PDGS = (111, 130, 310, 12, 14, 16)
PDG_RELABEL = {2112: 2212, -2112: -2212}

LABEL_DEFAULTS = dict(
    led_ke_MeV=5.0,
    michel_max_dist_cm=0.5,
    ke_thresholds=PARTICLE_KE_THRESH_MeV,
    other_ke_threshold=PARTICLE_OTHER_KE_THRESH_MeV,
    never_visible=NEVER_VISIBLE_PDGS,
)

TRAJ_DTYPE = np.dtype([
    ("file_traj_id", "i8"), ("vertex_id", "i8"), ("traj_id", "i8"), ("parent", "i4"),
    ("pdg", "i4"), ("KE", "f4"), ("xyz_start", "f4", 3), ("xyz_end", "f4", 3),
    ("t_start", "f8"), ("t_end", "f8"), ("vis_start", "f4", 3), ("vis_end", "f4", 3),
    ("edep", "f4"), ("n_seg", "i4"), ("n_hits", "i4"), ("interaction", "i4"),
    ("em_root", "i4"), ("sem8", "i1"), ("particle", "i4"),
    ("start_process", "i4"), ("start_subprocess", "i4"), ("end_process", "i4"),
])
INTER_DTYPE = np.dtype([
    ("vertex_id", "i8"), ("xyz", "f4", 3), ("t", "f8"), ("in_lar", "?"), ("isCC", "?"),
    ("nu_pdg", "i4"), ("Enu", "f4"), ("reaction", "i4"), ("target", "i4"),
    ("lep_pdg", "i4"), ("Elep", "f4"), ("n_hits", "i4"),
])
PART_DTYPE = np.dtype([
    ("root_traj", "i4"), ("pdg", "i4"), ("pdg_raw", "i4"), ("cls", "i1"), ("KE", "f4"),
    ("start_pos", "f4", 3), ("vis_start", "f4", 3), ("vis_end", "f4", 3),
    ("interaction", "i4"), ("origin", "i1"), ("n_hits", "i4"), ("sumQ", "f4"),
])
KP_DTYPE = np.dtype([
    ("pos", "f4", 3), ("type", "i1"), ("particle", "i4"), ("traj", "i4"),
    ("interaction", "i4"), ("n_hits", "i4"),
])


def _kinetic_energy(traj):
    E = traj["E_start"].astype(np.float64)
    p2 = (traj["pxyz_start"].astype(np.float64) ** 2).sum(1)
    m = np.sqrt(np.clip(E * E - p2, 0, None))
    return (E - m).astype(np.float32)


def _parents(traj):
    key = {(int(v), int(t)): i for i, (v, t) in enumerate(zip(traj["vertex_id"], traj["traj_id"]))}
    par = np.full(len(traj), -1, np.int32)
    for i, (v, p) in enumerate(zip(traj["vertex_id"], traj["parent_id"])):
        if p >= 0:
            par[i] = key.get((int(v), int(p)), -1)
    return par


def _em_roots(apdg, parent):
    is_em = np.isin(apdg, EM_PDGS)
    root = np.arange(len(apdg), dtype=np.int32)
    for i in range(len(apdg)):
        if not is_em[i]:
            continue
        r = i
        guard = 0
        while parent[r] >= 0 and is_em[parent[r]] and guard < 10000:
            r = parent[r]
            guard += 1
        root[i] = r
    return root


def _group_extremes(group, t_first, xyz_first, t_last, xyz_last, n_groups):
    """Per group: xyz of the earliest-start and latest-end member rows."""
    first = np.full((n_groups, 3), np.nan, np.float32)
    last = np.full((n_groups, 3), np.nan, np.float32)
    ok = group >= 0
    if not ok.any():
        return first, last
    g = group[ok]
    o = np.lexsort((t_first[ok], g))           # by group, then time
    gs = g[o]
    starts = np.r_[0, np.nonzero(np.diff(gs))[0] + 1]
    first[gs[starts]] = xyz_first[ok][o[starts]]
    o = np.lexsort((-t_last[ok], g))
    gs = g[o]
    starts = np.r_[0, np.nonzero(np.diff(gs))[0] + 1]
    last[gs[starts]] = xyz_last[ok][o[starts]]
    return first, last


def build_spill_truth(traj, segs, seg_traj_local, inter, lar_bounds, hit_traj_local,
                      hit_q, params=None):
    """Truth tables and per-hit labels for one spill.

    Args:
        traj: structured array of the spill's mc_truth/trajectories rows.
        segs: the spill's mc_truth/segments rows.
        seg_traj_local: (S,) index into ``traj`` for each segment (-1 unknown).
        inter: the spill's mc_truth/interactions rows.
        lar_bounds: (2,3) LAr active-volume bounds (cm).
        hit_traj_local: (N,) index into ``traj`` of each hit's dominant
            segment's trajectory (-1 = no truth).
        hit_q: (N,) hit charge (for per-particle sums).
        params: overrides of LABEL_DEFAULTS.
    Returns:
        dict(traj=TRAJ_DTYPE, inter=INTER_DTYPE, part=PART_DTYPE, kp=KP_DTYPE,
             hit=dict(sem8, particle, interaction, origin)).
    """
    p = dict(LABEL_DEFAULTS)
    if params:
        p.update(params)
    nT, nH = len(traj), len(hit_traj_local)
    hit_traj_local = np.asarray(hit_traj_local)
    hok = hit_traj_local >= 0

    # ---- interactions
    T = np.zeros(nT, TRAJ_DTYPE)
    I = np.zeros(len(inter), INTER_DTYPE)
    if len(inter):
        if "x_vert" in inter.dtype.names:
            vxyz = np.stack([inter["x_vert"], inter["y_vert"], inter["z_vert"]], 1)
            vt = inter["t_vert"]
        else:  # MiniRun6 layout: one (x, y, z, t) 'vertex' field
            vxyz, vt = inter["vertex"][:, :3], inter["vertex"][:, 3]
        I["vertex_id"] = inter["vertex_id"]
        I["xyz"] = vxyz
        I["t"] = vt
        I["in_lar"] = np.all((vxyz >= lar_bounds[0]) & (vxyz <= lar_bounds[1]), 1)
        for name in ("isCC", "nu_pdg", "Enu", "reaction", "target", "lep_pdg", "Elep"):
            if name in inter.dtype.names:
                I[name] = inter[name]
    vmap = {int(v): i for i, v in enumerate(I["vertex_id"])}

    # ---- trajectories
    if nT:
        T["file_traj_id"] = traj["file_traj_id"]
        T["vertex_id"] = traj["vertex_id"]
        T["traj_id"] = traj["traj_id"]
        T["pdg"] = traj["pdg_id"]
        T["KE"] = _kinetic_energy(traj)
        T["xyz_start"] = traj["xyz_start"]
        T["xyz_end"] = traj["xyz_end"]
        T["t_start"] = traj["t_start"]
        T["t_end"] = traj["t_end"]
        for k in ("start_process", "start_subprocess", "end_process"):
            T[k] = traj[k]
        T["parent"] = _parents(traj)
        T["interaction"] = [vmap.get(int(v), -1) for v in traj["vertex_id"]]
    apdg = np.abs(T["pdg"])
    parent = T["parent"]

    # segments: per-trajectory visible extent and deposited energy
    sok = seg_traj_local >= 0
    # Order segments by the TRUE particle time (t0_*). In larnd-sim output the segments' t_start / t_end are the
    # drift-arrival times, so ordering by them returns the ends nearest / farthest from the anode instead of the
    # particle's start and end (converter <= 1.0 did this: start and end were swapped at random).
    names = segs.dtype.names or ()
    s_t0 = segs["t0_start" if "t0_start" in names else "t_start"].astype(np.float64)
    s_t1 = segs["t0_end" if "t0_end" in names else "t_end"].astype(np.float64)
    # a segment can be stored end-first; take its earlier end as the start
    swap = s_t1 < s_t0
    s_a = np.stack([segs["x_start"], segs["y_start"], segs["z_start"]], 1).astype(np.float32)
    s_b = np.stack([segs["x_end"], segs["y_end"], segs["z_end"]], 1).astype(np.float32)
    if swap.any():
        s_a[swap], s_b[swap] = s_b[swap].copy(), s_a[swap].copy()
        s_t0[swap], s_t1[swap] = s_t1[swap].copy(), s_t0[swap].copy()
    vs, ve = _group_extremes(np.where(sok, seg_traj_local, -1), s_t0, s_a, s_t1, s_b, nT)
    T["vis_start"], T["vis_end"] = vs, ve
    if nT:
        T["edep"] = np.bincount(seg_traj_local[sok], weights=segs["dE"][sok], minlength=nT)
        T["n_seg"] = np.bincount(seg_traj_local[sok], minlength=nT)
        T["n_hits"] = np.bincount(hit_traj_local[hok], minlength=nT)

    # ---- EM roots and sem8
    em_root = _em_roots(apdg, parent)
    T["em_root"] = em_root
    sem8 = np.full(nT, 8, np.int8)
    sem8[apdg == 13] = 1
    sem8[apdg == 211] = 2
    sem8[(apdg == 2212) | (apdg == 2112)] = 3
    em_root_cls = {}
    for i in np.nonzero(np.isin(apdg, EM_PDGS))[0]:
        r = int(em_root[i])
        if r not in em_root_cls:
            rp = int(parent[r])
            proc_ok = 0 <= T["start_process"][r] <= 10
            c = 4 if apdg[r] == 22 else 0
            if apdg[r] == 11 and rp >= 0 and apdg[rp] == 13 and (
                    (proc_ok and T["start_process"][r] == 6) or (not proc_ok and np.linalg.norm(
                        T["xyz_start"][r] - T["xyz_end"][rp]) < p["michel_max_dist_cm"])):
                c = 5
            elif apdg[r] == 11 and rp >= 0 and apdg[rp] not in EM_PDGS and proc_ok and \
                    T["start_process"][r] == 2 and T["start_subprocess"][r] == 2:
                c = 6
            elif T["KE"][r] < p["led_ke_MeV"]:
                c = 7
            em_root_cls[r] = c
        sem8[i] = em_root_cls[r]
    T["sem8"] = sem8

    # ---- particle instances
    thr = p["ke_thresholds"]
    is_em = np.isin(apdg, EM_PDGS)
    visible = np.zeros(nT, bool)
    for i in range(nT):
        a = int(apdg[i])
        if a in p["never_visible"] or a > 1000000000:
            continue
        if is_em[i] and parent[i] >= 0 and is_em[parent[i]]:
            continue
        visible[i] = T["KE"][i] >= thr.get(a, p["other_ke_threshold"])
    part_of = np.full(nT, -2, np.int32)

    def walk(i):
        seen = []
        while True:
            if part_of[i] != -2:
                root = part_of[i]
                break
            seen.append(i)
            if visible[i]:
                root = i
                break
            if parent[i] < 0:
                root = -1
                break
            i = parent[i]
        for s in seen:
            part_of[s] = root
        return root

    for i in range(nT):
        if part_of[i] == -2:
            walk(i)
    roots = np.unique(part_of[part_of >= 0])
    # keep instances with at least one hit
    hit_root = np.where(hok, part_of[np.clip(hit_traj_local, 0, None)], -1)
    roots = roots[np.isin(roots, hit_root)]
    ridx = np.full(nT, -1, np.int32)
    ridx[roots] = np.arange(len(roots))
    T["particle"] = np.where(part_of >= 0, ridx[np.clip(part_of, 0, None)], -1)

    hit_particle = np.where(hok, T["particle"][np.clip(hit_traj_local, 0, None)], -1).astype(np.int32)
    P = np.zeros(len(roots), PART_DTYPE)
    if len(roots):
        P["root_traj"] = roots
        P["pdg_raw"] = T["pdg"][roots]
        P["pdg"] = [PDG_RELABEL.get(int(x), int(x)) for x in T["pdg"][roots]]
        P["cls"] = [PART_CLASS_MAP.get(abs(int(x)), PART_OTHER_CLASS) for x in P["pdg"]]
        P["KE"] = T["KE"][roots]
        P["start_pos"] = T["xyz_start"][roots]
        P["interaction"] = T["interaction"][roots]
        P["n_hits"] = np.bincount(hit_particle[hit_particle >= 0], minlength=len(roots))
        P["sumQ"] = np.bincount(hit_particle[hit_particle >= 0],
                                weights=np.asarray(hit_q)[hit_particle >= 0], minlength=len(roots))
        # instance-level extent (all member segments); tracks use the root's own
        seg_part = np.where(sok, T["particle"][np.clip(seg_traj_local, 0, None)], -1)
        ps, pe = _group_extremes(seg_part, s_t0, s_a, s_t1, s_b, len(roots))
        own_s, own_e = T["vis_start"][roots], T["vis_end"][roots]
        is_track = np.isin(P["cls"], TRACK_CLASSES)
        has_own = ~np.isnan(own_s[:, 0])
        use_own = is_track & has_own
        P["vis_start"] = np.where(use_own[:, None], own_s, ps)
        P["vis_end"] = np.where(use_own[:, None], own_e, pe)
        inter_in = I["in_lar"][np.clip(P["interaction"], 0, None)] if len(I) else np.zeros(len(roots), bool)
        P["origin"] = np.where(P["interaction"] >= 0, np.where(inter_in, 1, 2), 0)

    # ---- per-hit labels
    hit_sem8 = np.where(hok, T["sem8"][np.clip(hit_traj_local, 0, None)], -1).astype(np.int8)
    hit_inter = np.where(hok, T["interaction"][np.clip(hit_traj_local, 0, None)], -1).astype(np.int32)
    in_lar_i = I["in_lar"] if len(I) else np.zeros(0, bool)
    hit_origin = np.where(hit_inter >= 0, np.where(in_lar_i[np.clip(hit_inter, 0, None)]
                                                   if len(I) else False, 1, 2), 0).astype(np.int8)
    if len(I):
        I["n_hits"] = np.bincount(hit_inter[hit_inter >= 0], minlength=len(I))

    # ---- keypoints
    kps = []
    for k in np.nonzero(I["in_lar"] & (I["n_hits"] > 0))[0]:
        kps.append((I["xyz"][k], 0, -1, -1, k, I["n_hits"][k]))
    for j in range(len(P)):
        if np.isnan(P["vis_start"][j, 0]):
            continue
        if P["cls"][j] in TRACK_CLASSES:
            kps.append((P["vis_start"][j], 1, j, P["root_traj"][j], P["interaction"][j], P["n_hits"][j]))
            kps.append((P["vis_end"][j], 2, j, P["root_traj"][j], P["interaction"][j], P["n_hits"][j]))
        else:
            kps.append((P["vis_start"][j], 3, j, P["root_traj"][j], P["interaction"][j], P["n_hits"][j]))
    # michel / delta EM groups
    seg_emroot = np.where(sok, em_root[np.clip(seg_traj_local, 0, None)], -1)
    eg_s, _ = _group_extremes(seg_emroot, s_t0, s_a, s_t1, s_b, nT)
    hit_emroot = np.where(hok, em_root[np.clip(hit_traj_local, 0, None)], -1)
    n_hits_em = np.bincount(hit_emroot[hit_emroot >= 0], minlength=nT) if nT else np.zeros(0, int)
    for r, c in em_root_cls.items():
        if c in (5, 6) and n_hits_em[r] > 0 and not np.isnan(eg_s[r, 0]):
            kps.append((eg_s[r], 4 if c == 5 else 5, int(T["particle"][r]), r,
                        int(T["interaction"][r]), int(n_hits_em[r])))
    K = np.zeros(len(kps), KP_DTYPE)
    for n, (pos, t, pj, tr, ii, nh) in enumerate(kps):
        K[n] = (pos, t, pj, tr, ii, nh)

    return dict(traj=T, inter=I, part=P, kp=K,
                hit=dict(sem8=hit_sem8, particle=hit_particle,
                         interaction=hit_inter, origin=hit_origin))
