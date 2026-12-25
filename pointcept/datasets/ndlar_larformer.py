"""
NDLArLArFormerDataset: LArFormer input pipeline for the DUNE 2x2 (compact point files, one sample = one spill).

Emits the per-event dict of ``LArFormerDataset`` (pointcept/datasets/larformer.py) so ``larformer_collate``, the
``LArFormer`` model, its losses and ``LArFormerSlicerEvaluator`` work unchanged. Differences from MicroBooNE:

* no deghosting stage and no LArMatch score: every hit is kept (``lm_score`` = 1, ``hasmatch`` = 1,
  ``wire`` = 0, ``ssnet_label`` = -1 are neutral fillers required by the collate function);
* ``feat`` = (coord_norm, log-strength), 4 channels, built exactly like the Sonata pretraining / probe transforms
  (GridSample at ``backbone_grid_size_cm`` -> NormalizeCoord(center, scale) -> LogTransform(min 1, max 1000) ->
  CenterShift over x, y, z), so a frozen 2x2 Sonata encoder sees the input distribution it was trained on;
* ``gt_source="slice"``: one instance per generated interaction that left hits in the spill. In-LAr neutrino
  interactions are class ``slice_class_map[1]`` (default 0, "nu"), interactions outside the LAr (rock muons, hall
  neutrinos) are class ``slice_class_map[2]`` (default 1, "external"). Slices are NOT merged across interactions.

Per-hit truth comes from the frozen definitions written by the converter (``hits.interaction``, ``hits.origin``).

Stage 3 (``gt_source="particle"``, ``sample_unit="nu_slice"``): one sample = ONE in-LAr neutrino interaction of a
spill, the input restricted to that interaction's hits (the true slice, "oracle" Stage 2). Instances are the visible
particles of the converter's particle table (``hits.particle`` -> ``part``; showers and sub-threshold daughters are
already merged into their visible ancestor there), class = ``part.cls`` (0 e, 1 gamma, 2 mu, 3 pi, 4 p,
5 other track), origin = the particle's first visible point (``part.vis_start``). Hits of the interaction that
belong to no visible particle stay in the input with ``particle_class_id`` = -1 and are in no instance.
The CenterShift is recomputed on the slice (the analogue of MicroBooNE's recenter-to-slice).
"""

import os

import numpy as np

from .builder import DATASETS
from .ndlar_points import NDLArPointsDataset

DEFAULT_COORD_SCALE = 129.0 * 3 ** 0.5 / 2.0 / 5.0  # 22.34 cm, as in the 2x2 Sonata recipe


def connected_to(xyz, core, link_cm):
    """(N,) bool: points of ``xyz`` linked to a ``core`` point by steps <= link_cm between points."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(xyz)
    e = cKDTree(xyz).query_pairs(link_cm, output_type="ndarray")
    lab = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n)),
                               directed=False)[1]
    return np.isin(lab, np.unique(lab[core]))


@DATASETS.register_module()
class NDLArLArFormerDataset(NDLArPointsDataset):
    """
    Args (in addition to NDLArPointsDataset's file/list arguments):
        coord_center, coord_scale: NormalizeCoord parameters of the backbone recipe.
        backbone_grid_size_cm: dedup grid of the backbone (first hit per cell is kept).
        gt_source: "slice" (one instance per interaction), "particle" (one per visible particle) or "none".
        sample_unit: "spill" (default) or "nu_slice" (one sample per in-LAr nu interaction, input = its hits).
        min_nu_slice_hits: nu_slice samples need at least this many hits (before dedup) in the interaction.
        min_particle_hits: particles with fewer hits (after dedup) are not instances.
        nu_paste_prob: (spill samples, training) probability of adding ONE in-LAr nu interaction taken from another
            spill of the file list ("copy-paste"): its hits are appended at their original detector position as a
            new nu slice. Donor hits that fall in a 0.45 cm cell already occupied by a host hit are dropped; a donor
            losing more than ``nu_paste_max_overlap`` of its hits is redrawn (up to 3 tries). Overlaps are rare:
            98 % of random pairs share no cell.
        particle_origin_kind: "nearest_hit" (default: the particle's hit closest to its first true energy deposit
            ``part.vis_start``) or "vis_start" (the deposit itself). For tracks the two agree within a hit spacing;
            for showers the first deposit leaves no hit within 10 cm in about half of the cases (sub-threshold
            first deposits), so the raw point is not a visible start.
        clean_track_instances: (Stage 3) take merged low-energy daughters out of the track-class instances (mu, pi, p,
            other). The hits of the particle's own Geant4 trajectory are always kept, also across module gaps; other
            hits are kept only if a chain of the instance's hits with steps <= ``clean_link_cm`` connects them to it.
            An instance without any hit of its own trajectory (mostly neutrons relabelled as protons, whose hits are
            scattered recoils below the visibility threshold) is dropped. Removed hits stay in the input and belong
            to no instance, like other sub-threshold deposits. e / gamma instances are not changed.
        slice_class_map: hit ``origin`` (1 in-LAr nu, 2 external) -> class slot.
        slice_origin_kind: "vertex" (interaction vertex, may lie outside the detector) or "centroid".
        min_slice_hits: interactions with fewer hits (after dedup) are not instances; their hits get slice_id -1.
        max_spacepoints: random subsample above this many hits (None = keep all).
        flip_p: per-axis probability of a mirror flip about the spill's box centre (train augmentation).
        strength_log_min_val / strength_log_max_val: LogTransform parameters.
    """

    def __init__(self, split="train", data_root="data/2x2", data_list_file=None,
                 coord_center=(0.0, 0.0, 0.0), coord_scale=DEFAULT_COORD_SCALE, backbone_grid_size_cm=0.3,
                 gt_source="slice", slice_class_map=None, slice_origin_kind="vertex", min_slice_hits=1,
                 max_spacepoints=None, flip_p=0.0, strength_log_min_val=1.0, strength_log_max_val=1000.0,
                 min_hits=50, strength_key="Q", strength_clip_min=None, loop=1,
                 sample_unit="spill", min_nu_slice_hits=20, min_particle_hits=3,
                 particle_origin_kind="nearest_hit", nu_paste_prob=0.0, nu_paste_max_overlap=0.02,
                 emit_keypoints=False, keypoint_sigma_cm=3.0, keypoint_score_threshold=0.01,
                 keypoint_snap=True, keypoint_min_hits=3,
                 clean_track_instances=False, clean_link_cm=3.0, **kwargs):
        self.clean_track_instances = bool(clean_track_instances)
        self.clean_link_cm = float(clean_link_cm)
        # Stage 4: per-hit keypoint proximity scores from the file's `kp` table (6 types: nu_vertex, track_start,
        # track_end, shower, michel, delta). keypoint_snap moves every particle-owned keypoint onto the nearest kept
        # hit of its owner (the "visible" point); the nu vertex keeps its true position. Owners with fewer than
        # keypoint_min_hits kept hits contribute no keypoint.
        self.emit_keypoints = bool(emit_keypoints)
        self.keypoint_sigma_cm = float(keypoint_sigma_cm)
        self.keypoint_score_threshold = float(keypoint_score_threshold)
        self.keypoint_snap = bool(keypoint_snap)
        self.keypoint_min_hits = int(keypoint_min_hits)
        self.nu_paste_prob = float(nu_paste_prob)
        self.nu_paste_max_overlap = float(nu_paste_max_overlap)
        self.nu_donors = None
        assert not (self.nu_paste_prob > 0 and sample_unit != "spill"), "nu_paste_prob needs sample_unit='spill'"
        assert particle_origin_kind in ("nearest_hit", "vis_start"), particle_origin_kind
        self.particle_origin_kind = particle_origin_kind
        assert gt_source in ("slice", "particle", "none"), gt_source
        assert sample_unit in ("spill", "nu_slice"), sample_unit
        self.sample_unit = sample_unit
        self.min_nu_slice_hits = int(min_nu_slice_hits)
        self.min_particle_hits = int(min_particle_hits)
        self.sample_inter = None  # per data_list entry: the spill-local interaction index (nu_slice samples)
        assert slice_origin_kind in ("vertex", "centroid"), slice_origin_kind
        self.lf_center = np.asarray(coord_center, np.float32)
        self.lf_scale = float(coord_scale)
        self.backbone_grid_size_cm = float(backbone_grid_size_cm)
        self.gt_source = gt_source
        self.slice_class_map = dict(slice_class_map) if slice_class_map is not None else {1: 0, 2: 1}
        self.slice_origin_kind = slice_origin_kind
        self.min_slice_hits = int(min_slice_hits)
        self.max_spacepoints = max_spacepoints
        self.hit_filter = None  # optional callable (idx, pos_cm (N,3)) -> bool mask, set by evaluation tools
        self.flip_p = float(flip_p)
        self.log_min = float(strength_log_min_val)
        self.log_max = float(strength_log_max_val)
        kwargs.pop("transform", None)
        super().__init__(split=split, data_root=data_root, data_list_file=data_list_file, min_hits=min_hits,
                         strength_key=strength_key, strength_clip_min=strength_clip_min, label_mode="sem8",
                         other_as_ignore=False, transform=None, loop=loop, **kwargs)

    def __getitem__(self, idx):
        return self.get_data(idx)

    def get_data_list(self):
        out = super().get_data_list()
        import h5py
        if self.nu_paste_prob > 0:  # donor table: every in-LAr nu interaction with enough hits
            don = []
            for path in sorted({p for p, _ in out}):
                with h5py.File(path, "r") as g:
                    sp, it = g["spill"][:], g["inter"][:]
                for si in range(len(sp)):
                    a, n = int(sp["inter_start"][si]), int(sp["inter_count"][si])
                    loc = it[a:a + n]
                    don += [(path, si, int(k)) for k in
                            np.nonzero(loc["in_lar"] & (loc["n_hits"] >= max(self.min_slice_hits, 10)))[0]]
            self.nu_donors = don
        if self.sample_unit != "nu_slice":
            return out
        exp, inter_k, cache = [], [], {}
        for path, si in out:
            if path not in cache:
                with h5py.File(path, "r") as g:
                    cache = {path: (g["spill"][:], g["inter"][:])}
            sp, it = cache[path]
            a, n = int(sp["inter_start"][si]), int(sp["inter_count"][si])
            loc = it[a:a + n]
            for k in np.nonzero(loc["in_lar"] & (loc["n_hits"] >= self.min_nu_slice_hits))[0]:
                exp.append((path, si))
                inter_k.append(int(k))
        self.sample_inter = np.asarray(inter_k, np.int64)
        return exp

    def get_data(self, idx):
        path, si = self.data_list[idx % len(self.data_list)]
        d = super().get_data(idx)
        g = self.h5(path)
        s = g["spill"][si]
        inter = self._slice(g, "inter", s)
        traj_idx = self._slice(g, "hit", s)["traj"].astype(np.int64)
        pos = d["coord"].astype(np.float32)
        q = d["strength"][:, 0].astype(np.float32)
        part_idx = d["instance"].astype(np.int64)
        sem8_all = d["segment"].astype(np.int64)
        inter_all = d["interaction"].astype(np.int64)
        origin_all = d["origin"].astype(np.int64)
        # row of each point in the spill's hit table (-1 for pasted hits); emitted as `hit_index` (not collated)
        hit_row = (np.nonzero(~self._slice(g, "hit", s)["is_disabled"])[0] if self.drop_disabled
                   else np.arange(len(pos))).astype(np.int64)
        pasted = {}  # new interaction id -> (vertex xyz, nu pdg)
        if self.nu_paste_prob > 0 and self.nu_donors and np.random.rand() < self.nu_paste_prob:
            cell = 0.45
            host = {tuple(c) for c in np.floor(pos / cell).astype(np.int64).tolist()}
            for _ in range(3):
                dp, dsi, dk = self.nu_donors[np.random.randint(len(self.nu_donors))]
                if dp == path and dsi == si:
                    continue
                gd = self.h5(dp)
                sd = gd["spill"][dsi]
                hd = self._slice(gd, "hit", sd)
                hd = hd[hd["interaction"] == dk]
                dpos = np.stack([hd["x"], hd["y"], hd["z"]], 1).astype(np.float32) * self.coord_scale
                free = np.array([tuple(c) not in host for c in np.floor(dpos / cell).astype(np.int64).tolist()], bool)
                if len(hd) == 0 or 1.0 - free.mean() > self.nu_paste_max_overlap:
                    continue
                hd, dpos = hd[free], dpos[free]
                new_id = int(inter_all.max(initial=-1)) + 1 + len(inter)
                dq = (hd[self.strength_key] / self.strength_scale).astype(np.float32)
                pos = np.concatenate([pos, dpos]); q = np.concatenate([q, dq])
                traj_idx = np.concatenate([traj_idx, np.full(len(hd), -1, np.int64)])
                part_idx = np.concatenate([part_idx, np.full(len(hd), -1, np.int64)])
                sem8_all = np.concatenate([sem8_all, hd["sem8"].astype(np.int64)])
                inter_all = np.concatenate([inter_all, np.full(len(hd), new_id, np.int64)])
                origin_all = np.concatenate([origin_all, np.ones(len(hd), np.int64)])
                hit_row = np.concatenate([hit_row, np.full(len(hd), -1, np.int64)])
                di = self._slice(gd, "inter", sd)[dk]
                pasted[new_id] = (np.asarray(di["xyz"], np.float32), int(di["nu_pdg"]))
                break
        n_unfiltered = len(pos)
        nu_k = -1
        if self.sample_unit == "nu_slice":  # true-slice input: only the hits of this interaction
            nu_k = int(self.sample_inter[idx % len(self.data_list)])
            m = inter_all == nu_k
            pos, q, traj_idx, part_idx = pos[m], q[m], traj_idx[m], part_idx[m]
            sem8_all, inter_all, origin_all, hit_row = sem8_all[m], inter_all[m], origin_all[m], hit_row[m]

        if self.hit_filter is not None:  # external hit selection (e.g. a predicted slice), before the grid dedup
            m = np.asarray(self.hit_filter(idx, pos), bool)
            pos, q, traj_idx, part_idx = pos[m], q[m], traj_idx[m], part_idx[m]
            sem8_all, inter_all, origin_all, hit_row = sem8_all[m], inter_all[m], origin_all[m], hit_row[m]

        # ---- backbone grid dedup (as GridSample: floor(x / grid) - min, one hit per cell)
        gc = np.floor(pos / self.backbone_grid_size_cm).astype(np.int64)
        gc -= gc.min(0)
        _, first = np.unique(gc, axis=0, return_index=True)
        keep = np.sort(first)
        if self.max_spacepoints is not None and len(keep) > self.max_spacepoints:
            keep = np.sort(np.random.choice(keep, int(self.max_spacepoints), replace=False))
        pos, q, gc, traj_idx, part_idx = pos[keep], q[keep], gc[keep], traj_idx[keep], part_idx[keep]
        sem8, inter_id, origin, hit_row = sem8_all[keep], inter_all[keep], origin_all[keep], hit_row[keep]
        n = len(pos)

        # ---- coordinates: NormalizeCoord then CenterShift (x, y, z) as in the pretraining / probe transforms
        cn = (pos - self.lf_center) / self.lf_scale
        shift = (cn.min(0) + cn.max(0)) / 2
        cn = cn - shift
        sign = np.ones(3, np.float32)
        if self.flip_p > 0:
            sign[np.random.rand(3) < self.flip_p] = -1.0
            cn = cn * sign
        cn = cn.astype(np.float32)

        # ---- strength: LogTransform(min_val, max_val, log=True)
        y0, y1 = np.log10(self.log_min), np.log10(self.log_max + self.log_min)
        st = (2 * (np.log10(q + self.log_min) - y0) / (y1 - y0) - 1).astype(np.float32)
        feat = np.concatenate([cn, st[:, None]], 1).astype(np.float32)

        # ---- slices: one instance per interaction with hits
        slice_id = np.full(n, -1, np.int64)
        gt = []
        if self.gt_source == "slice":
            ids, counts = np.unique(inter_id[inter_id >= 0], return_counts=True)
            for k, c in zip(ids, counts):
                if c < self.min_slice_hits:
                    continue
                ti = np.nonzero(inter_id == k)[0].astype(np.int64)
                # origin of the interaction's hits (1 in-LAr nu, 2 external); the converter sets one value per vertex
                o = int(np.bincount(origin[ti], minlength=3)[1:].argmax()) + 1
                vtx, nu_pdg = pasted[int(k)] if int(k) in pasted else (np.asarray(inter["xyz"][k], np.float32),
                                                                       int(inter["nu_pdg"][k]))
                if self.slice_origin_kind == "centroid":
                    oc = cn[ti].mean(0)
                else:
                    oc = ((vtx - self.lf_center) / self.lf_scale - shift) * sign
                slice_id[ti] = int(k)
                gt.append(dict(primary_trackid=int(k), primary_origin=o, pid=nu_pdg,
                               origin_type=int(self.slice_class_map.get(o, o)),
                               origin_coord_norm=np.asarray(oc, np.float32), truth_indices=ti,
                               n_truth_points=int(c)))
        # per-hit origin label for the per-level class heads: 0 none, 1 in-LAr nu, 2 external (dropped slices -> 0)
        origin_label = np.where(slice_id >= 0, origin, 0).astype(np.int64) if self.gt_source == "slice" else origin

        # ---- particles: one instance per visible particle (Stage 3)
        particle_class_id = np.full(n, -1, np.int64)
        if self.gt_source == "particle":
            part = self._slice(g, "part", s)
            ids, counts = np.unique(part_idx[part_idx >= 0], return_counts=True)
            for k, c in zip(ids, counts):
                if c < self.min_particle_hits or (nu_k >= 0 and int(part["interaction"][k]) != nu_k):
                    continue
                ti = np.nonzero(part_idx == k)[0].astype(np.int64)
                cls = int(part["cls"][k])
                if self.clean_track_instances and cls >= 2:
                    own = traj_idx[ti] == int(part["root_traj"][k])
                    if not own.any():
                        continue
                    if not own.all():
                        ti = ti[own | connected_to(pos[ti], own, self.clean_link_cm)]
                    c = len(ti)
                    if c < self.min_particle_hits:
                        continue
                true_start_cm = np.asarray(part["vis_start"][k], np.float32)
                start_cm = true_start_cm
                if self.particle_origin_kind == "nearest_hit" or not np.isfinite(true_start_cm).all():
                    ref = true_start_cm if np.isfinite(true_start_cm).all() else np.asarray(part["start_pos"][k],
                                                                                           np.float32)
                    start_cm = pos[ti[np.argmin(((pos[ti] - ref) ** 2).sum(1))]]
                # tracks: prefer the hits of the root trajectory itself for the two ends
                root_hits = ti[traj_idx[ti] == int(part["root_traj"][k])] if cls >= 2 else ti
                has_root = len(root_hits) > 0
                if cls >= 2 and has_root and self.particle_origin_kind == "nearest_hit" \
                        and np.isfinite(true_start_cm).all():
                    start_cm = pos[root_hits[np.argmin(((pos[root_hits] - true_start_cm) ** 2).sum(1))]]
                oc = ((start_cm - self.lf_center) / self.lf_scale - shift) * sign
                # far end of the visible particle (own hit nearest the true visible end); equals the start
                # when the end is unknown
                true_end_cm = np.asarray(part["vis_end"][k], np.float32)
                eh = root_hits if has_root else ti
                end_cm = (pos[eh[np.argmin(((pos[eh] - true_end_cm) ** 2).sum(1))]]
                          if np.isfinite(true_end_cm).all() else start_cm)
                ec = ((end_cm - self.lf_center) / self.lf_scale - shift) * sign
                slice_id[ti] = int(k)
                particle_class_id[ti] = cls
                gt.append(dict(primary_trackid=int(k), pid=int(part["pdg"][k]), pid_raw=int(part["pdg_raw"][k]),
                               origin_type=cls, class_id=cls, origin_coord_norm=np.asarray(oc, np.float32),
                               origin_cm=start_cm, origin_cm_truth=true_start_cm, ke_mev=float(part["KE"][k]),
                               end_coord_norm=np.asarray(ec, np.float32), end_cm=end_cm,
                               interaction=int(part["interaction"][k]),
                               start_coord_norm=np.asarray(oc, np.float32), has_start=True,
                               has_end=bool(cls >= 2 and has_root and np.isfinite(true_end_cm).all()),
                               has_root_hits=bool(has_root),
                               truth_indices=ti,
                               n_truth_points=int(c)))

        kp_out = {}
        if self.emit_keypoints:
            from lartpc.data_prep.labels.keypoint_labels import compute_kpscores
            kp = self._slice(g, "kp", s)
            if nu_k >= 0:
                kp = kp[kp["interaction"] == nu_k]
            em_hit = None
            kpos, ktype, kpart, ktrue = [], [], [], []
            for r in kp:
                t, p0 = int(r["type"]), np.asarray(r["pos"], np.float32)
                if not np.isfinite(p0).all():
                    continue
                if t == 0:
                    own = None
                    if not (inter_id == int(r["interaction"])).any():
                        continue
                elif t in (1, 2):
                    # track ends: hits of the root trajectory itself. Instances whose root left no hits (their
                    # hits come from merged sub-threshold daughters) have no meaningful start / end.
                    own = np.nonzero((part_idx == int(r["particle"])) & (traj_idx == int(r["traj"])))[0]
                    if len(own) == 0:
                        continue
                elif t == 3:
                    own = np.nonzero(part_idx == int(r["particle"]))[0]
                else:
                    if em_hit is None:
                        em = self._slice(g, "traj", s)["em_root"].astype(np.int64)
                        em_hit = np.where(traj_idx >= 0, em[np.clip(traj_idx, 0, max(len(em) - 1, 0))], -1) \
                            if len(em) else np.full(n, -1, np.int64)
                    own = np.nonzero(em_hit == int(r["traj"]))[0]
                if own is not None:
                    if t >= 3 and len(own) < self.keypoint_min_hits:
                        continue
                    if self.keypoint_snap:
                        p1 = pos[own[np.argmin(((pos[own] - p0) ** 2).sum(1))]]
                    else:
                        p1 = p0
                else:
                    p1 = p0
                kpos.append(p1); ktype.append(t); kpart.append(int(r["particle"])); ktrue.append(p0)
            kpos = np.asarray(kpos, np.float32).reshape(-1, 3)
            ktrue = np.asarray(ktrue, np.float32).reshape(-1, 3)
            ktype = np.asarray(ktype, np.int64)
            sc, off = compute_kpscores(pos, kpos, ktype, sigma_cm=self.keypoint_sigma_cm,
                                       score_threshold=self.keypoint_score_threshold, n_types=6, return_offsets=True)
            to_norm = lambda x: (((x - self.lf_center) / self.lf_scale - shift) * sign).astype(np.float32)  # noqa: E731
            kp_out = dict(kpscores=sc.astype(np.float32), kpoffsets=(off / self.lf_scale * sign).astype(np.float32),
                          mckeypoints_pos_norm=to_norm(kpos) if len(kpos) else np.zeros((0, 3), np.float32),
                          mckeypoints_startpos_norm=to_norm(ktrue) if len(kpos) else np.zeros((0, 3), np.float32),
                          mckeypoints_pos_cm=kpos, mckeypoints_truepos_cm=ktrue,
                          mckeypoints_type=ktype, mckeypoints_trackid=np.asarray(kpart, np.int64),
                          mckeypoints_pid=np.zeros(len(ktype), np.int64),
                          nu_vertex_coord_norm=(to_norm(kpos[ktype == 0]) if (ktype == 0).any()
                                                else np.zeros((0, 3), np.float32)))

        name = os.path.basename(path).replace(".points.h5", "")
        try:
            run = int(name.split(".")[-1])
        except ValueError:
            run = -1
        return dict(
            coord=pos, coord_norm=cn, grid_coord=gc, feat=feat,
            lm_score=np.ones(n, np.float32), wire=np.zeros((n, 3), np.float32),
            trackid=traj_idx, pid=sem8, origin_label=origin_label,
            hasmatch=np.ones(n, np.int64), ssnet_label=np.full(n, -1, np.int64), slice_id=slice_id,
            particle_class_id=particle_class_id,
            gt_instances=gt, n_gt_instances=len(gt), n_spacepoints=int(n),
            n_spacepoints_unfiltered=int(n_unfiltered), lm_score_threshold=0.0,
            run=run, subrun=0, event=int(si), hit_index=hit_row, interaction=inter_id,
            name=f"{name}_sp{int(si):05d}" + (f"_nu{nu_k}" if nu_k >= 0 else ""),
            **kp_out,
        )
