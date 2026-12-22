"""Tracks, showers and interactions for one 2x2 slice.

Reuses the MicroBooNE LArFormer reco (lartpc/larformer_reco/trajfit): sliding-PCA track fits, the vertex-rooted track
tree, shower trunks and shower attachment. What differs for the 2x2:
  * hits are true 3D pixels: charge is summed directly, with no wire-plane double counting;
  * the gaps between the modules are the dead regions of the fragment stitcher;
  * small instances (down to 3 hits) are kept, because most 2x2 protons are short;
  * range gives the energy only for tracks that stop inside; for the others KE is the visible (calorimetric) energy
    and `exits` is set;
  * the Stage-4 start point orients each track, and is preferred when a track attaches away from the nu vertex.
No flash matching, and no attachment LLR tables (those were fitted on MicroBooNE).
"""
import json
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..trajfit.nu_interaction import build_tracks, reco_interactions, _initial_dir
from ..trajfit.range_momentum import MASS, RangeMomentum
from ..trajfit.shower_trunk import trunk_pca, trunk_vertex_biased
from ..trajfit.trajfit_io import InstanceRecord
from .geometry import in_gap, wall_dist
from .inputs import CLASS_NAMES, SliceInput

NAN3 = np.full(3, np.nan)
CALIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_2x2.json")
_TABLE = {"mu": "muon", "pi": "pion", "p": "proton", "other": "proton"}


@dataclass
class RecoParams:
    min_track_hits: int = 3
    min_shower_hits: int = 3
    d_vertex: float = 12.0        # track end -> vertex, max gap (cm)
    d_perp: float = 4.0
    front_tol: float = 1.5
    merge_radius: float = 3.0
    vertex_order: str = "score"   # "score": try the candidates in score order; "attached": the one attaching most
    snap: bool = False            # move a vertex candidate with no track end nearby (MicroBooNE behaviour)
    snap_radius: float = 30.0
    snap_support_radius: float = 5.0
    shower_mode: str = "greedy"
    shower_d_impact: float = 10.0
    shower_cos_min: float = 0.8
    shower_d_gap: float = 100.0
    max_interactions: int = 3
    exclude_radius: float = 10.0
    min_unassoc_points: int = 15
    seed_score: float = 0.3       # shower-only interactions
    wall_cut: float = 2.0         # a track whose far end is closer than this to an outer face exits (cm)
    use_kp_start: bool = True
    stitch_gap: float = 20.0      # fragment stitching inside one instance: max gap (cm) and end-tangent alignment
    stitch_min_dir: float = -1.0

    def ns(self):
        return SimpleNamespace(
            no_snap=not self.snap, snap_radius=self.snap_radius, snap_support_radius=self.snap_support_radius,
            d_vertex=self.d_vertex, d_perp=self.d_perp, front_tol=self.front_tol, merge_radius=self.merge_radius,
            shower_mode=self.shower_mode, shower_d_impact=self.shower_d_impact, shower_cos_min=self.shower_cos_min,
            shower_d_gap=self.shower_d_gap, shower_gap_touch=3.0, shower_seed_score=self.seed_score,
            attach_llr=None, max_interactions=self.max_interactions, reco_exclude_radius=self.exclude_radius,
            reco_min_unassoc_points=self.min_unassoc_points)


def load_calib(path=CALIB):
    """MeV per ke- by class; {} if the calibration file does not exist."""
    return json.load(open(path))["mev_per_ke"] if os.path.exists(path) else {}


def _record(inst, pos, q):
    c = inst.cls
    return InstanceRecord(
        event_file="", inst_idx=inst.inst_idx, points=pos[inst.hits].astype(np.float32), pred_cls=c,
        pred_cls_name=CLASS_NAMES[c], is_track=c >= 2, pred_start=np.asarray(inst.start, np.float32),
        pred_end=np.asarray(inst.end, np.float32), gt_trackid=-1, has_match=False, iou=0.0,
        gt_start=NAN3.astype(np.float32), gt_end=NAN3.astype(np.float32), truth_cloud=np.zeros((0, 3), np.float32),
        weights=np.clip(q[inst.hits], 0.0, None))


def _short_track(tid, rec):
    """Two-point track from the principal-axis extremes, for instances the fragment fit cannot handle."""
    P = rec.points.astype(np.float64)
    t = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    poly = np.stack([P[t.argmin()], P[t.argmax()]])
    L = float(np.linalg.norm(poly[1] - poly[0]))
    ends = [dict(zip(("pos", "u_in"), _initial_dir(poly, s))) for s in (True, False)]
    return dict(id=tid, inst_idx=rec.inst_idx, cls=rec.pred_cls, cls_name=rec.pred_cls_name, gt_trackid=-1,
                poly=poly, points=rec.points, ends=ends, kinks=np.zeros((0, 3)), truth_cloud=rec.truth_cloud, length=L)


def make_tracks(recs, use_kp_start=True, max_gap=20.0, min_dir=0.3):
    """Fit every track instance and orient it so that ends[0] / poly[0] is the end nearer the Stage-4 start."""
    out = []
    for tid, r in enumerate(recs):
        t = build_tracks([r], seg_cm=3.0, kink_tol=3.0, eps=1.2, max_gap_live=max_gap, min_dir=min_dir, dead_map=in_gap)
        T = t[0] if t and t[0]["length"] > 0 else _short_track(tid, r)
        T["id"] = tid
        s, e = r.pred_start, r.pred_end
        T["kp_oriented"] = False
        if use_kp_start and np.isfinite(s).all():
            a, b = T["ends"][0]["pos"], T["ends"][1]["pos"]
            fwd, bwd = np.linalg.norm(a - s), np.linalg.norm(b - s)
            if np.isfinite(e).all():
                fwd, bwd = fwd + np.linalg.norm(b - e), bwd + np.linalg.norm(a - e)
            if bwd < fwd:
                T["poly"], T["ends"] = T["poly"][::-1].copy(), T["ends"][::-1]
            T["kp_oriented"] = True
        T["pred_start"] = s
        out.append(T)
    return out


def resolve_overlaps(insts, n):
    """Give each hit to one instance: the one with the highest class probability."""
    owner, best = np.full(n, -1), np.full(n, -1.0)
    for j, i in enumerate(insts):
        c = float(i.probs[i.cls]) if len(i.probs) else 1.0
        m = i.hits[c > best[i.hits]]
        owner[m], best[m] = j, c
    return [np.nonzero(owner == j)[0] for j in range(len(insts))]


class Reco:
    def __init__(self, params=None, calib=None):
        self.p = params or RecoParams()
        self.rmom = RangeMomentum()
        self.calib = load_calib() if calib is None else calib

    # ------------------------------------------------------------------ energies
    def _kin(self, cls_name, direction, sumQ, length=None, far=None):
        """Kinetic energy, 4-momentum and method (0 range, 1 calorimetric, 2 calorimetric lower limit)."""
        a = self.calib.get(cls_name, self.calib.get("gamma", np.nan))
        ke_calo = a * sumQ
        ke_range, exits, method = np.nan, False, 1
        mass = 0.0 if cls_name in ("e", "gamma") else MASS.get(cls_name, MASS["p"])
        ke = ke_calo
        if length is not None:
            ke_range = self.rmom.ke(length, _TABLE[cls_name])
            exits = bool(wall_dist(far)[0] < self.p.wall_cut)
            ke, method = (ke_calo, 2) if exits else (ke_range, 0)
            if exits and not np.nan_to_num(ke_calo) > ke_range:
                ke = ke_range                       # the range to the wall is a lower limit too
        E = ke + mass
        pm = np.sqrt(max(E * E - mass * mass, 0.0)) if np.isfinite(E) else np.nan
        d = np.asarray(direction, np.float64)
        return dict(ke=ke, ke_range=ke_range, ke_calo=ke_calo, exits=exits, method=method,
                    p4=np.array([E, *(pm * d)]))

    # ------------------------------------------------------------------ interactions
    def _interactions(self, cands, tracks, showers):
        p, ns = self.p, self.p.ns()
        if p.vertex_order == "attached":
            return reco_interactions(cands, tracks, showers, ns)
        # best-scored candidate first, the next ones only on what is left over. The MicroBooNE order (most attached
        # particles first) moved the first vertex off a good Stage-4 peak on the 2x2.
        ns.max_interactions = 1
        out, lo_t, lo_s = [], tracks, showers
        for c in cands:
            if len(out) >= p.max_interactions or not (lo_t or lo_s):
                break
            if any(np.linalg.norm(c[0] - I["vertex"]) <= p.exclude_radius for I in out):
                continue
            if out and max([len(T["points"]) for T in lo_t] + [r.n_points for r in lo_s]) < p.min_unassoc_points:
                break
            new, t, s = reco_interactions([c], lo_t, lo_s, ns)
            if new:
                out, lo_t, lo_s = out + new, t, s
        return out, lo_t, lo_s

    # ------------------------------------------------------------------ slice
    def __call__(self, S: SliceInput):
        """Returns dict(interactions=[...], particles=[...], vertices=[...]). Every instance yields one particle;
        `interaction` is -1 for the ones attached to nothing."""
        p = self.p
        own = resolve_overlaps(S.insts, len(S.pos))
        inst = {}
        for i, h in zip(S.insts, own):
            if len(h):
                i.hits = h
                inst[i.inst_idx] = i
        recs = [_record(i, S.pos, S.q) for i in inst.values()]
        tr = [r for r in recs if r.is_track and r.n_points >= p.min_track_hits]
        sh = [r for r in recs if not r.is_track and r.n_points >= p.min_shower_hits]
        tracks = make_tracks(tr, p.use_kp_start, p.stitch_gap, p.stitch_min_dir)
        ints, lo_t, lo_s = [], tracks, sh
        if S.vertex_cands and (tracks or sh):
            ints, lo_t, lo_s = self._interactions(S.vertex_cands, tracks, sh)
        parts, verts, inter = [], [], []
        for ii, I in enumerate(ints):
            v0 = len(verts)
            for v in I["res"]["vertices"]:
                verts.append(dict(interaction=ii, pos=np.asarray(v["pos"]), depth=v["depth"],
                                  parent_inst=(tracks[v["parent_track"]]["inst_idx"]
                                               if v["parent_track"] is not None else -1)))
            for T in I["tracks"]:
                at = T["attach"]
                parts.append(self._track(T, S, inst, ii, at["end"], v0 + at["vertex"], at["depth"], at["gap"]))
            for s in I["showers"]:
                if s["attached"]:
                    vid = int(s["cp_id"][1:]) if s["cp_id"].startswith("v") else -1
                    depth = I["res"]["vertices"][vid]["depth"] if vid >= 0 else 1
                    parts.append(self._shower(s["inst"], s["trunk"], S, inst, ii, v0 + vid if vid >= 0 else -1,
                                              depth, s["geom"]["gap"]))
            mine = [q for q in parts if q["interaction"] == ii]
            inter.append(dict(vertex=np.asarray(I["vertex"]), score=I["vtx_score"], n_tracks=len(I["tracks"]),
                              n_showers=len(mine) - len(I["tracks"]),
                              n_primary=sum(q["depth"] == 0 for q in mine),
                              e_vis=float(np.nansum([q["ke"] + (MASS[q["cls_name"]] if q["cls_name"] in ("mu", "pi")
                                                                else 0.0) for q in mine if q["depth"] == 0])),
                              any_exit=any(q["exits"] for q in mine)))
        for T in lo_t:
            parts.append(self._track(T, S, inst, -1, 0, -1, -1, np.nan))
        for r in lo_s:
            P = r.points.astype(np.float64)
            st = r.pred_start if np.isfinite(r.pred_start).all() else P[0]
            parts.append(self._shower(r.inst_idx, trunk_pca(P, np.asarray(st, np.float64)), S, inst, -1, -1, -1,
                                      np.nan))
        return dict(interactions=inter, particles=parts, vertices=verts)

    def _track(self, T, S, inst, ii, end, vtx, depth, gap):
        i = inst[T["inst_idx"]]
        poly = np.asarray(T["poly"], np.float64)
        poly = poly[::-1] if end == 1 else poly
        d = T["ends"][end]["u_in"]
        sumQ = float(S.q[i.hits].sum())
        k = self._kin(T["cls_name"], d, sumQ, T["length"], poly[-1])
        return dict(kind=0, inst_idx=i.inst_idx, cls=i.cls, cls_name=T["cls_name"], interaction=ii, vertex=vtx,
                    depth=depth, gap=gap, start=poly[0], end=poly[-1], direction=np.asarray(d), length=T["length"],
                    sumQ=sumQ, n_hits=len(i.hits), poly=poly, flipped=bool(T["kp_oriented"] and end == 1),
                    kp_start=i.start, hits=i.hits, **k)

    def _shower(self, inst_idx, trunk, S, inst, ii, vtx, depth, gap):
        i = inst[inst_idx]
        sumQ = float(S.q[i.hits].sum())
        k = self._kin(CLASS_NAMES[i.cls], trunk.direction, sumQ)
        P = S.pos[i.hits]
        k["exits"] = bool(wall_dist(P).min() < self.p.wall_cut)   # shower energy leaks out
        return dict(kind=1, inst_idx=i.inst_idx, cls=i.cls, cls_name=CLASS_NAMES[i.cls], interaction=ii, vertex=vtx,
                    depth=depth, gap=gap, start=np.asarray(trunk.start), end=NAN3, direction=trunk.direction,
                    length=np.nan, sumQ=sumQ, n_hits=len(i.hits), poly=np.zeros((0, 3)), flipped=False,
                    kp_start=i.start, hits=i.hits, **k)
