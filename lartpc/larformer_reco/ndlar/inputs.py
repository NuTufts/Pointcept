"""Slice inputs of the 2x2 reco.

A `SliceInput` holds one slice: hit positions, charge, particle instances and ranked nu-vertex candidates. Providers:
  * `truth_slices(path)`  - true nu slices, true particle masks, true vertex and start / end points, read from a
    compact point file. Upper limit of the reco, and needs no GPU;
  * chain output (chain_io.py) - slicer -> Stage 3 -> Stage 4 predictions.
Truth is attached to both, so that the evaluation code is shared.
"""
from dataclasses import dataclass, field

import h5py
import numpy as np

from .geometry import cell_keys

CLASS_NAMES = ["e", "gamma", "mu", "pi", "p", "other"]


@dataclass
class Instance:
    inst_idx: int
    hits: np.ndarray            # indices into SliceInput.pos
    cls: int
    probs: np.ndarray           # class probabilities (may be empty)
    start: np.ndarray           # predicted start (cm), NaN if none
    end: np.ndarray             # predicted end (cm), NaN if none
    p_start: float = 1.0
    p_end: float = 1.0


@dataclass
class SliceInput:
    file: str
    spill: int
    slice_id: int               # slicer query (chain) or interaction index (truth slices)
    p_nu: float
    pos: np.ndarray             # (N,3) cm, after the 0.3 cm dedup
    q: np.ndarray               # (N,) ke-, summed over all raw hits of the cell
    insts: list
    vertex_cands: list          # [(xyz, score)], best first
    truth: dict = field(default_factory=dict)   # see slice_truth


def _tab(g, name, s):
    a, n = int(s[name + "_start"]), int(s[name + "_count"])
    return g["hits" if name == "hit" else name][a:a + n]


def read_spill(g, si):
    s = g["spill"][si]
    return {k: _tab(g, k, s) for k in ("hit", "traj", "inter", "part")}


def dedup(pos, Q):
    """First hit per 0.3 cm cell (same rule as the dataset) and the summed charge of the cell."""
    _, first, inv = np.unique(cell_keys(pos), return_index=True, return_inverse=True)
    order = np.argsort(first)                      # keep the file order, as the dataset does
    rank = np.empty(len(first), np.int64)
    rank[order] = np.arange(len(first))
    q = np.bincount(rank[inv.reshape(-1)], weights=Q, minlength=len(first))
    return first[order], q


def part_truth(sp, k):
    """Truth table of the visible particles of interaction k (dict of arrays; `row` = spill-local part row)."""
    P, T = sp["part"], sp["traj"]
    rows = np.nonzero(P["interaction"] == k)[0]
    rt = P["root_traj"][rows]
    par = T["parent"][rt]
    # neutrons are relabelled p in `pdg`; their hits start at a scatter, not at the vertex, so they are no vertex prongs
    prim = (par < 0) & (P["pdg_raw"][rows] != 2112)
    from_pi0 = np.array([a >= 0 and abs(int(T["pdg"][a])) == 111 and T["parent"][a] < 0 for a in par], bool)
    d = T["xyz_end"][rt] - T["xyz_start"][rt]
    return dict(row=rows, cls=P["cls"][rows].astype(int), pdg=P["pdg"][rows], ke=P["KE"][rows].astype(float),
                vis_start=P["vis_start"][rows], vis_end=P["vis_end"][rows], traj_start=T["xyz_start"][rt],
                traj_end=T["xyz_end"][rt], traj_disp=d, neutron=P["pdg_raw"][rows] == 2112, primary=prim, primary_pi0=from_pi0, sumQ=P["sumQ"][rows])


def slice_truth(sp, k, hit_part, hit_inter):
    """Truth attached to a slice matched to interaction k. hit_part / hit_inter: truth per slice hit."""
    if k is None or k < 0:
        return dict(inter=-1)
    it = sp["inter"][k]
    return dict(inter=int(k), vertex=np.asarray(it["xyz"], np.float64), in_lar=bool(it["in_lar"]),
                isCC=bool(it["isCC"]), nu_pdg=int(it["nu_pdg"]), Enu=float(it["Enu"]), n_hits=int(it["n_hits"]),
                part=part_truth(sp, k), hit_part=hit_part, hit_inter=hit_inter)


def truth_slices(path, min_hits=20, min_particle_hits=3):
    """Yield one SliceInput per true in-LAr nu interaction with >= min_hits raw hits."""
    with h5py.File(path, "r") as g:
        for si in np.nonzero(g["spill"]["n_in_lar_nu"] > 0)[0]:
            sp = read_spill(g, si)
            H, I, P = sp["hit"], sp["inter"], sp["part"]
            for k in np.nonzero(I["in_lar"] & (I["n_hits"] >= min_hits))[0]:
                h = H[H["interaction"] == k]
                pos = np.stack([h["x"], h["y"], h["z"]], 1)
                keep, q = dedup(pos, h["Q"])
                h, pos = h[keep], pos[keep]
                insts = []
                for r in np.unique(h["particle"][h["particle"] >= 0]):
                    if P["interaction"][r] != k:
                        continue
                    ti = np.nonzero(h["particle"] == r)[0]
                    if len(ti) < min_particle_hits:
                        continue
                    snap = lambda x: (pos[ti[((pos[ti] - x) ** 2).sum(1).argmin()]].astype(np.float64)  # noqa: E731
                                      if np.isfinite(x).all() else np.full(3, np.nan))
                    c = int(P["cls"][r])
                    insts.append(Instance(int(r), ti, c, np.eye(7)[c], snap(P["vis_start"][r]),
                                          snap(P["vis_end"][r]) if c >= 2 else np.full(3, np.nan)))
                yield SliceInput(path, int(si), int(k), 1.0, pos.astype(np.float64), q, insts,
                                 [(np.asarray(I["xyz"][k], np.float64), 1.0)],
                                 slice_truth(sp, k, h["particle"].astype(int), h["interaction"].astype(int)))
