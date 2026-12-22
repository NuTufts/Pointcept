"""Reader of tools/dune2x2/larformer_chain.py output (slicer -> Stage 3 -> Stage 4) for the 2x2 reco."""
import h5py
import numpy as np

from ..keypoint import KeypointRecoParams, KeypointRecoTorch
from .geometry import cell_keys
from .inputs import Instance, SliceInput, read_spill, slice_truth

# Gaussian width = the 2x2 Stage-4 label width (1.5 cm; MicroBooNE 3 cm)
_KP = KeypointRecoTorch(KeypointRecoParams(radius_cm=5.0, sigma_cm=1.5, score_thresh=0.3, min_neighbors=3))


def vertex_candidates(pos, score, max_cand=5):
    """Ranked vertex candidates of the phase-1 nu_vertex score field; the best-scored hit if no peak passes 0.3."""
    k = [(np.asarray(c.pos_cm, np.float64), float(c.peak_score)) for c in
         _KP.reconstruct(pos, score, max_keypoints=max_cand)]
    if not k and len(score):
        i = int(np.argmax(score))
        k = [(np.asarray(pos[i], np.float64), float(score[i]))]
    return k


def unique_slices(d, max_overlap=0.5):
    """Bool mask of the slices to keep. Several slicer queries often claim the same hits (no suppression is applied
    upstream), which would count one interaction several times. Per spill, slices are taken in order of p(nu), and one
    is dropped if more than max_overlap of the smaller of the two slices is shared with a slice already kept."""
    n = len(d["sl_file"])
    keep = np.ones(n, bool)
    off, kept, cur = d["sl_hit_off"], [], None
    for i in np.lexsort((-d["sl_prob"][:, 0], d["sl_spill"], d["sl_file"])):
        k = (d["sl_file"][i], d["sl_spill"][i])
        if k != cur:
            cur, kept = k, []
        h = d["sl_hits"][off[i]:off[i + 1]]
        if any(np.intersect1d(h, o, assume_unique=True).size > max_overlap * min(len(h), len(o)) for o in kept):
            keep[i] = False
        else:
            kept.append(h)
    return keep


def chain_slices(path, file_range=None, max_overlap=0.5):
    """Yield one SliceInput per slice of a chain npz (slicer or nu_slice mode), without duplicate slices."""
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    keep = unique_slices(d, max_overlap) if str(d["mode"]) == "slicer" else np.ones(len(d["sl_file"]), bool)
    no_obj = d["in_prob"].shape[1] - 1
    order = np.argsort(d["in_slice"], kind="stable")
    first = np.searchsorted(d["in_slice"][order], np.arange(len(d["sl_file"]) + 1))
    cur, sp, g, g_file = None, None, None, None
    for i in np.lexsort((d["sl_spill"], d["sl_file"])):
        f, si = int(d["sl_file"][i]), int(d["sl_spill"][i])
        if not keep[i]:
            continue
        if file_range and not file_range[0] <= f < file_range[1]:
            continue
        if (f, si) != cur:
            if f != g_file:
                if g is not None:
                    g.close()
                g, g_file = h5py.File(str(d["files"][f]), "r"), f
            sp, cur = read_spill(g, si), (f, si)
            H = sp["hit"]
            allpos = np.stack([H["x"], H["y"], H["z"]], 1)
            keys = cell_keys(allpos)
        a, b = d["sl_hit_off"][i], d["sl_hit_off"][i + 1]
        hits = d["sl_hits"][a:b].astype(np.int64)
        pos = allpos[hits].astype(np.float64)
        # charge: every raw hit of the spill in the cell of a kept hit
        ks = keys[hits]
        o = np.argsort(ks)
        j = np.clip(np.searchsorted(ks[o], keys), 0, len(ks) - 1)
        ok = ks[o][j] == keys
        q = np.bincount(o[j[ok]], weights=H["Q"][ok], minlength=len(hits))
        insts = []
        for r in order[first[i]:first[i + 1]]:
            pr = d["in_prob"][r]
            m = d["in_mask"][d["in_mask_off"][r]:d["in_mask_off"][r + 1]].astype(np.int64)
            c = int(pr[:no_obj].argmax())
            ps, pe = d["in_start_prob"][r], d["in_end_prob"][r]
            end = d["in_end"][r].astype(np.float64) if c >= 2 and pe[1] > pe[2] else np.full(3, np.nan)
            insts.append(Instance(int(r), m, c, pr, d["in_start"][r].astype(np.float64), end, float(ps[0]),
                                  float(pe[1])))
        k = int(d["sl_kmaj"][i])
        yield SliceInput(str(d["files"][f]), si, int(d["sl_query"][i]), float(d["sl_prob"][i][0]), pos, q, insts,
                         vertex_candidates(pos, d["sl_vtx_score"][a:b]),
                         slice_truth(sp, k, H["particle"][hits].astype(int), H["interaction"][hits].astype(int)))
    if g is not None:
        g.close()
