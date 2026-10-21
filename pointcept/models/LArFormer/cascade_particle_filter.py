"""Stage 2 → Stage 3 boundary — build the nu-candidate SP set the
particle segmenter consumes.

The Stage-3 particle segmenter operates on a subset of the post-deghoster
spacepoints: those whose membership in a model-predicted nu slice (with a
**loosened** mask-prob threshold τ_loose) is high enough to be plausibly
part of the nu interaction. See `docs/reference/LArFormer_particlesegment_stage.md`
§3 for the design rationale (loosened τ recovers under-clustered SPs that
panoptic-argmax dropped).

Public API:

    build_nu_keep_mask(slicer_predictions, n_sp_per_event,
                       nu_class_id, mask_prob_threshold,
                       spacepoint_level)
        → (N_total,) bool tensor — per-SP "is this SP in any model-nu
        query's above-loose-threshold mask?"

    filter_batch_for_particle_segmenter(filtered_batch, keep_mask,
                                         recenter=True)
        → new batch dict with per-SP tensors / gt_instances filtered to
        the nu set, optionally with `coord_norm` recentered to the
        per-event nu-SP centroid (§1f of the plan).

This module is intentionally thin — `filter_batch_by_keep_mask` (the
Stage-1 → 2 filter) already handles the per-SP / per-GT mechanics. We
add the (a) nu-keep-mask construction from slicer predictions and
(b) per-event recentering on top.
"""

from typing import Optional, Sequence

import numpy as np
import torch

from .cascade_filter import filter_batch_by_keep_mask


def _prob_to_logit(p: float) -> float:
    """Convert mask probability threshold to logit threshold.

    The decoder's mask_logits are pre-sigmoid; comparing logit > 0 is
    equivalent to p > 0.5. For τ_loose < 0.5 we want logit > log(τ/(1-τ))
    (a negative number, so MORE SPs survive).
    """
    eps = 1e-7
    p_clip = float(min(max(p, eps), 1.0 - eps))
    import math
    return math.log(p_clip / (1.0 - p_clip))


def _within_radius(a: torch.Tensor, b: torch.Tensor, radius: float) -> torch.Tensor:
    """(n_a,) bool: row i True if min_j |a_i - b_j| <= radius. Explicit
    elementwise differences (no GEMM), chunked over `a` to bound memory."""
    r2 = float(radius) ** 2
    out = torch.zeros(a.shape[0], dtype=torch.bool, device=a.device)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return out
    chunk = max(1, (1 << 24) // max(1, int(b.shape[0])))     # ~64M floats per chunk
    for i in range(0, a.shape[0], chunk):
        d2 = (a[i:i + chunk, None, :] - b[None, :, :]).pow(2).sum(dim=-1)
        out[i:i + chunk] = d2.min(dim=1).values <= r2
    return out


def nu_mask_prob_max(
    slicer_predictions: list,
    n_sp_per_event: torch.Tensor,
    nu_class_id: int,
    spacepoint_level: str = "spacepoint",
    device=None,
) -> torch.Tensor:
    """(N_total,) float32: per-SP max sigmoid(mask_logit) over the model-nu
    queries (0 where an event has no nu query / no usable mask). This is the
    quantity `build_nu_keep_mask` thresholds; recorded so the margin of every
    SP to τ_loose can be read back from the output file."""
    if device is None and slicer_predictions:
        for p in slicer_predictions:
            if "class_logits" in p:
                device = p["class_logits"].device
                break
        if device is None:
            device = torch.device("cpu")
    out = []
    for ev, n_sp in enumerate(int(x) for x in n_sp_per_event.detach().cpu().tolist()):
        prob = torch.zeros(n_sp, dtype=torch.float32, device=device)
        if n_sp > 0 and ev < len(slicer_predictions):
            pred = slicer_predictions[ev]
            cls_logits = pred.get("class_logits")
            ml = pred.get("mask_logits", {}).get(spacepoint_level, None) if "mask_logits" in pred else None
            if (cls_logits is not None and cls_logits.shape[0] > 0 and ml is not None
                    and ml.shape[1] == n_sp):
                nu_q = cls_logits.argmax(dim=-1) == int(nu_class_id)
                if bool(nu_q.any()):
                    prob = torch.sigmoid(ml[nu_q].float()).max(dim=0).values.to(device)
        out.append(prob)
    if not out:
        return torch.zeros(0, dtype=torch.float32, device=device)
    return torch.cat(out, dim=0)


def build_nu_keep_mask(
    slicer_predictions: list,
    n_sp_per_event: torch.Tensor,
    nu_class_id: int,
    mask_prob_threshold: float,
    spacepoint_level: str = "spacepoint",
    device=None,
    hysteresis_band: float = 0.0,
    hysteresis_radius_norm: float = 0.0,
    coord_norm: Optional[torch.Tensor] = None,
    return_core: bool = False,
):
    """Construct the flat per-SP keep mask for Stage 3 input.

    For each event:
      1. Identify queries with `class_argmax == nu_class_id`.
      2. For each such query, build a per-SP bool mask:
             mask_logits[q] > τ_loose_logit
      3. Union across all nu queries → per-event keep mask.

    Optional hysteresis (both `hysteresis_band` and `hysteresis_radius_norm`
    > 0): SPs above τ_loose + band form a confident *core*; SPs in the band
    (τ_loose - band, τ_loose + band] are kept only if they lie within
    `hysteresis_radius_norm` (coord_norm units) of a core SP. A single hard
    cut flips SPs whose mask probability sits within the GPU-to-GPU numeric
    jitter (~1e-2 for the slicer's mask logits) of τ_loose; the band makes the
    decision for those SPs geometric (coordinates are exact), so the Stage-3
    input set no longer depends on which GPU ran the slicer.
    The distance test is written as an explicit elementwise difference
    rather than torch.cdist, whose GEMM path would reintroduce the jitter.

    Concatenated across events the result is a (N_total,) bool tensor
    aligned with the post-deghoster `data_dict["offset"]`.

    Args:
        slicer_predictions: list of per-event dicts as returned by
                              `LArFormer.forward`'s eval path. Each must
                              expose `class_logits` (Q, C) and
                              `mask_logits` (OrderedDict {level_name:
                              (Q, M_level) tensor}).
        n_sp_per_event:    (B,) tensor of per-event post-deghoster SP
                              counts (= filtered `n_spacepoints`).
        nu_class_id:       which column of class_argmax counts as "nu".
        mask_prob_threshold: τ_loose (probability) — recommend 0.3–0.5.
        spacepoint_level:  level name in mask_logits to read. Default
                              "spacepoint" (the primary SP level the
                              cascade slicer uses).
        device:            torch device for the output mask. Defaults to
                              the first prediction tensor's device.
        hysteresis_band:   half-width of the probability band around
                              τ_loose (0 = plain hard cut, the default).
        hysteresis_radius_norm: neighbour radius for band SPs, in coord_norm
                              units (= cm / coord_scale). 0 disables.
        coord_norm:        (N_total, 3) coord_norm aligned with
                              `n_sp_per_event`; required for the hysteresis.
        return_core:       also return the (N_total,) core mask (SPs above
                              τ_loose + band; == keep when the hysteresis is
                              off). Store it in the batch as
                              `stage3_centroid_mask` so the recentering uses
                              only confident SPs (see
                              `recenter_coord_norm_to_per_event_centroid`).

    Returns:
        (N_total,) bool tensor where True = SP belongs to at least one
        model-nu query at τ_loose; with `return_core`, a (keep, core) tuple.
    """
    if device is None and slicer_predictions:
        # Snag a device handle from the first non-empty prediction.
        for p in slicer_predictions:
            if "class_logits" in p:
                device = p["class_logits"].device
                break
        if device is None:
            device = torch.device("cpu")

    tau_logit = _prob_to_logit(float(mask_prob_threshold))
    band = float(hysteresis_band)
    radius = float(hysteresis_radius_norm)
    use_hyst = band > 0.0 and radius > 0.0 and coord_norm is not None
    if use_hyst:
        eps = 1e-6
        tau_hi = _prob_to_logit(min(float(mask_prob_threshold) + band, 1.0 - eps))
        tau_lo = _prob_to_logit(max(float(mask_prob_threshold) - band, eps))

    per_event_masks = []
    per_event_cores = []
    n_sp_list = [int(x) for x in n_sp_per_event.detach().cpu().tolist()]
    sp_start = 0

    def _empty(n, dev=None):
        z = torch.zeros(n, dtype=torch.bool, device=dev or device)
        per_event_masks.append(z)
        per_event_cores.append(z)

    for ev, n_sp in enumerate(n_sp_list):
        sp_start_ev, sp_start = sp_start, sp_start + n_sp
        if n_sp == 0:
            _empty(0)
            continue
        if ev >= len(slicer_predictions):
            _empty(n_sp)
            continue
        pred = slicer_predictions[ev]
        if "class_logits" not in pred or "mask_logits" not in pred:
            _empty(n_sp)
            continue
        cls_logits = pred["class_logits"]                 # (Q, C)
        if cls_logits.shape[0] == 0:
            _empty(n_sp)
            continue
        ml = pred["mask_logits"].get(spacepoint_level, None)
        if ml is None or ml.shape[1] != n_sp:
            _empty(n_sp)
            continue
        cls_argmax = cls_logits.argmax(dim=-1)             # (Q,)
        nu_q = (cls_argmax == int(nu_class_id))            # (Q,) bool
        if not nu_q.any():
            _empty(n_sp, ml.device)
            continue
        nu_q_idx = nu_q.nonzero(as_tuple=False).squeeze(-1)
        if not use_hyst:
            above = ml[nu_q_idx] > tau_logit               # (Q_nu, n_sp)
            ev_mask = above.any(dim=0)                     # (n_sp,)
            per_event_masks.append(ev_mask.to(device))
            per_event_cores.append(ev_mask.to(device))
            continue
        ml_nu = ml[nu_q_idx]
        core = (ml_nu > tau_hi).any(dim=0)                 # confident members
        cand = (ml_nu > tau_lo).any(dim=0)                 # core ∪ band
        ev_mask = core.clone()
        band_pts = cand & ~core
        if bool(band_pts.any()) and bool(core.any()):
            cn = coord_norm[sp_start_ev:sp_start_ev + n_sp].to(ml.device).float()
            near = _within_radius(cn[band_pts], cn[core], radius)
            ev_mask[band_pts.nonzero(as_tuple=False).squeeze(-1)[near]] = True
        per_event_masks.append(ev_mask.to(device))
        per_event_cores.append(core.to(device))

    if not per_event_masks:
        keep = torch.zeros(0, dtype=torch.bool, device=device)
        return (keep, keep.clone()) if return_core else keep
    keep = torch.cat(per_event_masks, dim=0)
    if return_core:
        return keep, torch.cat(per_event_cores, dim=0)
    return keep


def build_forced_keep_mask(slicer_predictions, n_sp_per_event, spec, nu_class_id,
                           mask_prob_threshold, spacepoint_level="spacepoint",
                           device=None):
    """Keep mask for a CHOSEN slice, built from THIS forward's slicer predictions
    so it always matches the current filtered batch (avoids cross-forward
    nondeterminism). Single-event (B == 1). `spec`:
      "nu"        -> union of nu-class queries (== build_nu_keep_mask), or
      ("q", qi)   -> just query index qi's mask (regardless of its class), i.e. one
                     cosmic slice selected by stable query slot.
      ("mask", m) -> an explicit bool keep mask over the FILTERED (post-deghost)
                     points of this single event, e.g. a connected-component
                     cluster chosen by the flash-calibration mode. Its length
                     must equal the filtered point count.
    """
    if spec == "nu":
        return build_nu_keep_mask(slicer_predictions, n_sp_per_event, nu_class_id,
                                  mask_prob_threshold, spacepoint_level, device)
    if isinstance(spec, tuple) and spec[0] == "mask":
        n_sp = [int(x) for x in n_sp_per_event.detach().cpu().tolist()]
        n_filt = n_sp[0] if n_sp else 0
        m = torch.as_tensor(np.asarray(spec[1], dtype=bool))
        if m.numel() != n_filt:
            dev = device or torch.device("cpu")
            return torch.zeros(n_filt, dtype=torch.bool, device=dev)
        return m.to(device) if device is not None else m
    _, qi = spec
    n_sp = [int(x) for x in n_sp_per_event.detach().cpu().tolist()]
    n_filt = n_sp[0] if n_sp else 0
    pred = slicer_predictions[0] if slicer_predictions else {}
    ml = (pred.get("mask_logits") or {}).get(spacepoint_level)
    if ml is None or ml.shape[1] != n_filt or int(qi) >= ml.shape[0]:
        dev = device or (ml.device if ml is not None else torch.device("cpu"))
        return torch.zeros(n_filt, dtype=torch.bool, device=dev)
    keep = ml[int(qi)] > _prob_to_logit(float(mask_prob_threshold))
    return keep.to(device) if device is not None else keep


def recenter_coord_norm_to_per_event_centroid(
    batch: dict, coord_norm_key: str = "coord_norm",
    snap_norm: Optional[float] = None,
    centroid_mask_key: str = "stage3_centroid_mask",
) -> dict:
    """Subtract the per-event SP centroid from `coord_norm`.

    If `batch[centroid_mask_key]` (a per-SP bool, e.g. the hysteresis core
    from `build_nu_keep_mask(return_core=True)`) is present, the centroid is
    taken over those SPs only (falling back to all SPs of an event whose mask
    is empty). Band SPs, the knife edge of the hysteresis cut, then cannot
    move the centroid at all: a single band SP 380 cm from the slice was seen
    to shift it by 2.5 cm, across a snap boundary.

    `snap_norm` (coord_norm units, i.e. cm / coord_scale) > 0 rounds the
    centroid to an integer multiple of that pitch before subtracting. The
    Stage-3 VoxelBuilders floor `coord_norm / voxel_size_norm`, so with the
    pitch equal to (a multiple of) the coarsest voxel size the recentered
    voxel partition coincides with a detector-frame partition: a kept set
    that differs by a few SPs (GPU-to-GPU jitter at τ_loose) no longer
    shifts every coordinate and re-voxelizes the whole slice. Without the
    snap, a 0.4 cm centroid shift was seen to change the 8 cm voxel count
    and flip Stage-3 query classes by 0.3-0.9 in probability.

    Does NOT mutate the caller's batch — returns a shallow-copied dict
    with a new `coord_norm` tensor. Other keys (`coord`, `grid_coord`,
    `feat`, etc.) pass through unchanged — only the model's pos_emb
    input is recentered, so flash-match / OOB checks against absolute
    detector cm continue to work downstream.

    No-op for events with 0 SPs (their slice contributes nothing).
    Per-event centroid is computed at fp32 even when the input is fp16,
    then the subtraction casts back.
    """
    if coord_norm_key not in batch:
        return dict(batch)
    coord_norm = batch[coord_norm_key]
    offset = batch["offset"]
    cmask = batch.get(centroid_mask_key)
    if cmask is not None and (not isinstance(cmask, torch.Tensor) or cmask.shape[0] != coord_norm.shape[0]):
        cmask = None
    out = dict(batch)
    new_cn = coord_norm.clone()
    prev = 0
    offsets_cpu = [int(x) for x in offset.detach().cpu().tolist()]
    for end in offsets_cpu:
        if end > prev:
            sl = slice(prev, end)
            pts = coord_norm[sl]
            if cmask is not None and bool(cmask[sl].any()):
                pts = pts[cmask[sl].to(pts.device)]
            centroid = pts.float().mean(dim=0)              # (3,) fp32
            if snap_norm is not None and float(snap_norm) > 0.0:
                centroid = torch.round(centroid / float(snap_norm)) * float(snap_norm)
            new_cn[sl] = (coord_norm[sl].float() - centroid).to(coord_norm.dtype)
        prev = end
    out[coord_norm_key] = new_cn
    return out


def filter_batch_for_particle_segmenter(
    filtered_batch: dict,
    keep_mask: torch.Tensor,
    recenter: bool = True,
    drop_empty_instances: bool = True,
    recenter_snap_norm: Optional[float] = None,
) -> dict:
    """Apply the nu-keep mask to the post-deghoster batch, optionally
    recentering coord_norm to the per-event nu-SP centroid.

    Args:
        filtered_batch:   the post-deghoster batch (= what the Stage-2
                            slicer saw). Typically read from CascadedSlicer's
                            eval output under `filtered_batch`.
        keep_mask:        (N_total,) bool — output of `build_nu_keep_mask`.
        recenter:         apply per-event centroid recentering of
                            `coord_norm`. See §1f of the plan.
        drop_empty_instances: forwarded to `filter_batch_by_keep_mask`.
        recenter_snap_norm: see `recenter_coord_norm_to_per_event_centroid`
                            (None/0 = exact centroid, the historical
                            behaviour).

    Returns:
        New batch dict ready for the Stage-3 LArFormer's forward.
    """
    sub = filter_batch_by_keep_mask(
        filtered_batch, keep_mask,
        drop_empty_instances=drop_empty_instances,
    )
    if recenter:
        sub = recenter_coord_norm_to_per_event_centroid(sub, snap_norm=recenter_snap_norm)
    return sub


def slicer_predictions_empty(slicer_predictions: Sequence[dict]) -> bool:
    """True if every per-event prediction lacks usable nu-mask info
    (e.g. the slicer's decoder was disabled / cascade dropped the batch).
    """
    if not slicer_predictions:
        return True
    for p in slicer_predictions:
        if ("class_logits" in p and "mask_logits" in p
                and p["class_logits"].shape[0] > 0):
            return False
    return True
