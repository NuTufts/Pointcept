"""As finetune-sonata-2x2-s-sem8.py with a per-spill charge-scale augmentation in training (RandomStrengthScale):
Q *= exp(u), u ~ U(-0.09, +0.09). The 6.5 -> 6.2 charge-per-hit ratio is 0.835, |ln| = 0.18, so 0.09 under-covers,
0.18 just covers and 0.36 over-covers that difference (tools/dune2x2/compare_charge_62_65.py)."""

_base_ = ["./finetune-sonata-2x2-s-sem8.py"]

_qs = 0.09
_grid = 0.3
_scale = 22.343455417638516
_sgrid = _grid / _scale
data = dict(train=dict(transform=[
    dict(type="GridSample", grid_size=_grid, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="NormalizeCoord", center=[0.0, 0.0, 0.0], scale=_scale),
    dict(type="RandomStrengthScale", log_range=_qs, keys=("strength",)),
    dict(type="LogTransform", min_val=1.0, max_val=1000.0, log=True, keys=("strength",)),
    dict(type="CenterShift", apply_z=False, axes=("x", "y", "z")),
] + [
    dict(type="RandomFlipAxis", p=0.5, axis=a, center="mean", coord_scale=1.0,
         swap_strength_columns=None, wire_projections=None) for a in ("x", "y", "z")
] + [
    dict(type="RandomJitter", sigma=_sgrid / 4, clip=_sgrid, keys=("coord",)),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "segment_counts"), feat_keys=("coord", "strength")),
]))
