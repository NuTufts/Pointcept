"""
Stage 4, phase 2 for the 2x2: the phase-1 slice model plus the per-particle keypoint query decoder (port of
configs/lartpc/larformer/stage4_keypoint/larformer-keypoint2-particle-v1.py). For every true particle instance the
decoder predicts typed start / end keypoints, seeded from the dec2 "object" head and supervised by the instance's
visible start (all classes) and end (tracks whose root trajectory left hits: `has_end`).
"""

_base_ = ["./larformer-keypoint2-slice-2x2-s-v1.py"]

_coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0

model = dict(
    enable_particle_keypoint=True,
    particle_keypoint_cfg=dict(
        num_queries=8, num_layers=3, num_heads=4, mlp_ratio=4.0, pos_emb_kind="sinusoidal",
        seed_level="ptv3_dec2", seed_head="object", n_seed_queries=4,
        weight_class=1.0, weight_pos=5.0, coord_scale=_coord_scale,
        denoise=dict(enable=True, n_groups=3, anchor_jitter_std=0.03, drop_frac=0.2, add_frac=0.2, weight=1.0),
    ),
)

save_path = "exp/dune2x2/larformer/keypoint2_particle_2x2_s_v1"
epoch = 20
eval_epoch = 20
