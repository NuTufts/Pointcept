"""
LArFormer Stage-3 particle segmenter for the DUNE 2x2 on the TRUE neutrino slice ("oracle" Stage 2). Plan milestone M5.

One sample = one in-LAr neutrino interaction; the input is that interaction's hits only (NDLArLArFormerDataset,
sample_unit="nu_slice"), recentred on the slice. One GT instance per visible particle of the converter's particle
table (showers and sub-threshold daughters merged into their visible ancestor), 6 classes
(e, gamma, mu, pi, p, other track) + no_object, and an origin point = the particle's first visible hit.

Architecture and recipe follow the 2x2 slicer (same frozen S encoder, trainable PTv3 decoder, token refiner,
Mask2Former decoder; m2frecipe-v2 loss settings) and the MicroBooNE particle stage
(configs/lartpc/larformer/stage3_particle/larformer-particle-v2-cached-ptv3crosslevel-m2frecipe.py):
origin head on, per-voxel class from particle_class_id with soft-presence targets, finer voxel levels (6 and 3 cm).
48 queries: 5 particles per slice at the median, 19 at the 95th percentile (600 val slices).

  --options model.backbone_weight=<pretrain checkpoint> save_path=<dir>
"""

_base_ = ["../stage2_slicer/larformer-slicer-2x2-s-v1.py"]
wandb_project = "dune2x2_larformer_particle"  # Stage 3 runs log separately from the slicer

from pointcept.models.LArFormer import trainer as _larformer_trainer_module
from pointcept.models.LArFormer import particle_evaluator as _larformer_particle_evaluator_module
del _larformer_trainer_module
del _larformer_particle_evaluator_module

_PTV3_DEC_CHANNELS = (64, 64, 128, 128)
_coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0
NUM_CLASSES = 7  # e, gamma, mu, pi, p, other track, no_object
NUM_QUERIES = 48
_names = ["e", "gamma", "mu", "pi", "p", "other", "no_object"]

_ds = dict(gt_source="particle", sample_unit="nu_slice", min_nu_slice_hits=20, min_particle_hits=3,
           particle_origin_kind="nearest_hit")
data = dict(
    num_classes=NUM_CLASSES, names=_names,
    train=dict(**_ds), val=dict(**_ds), test=dict(**_ds),
)

_levels = [
    dict(name="voxel_6cm", builder="VoxelBuilder",
         builder_cfg=dict(voxel_size_cm=6.0, coord_scale=_coord_scale),
         supervision=dict(mask=dict(weight=1.0, mode="aux"))),
    dict(name="voxel_3cm", builder="VoxelBuilder",
         builder_cfg=dict(voxel_size_cm=3.0, coord_scale=_coord_scale),
         supervision=dict(
             mask=dict(weight=1.0, mode="aux"),
             cls=dict(num_classes=NUM_CLASSES, label_src="particle_class_id", reduce="soft_presence",
                      weight=0.3, loss="ce", ignore_index=-1))),
    dict(name="ptv3_dec3", builder="PTv3DecoderStageLevel",
         builder_cfg=dict(stage_key="dec3", in_dim=_PTV3_DEC_CHANNELS[3]),
         supervision=dict(mask=dict(weight=1.0, mode="aux"))),
    dict(name="ptv3_dec2", builder="PTv3DecoderStageLevel",
         builder_cfg=dict(stage_key="dec2", in_dim=_PTV3_DEC_CHANNELS[2]),
         supervision=dict(mask=dict(weight=1.0, mode="aux"))),
    dict(name="spacepoint", builder="SpacepointBuilder",
         supervision=dict(mask=dict(weight=5.0, mode="primary"))),
]

model = dict(
    levels=_levels,
    scale_pattern=["voxel_6cm", "voxel_3cm", "ptv3_dec3", "ptv3_dec2", "spacepoint", "spacepoint"],
    num_queries=NUM_QUERIES,
    num_classes=NUM_CLASSES,
    enable_origin_head=True,
    token_refiner=dict(target_levels=["voxel_6cm", "voxel_3cm", "ptv3_dec3", "ptv3_dec2"],
                       max_source_tokens_per_level=8192),
    loss_kwargs=dict(weight_aux_mask=0.5, weight_per_level_cls=0.3, weight_origin=0.5, cost_origin=0.5,
                     num_sample_points=8192, aux_max_tokens=10_000, weight_dn_loss=1.0),
    mixed_query_selection=dict(source_level="voxel_3cm"),
    mask_denoising=dict(max_dn_per_event=64),
)

save_path = "exp/dune2x2/larformer/particle_2x2_s_v1"
epoch = 30
eval_epoch = 30
batch_size = 32
batch_size_val = 32

hooks = [
    dict(type="CheckpointLoader", extend_scheduler=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="LArFormerParticleEvaluator", best_metric="mask_iou_mean", class_names=_names,
         coord_scale=_coord_scale, probe_freq=500, probe_max_events=256),
    dict(type="LREpochScheduler"),
    dict(type="CheckpointSaver", save_freq=5),
    dict(type="IterCheckpointSaver", save_iter_freq=200, keep_history=False),
    dict(type="SignalCheckpointHook", check_every_n_iter=30),
]
