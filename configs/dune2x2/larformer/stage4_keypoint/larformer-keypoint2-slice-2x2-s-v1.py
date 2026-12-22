"""
Stage 4, phase 1 for the 2x2: slice-level dense keypoint heads on the true in-LAr nu slice (port of
configs/lartpc/larformer/stage4_keypoint/larformer-keypoint2-slice-v1.py).

Frozen S encoder (SSL pretrain) + trainable PT-v3 decoder, no Mask2Former query decoder (num_queries=0), two dense
heads supervised by the per-hit Gaussian keypoint proximity `kpscores` (NDLArLArFormerDataset emit_keypoints=True):
  * ptv3_dec2 "object"     : track_start / track_end / shower / michel / delta (kpscores columns 1..5, unioned)
  * spacepoint "nu_vertex" : nu vertex (column 0)
Keypoints are the converter (>= 1.1) truth snapped to the nearest kept hit of the owner (the nu vertex keeps its true
position). The proximity width is 1.5 cm (MicroBooNE used 3 cm; 2x2 slices are ~400 hits at a 0.3 cm grid).

Launch:
  sbatch slurm_scripts/dune2x2/submit_larformer.sbatch \\
      configs/dune2x2/larformer/stage4_keypoint/larformer-keypoint2-slice-2x2-s-v1.py <save_path> \\
      "model.backbone_weight=<pretrain checkpoint>"
"""

_base_ = ["../stage2_slicer/larformer-slicer-2x2-s-v1.py"]
wandb_project = "dune2x2_larformer_keypoints"

from pointcept.models.LArFormer import trainer as _larformer_trainer_module
from pointcept.models.LArFormer import keypoint2_evaluator as _kp2_eval_module
del _larformer_trainer_module
del _kp2_eval_module

_PTV3_DEC_CHANNELS = (64, 64, 128, 128)
_coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0
_names = ["e", "gamma", "mu", "pi", "p", "other", "no_object"]

_ds = dict(gt_source="particle", sample_unit="nu_slice", min_nu_slice_hits=20, min_particle_hits=3,
           particle_origin_kind="nearest_hit", emit_keypoints=True, keypoint_sigma_cm=1.5)
data = dict(
    num_classes=7, names=_names,
    train=dict(**_ds), val=dict(**_ds), test=dict(**_ds),
)

_levels = [
    dict(name="voxel_3cm", builder="VoxelBuilder", builder_cfg=dict(voxel_size_cm=3.0, coord_scale=_coord_scale)),
    dict(name="ptv3_dec3", builder="PTv3DecoderStageLevel",
         builder_cfg=dict(stage_key="dec3", in_dim=_PTV3_DEC_CHANNELS[3])),
    dict(name="ptv3_dec2", builder="PTv3DecoderStageLevel",
         builder_cfg=dict(stage_key="dec2", in_dim=_PTV3_DEC_CHANNELS[2])),
    dict(name="spacepoint", builder="SpacepointBuilder"),
]

model = dict(
    levels=_levels,
    scale_pattern=[],
    num_queries=0,
    num_classes=7,
    enable_origin_head=False,
    token_refiner=None,
    mixed_query_selection=None,
    mask_denoising=None,
    level_keypoint_heads=[
        dict(level="ptv3_dec2", name="object", kp_types=[1, 2, 3, 4, 5],
             hidden_dim=256, weight=1.0, pos_weight=20.0, pos_threshold=0.05),
        dict(level="spacepoint", name="nu_vertex", kp_types=[0],
             hidden_dim=256, weight=1.0, pos_weight=50.0, pos_threshold=0.05),
    ],
)

save_path = "exp/dune2x2/larformer/keypoint2_slice_2x2_s_v1"
epoch = 30
eval_epoch = 30
batch_size = 32
batch_size_val = 32
clip_grad = 5.0

hooks = [
    dict(type="CheckpointLoader", extend_scheduler=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="LArFormerLevelKeypointEvaluator", object_head="object", nu_vertex_head="nu_vertex",
         object_kp_types=[1, 2, 3, 4, 5], target_pos_thresh=0.5, score_thresh=0.5,
         nu_decode_thresh=0.3, nu_recall_cm=3.0, coord_scale=_coord_scale, best_metric="val/object_ap"),
    dict(type="LREpochScheduler"),
    dict(type="CheckpointSaver", save_freq=5),
    dict(type="IterCheckpointSaver", save_iter_freq=200, keep_history=False),
    dict(type="SignalCheckpointHook", check_every_n_iter=30),
]
