"""
LArFormer Stage-2 slicer for the DUNE 2x2, frozen 2x2 Sonata (S) encoder. Plan milestone M4.

Adapted from the MicroBooNE production slicer
(configs/lartpc/larformer/stage2_slicer/larformer-slicer-v1-cascaded-ptv3hybrid-crosslevel-m2frecipe-v2.py):

  * no Stage-1 deghoster: the model is a standalone `LArFormer` (not `CascadedSlicer`), every hit is used;
  * one GT instance per generated interaction with >= 10 hits: class 0 = in-LAr neutrino, class 1 = external
    (rock muon / hall neutrino), class 2 = no object. Hits of smaller interactions are left unassigned;
  * geometry: 0.3 cm backbone grid, coord_scale 22.34 cm, user voxel levels at 10 and 5 cm, PTv3 decoder stages
    dec3 (2.4 cm) and dec2 (1.2 cm), then the hit level;
  * 32 queries (spills hold 2 interactions with hits at the median, 7 at most in 600 sampled val spills);
  * the backbone is the S-width encoder of the pretraining recipe (enc_channels 16..160); the PTv3 decoder,
    token refiner and Mask2Former decoder train from scratch.

Backbone checkpoint and save path are set on the command line:
  --options model.backbone_weight=<pretrain checkpoint> save_path=<dir>
(model.backbone_weight=None trains the same architecture on a random, frozen encoder: use the -scratch config for
the from-scratch baseline instead, which unfreezes the encoder).
"""

_base_ = ["../../../_base_/default_runtime.py"]

from pointcept.models.LArFormer import trainer as _larformer_trainer_module
from pointcept.models.LArFormer import evaluator as _larformer_evaluator_module
del _larformer_trainer_module
del _larformer_evaluator_module

DATA = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists/"
TRAIN_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.final.train.txt"
VAL_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.final.val.txt"

_PTV3_DEC_CHANNELS = (64, 64, 128, 128)  # head dims 16 (multiples of 8, so xformers also works)
backbone_out_channels = _PTV3_DEC_CHANNELS[0]
coord_center = (0.0, 0.0, 0.0)
coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0  # 22.34 cm
grid_size = 0.3
flash_backend = "flash_attn"  # never train with xformers (fp16 attention without gradient scaling)
token_dim = 256
NUM_QUERIES = 32

_dataset_common = dict(
    type="NDLArLArFormerDataset", data_root="/", coord_center=coord_center, coord_scale=coord_scale,
    backbone_grid_size_cm=grid_size, gt_source="slice", slice_class_map={1: 0, 2: 1},
    slice_origin_kind="vertex", min_slice_hits=10, min_hits=50, strength_key="Q", loop=1,
)
data = dict(
    num_classes=3, ignore_index=-1, names=["nu", "external", "no_object"],
    train=dict(split="train", data_list_file=TRAIN_FILE_LIST, flip_p=0.5, **_dataset_common),
    val=dict(split="val", data_list_file=VAL_FILE_LIST, **_dataset_common),
    test=dict(split="test", data_list_file=VAL_FILE_LIST, **_dataset_common),
)

levels = [
    dict(name="voxel_10cm", builder="VoxelBuilder",
         builder_cfg=dict(voxel_size_cm=10.0, coord_scale=coord_scale),
         supervision=dict(mask=dict(weight=1.0, mode="aux"))),
    dict(name="voxel_5cm", builder="VoxelBuilder",
         builder_cfg=dict(voxel_size_cm=5.0, coord_scale=coord_scale),
         supervision=dict(
             mask=dict(weight=1.0, mode="aux"),
             # per-voxel class from the per-hit origin (0 none, 1 in-LAr nu, 2 external); remapped so that
             # reduce="amax" labels any voxel holding a nu hit as nu
             cls=dict(num_classes=3, label_src="origin_label", label_remap={0: 0, 1: 2, 2: 1}, reduce="amax",
                      weight=0.5, loss="ce", ignore_index=-1))),
    dict(name="ptv3_dec3", builder="PTv3DecoderStageLevel",
         builder_cfg=dict(stage_key="dec3", in_dim=_PTV3_DEC_CHANNELS[3]),
         supervision=dict(mask=dict(weight=1.0, mode="aux"))),
    dict(name="ptv3_dec2", builder="PTv3DecoderStageLevel",
         builder_cfg=dict(stage_key="dec2", in_dim=_PTV3_DEC_CHANNELS[2]),
         supervision=dict(mask=dict(weight=1.0, mode="aux"))),
    dict(name="spacepoint", builder="SpacepointBuilder",
         supervision=dict(mask=dict(weight=5.0, mode="primary"))),
]
scale_pattern = ["voxel_10cm", "voxel_5cm", "ptv3_dec3", "ptv3_dec2", "spacepoint", "spacepoint"]

model = dict(
    type="LArFormer",
    backbone=dict(
        type="Sonata-v1m1",
        backbone=dict(
            type="PT-v3m2", in_channels=4,
            order=("z", "z-trans", "hilbert", "hilbert-trans"), stride=(2, 2, 2, 2),
            enc_depths=(3, 3, 3, 9, 3), enc_channels=(16, 32, 64, 128, 160), enc_num_head=(2, 4, 8, 16, 20),
            enc_patch_size=(256, 256, 256, 256, 256),
            dec_depths=(2, 2, 2, 2), dec_channels=_PTV3_DEC_CHANNELS, dec_num_head=(4, 4, 8, 8),
            dec_patch_size=(256, 256, 256, 256),  # must match enc_patch_size: the padding layout is cached per point level
            mlp_ratio=4, qkv_bias=True, qk_scale=None, attn_drop=0.0, proj_drop=0.0, drop_path=0.0,
            shuffle_orders=False, pre_norm=True, enable_rpe=False, enable_flash=True, flash_backend=flash_backend,
            upcast_attention=False, upcast_softmax=False, traceable=True, enc_mode=False, mask_token=False,
        ),
        head_in_channels=352, head_hidden_channels=2048, head_embed_channels=256, head_num_prototypes=4096,
        num_global_view=2, num_local_view=6, up_cast_level=0,
    ),
    backbone_weight=None,
    backbone_out_channels=backbone_out_channels,
    levels=levels,
    scale_pattern=scale_pattern,
    token_dim=token_dim,
    num_queries=NUM_QUERIES,
    num_classes=3,
    freeze_backbone=True,
    unfreeze_decoder=True,
    capture_decoder_stages=True,
    ptv3_decoder_init_scale=0.01,
    ptv3_decoder_flash_backend="flash_attn",  # bf16 attention; the fp16 xformers path stalled 2x2 pretraining
    enable_origin_head=False,
    token_refiner=dict(type="CrossLevelAttn", num_layers=2, num_heads=4, mlp_ratio=4.0,
                       target_levels=["voxel_10cm", "voxel_5cm", "ptv3_dec3", "ptv3_dec2"],
                       max_source_tokens_per_level=16392),
    decoder_kwargs=dict(num_heads=4, mlp_ratio=4.0, zero_init_output_proj=False),
    loss_kwargs=dict(
        weight_class=2.0, weight_mask_primary=5.0, weight_dice_primary=5.0, weight_aux_mask=0.7,
        weight_per_level_cls=0.5, weight_origin=0.0, num_sample_points=16392,
        use_importance_sampling=True, importance_oversample_ratio=3.0, importance_ratio=0.375,
        importance_hard_neg_ratio=0.375, aux_max_tokens=20_000, no_object_weight=0.1, cost_origin=0.0,
        log_diagnostics=True,
        # m2frecipe-v2 settings of the MicroBooNE slicer: batched per-pair mask loss (the per-pair Python loop
        # dominated the step time) and Hungarian matching recomputed per supervision layer
        use_vectorized_pair_loss=True, match_per_layer=True,
    ),
    mixed_query_selection=dict(source_level="voxel_5cm", score_source="cls_head",
                               selection_mode="top_m_then_fps", score_filter_multiplier=4),
    mask_denoising=dict(dn_groups=3, max_dn_per_event=24, anchor_jitter_std=0.05),
)

weight = None
save_path = "exp/dune2x2/larformer/slicer_2x2_s_v1"
epoch = 12
eval_epoch = 12
batch_size = 32          # total across GPUs
gradient_accumulation_steps = 1
batch_size_val = 32
num_worker = 16
num_worker_val = 8
evaluate = True
enable_amp = False
amp_dtype = "bfloat16"
empty_cache = False
clip_grad = 0.1
enable_wandb = True
wandb_project = "dune2x2_larformer"
find_unused_parameters = True
skip_dataloader_on_resume = True
resume_seed_strategy = "per_resume"

base_lr = 1.0e-4
param_dicts = None
optimizer = dict(type="AdamW", lr=base_lr, weight_decay=0.05,
                 no_decay_on_1d_and_embeddings=["query_content", "query_pos", "class_embedding"])
scheduler = dict(type="OneCycleLR", max_lr=base_lr, pct_start=0.02, anneal_strategy="cos",
                 div_factor=25.0, final_div_factor=100.0)

hooks = [
    dict(type="CheckpointLoader", extend_scheduler=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="LArFormerSlicerEvaluator", eval_freq=0, best_metric="nu_mIoU", class_names=["nu", "external"],
         nu_class_id=0, empty_cache=True, log_per_event=False, probe_freq=1000, probe_max_events=256),
    dict(type="LREpochScheduler"),
    dict(type="CheckpointSaver", save_freq=1),
    dict(type="IterCheckpointSaver", save_iter_freq=200, keep_history=False),
    dict(type="SignalCheckpointHook", check_every_n_iter=30),
]

train = dict(type="LArFormerTrainer")
