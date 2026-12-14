"""
DUNE 2x2 Sonata pretraining, S width: the MicroBooNE converged recipe
(configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32wei5r70m4u2son-mc-lm-416k.py) re-scaled to the 2x2.
Plan: dune2x2/docs/2X2_SSL_AND_LARFORMER_TRAINING_PLAN.md §3.

Changes vs MicroBooNE (plan §3.2):
  * input = compact point files (NDLArPointsDataset), calib_final_hits, MiniRun6.5 train split
  * 4 input channels (xyz + log Q); grid 0.3 cm; coord_scale 22.3 cm, centre (0,0,0)
  * whole-spill global views (no sphere crop); spills with < min_hits hits skipped
  * flips in x, y and z (the 2x2 is mirror-symmetric about its cathodes)
  * batch counted in spills (~500 hits each), set per run with --options batch_size=...
Smoke-test usage (P0): add `StopAtIter` via --options or the smoke launcher.
"""

_base_ = ["../../_base_/default_runtime.py"]

seed = 0
batch_size = 256          # spills (total over GPUs)
batch_size_val = 32
num_worker = 24
mix_prob = 0
clip_grad = 1.0
empty_cache = False
enable_amp = False
evaluate = False
find_unused_parameters = False
skip_dataloader_on_resume = True
resume_seed_strategy = "per_resume"

flash_backend = "flash_attn"
amp_dtype = "bfloat16"
enable_wandb = False
wandb_project = "dune2x2_sonata"

DATA = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists/"
TRAIN_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.final.train.txt"
VAL_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.final.val.txt"
min_hits = 50

max_points_per_view = 20480

# schedule (constant LR after warm-up, as the MicroBooNE recipe; LR cuts come as branches)
epoch = 200
eval_epoch = 200
base_lr = 0.0032
lr_final_div_factor = 1000.0
lr_decay = 0.9
base_wd = 0.04
final_wd = 0.2
warmup_iters = 1560

# 2x2 scale parameters
grid_size = 0.3  # cm
coord_center = [0.0, 0.0, 0.0]
coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0  # = 22.34 cm, normalised coords span ~ +-5 as on MicroBooNE
scaled_grid_size = grid_size / coord_scale
mask_size_cm = 5.0

# weights-only snapshots for the probe curve (global steps; ~354 steps/epoch at batch 256 -> ~70.8k total)
snapshot_at_iters = [250, 500, 1000, 2000, 4000, 8000, 12000, 17700, 24000, 35400, 44000, 53100, 62000]

model = dict(
    type="Sonata-v1m1",
    backbone=dict(
        type="PT-v3m2",
        in_channels=4,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 9, 3),
        enc_channels=(16, 32, 64, 128, 160),
        enc_num_head=(2, 4, 8, 16, 20),
        enc_patch_size=(256, 256, 256, 256, 256),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        flash_backend=flash_backend,
        upcast_attention=False,
        upcast_softmax=False,
        traceable=True,
        enc_mode=True,
        mask_token=True,
    ),
    teacher_custom=dict(attn_drop=0.0, proj_drop=0.0, drop_path=0.0),
    head_in_channels=352,
    head_hidden_channels=2048,
    head_embed_channels=256,
    head_num_prototypes=4096,
    student_input="visible",
    num_global_view=2,
    num_local_view=6,
    mask_size_start=2.0 / coord_scale,
    mask_size_base=mask_size_cm / coord_scale,
    mask_size_warmup_ratio=0.06,
    mask_ratio_start=0.2,
    mask_ratio_base=0.7,
    mask_ratio_warmup_ratio=0.06,
    mask_jitter=0.125 / coord_scale,
    teacher_temp_start=0.04,
    teacher_temp_base=0.07,
    teacher_temp_warmup_ratio=0.06,
    student_temp=0.1,
    schedule_warmup_iters=warmup_iters,
    momentum_cooldown_iters=0,
    mask_loss_weight=4 / 8,
    roll_mask_loss_weight=2 / 8,
    unmask_loss_weight=2 / 8,
    momentum_base=0.994,
    momentum_final=1.0,
    match_max_k=8,
    match_max_r=16.0 * grid_size / coord_scale,
    up_cast_level=2,
)

enc_depths = model["backbone"]["enc_depths"]
param_dicts = [
    dict(keyword=f"enc{e}.block{b}.",
         lr=base_lr * lr_decay ** (sum(enc_depths) - sum(enc_depths[:e]) - b - 1))
    for e in range(len(enc_depths)) for b in range(enc_depths[e])
]
del enc_depths

optimizer = dict(type="AdamW", lr=base_lr, weight_decay=base_wd)
scheduler = dict(type="WSDLR", warmup_iters=warmup_iters, cooldown_iters=0, cooldown="sqrt",
                 div_factor=100.0, final_div_factor=lr_final_div_factor)

dataset_type = "NDLArPointsDataset"
data_root = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2"

_flips = [dict(type="RandomFlipAxis", p=0.5, axis=a, center="mean", coord_scale=1.0,
               swap_strength_columns=None, wire_projections=None) for a in ("x", "y", "z")]
_view_tf = [dict(type="CenterShift", apply_z=False, axes=("x", "y", "z"))] + _flips + [
    dict(type="RandomJitter", sigma=scaled_grid_size / 4, clip=scaled_grid_size, keys=("coord",)),
]

transform = [
    dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="NormalizeCoord", center=coord_center, scale=coord_scale),
    dict(type="LogTransform", min_val=1.0, max_val=1000.0, log=True, keys=("strength",)),
    dict(type="Copy", keys_dict={"coord": "origin_coord"}),
    dict(
        type="MultiViewGenerator",
        view_keys=("coord", "origin_coord", "strength", "segment"),
        global_view_num=2,
        global_view_scale=(1.0, 1.0),
        local_view_num=6,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=[
            dict(type="MultiplicativeRandomJitter", sigma=0.05, clip=0.05, keys=("strength"), p=0.8, log_space=True),
        ],
        global_transform=_view_tf,
        local_transform=_view_tf,
        max_size=max_points_per_view,
    ),
    dict(type="ToTensor"),
    dict(type="Update", keys_dict={"grid_size": scaled_grid_size}),
    dict(
        type="Collect",
        keys=("global_origin_coord", "global_coord", "global_offset", "global_segment",
              "local_origin_coord", "local_coord", "local_offset", "grid_size", "name"),
        offset_keys_dict=dict(),
        global_feat_keys=("global_coord", "global_strength"),
        local_feat_keys=("local_coord", "local_strength"),
    ),
]

val_transform = [
    dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="NormalizeCoord", center=coord_center, scale=coord_scale),
    dict(type="LogTransform", min_val=1.0, max_val=1000.0, log=True, keys=("strength",)),
    dict(type="CenterShift", apply_z=False, axes=("x", "y", "z")),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord", "grid_coord", "segment"), feat_keys=("coord", "strength")),
]

class_names = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
_ds = dict(type=dataset_type, data_root=data_root, min_hits=min_hits, strength_key="Q",
           label_mode="sem8", other_as_ignore=True, test_mode=False, loop=1)
data = dict(
    num_classes=8,
    ignore_index=-1,
    names=class_names,
    train=dict(split="train", data_list_file=TRAIN_FILE_LIST, transform=transform, **_ds),
    val=dict(split="val", data_list_file=VAL_FILE_LIST, transform=val_transform, **_ds),
)

hooks = [
    dict(type="CheckpointLoader", extend_scheduler=False),
    dict(type="ModelHook"),
    dict(type="WeightDecaySchedular", base_value=base_wd, final_value=final_wd,
         extend_scheduler=False, original_total_steps=None, cooldown_iters=0),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="CheckpointSaver", save_freq=25),  # full state every 25 epochs: epoch 100/150 = LR-cut branch points
    dict(type="IterCheckpointSaver", save_iter_freq=500, keep_history=False,
         snapshot_at_iters=snapshot_at_iters),
    dict(type="SignalCheckpointHook", check_every_n_iter=30),
    dict(type="BatchCompositionLogger", log_frequency=50, segment_key="global_segment"),
    dict(type="PrototypeUsageLogger", log_frequency=10, prefix="prototypes"),
    dict(type="FeatureStdMonitor", log_frequency=10, prefix="feature_std",
         monitor_student=True, monitor_teacher=True, track_channels=False),
]
