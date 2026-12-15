"""
DUNE 2x2 SUPERVISED CEILING for the sem8 linear probe (plan §5, milestone M3): the SAME architecture and feature path
as linearprobe-sonata-2x2-s-sem8.py (SonataSegmentor + PT-v3m2 S encoder + up_cast_level=4 + linear head), trained
END-TO-END from random init, as MicroBooNE P05A.1 (configs/lartpc/p05/supervised-ceiling-p05a1-mc-noghost.py):
AdamW lr 2e-4 wd 0.04, OneCycle (6 % warm-up), Focal + 0.1 Lovasz, batch 64 spills, 30 epochs (~2.7M spills).
One H200/B200, cu128 + flash_attn.
"""

_base_ = ["../../../_base_/default_runtime.py"]

seed = 0
batch_size = 64
batch_size_val = 64
num_worker = 24
num_worker_val = 12
mix_prob = 0.0
empty_cache = False
enable_amp = False
evaluate = True
find_unused_parameters = True  # student branch unused end-to-end

flash_backend = "flash_attn"
amp_dtype = "bfloat16"

enable_wandb = True
wandb_project = "dune2x2_semseg"
save_path = "exp/dune2x2/supervised/ceiling-s-sem8"
clip_grad = 1.0
skip_dataloader_on_resume = True
resume_seed_strategy = "per_resume"

epoch = 30
eval_epoch = 30
base_lr = 2.0e-4

DATA = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists/"
TRAIN_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.final.train.txt"
VAL_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.final.val.txt"
min_hits = 50

grid_size = 0.3
coord_center = [0.0, 0.0, 0.0]
coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0
scaled_grid_size = grid_size / coord_scale

model = dict(
    type="SonataSegmentor",
    num_classes=8,
    backbone_out_channels=400,  # 16+32+64+128+160 at up_cast_level=4 (S width)
    backbone=dict(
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
        head_in_channels=352,
        head_hidden_channels=2048,
        head_embed_channels=256,
        head_num_prototypes=4096,
        num_global_view=2,
        num_local_view=6,
        up_cast_level=4,
    ),
    criteria=[
        dict(type="FocalLoss", gamma=2.0, alpha=0.5, loss_weight=1.0, ignore_index=-1, reduction="mean"),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=0.1, ignore_index=-1),
    ],
    freeze_backbone=False,  # supervised: train the encoder end-to-end
    # sem8 hit fractions, MiniRun6.5 final train (every 35th file, spills >= 50 hits)
    class_priors=[0.029, 0.434, 0.093, 0.088, 0.250, 0.006, 0.085, 0.016],
)

optimizer = dict(type="AdamW", lr=base_lr, weight_decay=0.04)
scheduler = dict(type="OneCycleLR", max_lr=[base_lr], pct_start=0.06, anneal_strategy="cos",
                 div_factor=100.0, final_div_factor=1000.0)

dataset_type = "NDLArPointsDataset"
data_root = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2"

_head = [
    dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="NormalizeCoord", center=coord_center, scale=coord_scale),
    dict(type="LogTransform", min_val=1.0, max_val=1000.0, log=True, keys=("strength",)),
    dict(type="CenterShift", apply_z=False, axes=("x", "y", "z")),
]
_tail = [
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "segment_counts"),
         feat_keys=("coord", "strength")),
]
train_transform = _head + [
    dict(type="RandomFlipAxis", p=0.5, axis=a, center="mean", coord_scale=1.0,
         swap_strength_columns=None, wire_projections=None) for a in ("x", "y", "z")
] + [dict(type="RandomJitter", sigma=scaled_grid_size / 4, clip=scaled_grid_size, keys=("coord",))] + _tail
val_transform = _head + _tail

class_names = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
_ds = dict(type=dataset_type, data_root=data_root, min_hits=min_hits, strength_key="Q", label_mode="sem8",
           other_as_ignore=True, return_segment_counts=8, test_mode=False, loop=1)
data = dict(
    num_classes=8,
    ignore_index=-1,
    names=class_names,
    train=dict(split="train", data_list_file=TRAIN_FILE_LIST, transform=train_transform, **_ds),
    val=dict(split="val", data_list_file=VAL_FILE_LIST, transform=val_transform, **_ds),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True, eval_freq=0),  # every epoch (eval_freq>0 skips the epoch-end eval the CheckpointSaver needs)
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="IterCheckpointSaver", save_iter_freq=500, keep_history=False),
]
