"""
DUNE 2x2 linear semseg probe (sem8) on frozen Sonata S snapshots (plan §5).
Port of configs/lartpc/p05/linearprobe-sonata-p5e-smallwidth-tufts.py (MicroBooNE frozen probe protocol):
frozen teacher backbone, up-cast to full resolution (up_cast_level=4 -> 400 channels), one nn.Linear head,
Focal(+inverse-frequency weights from segment_counts) + 0.1 Lovasz, AdamW lr 1e-3 OneCycle, batch 64, A100 + xformers.

2x2 differences: NDLArPointsDataset whole spills (no crop), 4 input channels (xyz + log Q), grid 0.3 cm,
coord_scale 22.34 cm, x/y/z flips, MiniRun6.5 final train/val lists, spills with >= 50 hits.
Budget (epoch=2 at lr 1e-3, ~2.8k iters) is provisional: calibrate on 3 snapshots as MicroBooNE WP3.5 did, then freeze.

Per snapshot:  --options weight=<snapshot.pth> save_path=exp/dune2x2/probes/<run>.<probe>/<snapshot> (wandb name = last two parts)
Random-init control: weight=None.
"""

_base_ = ["../../../_base_/default_runtime.py"]

seed = 0
batch_size = 64
batch_size_val = 64
num_worker = 14
num_worker_val = 12
mix_prob = 0.0
empty_cache = False
enable_amp = False
evaluate = True
find_unused_parameters = False

flash_backend = "xformers"
amp_dtype = "float16"

enable_wandb = True
wandb_project = "dune2x2_semseg"
save_path = "exp/dune2x2/probes/default"

epoch = 2
eval_epoch = 2
base_lr = 1.0e-3

DATA = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists/"
TRAIN_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.prompt.train.txt"
VAL_FILE_LIST = DATA + "MiniRun6.5_1E19_RHC.prompt.val.txt"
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
    freeze_backbone=True,
    # sem8 hit fractions, MiniRun6.5 final train (every 35th file, spills >= 50 hits)
    class_priors=[0.029, 0.434, 0.093, 0.088, 0.250, 0.006, 0.085, 0.016],
)

optimizer = dict(type="AdamW", lr=base_lr, weight_decay=0.0)
scheduler = dict(type="OneCycleLR", max_lr=[base_lr], pct_start=0.05, anneal_strategy="cos",
                 div_factor=1000.0, final_div_factor=1000.0)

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
           other_as_ignore=True, return_segment_counts=8, test_mode=False, loop=1,
           strength_clip_min=0.0)  # prompt Q can be negative
data = dict(
    num_classes=8,
    ignore_index=-1,
    names=class_names,
    train=dict(split="train", data_list_file=TRAIN_FILE_LIST, transform=train_transform, **_ds),
    val=dict(split="val", data_list_file=VAL_FILE_LIST, transform=val_transform, **_ds),
)

hooks = [
    dict(type="SonataCheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True, eval_freq=500),
    dict(type="CheckpointSaver", save_freq=None),
]
