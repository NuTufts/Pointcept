"""
DUNE 2x2 LoRA FINE-TUNE from an SSL checkpoint (shift study, plan §7): the intermediate point between the frozen
linear probe and the full fine-tune (finetune-sonata-2x2-s-sem8.py). Same data, losses, schedule and 30 epochs as the
full fine-tune; the encoder is frozen and low-rank adapters are trained in the teacher encoder (the branch the
segmentation forward uses) together with the linear head.
  sbatch slurm_scripts/dune2x2/submit_supervised.sbatch <this config> <save_path> "weight=<snapshot.pth> [options]"
Options worth scanning: model.lora_rank, model.lora_alpha, model.lora_target_modules (add fc1 fc2 for the MLPs).
OneCycleLR needs one max_lr per parameter group, [default, lora, head]: a scalar would give every group the same lr.
"""

_base_ = ["./supervised-ceiling-sonata-2x2-s-sem8.py"]

save_path = "exp/dune2x2/supervised/lora-s-sem8"
flash_backend = "flash_attn"
base_lr = 5.0e-4
lora_lr = 5.0e-4
head_lr = 1.0e-3

model = dict(
    _delete_=True,
    type="SonataLoRASegmentor",
    num_classes=8,
    backbone_out_channels=400,
    lora_rank=16,
    lora_alpha=32.0,
    lora_dropout=0.05,
    lora_target_modules=["qkv", "proj"],  # attention qkv / output projection (+ the pooling projections)
    lora_scope="teacher.backbone",
    freeze_backbone_non_lora=True,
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
    class_priors=[0.029, 0.434, 0.093, 0.088, 0.250, 0.006, 0.085, 0.016],
)

optimizer = dict(type="AdamW", lr=base_lr, weight_decay=0.01)
param_dicts = [
    dict(keyword="lora_", lr=lora_lr, weight_decay=0.01),
    dict(keyword="seg_head", lr=head_lr, weight_decay=0.0),
]
scheduler = dict(type="OneCycleLR", max_lr=[base_lr, lora_lr, head_lr], pct_start=0.06, anneal_strategy="cos",
                 div_factor=100.0, final_div_factor=1000.0)

hooks = [
    dict(type="SonataCheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True, eval_freq=709),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="IterCheckpointSaver", save_iter_freq=500, keep_history=False),
]
