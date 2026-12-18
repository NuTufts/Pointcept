"""
DUNE 2x2 FULL FINE-TUNE from an SSL checkpoint (control for the semseg shift study, plan §7): identical to
supervised-ceiling-sonata-2x2-s-sem8.py (all weights trained, same recipe and schedule) except that the encoder starts
from a Sonata snapshot given by `weight=` instead of random init.
  sbatch slurm_scripts/dune2x2/submit_supervised.sbatch <this config> <save_path> "weight=<snapshot.pth>"
"""

_base_ = ["./supervised-ceiling-sonata-2x2-s-sem8.py"]

save_path = "exp/dune2x2/supervised/finetune-s-sem8"
hooks = [
    dict(type="SonataCheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True, eval_freq=2000),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="IterCheckpointSaver", save_iter_freq=500, keep_history=False),
]
