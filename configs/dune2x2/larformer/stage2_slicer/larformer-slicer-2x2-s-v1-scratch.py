"""From-scratch baseline of the 2x2 slicer: same architecture and recipe as larformer-slicer-2x2-s-v1.py, but the
S encoder starts from random weights and trains end to end (no pretraining)."""

_base_ = ["./larformer-slicer-2x2-s-v1.py"]

model = dict(backbone_weight=None, freeze_backbone=False)
save_path = "exp/dune2x2/larformer/slicer_2x2_s_v1_scratch"
