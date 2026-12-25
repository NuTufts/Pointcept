"""From-scratch baseline of larformer-particle-2x2-s-v1.py: same architecture, random encoder, all weights trained."""

_base_ = ["./larformer-particle-2x2-s-v1.py"]

model = dict(backbone_weight=None, freeze_backbone=False)
save_path = "exp/dune2x2/larformer/particle_2x2_s_v1_scratch"
