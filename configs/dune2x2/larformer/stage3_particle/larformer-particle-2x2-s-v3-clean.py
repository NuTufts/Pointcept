"""
LArFormer Stage-3 particle segmenter for the 2x2: larformer-particle-2x2-s-v1 with one change per paragraph below.

Clean labels: hits of merged low-energy daughters that are detached from a mu / pi / p / other track are taken out of its
instance, and instances with no hit of their own trajectory (mostly neutrons called protons) are dropped
(NDLArLArFormerDataset, clean_track_instances).
"""

_base_ = ["./larformer-particle-2x2-s-v1.py"]

data = dict(
    train=dict(clean_track_instances=True), val=dict(clean_track_instances=True), test=dict(clean_track_instances=True),
)

save_path = "exp/dune2x2/larformer/particle_v3_clean"
