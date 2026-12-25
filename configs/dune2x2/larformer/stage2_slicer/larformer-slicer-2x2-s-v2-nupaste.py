"""
2x2 slicer v2: as larformer-slicer-2x2-s-v1.py plus two measures against the weak nu tagging of v1 (60 % of true nu
slices labelled nu; nu slices are ~10 % of all slices):
  * nu copy-paste: half of the training spills get one in-LAr nu interaction from another spill added at its
    original detector position (NDLArLArFormerDataset nu_paste_prob); validation spills are untouched;
  * class weight 2 on the nu class in the query classification loss.
"""

_base_ = ["./larformer-slicer-2x2-s-v1.py"]

data = dict(train=dict(nu_paste_prob=0.5, nu_paste_max_overlap=0.02))
model = dict(loss_kwargs=dict(class_weights=[2.0, 1.0, 1.0]))  # nu, external, no_object (no_object_weight overrides)
save_path = "exp/dune2x2/larformer/slicer_2x2_s_v2_nupaste"
epoch = 8
eval_epoch = 8
