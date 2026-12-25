"""
LArFormer Stage-3 particle segmenter for the 2x2: larformer-particle-2x2-s-v1 with one change per paragraph below.

Clean labels: hits of merged low-energy daughters that are detached from a mu / pi / p / other track are taken out of its
instance, and instances with no hit of their own trajectory (mostly neutrons called protons) are dropped
(NDLArLArFormerDataset, clean_track_instances).

No origin: the per-query start-point head is removed. That takes away its loss, its term in the Hungarian matching cost, and
the position embedding of the predicted origin that each decoder layer added to the query position. Start and end points
come from Stage 4. The denoising queries (training only) are still anchored near the true start point.
"""

_base_ = ["./larformer-particle-2x2-s-v1.py"]

data = dict(
    train=dict(clean_track_instances=True), val=dict(clean_track_instances=True), test=dict(clean_track_instances=True),
)

model = dict(enable_origin_head=False, loss_kwargs=dict(weight_origin=0.0, cost_origin=0.0))

_coord_scale = 129.0 * 3**0.5 / 2.0 / 5.0
hooks = [
    dict(type="CheckpointLoader", extend_scheduler=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="LArFormerParticleEvaluator", best_metric="mask_iou_mean", report_origin_error=False,
         class_names=["e", "gamma", "mu", "pi", "p", "other", "no_object"],
         coord_scale=_coord_scale, probe_freq=500, probe_max_events=256),
    dict(type="LREpochScheduler"),
    dict(type="CheckpointSaver", save_freq=5),
    dict(type="IterCheckpointSaver", save_iter_freq=200, keep_history=False),
    dict(type="SignalCheckpointHook", check_every_n_iter=30),
]

save_path = "exp/dune2x2/larformer/particle_v3_clean_noorigin"
