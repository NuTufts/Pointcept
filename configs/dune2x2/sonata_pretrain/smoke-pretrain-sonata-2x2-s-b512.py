"""P0 smoke test (plan §3.3): the S config at batch 512 spills, stopped after 150 steps."""
_base_ = ["./pretrain-sonata-2x2-s-wei5r70m4u2son.py"]
batch_size = 512
hooks = [
    dict(type="CheckpointLoader", extend_scheduler=False),
    dict(type="ModelHook"),
    dict(type="WeightDecaySchedular", base_value=0.04, final_value=0.2,
         extend_scheduler=False, original_total_steps=None, cooldown_iters=0),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="BatchCompositionLogger", log_frequency=50, segment_key="global_segment"),
    dict(type="PrototypeUsageLogger", log_frequency=10, prefix="prototypes"),
    dict(type="FeatureStdMonitor", log_frequency=10, prefix="feature_std",
         monitor_student=True, monitor_teacher=True, track_channels=False),
    dict(type="StopAtIter", stop_iter=150),
]
