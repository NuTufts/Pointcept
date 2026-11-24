# Physics probes: does the frozen feature know how particles lose energy?

A benchmark alongside the semseg linear probe and the zero-shot clustering.  It quantifies how much of the
*energy-loss physics* of each particle type is embedded in a frozen Sonata feature: where along its trajectory a point
sits (arrow of time), how far it is from the particle's start and end (residual range, i.e. the Bragg-peak side),
and, with the truth sidecars, its remaining kinetic energy.  Every readout is scored per particle and per class on
held-out events, against a geometry-only control.

## Stages

1. **Target cache (CPU, once per event set)** — `build_target_cache.py` via `targets_cpu.sbatch`.
   Per event: geodesic distance from the start/end keypoints along the particle's own kNN graph, progression s,
   particle id, kind (track / shower); remaining-KE fraction and time from a Geant4 step-table sidecar when present
   (`targets.py`).  Built on the point set the linear-probe val pipeline returns for WHOLE events (no crop, cosmics kept).
2. **Feature cache (GPU, once per checkpoint)** — `extract_feature_cache.py` (via `analysis_gpu.sbatch`).
   Frozen backbone + up_cast features (what the linear probe reads) on whole events, <= 60 points per particle and
   <= 3,000 per event, plus per-particle endpoint means (5 cm around each end) for the direction test.
3. **Readouts (GPU, one job per checkpoint)** — `run_readouts.py` -> `results/<set>/<run>_img<N>.json` + `_rhos.npz`.
   ridge (linear), MLP (non-linear), kNN, the geometry-only `input` control, and the pairwise which-end classifier.
   Splits by event (fit 60 % / select 20 % / test 20 %), identical for every checkpoint.
4. **Table** — `compare_checkpoints.py results/<set>/*.json [--classes] [--ref <json>]` gives medians with event-bootstrap
   intervals and paired per-particle deltas against a reference checkpoint.

`launch_bench.sh` chains 1-3 for a checkpoint list.  Event set `val5k` = the standard 5,000-event val list
(h5list_v3_mc_only_val_tufts.txt), the same events the semseg probe scores.

## Metrics
within-particle Spearman rho of the readout vs the target (median over particles, event-bootstrap 68 % interval,
fraction of particles ordered the right way), global Spearman, R^2; pairwise which-end accuracy per class.
Compare checkpoints with the paired deltas (same particles), not the raw medians.

## Adding a target
Extend `targets.build_targets` + `TARGET_KEYS` and add a line to `readouts.TARGETS`; rebuild the target cache.
Energy-based targets (true dE/dx, KE) need the ROOT sidecars (`../arrow_of_time/extract_mcsteps_sidecar.py`).
