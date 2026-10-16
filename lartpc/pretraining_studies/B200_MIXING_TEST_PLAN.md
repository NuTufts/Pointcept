# Plan: tests before mixing Tufts B200 (blackwell partition) into the scaling study

Written 2026-10-16. Status: PLAN ONLY, nothing queued. PI concern: machine-dependent
numerics (48% of events bit-identical between Tufts A100 and Polaris A100 at
inference, physics distributions statistically the same) could become a confound
if cells of the scaling grid run on different GPUs.

## Facts (checked 2026-10-16)

- `blackwell` partition: pax184-185, 8 x B200 each, MaxTime 2-00:00:00 (an L C/4
  cell fits in ONE link; full-C L needs 3), QOS normal (same 12-GPU/user cap),
  AllowGroups=blackwell -- user not yet in the group (`groups` shows ccgpu only).
  Both nodes idle.
- Container `pointcept_cuml.sif` = torch 2.5.0+cu124, cuDNN 9.1, flash-attn
  2.8.0.post2, spconv 2.3.8. CUDA 12.4 cannot run on B200 (sm_100 needs CUDA
  >= 12.8, torch >= 2.7). B200 therefore means a NEW container with rebuilt
  flash-attn, spconv, pointops and pointgroup_ops -- the same situation as the
  Isambard GH200 (aarch64) container. The software change is at least as large a
  factor as the silicon and must be measured separately from it.
- `pointcept/utils/env.py:set_seed` seeds python/numpy/torch only; cuDNN
  deterministic mode and `torch.use_deterministic_algorithms` are NOT set.
  spconv scatter/gather, pointops and the flash-attn backward use atomics, so
  two runs on the SAME GPU are not expected to be bit-identical either. Bit
  identity across GPUs is therefore the wrong criterion; the 48% figure needs a
  same-GPU rerun baseline before it means anything.
- Hardware is already mixed in the grid: full-C cells (L0, S1-S4, M1, M2,
  P1A.*, P5B.*) ran on Isambard GH200 (aarch64 container); every C/4 cell
  (S5-S11, M3-M6, L1-L4) runs on Tufts H200 (x86 container); the P1A.3/P1A.4/
  P5B.2/P05A.1x resumes switched GH200 -> H200 mid-run. The registry
  (`exp/registry_tufts.csv`, `exp/registry_isambard.csv`) has no hardware or
  container column; provenance is recoverable only from which file a run is in
  and from SLURM node lists.
- The effects the grid has to resolve: bracket differences of 0.01-0.03 probe
  mIoU (L2-L1 = -0.011, M4-M3 = +0.034) and ~0.1 in epoch-9 loss; paired
  event-bootstrap SE 0.0013 (identical crops), marginal SE 0.0045. Pretraining
  seed noise and probe-fit seed noise are still unmeasured (open items).

## Framing for a reviewer

Hardware/container is a nuisance factor. The claim to establish is an
equivalence statement, not a bit-identity statement: for a fixed recipe, the
cross-hardware difference is (a) no larger than the same-hardware seed-to-seed
difference and (b) small against a pre-declared margin delta equal to the
smallest effect the study claims (delta = 0.01 mIoU for probes, 0.03 for
epoch-9 loss). (b) is a two-one-sided (TOST) test on the paired CI. If both
hold, hardware is absorbed into the run-to-run noise term sigma_run and every
cell is reported with that term; if (a) fails, hardware becomes a BLOCKED
factor (whole comparisons on one hardware, never resumed across hardware) and
the fit gets a hardware indicator.

## Tests, cheapest first

### T0. Free, retrospective (do now, no GPUs)
1. Add `hardware` (GH200-isambard / H200-tufts / A100-tufts / B200-tufts) and
   `container` (sif name + torch/cuda version) columns to both registries and
   to every probe dir's `.done` record; fill from SLURM node lists (sacct
   NodeList) for past jobs. Cost: a script; makes any later blocking possible.
2. Loss-curve continuity at the GH200 -> H200 resume points (P1A.3, P1A.4,
   P5B.2): compare the epoch-to-epoch loss decrement across the switch with
   the decrements of neighbouring epochs and with P1A.1/P1A.2 (finished on
   GH200). A visible step at the switch is the one signal that would already
   invalidate mixing; its absence is weak but free evidence.

### T1. Forward-pass numerics (minutes per GPU; A100 now, B200 when access lands)
Tool: `probe_per_event_eval.py` (frozen backbone + saved head, worker-seeded
identical crops, ~1 min per backbone). Backbones: L1, M4, S9 final snapshots.
1. Same-GPU baseline: run twice on one A100 (same seed). Record fraction of
   events with bit-identical per-event IoU, max |delta logit| and delta mIoU.
   This calibrates the 48% number.
2. Cross-silicon, same container: A100 vs H200 (old container). Paired
   per-event delta + bootstrap CI (`bootstrap_probe_ci.py`).
3. Cross-container, same silicon: new container vs old on A100 and on H200.
4. B200 (new container only, since the old one cannot run there) vs H200-new.
Acceptance: every paired delta mIoU CI inside +-0.005 (half the probe margin)
and per-class deltas without a consistent sign. Expected cost < 1 GPU-hour.

### T2. Probe-fit level (hours; isolates the training loop, 1 GPU each)
Refit the frozen probe on one backbone (L1 final snapshot) in a 2 x 2 (+2):
  {A100 old container, B200 new container} x {probe seed 0, probe seed 1}
  plus {A100 new container, H200 new container} at seed 0.
~2.3 h each, 6 jobs, ~15 GPU-hours. Compare final mIoU and the paired
per-event eval of each head against seed-to-seed spread on the same GPU. This
also closes the open "probe-fit seed noise" item for the grid.
Acceptance: |hardware delta| <= |seed delta| and both within +-0.01.

### T3. Pretraining cell level (the test the PI proposed; 15 h per S cell)
A single S9 repeat on B200 cannot be interpreted alone: without a same-hardware
seed replicate there is no yardstick, and S9 (seed 0) vs S9-B200 (seed 0) is a
different-hardware AND different-container draw. Minimal valid design, all at
the S9 recipe (mup-base S width, base LR 1.6e-3, C/4, 4 GPUs, batch 48):
  a. S9r  = seed 1, H200, old container      (needed anyway for fit error bars)
  b. S9b  = seed 0, B200, new container      (hardware + container)
  c. S9n  = seed 0, H200, new container      (container only; optional but it
            is the only way to attribute a difference to silicon vs software)
Needs a @SEED@ placeholder in `gen_p05_configs.py` SSL_TEMPLATE (seed is
hard-coded 0) and a B200 variant of `submit_pretrain_tufts.sbatch`
(partition blackwell, gres gpu:4, CONTAINER override, 4 GPUs and per-GPU batch
unchanged so the global batch and DDP reduction pattern stay the same).
Compare, per pair: epoch-by-epoch loss (9 values), final probe mIoU with the
paired event bootstrap on identical crops, and the 8-snapshot probe curve.
Acceptance: |S9b - S9| and |S9n - S9| no larger than |S9r - S9| on loss and
probe, and all three within the margins (0.03 loss, 0.01 mIoU). If the seed
spread itself exceeds 0.01 mIoU the brackets need seed replicates regardless
of hardware, which is the more important finding.
Cost: 2-3 cells x ~60 GPU-h. S9b runs on the idle blackwell nodes without
waiting for H200s but counts against the same 12-GPU cap.

## Rules once B200 is in use (whatever T1-T3 show)
- Block by hardware: every direct comparison (a bracket, a seed pair, a
  tuned-vs-untuned pair) runs entirely on one GPU type and one container.
- Never resume a fit cell across hardware; the paused P1A/P5B resumes already
  did, and they are not fit cells.
- Put whole new tiers on B200 (e.g. the tuned full-C grid or XL at C/4) and
  include one bridging replicate (S9 or M4 recipe) on each hardware so the
  tiers can be joined with a measured offset.
- Registry hardware/container columns are mandatory from now on.
- The pacer must count blackwell jobs: `pace_gpu_queue.sh` queries
  `squeue -p gpu` only, so B200 jobs would be invisible to it and the cap
  would be violated. Change to `-p gpu,blackwell` before the first B200 job.

## Prerequisites and order
1. Blackwell group membership (IT).
2. New container: torch >= 2.7 (cu128), flash-attn with sm_100, spconv cu128
   build, pointops/pointgroup_ops recompiled; validated on A100/H200 by T1.3.
3. T0 now; T1 on the day access lands; T2 the same week; T3 after L3/L4
   (queued behind the brackets, or S9b immediately on blackwell since it does
   not compete for H200s).
