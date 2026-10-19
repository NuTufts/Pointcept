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


## T0 results (done 2026-10-16)

Tool: `probe_orchestration/build_hardware_provenance.py --nodes probe_orchestration/nodes_gpu_types.map`
(one row per job segment from the `events.out.tfevents.<ts>.<host>` files and
the appended train.log; writes `exp/provenance_runs.csv`, `exp/provenance_probes.csv`;
snapshot `provenance_runs_2026-10-16.csv`). exp/ is untracked; rerun to refresh.

**Provenance.** 48 runs, 146 job segments. GH200 only: P05*, P5A*, P5E.S5/S6/S7,
M3, L1. H200 only: P5E.S8-S11, M4-M6, L2-L4. GH200 then H200 (resumed): P1A.1-4/4b,
P5B.1-3, P5E.L0, M1, M2, S1-S4. All 482 probes: Tufts A100 (pax049-052, 105, 106,
142-144, 007, 003).

**Resume continuity.** 75 segment boundaries with completed epochs on both sides
(62 same-cluster, 13 cross-cluster). Statistic: loss decrement across the boundary
minus the mean of the neighbouring decrements ("excess"; + = loss step up).
Big-data cross-cluster boundaries: L0 -0.010, M1 -0.002, S1 -0.006, P1A.1 +0.019,
P1A.2 -0.001, P1A.3 +0.002, P1A.4 0.000, P5B.1 -0.006, P5B.2 +0.010 -- all inside
the +-0.02 same-cluster scatter at the same training stage. **No step from the
GH200/aarch64 -> H200/x86 + container switch itself.** The cleanest case is P1A.3
(EXTBNB data, no truth labels, resumed 2026-10-08): +0.002.

**But S2 +0.038, S3 +0.041, S4 +0.069** (persistent: S4 sat at 4.127-4.129 for 10
epochs on GH200, jumped to 4.19 at the first Tufts epoch and stayed at 4.17-4.19
with 3x larger epoch-to-epoch scatter for the next 25 epochs; same-cluster
resumes of the same cells gave +0.005/+0.008). Cause is NOT hardware: it is the
in-place A2 label expansion of 2026-08-19 (see
label-expansion-contaminates-probe-split). The cells resumed on Tufts before
08-19 (L0 Aug 12, M1 Aug 14, M2 Aug 16, S1 Aug 18) show nothing; the three
resumed after (S2 Aug 21, S3 Aug 23, S4 Aug 25) all step. Mechanism: pretraining
configs use `label_version='asis'` (0 of 23 set it), and `drop_cosmics`
(fires with p=0.9) keeps `origin == 1` points, read from the rewritten `origin`.
In S4's 6,495-file list 3,394 files (52%) have mtime 2026-08-19; in 214 sampled
expanded files 20.5% of points changed origin (neutrino 2.85% -> 4.54%, cosmic
34.6% -> 53.4%, unknown 62.5% -> 42.0%), so the retained point set under the
cosmic drop grew by +59% relative on those files. The small-data cells had
memorised their training set and show the input change immediately; big-data
cells started after 08-19 never saw the old inputs, so there is no boundary to
see it at (P5B.2 mix_clean, resumed Oct 14, +0.010 is the only MC-containing
post-08-19 boundary, and it is small).

**Consequence for the grid.** Every Isambard-vs-Tufts cell comparison differs in
hardware+container AND in the cosmic-drop label version: S5/S6/S7 (GH200,
pre-expansion) vs S8-S11 (H200, expanded); M3 vs M4-M6; L1 vs L2-L4. The L2-L1
probe gap (-0.011) and the S LR optimum sit on this seam. The brackets
M5/M6/L3/L4 vs M4/L2 are internally consistent (all H200, all expanded).
Probes are unaffected (label_version=precomplete, true_points_only).

**Follow-ups (PI decision 2026-10-16: item 2 QUEUED as P5E.S9P, head of the
pacer chain order, jobs 5327008 -> 5327009; items 1 and 3 still open and
depend on what S9P shows).**
1. Pin `data.train.label_version='precomplete'` in every FUTURE pretraining
   config (gen_p05_configs.py SSL_TEMPLATE). This restores the pre-08-19 input
   definition used by all Isambard cells and matches the probe protocol, but
   makes new cells differ from M4/L2/S8-S11. Do not change running cells.
2. Measure the data-version effect directly at S: one S9-recipe cell with
   precomplete (H200, seed 0) against the existing S9 (asis). 15 h. It also
   tells whether the S5-S7 vs S8-S10 LR curve needs a correction.
   Status: queued 2026-10-16 18:37 as P5E.S9P
   (`label_version="precomplete"` on train and val; config generated by
   gen_p05_configs.py, otherwise byte-identical to S9). Acceptance as in T3:
   paired per-event bootstrap of the probe at 3.07M images and the epoch-9
   loss. |S9P - S9| within the seed yardstick (S9r, when run) = data version
   is subleading, grid stands; larger = the Isambard-vs-Tufts pairs need
   precomplete reruns (S8-S11 at least; M4/L2 brackets stay valid among
   themselves).
   RESULT 2026-10-19: S9P - S9 = -0.0037 mIoU [-0.0056, -0.0018] (paired event
   bootstrap, head_last, 3.07M images): inside the +-0.01 margin, so no probe
   reruns are needed and cross-cluster probe comparisons stand. Epoch-9 loss
   4.121 vs 4.183 (-0.062): the loss axis is NOT comparable across label
   versions (twice the 0.03 hardware margin). For the loss-primary fit either
   apply the offset to the Isambard cells, re-evaluate all checkpoints on one
   label version, or rerun S5-S7/M3/L1 on Tufts. Item 1 (pin precomplete in
   future configs) is still open; whichever version is chosen, every future
   cell must state it in the registry (item 3).
3. Put the `label_version` of each cell in the registry notes; the provenance
   CSV now carries hardware/container; the data version follows from the job
   start date (>= 2026-08-19 on Tufts = expanded) until (1) is in place.

## Container route (findings 2026-10-16)

- **spconv is not the hard part any more.** Pointcept forked cumm and spconv
  (github.com/Pointcept/cumm v0.8.2, Pointcept/spconv v2.3.8, released
  2026-04-03; build repo Pointcept/spconv_package, `CUMM_CUDA_ARCH_LIST=all`,
  cumm maps CUDA 12.8 -> max arch 10.0). The published
  `spconv_cu128-2.3.8-cp312-manylinux_2_28_x86_64.whl` was checked with cuobjdump:
  411 kernels each for sm_75/80/86/89/90/100/120 (sm_100 = B200). cu130 wheels
  exist too. So: `pip install` the cumm_cu128 + spconv_cu128 wheels, no source build.
- **Base image:** NGC `nvcr.io/nvidia/pytorch:25.0x-py3` (x86). 25.01+ are
  Blackwell-optimised; 25.06 = torch 2.8.0a0, CUDA 12.9.1, Python 3.12, TE 2.4.
  Same family as the Isambard recipe (`isambard/container/pointcept.def` used
  24.10 on aarch64), so that def is the template: swap the base tag, set
  `TORCH_CUDA_ARCH_LIST="9.0;10.0"` (one image for H200 AND B200 -- required for
  the T1.3 container-only comparison), replace the cumm/spconv source build by the
  wheels, keep pointops/pointgroup_ops/pointseg/pointops2 `setup.py install`.
  Verify: whether the NGC image ships flash-attn (24.10 did; 25.0x unverified) --
  else `pip install flash-attn==2.8.x --no-build-isolation` (prebuilt wheel for
  the matching torch/cu if available, otherwise ~1 h compile, MAX_JOBS=16);
  and that cu128 wheels load on a cu129 runtime (12.x minor compatibility;
  if not, use the 25.02/25.03 tag with CUDA 12.8).
- **Utonia images** (`hughbertlong/utonia-cu128-x86-ubuntu24.04-flashattn`,
  `.../utonia-cuda-128-rtx-blackwell`): community-built (Utonia issue #28) for an
  RTX PRO 6000 (sm_120, consumer Blackwell) and tested on Ada; no Dockerfile,
  torch version and arch list unpublished. The inspection pull was not completed
  (see below). Not needed given the wheels above; at most a reference.
- **Where to build: on Tufts, inside a SLURM job, not on a laptop.** Rootless
  builds work here without subuid: `apptainer build --sandbox dir docker://...`
  succeeds, `apptainer exec --writable dir` lets pip/nvcc write (apk/apt also
  work in the user namespace), and `apptainer build img.sif dir` produces the
  image (tested 2026-10-16 with alpine; `--fakeroot` on a .def fails in %post).
  That is the same sandbox -> localimage path the current pointcept_cuml.sif
  was made with. Compiling needs nvcc and cores, not a GPU: use a batch CPU
  job (16 cores, 64 GB, 4 h) with `APPTAINER_TMPDIR`/`APPTAINER_CACHEDIR` on
  /cluster/tufts/wongjiradlabnu (disk). **Never on a login node under /tmp:
  /tmp is a tmpfs in RAM; the 13 GB image pull there OOM-killed this session.**
  Smoke-test the sif on an H200 (interactive job, old vs new container, T1.3)
  and on a B200 once the group membership lands.
