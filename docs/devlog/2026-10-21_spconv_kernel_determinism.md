# 2026-10-21 — Stage-3 cascade not reproducible across processes: spconv kernel race

**Branch:** `nutufts_lartpc_spconv_determinism` (off `7b7b8a7`, independent of the pysbn M4 branch).
**Reference doc:** `docs/reference/LArFormer_Reproducibility.md` §3.3.
**Tools:** `lartpc/larformer_analysis/physics/repeatability_tests/probe_kernel_determinism.py`,
`slurm/submit_kernel_probe.sh`; fix in `pointcept/utils/spconv_determinism.py`.

## Symptom (found during the pysbn M4 smokes)
Two single-event `--deterministic` runs of `run_larformer_stage3_inference.py --input-mode
full-cascade` on the **same L40S in the same slurm job** differed: deghoster `P(real)`
by ≤2.8e-6 on 218,961 / 259,162 points, slicer mask probabilities by ≤1e-2, Stage 3 kept
5,232 vs 5,230 points. Which of the three events differed changed from pair to pair.
Hypotheses checked and ruled out: serialization order shuffle (`shuffle_orders=False` in
both configs and forced off on 20 modules by the script), `max_spacepoints` subsample
(forced `None`; raw count and coordinates identical), different GPU/driver (same card UUID).

## Localization
`probe_kernel_determinism.py` builds the cascade exactly like the stage-3 script, loads
one event and fingerprints (bit-exact GPU hash) the input and output of every module and
of `segment_csr`, `torch.sort/unique/argsort`, flash-attn, for repeated forwards in one
process (plain, re-uploaded batch, perturbed allocator) and across processes.

| run | L40S | A100 |
|---|---|---|
| in-process repeats (8 variants) | identical trace | identical |
| two processes, default spconv (C++ tuner) | first diff `enc1.block0.cpe.0` SubMConv3d, input identical; 1210/1472 events differ | identical in 3 trials |
| three processes, spconv Python tuner + kernel dump | process C picked `Simt…m64n64k8` instead of `m32n64k16` for the 48-ch CPE; first diff `enc0.block0.cpe.0` | same: one of three picked another tile and differed |
| two processes, pinned | identical | identical |
| two processes, whole slicer, pinned | identical (3840 events) | identical |

Cause: spconv 2.3.8 chooses the implicit-GEMM kernel per (dtypes, K, C, arch) by timing
all candidate tile shapes on first use (`spconv.algo.SimpleConv.tune_and_cache`, used via
its C++ twin by default). Candidates accumulate the 27-tap sum in different orders. Near
-equal timings make the winner a per-process race. Third-party kernel: no torch warning.

## Fix
`pin_spconv_kernel_choice()` sets `spconv.pytorch.ops.SPCONV_CPP_GEMM = False` (route
through the Python tuner) and replaces `CONV/GEMM.get_all_available` so the tuner sees one
canonical candidate per shape (first by descriptor string). `set_deterministic()` calls it,
so the three cascade inference scripts and the production launchers (`--deterministic`)
inherit it. Forward time unchanged (2.6 s deghoster / 4.3 s slicer on L40S).

## End-to-end validation
Stage-3 script, one process per event, entries 0/2/5 of run-1 BNB overlay file 1:
L40S three passes → 3/3 h5 files identical for every pair; A100-80GB two passes → 3/3.
Entries 1/3/4 still die in the pre-existing slicer GT-matcher CUDA assert (unrelated).
L40S vs A100 (both pinned) still differ: P(real) by ~2e-6, slicer masks by ~1e-3. Cross-arch
differences remain (other kernels), as the reference doc already states.

## Consequences / follow-ups
- Pinned output ≠ earlier timing-tuned output (different fixed kernel, ~1e-6). Regenerate
  golden references recorded before 2026-10-21; re-measure the §4.3 conformance map.
- The pin relies on spconv internals (`ops.SPCONV_CPP_GEMM`, `get_all_available`); after
  any spconv upgrade run `submit_kernel_probe.sh` once.
- Not merged or pushed. Scratch: `m4_scratch/determinism/{out,logs}`, worktree `m4_scratch/det_fix`.

## Addendum: the "GT matcher CUDA assert" (same day, same branch)

**Symptom.** `run_larformer_stage3_inference.py --input-mode full-cascade` died on run-1 BNB
overlay entries 1/3/4 with `CUDA error: device-side assert triggered` (index out of bounds)
reported at `matcher.py _pairwise_bce_cost`, with or without `--no-gt`; entries 0/2/5 ran.
A `CUDA_LAUNCH_BLOCKING=1` rerun attributes it to `cls_cost = -probs[:, gt_classes]`.

**Cause.** The cascade config's test split has `gt_source="particle"` (8-class particle
taxonomy, instance `origin_type` 0..6). `CascadedSlicer` hands the deghosted batch, GT
included, to the slicer, a 3-class model (nu / cosmic / no_object); in eval mode the slicer
runs its loss/matcher whenever `gt_instances_per_event` is present, and the matcher gathers
`(Q, 3)` class probabilities at class ids up to 5. Events with K=0 instances skip the matcher
(entries 0/2/5 have no particle instances), events with K>=1 assert. `--no-gt` only skipped
*forcing* `gt_source="particle"`; the config already had it, so GT still flowed in. The
keypoint2 script had worked around the same assert ("event-specific") by stripping GT.

**Fix (commit 2 on `nutufts_lartpc_spconv_determinism`).**
- stage-3 script: the slicer sees GT only when it is slice GT (`gt_source` slice/deghost);
  with particle GT the slicer input is stripped of `gt_instances_per_event`/`n_gt_instances`
  and the GT is re-attached to the deghosted batch for Stage-3 matching by replaying the
  deghoster keep (`P(real) > tau` from the slicer output; survivor counts checked).
  `--no-gt` now sets `gt_source="deghost"` (no instances) so it really disables GT.
- `HungarianMatcher.forward`: raises `ValueError` naming the class-range mismatch instead of
  a CUDA assert (which poisons the context and surfaces at an unrelated kernel).

**Validation (L40S pax064, pinned).** All six events complete; entries 1/3/4 now report
Stage-3 matching (8/8 IoU 0.83, 3/3 IoU 0.92, 4/4 IoU 0.86); `--no-gt` runs with matched=0/0.
Entries 0/2/5 are **bit-identical** to the pre-fix pinned run (3/3 files), so events without
particle instances are untouched.

**Observation, not fixed.** Entries 0/2/5 of a BNB overlay file carry zero particle GT
instances. Worth a look at the particle-GT builder / the events (out-of-fiducial or no
visible final state?) if Stage-3 efficiency is ever computed on this sample.
