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

**Observation, resolved.** Entries 0/2/5 of the BNB overlay file carry zero particle GT
instances because the neutrino vertex is outside the active volume in all three
(x=300 cm; y=-151/z=1060 cm; y=-138 cm) and no neutrino-origin energy is labelled in the
images (`triplet_data/origin` has no origin-1 spacepoints, `nu_vertex_is_visible=0`).
Entry 0 is CC with a 344 MeV muon and a pi0 that never enter the TPC; 2 and 5 are NC with
only neutrons / sub-20 MeV protons. Zero GT is correct; an efficiency denominator on this
sample needs a fiducial or visible-energy requirement.

## Addendum 2: cross-GPU (L40S vs A100) differences and the Stage-3 handoff

**Question.** With spconv pinned, how to widen decision margins so the two architectures
agree? Measured first (pinned validate runs, `xarch_report.py`): deghoster `P(real)` moves
≤3e-6 and no keep flips; slicer mask probs move up to 2.4e-2 but 0 slice-id flips; the
Stage-3 input cut (nu mask prob > 0.5) flips 8/1/0 SPs on entries 0/2/5; because Stage 3
recenters on the exact centroid of the kept set, those few SPs shift every coordinate
(0.36 cm), re-partition the 8 cm voxel grid (81→79 voxels) and on the cosmic-only entry 0
the segmenter's query classes move by 0.3–0.9 (4 vs 7 active queries, 3696/5224 shared SPs
change class). The amplifier, not the cuts, is the problem.

**Implemented (commit 3 on `nutufts_lartpc_spconv_determinism`, all default-off).**
- `cascade_particle_filter.recenter_coord_norm_to_per_event_centroid(snap_norm=)`: centroid
  rounded to a multiple of the pitch (8 cm recommended) so the voxel partition is anchored to
  the detector frame.
- `build_nu_keep_mask(hysteresis_band=, hysteresis_radius_norm=, coord_norm=)`: core above
  τ+band, band SPs kept only within the radius of a core SP (elementwise distances, no cdist
  GEMM). `nu_mask_prob_max()` records the thresholded quantity.
- `CascadedParticleSegmenter(recenter_snap_cm, nu_keep_hysteresis_band,
  nu_keep_hysteresis_radius_cm, coord_scale)` for the model path (fullcascade / keypoint2);
  stage-3 script flags `--stage3-recenter-snap-cm`, `--stage3-nu-keep-band`,
  `--stage3-nu-keep-radius-cm` override the config; `stage3/stage2_nu_mask_prob` and
  `stage3_meta/{recenter_snap_cm,nu_keep_hysteresis_band,nu_keep_hysteresis_radius_cm}` are
  written.
- Unit-tested on synthetic data (hard cut unchanged at band=0; band SPs kept/dropped by
  distance; snap arithmetic). Scratch: `m4_scratch/determinism/{validate_margin.sbatch,
  xarch_report.py, out/margin_*}`.

**Cross-GPU validation (L40S pax064 vs A100 pax141, six events, `margin_*_615523[35]`).**
Base handoff: 13 Stage-3 input SPs differ, 5 query flips (entry 0: 4 vs 7 active), 3696
per-SP class flips. Snap 8 cm + band 0.05/1.5 cm: 7 input SPs differ, 0 query flips, 88
per-SP flips (entry 0, slicer-level jitter, no longer amplified), identical recentered
coordinates on 5/6 events. The exception (entry 5) was a band SP 380 cm from the slice
(prob 0.458 vs 0.433) moving the centroid 2.5 cm across a snap boundary → the recentering
now uses the hysteresis core only (`stage3_centroid_mask`). Final (`marginv2_*_61557{97,98}`):
recentered coordinates identical on 6/6 events, 0 query flips, 88 per-SP flips (entry 0),
7 band-edge input SPs; GT matching identical (8/8, 3/3, 4/4; IoU 0.750 / 0.924 / 0.852).

**Ablation (same L40S, `marginabl_l40s_6155476`): Stage 3 is sensitive to cm-scale
translations.** Snap only (same SPs, cloud shifted ≤4 cm): 37 query flips, 2703 per-SP
flips, pair IoU 0.834→0.807 (ev1), 0.857→0.808 (ev4). Band only: similar. So the IoU
differences between variants are the model's sensitivity, not a gain/loss of the knobs; they
freeze one realisation of a sensitive model. Production adoption needs a validation-sample
comparison; the durable fix is training Stage 3 with recentering-origin jitter (± one coarse
voxel) and the snapped centroid.

Not merged or pushed. Default behaviour unchanged (all knobs default-off); only the
`stage3/stage2_nu_mask_prob` field (previously zeros) and three `stage3_meta/*` attributes
are new in the output files.

## Addendum 3: validation-sample study of the knobs (same day)

**Question.** Are the margin knobs acceptable as a production default? Six events could not
say. **Samples** (user's choice: the isotropic gamma gun, hardest and the program's focus, plus
an in-distribution multi-particle control): 3,000 gun events with a converted photon and
E_vis ≥ 20 MeV (`select_isogamma_events.py`, seed 0; 54 % of the sample qualifies, one GT
photon per event, CORSIKA cosmics unlabelled so they are invisible to the pair metrics) and
the run-3 overlay `merged_sp_confusion_test2000.txt`. **Method.** Paired same-GPU runs
(`slurm/submit_pair_study.sh`: 20 A100 shards of 250 events, each event base then knobs in
the same job; ~7 s/event; 33 GB of stage3pred), distilled with `particle_eval/analyze_event.py`,
compared with `pair_summary.py` (paired differences, bootstrap CIs, gun metrics binned in E_γ).

**Result** (full tables in the reproducibility doc §3.4). Mean pair IoU and class accuracy are
unchanged within ± 0.01 on both samples (gun IoU 0.833 → 0.832, overlay 0.766 → 0.767), but
8 % of Stage-3 points change class in both samples, 39 % of overlay GT pairs move by > 0.1 IoU,
and photons lose coherently: overlay photon class accuracy 0.818 → 0.773 (−0.045 [−0.088,
−0.008]), gun 200–400 MeV completeness −0.013 and purity −0.016 (intervals exclude zero),
400–800 MeV class accuracy −0.019. Other classes within noise. **Decision: knobs stay
default-off; not for production.** Next, if wanted: snap-only and band-only at the same scale
to attribute the photon loss (likely the band's ~1 % of added low-confidence edge SPs), and
the training-side fix. Outputs: `m4_scratch/determinism/study/` (jobs 6158224 / 6158225).

## Addendum 4: snap-only arm (same day)

**Question** (user: "try the snap for now"). Does the 8 cm centroid snap alone carry the
cross-GPU benefit, and is it the snap or the band behind the churn / photon loss? **Method.**
The paired launcher gained `ARM` / `ARMFLAGS` / `RUN_BASE` and `pair_summary.py` an `--arm`
option; a snap-only arm was run against the existing base outputs on both samples (20 A100
shards, ~10 min each; Stages 1–2 bit-identical across the nodes involved), and the full-knobs
arm was read against the snap arm to isolate the band's increment. The six smoke events were
re-run base + snap-only on an L40S and an A100 (`xarch_report.py`).

**Result** (tables in the reproducibility doc §3.4). Cross-GPU: snap alone → recentered coords
identical 6/6, point class flips 3,696 → 90, query flips 5 → 2 (full knobs: 88 / 0). At scale:
base → snap flips 6.9 % of Stage-3 point classes on both samples and moves 39 % of overlay GT
pairs by > 0.1 IoU — the same as the full knob set; snap → snap + band flips another 6.3 %;
base → snap + band 8 %. The churn is a fixed population of sub-voxel-ambiguous points that any
input perturbation re-draws, not something the knobs add. Means neutral. Overlay photon IoU
−0.030 [−0.058, −0.004] under the snap (406 pairs; +0.009 for the band on top; gun photons
−0.001 on 2,977 pairs). **Decision: the band is dropped from consideration; the snap alone is
the candidate if a handoff knob is enabled before the retrain, but it stays default-off** —
enabling it is a one-time re-draw of 7 % of point classes relative to today's goldens. A 4 cm
snap arm would tell whether the overlay photon dip is systematic. Outputs:
`m4_scratch/determinism/study/{out,analysis}/*/snap`, `summary/*_snap_report.txt`,
`summary/*_bandgiven_report.txt`, `m4_scratch/determinism/out/xsnap_*`.

## Addendum 5: cross-GPU at scale — the benefit side (same day)

**Question** (user: the same-GPU tables isolate the cost of each intervention; what is the
cross-GPU change for base, snap-only and snap + band?). **Method.** All three arms re-run on
L40S for both samples (40 shards), each A100 arm paired with its L40S twin via symlinked study
dirs and `pair_summary.py`; `xarch_report.py` for the Stage-1/2 attribution.

**Result** (table in the reproducibility doc §3.4). Cross-GPU point class flips: base 2.06 % /
4.05 % (gun / overlay), snap 1.37 % / 3.48 %, snap + band 1.39 % / 2.96 %. The Stage-3 input
set differs across GPUs in 26 % / 37 % of events, entirely through the nu-keep mask at τ_loose
(zero slice-id flips; 10 / 20 whole-slice flips carry two thirds of the differing SPs), and
Stage 3 re-draws ~150–200 point classes per event from 4–5 differing SPs even when the snapped
recentering is identical (626 of 630 small-difference gun events). The six-event smoke set was
a lucky draw. **Decision: the margin knobs are not worth enabling — a 7 % one-time re-draw to
remove ~0.6 point of a 2–4 % cross-GPU flip rate.** They stay default-off; the code remains as
the measurement instrument. Cross-GPU repeatability stays with the conformance allowlist; the
re-draw population is the retrain's problem. Outputs: `study/out/*_l40s`, `study/summary/*_xgpu_*`.

## Addendum 6: are the photon curves the same across GPUs? (2026-10-22)

**Question** (user). Stage-3-level efficiency vs true E_γ and purity vs reco E_γ, A100 vs L40S
on the same events (`xgpu_photon_curves.py`; per-bin event-bootstrap CIs, McNemar, paired
permutation test of the whole curve). **Result.** Statistically identical in every arm: base gun
efficiency 0.722 vs 0.723 with 17 / 18 discordant events of 2,974 (McNemar p = 1.0, whole-curve
p = 0.49), purity 0.979 vs 0.980 (p = 0.33); overlay photons p = 0.59 / 0.07. The cross-GPU
re-draw is symmetric and ~1 % of photons, well below the bin widths. Reproducibility doc §3.4.


## Addendum 7: the "crashed" isotropic-gamma events (2026-10-22)

**Question** (user): why do some isogamma events crash — memory, the kernel pin, or the
procedure? **Answer: GPU memory, in the Stage-1 deghoster, independent of the pin and of the
knobs.** No shard crashed; the script's per-event OOM guard (pre-existing, `OOM (stage1/2) —
skipped`) dropped 3 of 3,000 gun events, the three largest in the sample (raw 3.39 M, 4.08 M,
4.85 M points; sample median 0.23 M, p99 0.78 M; largest overlay event 1.9 M). Which ones were
skipped depended only on the card the shard landed on: the 48 GB L40S skipped all three, the
40 GB A100 (shards 8–11 of the first A100 run) skipped the 4.85 M one, the 80 GB A100 ran all
three. Direct test (`m4_scratch/determinism/oom_test/`, one process per event, pin on vs off,
on L40S / A100-40G / A100-80G): peak allocated memory is identical to 0.01 GB with and without
the pin (25.9 / 30.7 / 36.1 GB at the point of failure on the small cards; 40.1 / 48.8 / 58.7 GB
to completion on the 80 GB card), and the swallowed traceback is the LoRA-Sonata deghoster's
PTv3 attention (`enable_flash=False` in the hybrid config → materialised fp32 K×K attention
per patch, single 14–16 GB allocations) and the up-cast feature concat. The same events skip
with or without `--deterministic`, so the pre-fix procedure skips them too. Production
launchers request `gpu:a100:1` without a memory constraint, so the biggest events are silently
dropped whenever a shard lands on a 40 GB card; a `--constraint=a100-80G` (or flash attention /
chunking in the deghoster) would be the fix, not anything in this branch.
