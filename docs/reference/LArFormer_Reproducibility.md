# LArFormer Cascade Inference Reproducibility

> **Status: REFERENCE** — Training-run reproducibility (seeds, RNG, checkpoints).

How to make LArFormer cascade inference repeatable for physics, what makes it
*not* repeatable by default, and the limits of that repeatability across
different GPUs. Written from the single-photon (1γ+0X) study, where a small
selection effect was being swamped by run-to-run output churn.

**TL;DR**

- By default, inference is **non-deterministic**: the same input produces
  different outputs run-to-run. The instability starts at the **deghoster**
  (the surviving point cloud changes every run) and is amplified by downstream
  hard cuts into ~9% event-level label flips.
- A `--deterministic` mode makes inference **bit-exact on a fixed GPU**
  (validated: 0 / 1,079,839 spacepoints differ across two runs). **2026-10-21
  addendum:** that validation was lucky. spconv picks its sparse-conv kernel by
  *timing* the candidates in each process, and a different winner changes the
  low bits of every `SubMConv3d` output (P(real) jitter ~3e-6, seen on L40S and
  A100). `--deterministic` now pins the choice (§3.3).
- **Bit-exactness extends across a uniform driver+library pool, regardless of
  GPU model.** Four A100 nodes (mixed 80 GB / 40 GB, same driver) are
  **bit-identical** — 0 differences across 88 M spacepoints. Determinism is a
  property of the **driver + CUDA/torch stack**, not the GPU SKU.
- The 9% event-level churn that started this came from **one non-conforming node
  (pax003, a different driver/state) silently mixed into the pool** — not an
  intrinsic per-GPU systematic. The control is a **driver allowlist + a cheap
  per-node conformance test** (the capture harness), not a widened error bar.

---

## 1. Why this matters

A physics measurement must be repeatable: re-running the selection on the same
data must give the same events, or the result isn't well-defined. The
single-photon study exposed the problem — the 1γ+0X selection efficiency jumped
~9% (event-level) between identical re-runs, which is larger than the effects
(flash recovery, deghost-threshold changes) we were trying to measure.

There are **two distinct levels** of reproducibility, and they have very
different difficulty:

| Level | Question | Status |
|-------|----------|--------|
| **Run-to-run, same machine** | same input + same GPU → same output? | **Solved** — bit-exact with `--deterministic` |
| **Cross-hardware** | same input, *different* GPU model → same output? | **Not solved** — large divergence; treat as systematic |

---

## 2. Sources of variability (what we found in the code)

### 2.1 Input pipeline — NOT a source (in this path)

The data loader is deterministic for full-cascade inference:

- `LArFormerDataset` has a random spacepoint subsample
  (`np.random.permutation`, `pointcept/datasets/larformer.py:440`) but it only
  fires when `max_spacepoints` is set **and** exceeded. The full-cascade
  inference forces `ds_cfg["max_spacepoints"] = None`
  (`tools/larformer/run_larformer_stage3_inference.py`, `run_full_cascade_mode`), so it
  never runs. **(If you reuse the dataset with a `max_spacepoints` cap, this
  becomes a real per-run input-level source — seed it.)**
- The larmatch-score pre-filter uses a *fixed* `lm_score_val_threshold` for the
  test split (`_sample_threshold`, `larformer.py:328`); only the `train` split
  randomizes it.
- Voxel dedup is `np.unique(...)` — deterministic.

So identical bytes enter the model each run. The variation is entirely in the
**GPU forward pass**.

### 2.2 GPU forward — the actual sources

By default the inference sets **none** of the PyTorch determinism controls (no
seed, no TF32 disable, no deterministic algorithms, no `CUBLAS_WORKSPACE_CONFIG`,
no cuDNN flags). That leaves several jitter generators active:

1. **TF32 matmul (Ampere+ default) — the dominant source.** With TF32, every
   linear / attention projection truncates inputs to a 10-bit mantissa
   (~1e-3 relative), and cuBLAS is free to pick a *different split-K reduction
   order* run-to-run. This produces logit differences far larger than typical
   argmax margins.

2. **Non-stable pooling reduction in the PTv3 backbone.** `SerializedPooling`
   runs at every downsampling stage
   (`pointcept/models/point_transformer_v3/point_transformer_v3m2_sonata.py:509-526`):

   ```python
   _, indices = torch.sort(cluster)        # CUDA sort: NOT stable for ties
   feat = torch_scatter.segment_csr(self.proj(feat)[indices], idx_ptr,
                                    reduce=self.reduce)   # mean: non-associative
   coord = torch_scatter.segment_csr(coord[indices], idx_ptr, reduce="mean")
   ```

   Points sharing a parent voxel (ties in `cluster`) receive a
   nondeterministic intra-segment order, and `mean`/`sum` reduction is
   non-associative in floating point. Each pooled feature differs by ~1e-7,
   and the error propagates and amplifies through depth.

3. **Atomic-accumulation kernels** (`torch_scatter` segment ops; any
   scatter/`index_add` in mask assembly) accumulate in hardware-nondeterministic
   order when deterministic algorithms are off.

4. **cuDNN benchmark autotuner** can select different conv algorithms run-to-run
   (minor here — the model is attention-dominated).

### 2.3 The amplifier: hard cuts turn ~1e-4 jitter into label flips

The per-spacepoint particle label is an `argmax` over query-mask logits,
followed by a **hard no_object threshold**, then fragment grouping, then the
1γ+0X **X-veto** (a discrete cut on particle counts). Every stage is a step
function. Spacepoints whose top-two logits sit within the numerical jitter band
flip assignment; flips across the no_object boundary add/remove points from a
fragment; occasionally that tips the X-veto and changes the event's label.

This is why the instability presents as **event-level label churn** rather than
visibly broken output — and why it starts at the deghoster: in default mode the
deghoster's `P(real) > τ` decision flips for boundary spacepoints, so the
*surviving point cloud itself* differs every run (measured: 24/24 events had a
different `N_post` between two default-mode runs), which then cascades into
different slicer and segmenter inputs.

---

## 3. The fix: bit-exact on a fixed GPU

`tools/larformer/run_larformer_stage3_inference.py` provides `--deterministic`, which calls
`set_deterministic()` **before the model is built**:

```python
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # deterministic cuBLAS (read at init)
np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False        # the big lever on Ampere
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.use_deterministic_algorithms(True, warn_only=True)
```

What each piece addresses:

| Control | Removes |
|---------|---------|
| `allow_tf32 = False` + `matmul_precision("highest")` | TF32 mantissa truncation + variable split-K order (§2.2-1) |
| `use_deterministic_algorithms(True)` | forces deterministic `torch.sort` → fixes `SerializedPooling` input order → reproducible `segment_csr` (§2.2-2); pins atomic-kernel paths (§2.2-3) |
| `CUBLAS_WORKSPACE_CONFIG=:4096:8` | required for cuBLAS to be deterministic; must be set **before** the first cuBLAS call (so also exported at the shell level in `run_stageB_capped.sh`) |
| `cudnn.deterministic/benchmark` | conv autotuner variation (§2.2-4) |
| seeds | any residual RNG (e.g. the dataset subsample if `max_spacepoints` is ever set) |

`warn_only=True` is deliberate: instead of hard-failing if some op lacks a
deterministic CUDA kernel, it prints a warning naming the op. In our validation
**no op fell back** — once TF32 is off and `torch.sort` is pinned, every *torch*
kernel in the cascade path has a deterministic implementation. (Third-party
kernels — spconv, torch_scatter, flash-attn — never warn; one of them was in fact
non-deterministic across processes, see §3.3.)

**Usage**

```bash
# direct
python tools/larformer/run_larformer_stage3_inference.py ... --deterministic

# via the single-photon Stage-B wrapper (also exports CUBLAS_WORKSPACE_CONFIG)
DETERMINISTIC=1 source run_stageB_capped.sh <config> <list> <outdir>
```

Cost: ~1.3–2× forward latency on A100 (TF32 off). Keep the fast
non-deterministic mode for exploration; use `--deterministic` for any
measurement.

### 3.1 Validation (same GPU)

`slurm/submit_determinism_test.sh` runs the baseline cascade on the same 24
events **4×** (2 default, 2 deterministic, all on one A100) and diffs each pair
with `determinism_diff.py`:

- **Default mode:** every event differs — 24/24 had a different deghosted
  `N_post`, and the drop decision flipped for 6/24 (25%).
- **Deterministic mode:** **bit-exact** — `0 / 1,079,839` post spacepoints
  differ, `0 / 3,664` stage-3 spacepoints differ, 0 drop-flag changes, 0
  coord mismatches across two independent runs. No deterministic-algorithm
  fallback warnings.

So on a fixed GPU + driver + library stack, inference is fully repeatable
**when the events are processed in the same order** (see §3.2).

### 3.2 Event-order invariance (same-order repeatability is not enough)

`set_deterministic()` seeds the RNG **once at startup**. That is sufficient for
the §3.1 validation, which re-runs the *same event list in the same order* — both
runs consume the identical RNG sequence, so they match. It does **not** by itself
guarantee that a given event produces the same output independent of its
**position** in the batch sequence.

The forward consumes a small amount of per-event RNG. With a single startup seed,
the Nth event sees RNG state already advanced by the N−1 events before it — so the
*same* physical event processed at a different position (a reordered input list,
or a subset) can give a different result. The dataset itself is not the source
(test split: fixed lm-score threshold, `max_spacepoints=None` → no subsample;
note the loader also `sorted()`s the file list, so input-list order is
canonicalized — reordering must be probed via subsets or the per-event identity,
not list order alone).

Measured on the attempt-2 keypoint cascade (which exercises the full
deghoster→slicer→particle→keypoint stack): the same event processed alone vs 2nd
in a trio differed by **up to 985 cm with an endpoint-existence flip** — a
discrete amplifier flip (§2.3), purely from processing position.

**Fix — re-seed before every event** (`reseed_per_event()` in
`tools/larformer/run_larformer_stage3_inference.py`, called at the top of each event loop
in `--deterministic` mode):

```python
np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
```

so each event's RNG is reset and its output depends only on the event, not its
position. Wired into all three inference paths (cached-mode + full-cascade-mode
in `run_larformer_stage3_inference.py`, and
`run_larformer_keypoint2_cascade_inference.py`). After the fix (deterministic,
A100): single-event run-to-run **bit-exact (Δ=0)**; the same event processed
alone vs in a set, or a set processed in a different order, agrees to
**≤2e-3 cm (21 µm) with 0 particle-count / class / endpoint-existence flips**
(residual is float-level cuBLAS accumulation order, no deterministic-algorithm
fallbacks — physically negligible vs the cm-scale targets). Use `--deterministic`
for any measurement that re-processes events in a different order or as subsets.

### 3.3 The spconv kernel race (found 2026-10-21, fixed in `set_deterministic()`)

**Symptom.** With every control above on, two *separate* `--deterministic` processes
running the same single event on the same L40S (same node, same job) differed: the
deghoster `P(real)` moved by ≤2.8e-6 on 218,961 of 259,162 spacepoints, the slicer
masks then differed by up to 1e-2, and Stage 3 kept 5,232 vs 5,230 points. Inside one
process, repeated forwards were bit-identical. Neither the order shuffle (off in the
configs and forced off by the script) nor the `max_spacepoints` subsample (forced to
`None`; raw point count and coordinates identical) was involved.

**Localization.** `lartpc/larformer_analysis/physics/repeatability_tests/probe_kernel_determinism.py`
fingerprints the input and output of every module and of `segment_csr`,
`torch.sort/unique/argsort` and flash-attn on the GPU, for repeated forwards in one
process and across processes. The first op to differ between processes was always a
`SubMConv3d` positional-encoding conv (`enc1.block0.cpe.0`, or `enc0.block0.cpe.0`)
**with a bit-identical input**; everything upstream, including the Linear stem,
serialization and `GridPooling`, matched.

**Cause.** spconv 2.x (`spconv.algo.SimpleConv.tune_and_cache`, and its C++ twin that is
used by default) selects the implicit-GEMM kernel for each (dtypes, K, C, arch) by
timing every candidate tile shape on first use and caching the fastest for the rest of
the process. The candidates (`Simt_f32…_m32n64k16`, `m64n64k8`, `m32n128k16`, …)
accumulate the 27-tap sum in different orders, so the race winner sets the low bits of
every sparse-conv output. Routing the tuner through Python and dumping its table showed
two L40S processes picking `m32n64k16` vs `m64n64k8` for the 48-channel CPE, and the
same on an A100 (`enc0.block0.cpe.0` differed). Candidates with near-equal timings
make the race flaky; the earlier A100 validations simply never hit a flip. This is a
third-party kernel, so `torch.use_deterministic_algorithms` cannot see it.

**Fix.** `pointcept/utils/spconv_determinism.py::pin_spconv_kernel_choice()` routes
spconv's GEMMs through its Python tuner and hands it one canonical candidate per shape
(first by descriptor string), so the kernel depends only on shapes/dtypes/arch.
`set_deterministic()` calls it, so all three cascade inference scripts and the
production launchers (`--deterministic`) get it. Measured: deghoster and whole slicer
traces bit-identical across processes on L40S and A100; forward time unchanged
(2.6 s deghoster, 4.3 s slicer on L40S either way).

**Consequence.** Pinned output is not bit-identical to earlier timing-tuned output (a
different, now fixed, kernel; same ~1e-6 scale). Golden references recorded before
2026-10-21 must be regenerated, and the §4.3 conformance map should be re-measured with
the pin on before it is relied on again.

End-to-end validation (2026-10-21, `run_larformer_stage3_inference.py --input-mode
full-cascade --deterministic --flash-recover-k 3`, one process per event, run-1 BNB
overlay entries 0/2/5): L40S (pax020) three separate passes **3/3 files identical** on
every pass pair; A100-80GB (pax106) two passes **3/3 identical**. Before the pin the
same L40S comparison differed on one of three events per pass pair.

### 3.4 Cross-architecture margins: the Stage-3 handoff is the amplifier (2026-10-21)

With the spconv pin, L40S and A100 still differ. Measured on the pinned six-event smoke set
(`m4_scratch/determinism/xarch_report.py`), the difference does **not** come from scores
sitting near a cut; it comes from one knife-edge decision being amplified by the Stage 2→3
handoff:

| stage | score perturbation L40S vs A100 | points near the cut | flips |
|-------|-------------------------------|---------------------|-------|
| deghoster `P(real)` vs τ=0.2 | max 3e-6 | ~1 per event within 1e-5 | 0 |
| slicer per-SP mask prob | max 4e-3 … 2.4e-2 | 0–12 within 1e-3 of 0.5 | slice id: 0 |
| Stage-3 input cut (nu mask prob > τ_loose=0.5) | as above | — | 8, 1, 0 SPs per event |
| Stage-3 recentering (exact centroid) | centroid moves 0.36 / 0.07 cm | — | 8 cm voxel grid re-partitions (81→79, 96→94 voxels) |
| Stage-3 queries (entry 0, cosmic-only event) | 0.3–0.9 in class prob | — | 5 queries, 4 vs 7 active, 3696/5224 shared SPs change class |

The slicer's mask logits (query·point dot products at the end of a decoder) jitter ~1000×
more than the deghoster's `P(real)`. A few SPs at τ_loose flip, the kept set's centroid
moves, every recentered coordinate shifts, the `VoxelBuilder` grids (which floor
`coord_norm / voxel_size_norm`) re-partition, and the segmenter answers differently. On a
cosmic-only event (false-positive nu slice, out of distribution for Stage 3) the answer
changes wholesale; on a real nu event (entry 2) the same grid change produced 0 flips.

Bit-identical output across architectures is unreachable with continuous scores and hard
cuts; what can be shrunk is (#SPs near a cut) × (score movement). Rounding/quantizing scores
adds boundaries and does not help. Two knobs were added
(`pointcept/models/LArFormer/cascade_particle_filter.py`, `CascadedParticleSegmenter`,
and the stage-3 script's `--stage3-*` flags), both default-off so existing behaviour is
unchanged:

1. **Snapped recentering** (`recenter_snap_cm`, use 8 = the coarsest Stage-3 voxel):
   the centroid is rounded to a multiple of the pitch before subtraction, so the recentered
   voxel partition coincides with a detector-frame partition and a kept set that differs by
   a few SPs changes only those SPs' voxels. Moves the cloud by ≤ half a pitch relative to
   what training saw; validate Stage-3 metrics before adopting in production configs.
2. **Hysteresis at τ_loose** (`nu_keep_hysteresis_band` 0.05, `nu_keep_hysteresis_radius_cm`
   1.5): SPs above τ+band form the core; SPs within ±band are kept only if within the radius
   of a core SP (explicit elementwise distances, no GEMM). The band exceeds the measured
   slicer jitter, so the decision for knife-edge SPs becomes geometric.

The thresholded quantity is now recorded (`stage3/stage2_nu_mask_prob`, previously zeros in
full-cascade mode) so the margin of every kept SP can be read from the output.

**Validation (2026-10-21, six-event smoke set, L40S pax064 vs A100 pax141, pinned,
`xarch_report.py`; `base` = historical handoff, `margin` = snap 8 cm + band 0.05 / 1.5 cm):**

| L40S vs A100 | base | margin |
|--------------|------|--------|
| deghost keep flips | 0 | 0 |
| slice-id flips | 0 | 0 |
| Stage-3 input SPs differing (of ~30 k) | 13 | 7 |
| events whose recentered coordinates differ on shared SPs | 4 / 6 | 0 / 6 (final; 1 / 6 before the core-centroid change, see below) |
| Stage-3 voxel-level counts differ | 3 events | 0 events at the voxel levels (PT-v3 levels differ by the 1–2 differing SPs) |
| Stage-3 query argmax/active flips | 5 (entry 0: 4 vs 7 active) | 0 |
| Stage-3 per-SP class flips on shared SPs | 3696 (entry 0) | 88 (entry 0) |
| Stage-3 GT matched (entries 1/3/4) | 8/8, 3/3, 4/4 on both | 8/8, 3/3, 4/4 on both |

The remaining entry-0 flips are slicer-level jitter (max class-prob change 4e-2) on a
cosmic-only false-positive slice, no longer amplified. The residual input-set differences
are SPs at the *edges* of the band (0.45 / 0.55), where the knife edge now sits; because
of the snap they no longer move the other SPs. Before the core-centroid change, entry 5 showed one
remaining path: a band SP 380 cm from the slice (a cosmic fragment partly claimed by a nu
query, prob 0.458 vs 0.433) moved the centroid 2.5 cm across a snap boundary, so all
recentered coordinates shifted by one pitch. With the centroid taken over the core only
(`marginv2_*_61557{97,98}`), the recentered coordinates are identical on all six events
and the residual is 88 per-SP flips on the cosmic-only entry 0 (slicer jitter, max
class-prob change 4e-2) and 7 band-edge SPs.

**The knobs perturb Stage 3 as much as the GPU swap did, because Stage 3 is sensitive to
cm-scale translations.** Same-GPU (L40S) ablation vs `base`, same six events:

| L40S, vs base | Stage-3 input SPs changed | query argmax/active flips | per-SP class flips | pair IoU entries 1 / 3 / 4 (base 0.834 / 0.924 / 0.857) |
|---------------|---------------------------|---------------------------|--------------------|----------------------------------------------------------|
| snap 8 cm only (same SPs, cloud shifted ≤ 4 cm) | 0 | 37 | 2703 | 0.807 / 0.921 / 0.808 |
| band only (18–193 SPs added, centroid moves 0.1–2.4 cm) | 287 | 40 | 2785 | 0.721 / 0.922 / 0.802 |
| snap 4 cm + band | 287 | 37 | 2818 | 0.837 / 0.925 / 0.857 |
| snap 8 cm + band | 287 | — | — | 0.750 / 0.925 / 0.852 |

A pure translation of the recentered cloud by ≤ 4 cm (no change of SPs) flips 37 queries
and 2703 per-SP labels over six events, and moves pair IoU by up to 0.05. The segmenter was
trained on exactly-centred inputs and has no translational robustness at the voxel scale;
any perturbation of its input (GPU, extra SPs, a shifted origin) lands in the same
"different answer" regime. Consequences:

- The IoU differences between the variants above are this sensitivity, not a measured
  gain or loss of the knobs; a judgement needs a validation sample, not six events.
- The knobs do what they were built for (cross-GPU: Stage-3 query flips 5 → 0, per-SP
  flips 3696 → 88, identical recentered coordinates on 5/6 events) but they do so by
  freezing one arbitrary realisation of a sensitive model, and they move production output
  relative to the historical path. Adopt in a production config only after a Stage-3
  metric comparison on a proper validation sample.
- The durable fix is on the model side: train Stage 3 with translation jitter of the
  recentering origin (± one coarse voxel) and with the snapped centroid, so a cm-scale
  shift of the origin is in-distribution and the voxel partition is anchored.

After the ablation the recentering was changed to use the hysteresis **core** only
(`stage3_centroid_mask`, set automatically when the band is on): band SPs, which are now
the knife edge, cannot move the centroid at all (entry 5's 380 cm fragment case).

#### Validation-sample study (2026-10-21): the knobs are not a production default

Paired same-GPU comparison (A100 pool, driver 575.57.08, spconv pinned, `--deterministic`;
`slurm/submit_pair_study.sh`, `pair_summary.py`): every event run twice in the same job on the
same GPU, historical handoff (`base`) vs snap 8 cm + band 0.05 / 1.5 cm + core centroid
(`knobs`). Two samples: the isotropic single-photon gun (`select_isogamma_events.py`: 3,000
events with a converted photon and E_vis ≥ 20 MeV, seed 0; one GT photon per event, the
CORSIKA cosmics are unlabelled, flash gamma proxy 0.8325) and the run-3 BNB overlay
`merged_sp_confusion_test2000.txt` (the segmenter's acceptance subset; multi-particle GT).
Pair metrics are the particle_eval ones (Hungarian-matched, unmatched counts as IoU 0);
differences are knobs − base with a 95 % bootstrap interval on the paired mean.

| sample | events | GT pairs | band: Stage-3 input SPs added / removed | events with ≥ 1 per-SP class flip | per-SP class flips (shared SPs) | pairs with \|ΔIoU\| > 0.1 | mean pair IoU base → knobs (Δ [95 % CI]) | class accuracy base → knobs (Δ [95 % CI]) |
|---|---|---|---|---|---|---|---|---|
| isogamma (converted γ) | 2,999 | 2,990 | +110,237 / −4,361 of 12.35 M (0.9 %) | 22 % | 8.2 % | 7.0 % | 0.833 → 0.832 (−0.001 [−0.004, +0.001]) | 0.740 → 0.734 (−0.006 [−0.015, +0.003]) |
| confusion2000 (run-3 overlay) | 2,000 | 3,537 | +73,959 / −2,925 of 7.11 M (1.0 %) | 68 % | 8.0 % | 39 % | 0.766 → 0.767 (+0.001 [−0.009, +0.011]) | 0.800 → 0.796 (−0.004 [−0.018, +0.011]) |

(One isogamma event OOM-skipped in both arms; 25 overlay GT instances sit in events whose GT
list differs between arms because instances are defined on the kept SP set, and are excluded
from the pair table. Matched fraction is 1.000 in every arm and sample.)

Per class and per energy, where the interval excludes zero:

| where | metric | base → knobs | Δ [95 % CI] |
|---|---|---|---|
| overlay, photons (400 pairs) | class correct | 0.818 → 0.773 | −0.045 [−0.088, −0.008] (43 correct→wrong, 25 wrong→correct) |
| overlay, photons | pair IoU | 0.807 → 0.788 | −0.019 [−0.046, +0.008] |
| gun, E_γ 200–400 MeV (737) | dominant-instance completeness | 0.859 → 0.845 | −0.013 [−0.024, −0.002] |
| gun, E_γ 200–400 MeV | dominant-instance purity | 0.970 → 0.954 | −0.016 [−0.030, −0.003] |
| gun, E_γ 400–800 MeV (773) | class correct | 0.757 → 0.737 | −0.019 [−0.038, −0.001] |
| gun, E_γ < 100 MeV (67) | dominant-instance purity | 0.940 → 0.970 | +0.030 [0.000, +0.075] |

Muons, electrons, pions and protons in the overlay sample move by < 0.012 in IoU with
intervals that include zero. The number of active queries changes in 25 % (gun) and 45 %
(overlay) of events.

**Reading.** Averaged over a sample the knobs are neutral to ± 0.01 in IoU and class accuracy,
but they re-shuffle individual answers at the amplitude of the GPU swap they were built to
remove (8 % of Stage-3 points change class in both samples; 39 % of overlay GT pairs move by
more than 0.1 IoU), and the one class that moves coherently is the photon: a 4.5-point loss
of class accuracy on beam-event photons and a 1–2 % loss of completeness and purity for
200–400 MeV gun photons. With the band adding ~1 % low-confidence edge SPs to the Stage-3
input, diffuse shower edges are the natural place for that to land. **The knobs stay
default-off and are not to be enabled in a production config.** The snap-only arm below
attributes it. The durable fix remains the training-side one (recentering-origin jitter +
snapped centroid), after which the snap costs nothing.
Study outputs: `m4_scratch/determinism/study/{summary,out,analysis}` (jobs 6158224 / 6158225).

**Snap-only arm (same day; `ARM=snap ARMFLAGS="--stage3-recenter-snap-cm 8" RUN_BASE=0`,
jobs 6166849 / 6166850; `pair_summary.py NAME --arm snap`).** Same events, same base outputs
(Stages 1–2 were bit-identical across the A100 nodes involved: 0 deghost keep flips, 0 Stage-3
input set difference), the second arm with the 8 cm centroid snap only (hard τ_loose cut,
exact-set centroid rounded to a multiple of 8 cm; median recentered shift 3.2 cm). A third
comparison, snap → snap + band, is the full-knobs arm read against the snap arm and isolates
the band's increment. Δ are second − first with 95 % bootstrap intervals.

| comparison | sample | per-SP class flips | events with ≥ 1 flip | pairs with \|ΔIoU\| > 0.1 | mean pair IoU Δ | class accuracy Δ | overlay photon IoU Δ (406 / 400 pairs) | gun 200–400 MeV completeness Δ |
|---|---|---|---|---|---|---|---|---|
| base → snap | gun | 6.9 % | 20 % | 6.0 % | −0.001 [−0.003, +0.002] | +0.000 [−0.008, +0.008] | — | −0.006 [−0.017, +0.004] |
| base → snap | overlay | 6.9 % | 66 % | 39 % | −0.000 [−0.011, +0.010] | −0.006 [−0.020, +0.009] | −0.030 [−0.058, −0.004] | — |
| snap → snap + band | gun | 6.3 % | 19 % | 3.9 % | −0.001 [−0.003, +0.001] | −0.006 [−0.013, +0.001] | — | −0.007 [−0.015, +0.001] |
| snap → snap + band | overlay | 6.4 % | 52 % | 20 % | +0.001 [−0.006, +0.009] | +0.002 [−0.009, +0.012] | +0.009 [−0.019, +0.036] | — |
| base → snap + band (above) | gun | 8.2 % | 22 % | 7.0 % | −0.001 [−0.004, +0.001] | −0.006 [−0.015, +0.003] | — | −0.013 [−0.024, −0.002] |
| base → snap + band (above) | overlay | 8.0 % | 68 % | 39 % | +0.001 [−0.009, +0.011] | −0.004 [−0.018, +0.011] | −0.019 [−0.046, +0.008] | — |

Overlay photon class accuracy splits between the two: base → snap −0.030 [−0.067, +0.010],
snap → snap + band −0.015 [−0.055, +0.025]. Gun photons (2,977 pairs) do not show the IoU dip
under the snap (−0.001 [−0.003, +0.001]); gun photons above 800 MeV gain +0.011 completeness
[−0.003, +0.026]; overlay pions lose class accuracy under the snap, −0.057 [−0.122, +0.003].

Cross-GPU, the six smoke events, L40S (pax020) vs A100 80 GB (pax049), same code
(`submit_margin_study.sh` with the second arm set to `--stage3-recenter-snap-cm 8`,
jobs 6167761 / 6167762, `xarch_report.py`):

| arm | Stage-3 input SPs differing (of 30,027) | events with identical recentered coords | Stage-3 query flips | Stage-3 point class flips |
|---|---|---|---|---|
| base | 13 | 2 / 6 | 5 | 3,696 |
| snap only | 13 | 6 / 6 | 2 | 90 |
| snap + band + core (earlier, §3.4 above) | 7 | 6 / 6 | 0 | 88 |

**Reading of the snap-only arm.** (i) The snap alone delivers the cross-GPU stabilisation:
with identical recentered coordinates the 13 differing input SPs cost 90 point flips instead
of 3,696; the band buys only the last two query flips. (ii) The churn is not additive. A 3 cm
translation (snap) and a 1 % change of the input set (band) each flip 6–7 % of Stage-3 point
classes, and both together flip 8 %: there is a population of roughly that size whose class is
decided by sub-voxel detail, and any perturbation of the Stage-3 input re-draws it. No handoff
knob removes that population; it is the training-side fix's job. (iii) Adopting the snap is
therefore a one-time re-draw of 7 % of point classes (39 % of overlay GT pairs move by
> 0.1 IoU) relative to today's outputs, neutral in sample means. The one coherent movement is
an overlay photon IoU loss of 0.03 on 406 pairs, at the edge of significance and absent on the
2,977 gun photons; a second, independent re-draw (e.g. a 4 cm snap) would tell a systematic
from a draw. The band is not needed and adds nothing but a second re-draw.
**Status: still default-off.** (Superseded by the cross-GPU-at-scale result below: the knobs
are not worth enabling at all.)

**Cross-GPU at scale (same day): the benefit side.** The three arms (base, snap, snap + band +
core) were re-run on L40S (pax020 / pax022, 48 GB; 3 gun events OOM-skipped) for both samples
(`NAME=<sample>_l40s ... sbatch --gres=gpu:l40s:1`, jobs 6172710 / 6172712 / 6172713 /
6172714) and each arm's A100 output paired with its L40S output (`pair_summary.py` on
`out/<sample>_xgpu_<arm>` symlink dirs; `xarch_report.py` for the Stage-1/2 attribution).
The same-GPU table above is the cost of each intervention; this one is what each arm leaves
of the hardware dependence, on the same events.

| arm | sample | events whose Stage-3 input set differs | per-SP class flips (A100 vs L40S) | events with ≥ 1 flip | pairs with \|ΔIoU\| > 0.1 | mean pair IoU Δ |
|---|---|---|---|---|---|---|
| base | gun | 26.5 % | 2.06 % | 9.4 % | 1.3 % | +0.000 [−0.001, +0.001] |
| snap | gun | 26.5 % | 1.37 % | 9.2 % | 1.0 % | +0.001 [−0.001, +0.002] |
| snap + band + core | gun | 23.2 % | 1.39 % | 9.3 % | 1.1 % | +0.000 [−0.001, +0.001] |
| base | overlay | 36.9 % | 4.05 % | 32.6 % | 9.0 % | −0.002 [−0.007, +0.004] |
| snap | overlay | 36.9 % | 3.48 % | 29.8 % | 5.2 % | +0.001 [−0.004, +0.005] |
| snap + band + core | overlay | 34.5 % | 2.96 % | 28.9 % | 5.6 % | −0.000 [−0.004, +0.004] |

Where the cross-GPU input differences come from (base arm): deghost keep flips in 17 gun /
9 overlay events; **zero** slicer slice-id flips on all 5,000 events; the Stage-3 input set
differs by 36,201 of 12.35 M SPs (gun) and 71,328 of 7.11 M (overlay), all through the nu-keep
mask at τ_loose (max cross-architecture |Δ mask prob| ≈ 1e-3). By event: 10 gun / 20 overlay
events where a whole candidate slice flips in or out (62 % / 66 % of the differing SPs,
centroid shift ~80–90 cm); 153 / 226 events with ~70–100 differing SPs and a ~2 cm centroid
shift; 630 / 492 events with ~4–5 differing SPs and a ≤ 0.5 cm shift. Stage 3 itself is not
bit-identical across the two architectures even on identical input: 41 gun / 144 overlay
events with an identical Stage-3 input set still show point class flips (2–3 % of all flips).

Why the snap buys so little: in the 630 / 492 small-difference events the snapped recentering
is identical across GPUs in 626 / 477 of them, yet those events still carry 109 k / 72 k point
class flips — about 150–200 per event from 4–5 differing input SPs. Stage 3 re-draws its
ambiguous population on *any* input perturbation, membership as much as translation; the
six-event smoke set (13 differing SPs → 90 flips with the snap) was a lucky draw. In the
~2 cm-shift events the snap replaces a 2 cm cross-GPU shift by an 8 cm step in about half of
them (the snapped centroid lands on different sides of a boundary).

**Verdict (cost vs benefit, same events).** Enabling the snap costs a one-time re-draw of
6.9 % of Stage-3 point classes (39 % of overlay GT pairs move by > 0.1 IoU) and removes
0.6–0.7 points of a 2.1 % / 4.0 % cross-GPU point-flip rate; the band adds another re-draw
for ≤ 0.5 point. The hardware dependence that remains is upstream (the nu-keep decision in
a quarter to a third of events, including whole-slice flips) plus Stage 3's own
architecture-level jitter, neither of which a handoff knob touches. **The margin knobs are
not worth enabling; they stay default-off and the code is kept only as the instrument of
this measurement.** Cross-GPU repeatability comes from the conformance allowlist (§4) and,
for the Stage-3 re-draw population, from retraining with recentering-origin jitter.

**Are the photon curves the same across GPUs?** (2026-10-22, `xgpu_photon_curves.py`,
`plot_xgpu_curves.py`.) Stage-3-level proxies of the selection's two headline graphs, on the
same events on both GPUs: *efficiency vs true photon energy* = GT photon matched with
IoU ≥ 0.5 and predicted class γ, binned in true E_γ (gun) or GT KE (overlay); *purity vs reco
photon energy* = fraction of predicted γ instances (active post-dedup queries with argmax γ)
whose SPs are ≥ 50 % GT-γ, binned in a reco-energy proxy (power-law calibration of the summed
normalized Y-plane pixval to truth E_vis, fitted on gun photons: log E = 0.108 + 0.809 log ΣQ,
ρ = 0.95; the stored pixval is the model's compressed input, not ADC). Paired statistics:
event-bootstrap CI per bin, McNemar on the per-event found flag, and a paired permutation
test (swap A100/L40S per event) of the whole curve.

| arm, sample | efficiency A100 → L40S (all E) | discordant events (A100-only / L40S-only) | McNemar p | whole-curve p | purity A100 → L40S (all E) | whole-curve p |
|---|---|---|---|---|---|---|
| base, gun (2,974 photons) | 0.722 → 0.723 | 17 / 18 | 1.00 | 0.49 | 0.979 → 0.980 (2,197 / 2,195 instances) | 0.33 |
| snap, gun | 0.719 → 0.720 | 12 / 17 | 0.46 | 0.17 | 0.979 → 0.981 | 0.12 |
| snap + band, gun | 0.713 → 0.711 | 16 / 9 | 0.23 | 0.20 | 0.978 → 0.980 | 0.76 |
| base, overlay (406 photons) | 0.769 → 0.759 | 5 / 7 | 0.77 | 0.59 | 0.876 → 0.880 (363 / 359) | 0.07 |

No bin differs by more than 0.012 in efficiency (gun) and the per-bin intervals that exclude
zero (1–2 of 9 per table) are at the level expected from 18 comparisons. **The curves are
statistically the same across GPUs in every arm**: the cross-GPU re-draw moves ~1 % of
photons in and out of "found" symmetrically (17 vs 18 of 2,974), far below the binomial
width of any bin. The hardware dependence is a per-event nuisance, not a bias on the
physics curves. Tables: `study/summary/xgpu_curves_*.txt`; figures
`study/summary/xgpu_photon_curves_base.png`, `..._isogamma_snap_knobs.png`.


---

## 4. Cross-node variation — it tracks the driver/library stack, NOT the GPU model

This is the part that matters for large-scale deployment, and the first answer
("treat cross-GPU as a systematic") turned out to be **too pessimistic** once we
measured it properly with the Tier-A harness (§6, `capture_cascade_tensors.py` +
`cross_gpu_diff.py`).

**What we first saw (and how it misled us).** The same `base` config
(`--deterministic`) on `pax050` vs `pax003` differed on 36/378 events
(drop-flag) with selection efficiency 0.14 ↔ 0.16 — a ~9 event swing, larger
than the physics effects under study. The natural inference was "different GPU
→ different result, treat as systematic."

**What is actually true (measured per-spacepoint, coordinate-aligned).** We
captured the 378-event decision tensors on **four** nodes and diffed them
spacepoint-by-spacepoint:

| Node | GPU | Driver | vs pax050 |
|------|-----|--------|-----------|
| pax050 | A100 **80 GB** PCIe | 575.57.08 | reference |
| pax052 | A100-PCIE-**40 GB** | 575.57.08 | **0 differences** |
| pax105 | A100 **80 GB** PCIe | 575.57.08 | **0 differences** |
| pax051 | A100-PCIE-**40 GB** | 575.57.08 | **0 differences** |

Zero divergence across **88 M** Stage-1 spacepoints, **17 M** Stage-2, **191 k**
Stage-3, and 0/378 drop-flips — **bit-identical across different GPU memory sizes
(80 GB vs 40 GB)** as long as the **driver + library stack** matches. Determinism
is a property of the **driver + CUDA/torch libraries**, not the GPU model.

**So what was pax003?** The one node that ever diverged. All *currently
available* nodes run the same driver (575.57.08) and agree to the bit; pax003
went **down** before we could read its driver, but the evidence points to it
having been on a **different driver/runtime** (the in-container CUDA/torch libs
are identical across all jobs, leaving the host driver as the variable). The
~9% was **a single non-conforming node silently mixed into the pool** — not an
intrinsic per-GPU systematic.

> Why a plain multi-arm SLURM array was still invalid: the deghost sweep
> scattered its arms across nodes, and *one* of them (pax003) happened to be the
> non-conforming node — so that arm's difference was the node, not the variable.
> The fix is the same either way: pin the comparison (§4.1).

### 4.1 Consequences

1. **Reproducibility within a uniform-driver pool is bit-exact** — across GPU
   memory sizes, physical chips, and nodes. The cross-GPU systematic inside such
   a pool is **zero**, not 9%.
2. **A non-conforming node (different driver) is the real hazard**, and it is
   *silent* — it just produces a different-but-internally-reproducible answer.
   Guard against it with the conformance test below, not by widening error bars.
3. **`Gres` is not a hardware identifier.** The `a100:8` tag spans both 80 GB and
   40 GB A100s; `a100:2` is 40 GB. It doesn't matter for *correctness* (same
   driver → same result regardless), but never use it to reason about hardware —
   read `nvidia-smi --query-gpu=name,driver_version`.
4. **For a pinned measurement**, `#SBATCH --nodelist=<node>` is the simplest
   guarantee; `submit_deghost_compare_3k_pin.sh` does this and adds a `base_dup`
   control arm (came back bit-identical, validating the pinned sweep).

### 4.2 The conformance test (the operational control)

The capture harness *is* a node-conformance gate. To clear a node for
production:

```bash
# capture a fixed reference event set on the candidate node, diff vs the reference node
sbatch --nodelist=<candidate> --export=ALL,CAPTURE_DIR=<dir>/<candidate> submit_capture.sh
python tools/cross_gpu_diff.py <dir>/<reference> <dir>/<candidate>   # must report 0 everywhere
```

Nodes that return 0 join the allowlist; a non-zero node is quarantined until its
driver/stack is brought into line. This is cheap (~10 min/node) and auditable —
a standard HPC practice, not a per-event uncertainty.

### 4.3 Cross-architecture conformance map (measured)

Same 378-event reference set, all driver 575.57.08, deterministic, diffed
spacepoint-by-spacepoint vs the A100-80GB reference (pax050):

| Pair | arch | keep-flips (of 88M) | slice-query flips | Stage-3 class flips | **event drop-flips** | verdict |
|------|------|---------------------|-------------------|---------------------|----------------------|---------|
| A100-80 vs A100-40 | Ampere↔Ampere | 0 | 0 | 0 | **0 / 378** | identical |
| A100 vs L40S | Ampere↔Ada | 3 (1e-5%) | 0.78% | 0.69% | **0 / 378** | **conforms** |
| A100 vs H100 | Ampere↔Hopper | 235 k (0.27%) | 20.2% | 3.2% | **7 / 378 (1.9%)** | **does NOT conform** |
| A100 vs H200 | Ampere↔Hopper | 235 k (0.27%) | 20.2% | 3.8% | **7 / 378 (1.9%)** | **does NOT conform** |
| H100 vs H200 | Hopper↔Hopper | 1 | 0.03% | 1.3% | **0 / 378** | conforms (event-level) |

**Polaris (ALCF) A100-SXM4-40GB, host driver 580.65.06 (2026-09-16, 2,000 bnb5e19
events, `docs/reference/Polaris_Conformance_2026-09-16.md`):** 47.6% bit-identical
partitions, foundVertex flips 3.8%, prong-count flips 21.6%, unbiased -> a
separate family (worse than Hopper at the event level). Same in-container
libraries as Tufts, different host driver: consistent with the driver-stack
attribution of section 4.

**Conformance families:** `{A100 (any memory size), L40S}` are mutually
bit/event-identical → one allowlist, zero systematic. `{H100, H200}` form a
separate Hopper family (event-level consistent with each other) that diverges
from the Ampere/Ada family by ~1.9% at the event level.

**Source of the Hopper divergence — it's the GEMMs, NOT attention (tested).** We
re-ran A100 and H100 with the `xformers` attention backend instead of
`flash_attn` and re-diffed:

| A100 vs H100 | keep-flips | slice churn | event drop-flips |
|--------------|-----------|-------------|------------------|
| flash_attn backend   | 0.27% | 20.2% | 7/378 |
| xformers backend     | 0.27% | 19.0% | 7/378 |

Identical — swapping the attention backend does **not** change the cross-arch
gap. The clincher: the **deghoster backbone runs `enable_flash=False`**
(config L161), so its `P(real)` is *bit-identical* between flash and xformers on
a fixed GPU — yet the deghoster is exactly where the cross-arch divergence
enters (the keep-flips that drive everything). Therefore the divergence comes
from the **architecture-specialized cuBLAS GEMMs (linear/QKV/MLP projections)
and `SerializedPooling`**, not the attention kernel. flash-attn's Hopper rewrite
was a red herring. (Swapping flash↔xformers *does* perturb Stage 2/3 by ~1-2%
per-SP on a fixed GPU with 0 event flips — so the backend is a minor
reproducibility knob to pin, but not the cross-arch driver.)

**Anatomy of the Hopper divergence** (from `cross_gpu_diff`'s margin analysis):
`|ΔP(real)|` is bimodal — per-event *median* max ≈ 4e-6 (most events nearly
identical) but *p95* ≈ 0.8 (a tail of events has points that flip hard). Of the
235 k Stage-1 keep-flips, **64% sit within 0.05 of τ and 89% within 0.1** — so a
dead-band / hysteresis at the deghoster (§5.4) would remove most, but not all,
of the Hopper-vs-Ampere divergence (the ~11% large-margin tail is genuinely
different output, not knife-edge). This quantifies the amplifier-reduction payoff
**before** any model change.

---

## 5. Deploying across many nodes

Given §4, large-scale deployment is **operationally** tractable — the controls are
about standardizing and gating the software stack, not inflating error bars.

1. **Standardize the driver + library stack.** The in-container CUDA/torch is
   already fixed (one `.sif`); pin production to a host **driver allowlist**.
   Within a uniform-driver A100 pool, output is bit-identical regardless of GPU
   memory size — the cross-node systematic is **zero**.

2. **Gate every node with the conformance test (§4.2).** Capture a fixed
   reference event set on each candidate node and `cross_gpu_diff` vs the
   reference; admit only nodes that return 0. This catches a non-conforming node
   (the pax003 failure mode) *before* it contaminates a production pass — the
   gate is the safeguard, run it whenever the pool or driver changes.

3. **Different GPU *architecture* splits into conformance families — MEASURED
   (§4.3).** Ampere (A100) and Ada (L40S) **conform** (0 event-level
   differences). Hopper (H100 / H200) does **not** conform with them (~1.9%
   event-level drop-flips, 20% slice-assignment churn). So the allowlist is
   **per architecture-family**: deploy a given measurement within one family, or
   quantify the cross-family shift as a measured systematic. Always run the
   conformance test before adding an architecture.

4. **Reduce the amplifier (defense-in-depth, highest-leverage code change).**
   Whatever the stack, the fragility is the **hard cuts** stacked on ~1e-6
   numerics (boundary `argmax`, no_object floor, X-veto). Worth pursuing
   independently because it shrinks sensitivity to *any* perturbation — a driver
   upgrade, a new GPU architecture, or a future kernel change:
   - compute the final decision logits / `argmax` in **fp32/fp64** even if the
     backbone runs lower precision, to widen decision margins;
   - propagate **soft scores** instead of hard per-SP labels where possible, and
     cut as late as possible;
   - add **hysteresis / dead-bands** around knife-edge thresholds (esp. the
     X-veto) so a single flipped spacepoint can't tip an event.
   The Tier-A captures let you estimate the payoff **offline** (the margin
   analysis in `cross_gpu_diff.py`) before changing any model code.
   **Status 2026-10-21:** the Stage 2→3 handoff was measured to be the dominant
   amplifier (§3.4); snapped recentering + a τ_loose hysteresis band are
   implemented, default-off.

5. **Golden reference for spot-checks.** A CPU (or single pinned node) run on a
   small fixed subset is a stable ground truth to regression-test production
   nodes against.

**Recommended operating procedure**

- *Exploration:* default (fast) mode.
- *Any measurement:* `--deterministic`, pinned to a conforming node
  (`--nodelist`).
- *Production at scale:* `--deterministic` ON + a **driver allowlist** + the
  **node conformance gate** (§4.2) run whenever the pool/driver changes. Within
  a conforming pool the cross-node systematic is zero; pursue §5.4 (amplifier
  reduction) as defense-in-depth against future stack changes.

---

## 6. Reproducing these checks

| What | Where |
|------|-------|
| `--deterministic` flag + `set_deterministic()` | `tools/larformer/run_larformer_stage3_inference.py` |
| spconv kernel pin (called by `set_deterministic()`) | `pointcept/utils/spconv_determinism.py` |
| **Op-level kernel probe** (first non-deterministic kernel, spconv picks) | `.../repeatability_tests/probe_kernel_determinism.py`, `slurm/submit_kernel_probe.sh` |
| **Stage-3 handoff margin knobs** (snapped recentering, τ_loose hysteresis, core centroid; default-off) | `pointcept/models/LArFormer/cascade_particle_filter.py`, `cascaded_particle.py`, stage-3 script `--stage3-*` flags |
| **Validation-sample A/B of the margin knobs** (§3.4) | `.../repeatability_tests/pair_summary.py`, `slurm/submit_pair_study.sh`, `select_isogamma_events.py` |
| **Cross-GPU divergence report + margin study job** (§3.4) | `.../repeatability_tests/xarch_report.py`, `slurm/submit_margin_study.sh` |
| Stage-B env knob `DETERMINISTIC=1` | `lartpc/larformer_analysis/physics/single_photon/run_stageB_capped.sh` |
| Same-GPU bit-exact validation (4× run + diff) | `.../single_photon/slurm/submit_determinism_test.sh`, `determinism_diff.py` |
| Pinned single-node sweep (+ `base_dup` control) | `.../single_photon/slurm/submit_deghost_compare_3k_pin.sh` |
| **Tier-A stage-by-stage tensor capture** (no model edits) | `tools/capture_cascade_tensors.py` |
| **Cross-node attribution + margin analysis** | `tools/cross_gpu_diff.py` |
| **Node conformance capture job** | `.../single_photon/slurm/submit_capture.sh` |

**Conformance families (driver 575.57.08, full-cascade, 378 events) — see §4.3:**
`{A100 80/40 GB, L40S}` mutually identical at event level (one allowlist, zero
systematic); `{H100, H200}` a separate Hopper family that diverges ~1.9% at
event level from Ampere/Ada. pax003 diverged historically (driver unconfirmed —
node down at re-check).

Related: `docs/LArFormer.md`, `docs/devlog/LArFormer_Stage3_TrainingStability.md`.
