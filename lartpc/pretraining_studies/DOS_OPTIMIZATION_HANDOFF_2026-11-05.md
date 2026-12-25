# DOS objective: hand-off for the hyper-parameter optimisation session (2026-11-05)

**Purpose.** A separate Claude Code session takes over the DOS (Zipf-Sinkhorn softmap,
arXiv 2512.11465) objective and prepares it for a large-width, full-compute run. The
method is the one used for the Sonata uniform-objective scaling study: tune every knob on
S-width cells at the C/12 compute tier (~4-5 h each on 4xH200), then test which optima
transfer to M/L width and to C/4 / C compute before anything large is launched. The
main session is finishing the uniform-Sonata scaling write-up and will not touch DOS.

Everything below was established in the main session between 2026-10-31 and 2026-11-05.
Primary records: `P5E_GRID_RESULTS.md` (section "DOS-objective ablation at C/12",
lines ~560-720), `STATUS_AND_HANDOFF.md`, memory file `dos-ablation-flags.md`.

---

## 0. Standing rules (PI, non-negotiable)

- Work only inside a SLURM allocation (`echo $SLURM_JOB_ID` must be non-empty).
- Pretraining runs on H200 only (`--constraint=h200`, 4 GPUs, batch 48 = 12/GPU). Never
  move a pretraining cell to A100 for speed. Probes and analysis run on A100 (1 GPU).
- 12-GPU QOS cap per user. The GPU pacer (`probe_orchestration/pace_gpu_queue.sh`,
  config `pacer.conf`, `MAX_CELLS=3`) releases held cells in `CHAINS` order and backfills
  probes. 3 cells = the cap, so probes wait until a cell ends. Leftover PD chain links of a
  finished cell count as an active cell: scancel them together.
- Jobs import the live repo. Never edit model/loader/trainer code while a job is starting
  (lost a chain link once). `pointcept/models/sonata/sonata_v1m1_base.py` default code path
  must stay byte-identical: the uniform-objective chain links re-import it. New DOS
  behaviour goes behind new flags with defaults that reproduce the current code.
- Job cancellations, large deletions, L/XL launches and anything of the DOS family beyond
  C/12 are the PI's explicit call. S at C/12 cells are yours to launch under the cap.
- Compare DOS cells on probe mIoU, LDA mIoU and prototype occupancy, never on the training
  loss: softmap/assignment/Zipf losses are different objectives and their values are not
  comparable (uniform 4.43, Zipf-assignment 1.84, softmap 3.91, DOS 3.21 at C/12).
- Fit cells (the uniform scaling study) use `label_version=asis`; probes use
  `precomplete`. Keep both as they are.
- Record every result in `P5E_GRID_RESULTS.md` (dated block), the cells json
  `exp/probes/analysis/p5e_cells_2026-10-23.json` (tier `c12_<flag>`), and
  `STATUS_AND_HANDOFF.md`. Commit on the `nutufts_isambard` branch.

---

## 1. What DOS is in this codebase

Flags on `Sonata` (`pointcept/models/sonata/sonata_v1m1_base.py`, all default to Sonata):

| flag | Sonata default | DOS value | effect |
|---|---|---|---|
| `student_input` | `masked_tokens` | `visible` | masked points removed from the student input (supervision on observable points only); ~15% faster/iter |
| `target_mode` | `assignment` | `softmap` | per prototype a distribution over the points of each cloud (softmax over points at `teacher_temp`, Sinkhorn within the cloud, per-prototype cross-entropy over points, mean over prototypes and clouds) |
| `sinkhorn_prior` | `uniform` | `zipf` | column marginal of the Sinkhorn: prototype k gets ~1/k^alpha (fixed by index) |
| `zipf_alpha` | 1.3 | 1.3 | prior exponent; with K=4096: rank-1 27% of the mass, top-10 62%, top-100 85% |
| `softmap_num_iter` | 3 | 3 | Sinkhorn rounds (the Zipf marginal is approached, not reached: head 0.16 vs 0.27) |

Code: `zipf_sinkhorn_softmap()` and `softmap_loss()` (lines ~369-399);
`sinkhorn_knopp()` with `prior=` (assignment path, lines ~402-430). All three loss terms
(mask 0.25, roll_mask 0.25, unmask/local 0.5) use the same target mode.

The DOS C/12 S cell: `P5E.Sc12.lr32dos`, run dir
`sonata/p5e/P5E.Sc12.lr32dos-mc_lm_416k_c12_lr32_dos-s0/`, config
`configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32-dos-mc-lm-416k.py`. Everything other
than the three flags is the uniform C/12 S cell (`P5E.Sc12.lr32`): K 4096, head hidden
2048 / embed 256, 2 global views (scale 0.4-1.0) + 6 local views (0.1-0.4), mask_ratio
0.2 -> 0.7 (cosine warm-up 6%), mask_size 0.011 -> 0.084 (same warm-up), mask_jitter
7e-4, teacher_temp 0.04 -> 0.07, student_temp 0.1, EMA momentum 0.994 -> 1.0, AdamW wd
0.04, OneCycle lr 3.2e-3 (pct_start 0.06, div 100, final_div 1000, layer-wise decay 0.9),
clip_grad 1.0, no AMP, muP relative to S width, batch 48, 3 epochs of the 415,680-event
MC+LArMatch list = 1,247,040 images = 25,980 iters, 4 h 19 min on 4xH200.

### 1.1 How the batch enters the two objectives (asked 2026-11-05)

- Uniform/assignment Sonata: `sinkhorn_knopp` all-gathers the point count and all-reduces
  the per-prototype row sums across GPUs. The equipartition "every prototype gets 1/K" is
  enforced over the whole global batch (48 events x 2 global views x <=20,480 points x
  ranks). The target of an event depends on its batch-mates, so batch size and GPU count
  are hyper-parameters of the objective itself.
- DOS/softmap: target and loss are computed per cloud (`seg` = cloud index) and then
  averaged over clouds; the cross-GPU step is a plain loss average. The target for event
  i depends on event i and the Zipf prior only. Batch size changes gradient noise and
  nothing about the fixed point. It is therefore a legitimate optimiser/throughput knob
  for DOS, with three per-step couplings left: learning rate, the EMA momentum schedule
  and the teacher-temperature / mask warm-ups (all scheduled in steps, so fewer steps at
  larger batch moves them). The uniform study found the full-C bend is in steps, not
  unique events; expect the same for DOS when batch is varied at fixed epochs.

### 1.2 What the Zipf prior means in softmap mode (asked 2026-11-05)

After the Sinkhorn rounds every column is renormalised to sum to 1 per cloud and every
prototype carries weight 1/K in the loss. The prior never says "27% of the points belong
to prototype 1"; it sets the BREADTH of each prototype's distribution over points: rank 1
covers ~27% of a cloud's mass, rank 1000+ are sharp spikes. Rank controls breadth, not
population. A head prototype can keep a fixed direction ("track-like") and cover the
top-27% most similar points of whatever cloud it sees (muon points in a CC cloud, proton
and pion tracks in an NC cloud). Nothing forces the direction to change class, so the
feared "head prototype bounces between classes and never converges" has no driving force
in softmap mode. The variant that DOES bounce is the Zipf prior in assignment mode
(`P5E.Sc12.lr32z`): each point must choose a prototype and 27% of all batch points are
forced onto prototype 1; that cell collapsed (probe 0.445 vs 0.482 uniform).

Evidence from the DOS cell's validation prototype map (raw-similarity argmax, a
cross-objective view; `analyze_prototype_class_map.py` outputs in the run dir):

| Zipf rank band | argmax occupancy vs uniform | dominant classes | mean purity |
|---|---|---|---|
| 1 | 5.9x | muon | 0.53 |
| 2-10 | 2.6x | ghost 7, muon 2 | 0.46 |
| 11-100 | 2.5x | ghost 61, muon 28 | 0.49 |
| 101-1000 | 1.0x | ghost, muon, electron, gamma, led | 0.50 |
| 1001-4096 | 0.95x | all classes | 0.51 |

4,086 of 4,096 prototypes occupied; purity by band equals the uniform cell (0.50-0.57).
Head prototypes sit on the globally most abundant point types and are only a few times
over-occupied, not 27%. OPEN (tabled by the PI 2026-11-05, not for this session unless
asked): split validation clouds into cosmic-containing vs neutrino-only, compute the
softmap targets per cloud, and tabulate the class composition of the top-10 prototypes'
columns in each group. PI's working mental model: head prototypes claim local geometric
features common to all clouds (track segments by direction, common dE/dx, intersection
points); class information arises from co-occurrence clustering of such features.

---

## 2. Results so far (all one seed, S width, C/12 = 1.25M images)

Probe ladder = linear probe mIoU on the precomplete probe split, head last, final eval
(best == final at every point). LDA mIoU = `feature_stats.py` shrinkage-LDA proxy;
probe ~= 1.073 x LDA + 0.016 (held to 0.007 for every cell incl. softmap ones).

| cell | flags | 24k | 48k | 96k | 192k | 384k | 768k | 1247k | LDA | eff. rank |
|---|---|---|---|---|---|---|---|---|---|---|
| Sc12.lr32 (uniform) | none | .2986 | .3308 | .3625 | .4012 | .4398 | .4702 | **.4823** | .4326 | 88.5 |
| Sc12.lr32z | zipf (assignment) | .2802 | .3330 | .3694 | .3956 | .4220 | .4342 | .4445 | .3973 | 67.3 |
| Sc12.lr32ng | ghost-free inputs | .3013 | .3322 | .3622 | .4021 | .4397 | .4726 | .4862 | .4333 | 90.7 |
| Sc12.lr32v | visible | .3032 | .3543 | .3892 | .4148 | .4472 | .4734 | .4865 | .4322 | 75.3 |
| Sc12.lr32sm | softmap (uniform prior) | .3152 | .3923 | .4385 | .4721 | .4957 | .5174 | .5264 | .4758 | 87.4 |
| Sc12.lr32dos | visible+softmap+zipf | .3227 | .4115 | .4571 | .4992 | .5408 | .5561 | **.5629** | .5082 | 72.5 |

Per-class probe IoU at 1247k (elec muon pion prot gamma michel delta led):
uniform .650 .862 .215 .495 .405 .214 .490 .527; DOS .686 .903 .266 .722 .479 .353 .565 .530.

Readings that matter for the optimisation:
- DOS = +0.081 probe over uniform at equal compute. It matches the uniform cell's final
  probe at 192k images (6.5x fewer), beats L at C/12 (0.524) by 384k, and ends above
  uniform S at C/4 (0.556, 3x compute). The gap opens by 48k and stays flat (+0.08..0.10),
  so it is not an early-training effect the uniform cell catches up on at this budget.
- Decomposition: softmap alone +0.044; Zipf prior on top of softmap +0.032 (visible is a
  null on the mean, +0.004, but reshapes classes: proton +0.06, led -0.05, lowers rank).
- Proton is the class every non-null variant moves most (.495 -> .722 for DOS); DOS is
  the only variant that moves michel (.214 -> .353).
- The uniform-Sonata scaling law's intercept is objective-limited; whether its exponents
  are too is exactly what a DOS family on the surface would answer (PI call).
- Seed noise at C/12: LDA-proxy rms ~0.006 vs probe; 0.005 is the resolution of a single
  S/C12 comparison. Anything under ~0.01 needs a second seed before it is believed.

Context from the uniform study that transfers directly:
- LR optimum scales with steps: S optimum 3.2e-3 at C/36 and C/12, 1.6e-3 at C/4,
  0.8e-3 at C (roughly D^-0.5 in images). muP (base = S width, fixed head_dim 8) makes
  the S optimum transfer to M and L at the same tier (verified at C/36, C/12, C/4).
- The pretext loss falls mostly through teacher sharpening on abundant classes; the probe
  tracks feature effective rank, not loss. Rank peaks mid-run and falls in the anneal.
- Images-seen saturation (formerly "repeated-data penalty"): full-C cells (36 epochs) sit
  above the separable law; the penalised law with D_eff(R*) fits (R* 6.1 / 9.0 / 21.1
  epochs on train-log / held-out / probe). 2026-11-06 unique-event scan: S9-recipe cells
  on 104k / 26k events (same 3.74M images) equal S9 on every axis (held-out +0.012 /
  +0.007 where a repetition penalty predicts +0.37 / +0.92), so the bend is in images seen
  (steps), not in unique data. Relevant if DOS goes to C: the bend is on the objective /
  schedule side, so it MAY move with the objective -- a thing to measure, not assume.

---

## 3. The optimisation programme (PI request 2026-11-05)

Goal: an optimised DOS recipe for a large-width run, obtained from S/C12 sweeps, with an
explicit transfer test of each optimum before scaling. Knobs the PI named, in the order
I would run them (one-change cells around the current DOS point; the current cell is the
baseline for every sweep):

1. **Learning rate.** The DOS cell inherited the uniform optimum (3.2e-3). The objective
   changed, so bracket it: lr16 (1.6e-3), lr32 (done), lr64 (6.4e-3). Expect the optimum
   to be at or above uniform's (softmap targets are smoother). Decide on probe/LDA.
2. **Batch size.** Decoupled from the objective (section 1.1), so this is a real knob.
   Sweep at fixed epochs (3): batch 24, 48 (done), 96 (and 192 if 96 is not worse). Keep
   the LR sweep's winner and ALSO run the scaled LR (sqrt or linear in batch; muP + AdamW
   suggests roughly sqrt) at each batch, because batch and LR are not separable. Memory:
   batch 48 = 12/GPU at up to 20,480 points per crop fits easily on H200 (141 GB), batch
   96 should too (check the smoke). Note that `snapshot_iters(batch_size)` in
   `gen_p05_configs.py` converts the probe snapshot schedule from images to iters, so
   the ladders stay comparable in images. The per-step schedules (teacher temp, mask,
   momentum warm-ups as RATIOS of total steps) stay at the same fraction of training, but
   the EMA momentum per image changes: a larger batch means fewer EMA steps per epoch.
   Consider sweeping `momentum_base` (0.99, 0.994, 0.996) at the chosen batch.
3. **Masking ratio.** `mask_ratio_base` 0.7 (start 0.2, cosine warm-up 6%). PI suspects
   under-optimised (too low). With `student_input='visible'` the masked points are
   removed, so a higher ratio also makes the student cheaper per step. Sweep 0.7 (done),
   0.8, 0.9; also `mask_size_base` (0.084 in scaled units = ~15 cm with coord_scale
   179.4) at 0.5x and 2x, since block size and ratio interact.
4. **Data-prep knobs** (`LArTPCDataset` args and crop transform; see section 4):
   - `drop_cosmics_prob` 0.9 (current; 90% of clouds are neutrino-only). Sweep 0.5, 0.9,
     1.0 and 0.0. The 0.0 point (cosmic-dominated clouds) is the one that stresses the
     Zipf head prototypes most (section 1.2) and tells whether the DOS gain depends on the
     neutrino-centred input distribution.
   - Anchoring to the neutrino interaction: `BiasedSphereCrop` is in the configs but
     DISABLED (`prob_random=1.0`, `anchor_pdf_key=None`, radius 20 cm). Turn it on
     (`prob_random` 0.0/0.5, `anchor_points_key='nu_vertices'` (the dataset emits this key
     from the neutrino keypoints), radius 20/50 cm). This matters most when cosmics are kept.
   - Ghosts: `true_points_only=True, include_ghosts=False` was a null for the uniform
     objective (lr32ng, +0.004) but untested for DOS; `ghost_keep_frac` gives a dose
     response. Ghosts are ~46% of pretraining points and the head prototypes of the DOS
     cell sit on muon+ghost, so this is worth one cell.
   - Transform pipeline: views (2 global + 6 local, scales 0.4-1.0 / 0.1-0.4), strength
     jitter (MultiplicativeRandomJitter sigma 0.05 log-space p 0.8), RandomFlipAxis,
     RandomJitter, CenterShift; `filter_larmatch` threshold range (0.15, 0.75). Lower
     priority than the others; one cell each only if time allows.
5. **DOS-specific**: `zipf_alpha` (1.0, 1.3, 1.6), K (`head_num_prototypes` 1024 as in
   the DOS paper, 4096 current, 8192), `softmap_num_iter` (3 vs 10). The paper's K is
   1024; our 4096 was inherited, not chosen.

Transfer tests (the "big question"): for each knob whose optimum moves away from the
current value, run ONE M-width cell at C/12 at the old and new value (M C/12 ~6 h) and, for
the two or three most important knobs, S at C/4 (9 epochs, ~15 h; 3 links of 24 h are not
needed) at the old and new value. A knob transfers if the ordering and the gap size hold.
LR is expected to shift with compute as D^-0.5 and to hold across width under muP; batch
should hold across width; mask ratio and data-prep knobs have no prior and are the real
test. Anything at L, XL or full C is the PI's call.

Budget: an S/C12 cell is 4-5 h on 4 H200s; 3 at a time under the cap; a 7-point probe
ladder per cell is ~7 x 1-2.5 h of one A100 (the pacer runs it automatically once the
cell is in `CHAINS` and snapshots exist). About 6 cells per day of wall time if the queue
cooperates. Prioritise LR -> batch -> mask ratio -> cosmic/anchoring -> ghosts -> alpha/K.

---

## 4. Mechanics

**Cells are defined in the generator**, not by hand:
`lartpc/pretraining_studies/gen_p05_configs.py`, function `_tier_cell(...)` calls near
line 1720-1755 (the five ablation cells are the template; `MODEL_EXTRA` injects model
flags, `BASE_LR` sets the OneCycle max, `**WIDTH_S` the muP S geometry;
`TIER_EPOCHS = {"c36": 1, "c12": 3, "c1": 36}`). Dataset-level knobs need a dataset
block argument the way lr32ng did (`true_points_only=True, include_ghosts=False`); check
how `DATASET_COMMENT`/dataset kwargs are threaded in `_tier_cell` before adding
`drop_cosmics_prob` or crop changes, and add new keyword hooks rather than editing the
generated configs. Run `python3 gen_p05_configs.py` to regenerate configs (idempotent;
it rewrites every known config, so `git diff configs/` must show only your new files).
`python3 gen_p05_configs.py --tier-cells` lists `cell,run_id,config`.

**Launch**: `cd lartpc/pretraining_studies/probe_orchestration && ./launch_p5e_tier_cells.sh P5E.Sc12.<id>`
submits one 24 h H200 link ON HOLD (`DRY_RUN=1` to print). Add the cell id to `CHAINS`
in `pacer.conf` (front of the list = first released); the pacer (job name `gpu_pacer`,
must be running: `squeue -u $USER -n gpu_pacer`; resubmit `pace_gpu_queue.sbatch` if
not) releases it when fewer than `MAX_CELLS` cells run. A C/12 cell finishes inside one
link. Smoke first for anything that changes memory (batch 96, mask ratio with visible
input): `smoke_pretrain.sbatch` (see its header), compare `loss` at iter 100-200 with
the DOS cell's log and check peak memory.

**Probes**: automatic. `launch_probe_sweep.py` (called by the pacer) probes every snapshot
in `sonata/p5e/<run>/snapshot/` at the frozen budget (label_version precomplete, A100,
batch 64, S-width probe config `configs/lartpc/p05/linearprobe-sonata-p5e-smallwidth-tufts.py`;
M = `-midwidth-`, L = `-lhd8-`). Results in `exp/probes/<run>/img<N>/`; `harvest_probe_results.py`
collects them. Quote final mIoU, never best (selection bias +0.007-0.010).
`extract_probe_head.py` keeps only the head (probes write 3 x 787 MB; check `df` before
a campaign). `bootstrap_probe_ci.py` gives paired event-bootstrap SEs (0.0013 paired vs
0.0045 marginal).

**LDA proxy** (cheaper than a probe, same ranking): `feature_stats.py --probe-dir <probe dir>`
run through `analysis_gpu.sbatch --cmdfile <ABSOLUTE path>` from `probe_orchestration/`
(logs land in its `logs/`). Container for ad-hoc analysis:
`module load modtree/deprecated apptainer/1.2.4-suid; apptainer exec -B /cluster:/cluster /cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif python3 ...`.

**Other analysis tools**: `pretext_val_loss.py` (held-out pretext loss; objective-specific,
only compare within one objective), `pretext_loss_by_class.py` (per-class pretext loss;
also writes the class x prototype tables `*_class_x_prototype.npz` that the prototype map
is read from; `--batch-size` must equal the training global batch for assignment-mode
cells), `analyze_prototype_class_map.py`, `analyze_zipf_cell.py` (occupancy / entropy of the
teacher targets; the hook's "assignment" column is meaningless for softmap cells, see
the note in P5E_GRID_RESULTS.md), `tools/prototype_stats.py`.

**Data loader facts** (reviewed 2026-11-05): event order per epoch comes from
`DistributedSampler` with torch's default seed 0 and `set_epoch(global epoch)`, so every
cell with the same list sees the same per-epoch permutation regardless of cfg.seed;
restarts continue the same permutation (FastForwardSampler), nothing is replayed. A
second-seed cell changes init and augmentation draws only. Passing `seed=cfg.seed` to the
sampler in `pointcept/engines/train.py::_build_train_sampler` would fix that but is a
live-trainer edit: only on the PI's call and when no chain link is starting.
Augmentation RNG: worker seed = num_workers*rank + worker_id + seed, reseeded on resume
(`resume_seed_strategy='per_resume'`). Dataset randomness (cosmic drop, ghost keep,
LArMatch threshold) uses numpy inside the workers.

---

## 5. Open questions to carry (do not act on without the PI)

- DOS family on the compute surface (M/L at C/12, S at C/4 and C): is the +0.08 an
  intercept shift or does it change the exponents? Natural next programme after the
  sweeps; the PI decides the cells.
- Second seed of `Sc12.lr32dos` and `Sc12.lr32` to measure seed noise directly
  (both would share the event order, see above).
- Cosmic vs neutrino-only split of the softmap targets (section 1.2), tabled.
- Whether DOS's held-out pretext loss can serve as a fit axis at all (its loss is not
  comparable to Sonata's, and even within the objective the uniform study found the probe
  decouples from the loss).
