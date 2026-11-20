# DOS study plan (PI 2026-11-15): sweeps on small cells, then an open-horizon DOS run to test the knee

**Question.** The uniform Sonata objective saturates in images seen (the "knee": S at C sits 0.18 nats
above the small-tier power law; H(q) sharpening stops at ~9M images; probe plateau 0.6016 -> 0.6061 from
9.2M to 15M images). DOS (observable student input + softmap target + Zipf prior) gave +0.08 probe at
C/12 (0.563 vs 0.482). Does an optimised DOS run move or remove the knee?

**Method.** Tune the DOS recipe on S cells at C/36 and C/12 (probe seed SD 0.003 / 0.007, so gains
above 0.01 are real), transfer with a measured LR-vs-compute slope, then run ONE open-horizon S DOS run
and read it as it grows. Compare DOS cells on probe / LDA / prototype occupancy, never on raw loss
(objectives differ); within the DOS family the cooled held-out loss is its own fit axis.

## Why WSD (warm-up / stable / decay) instead of the tier cosine cells

- The knee test needs an open horizon: a stable-phase run continues (to C, 2C) and cooldown BRANCHES
  from the retained `model/epoch_N.pth` give the cooled loss at any epoch. One run replaces the ladder.
- Probe/LDA along the stable phase are the ladder points: uncooled WSD probe = annealed tier cell at
  matched images (0.418 at 384k vs the annealed C/36 cell 0.424; converged with the cosine curve past
  4.6M; the cooldown costs the probe 0.005). WSD RESULT 2026-11-13 in P5E_GRID_RESULTS.md.
- Cooled branches have the cosine cells' late slope with a constant offset (-0.06), so the DOS
  family's own loss law is readable from branches.

Conventions (fixed 2026-11-15):
1. Cooldown = 20% of the steps at the branch point (Hagele et al. 2024): 1,732 steps at epoch 1
   (C/36), 5,196 at epoch 3 (C/12), 15,588 at epoch 9 (C/4), 62,352 at epoch 36 (C). LR 1-sqrt to
   lr/1e5, momentum 0.994 -> 1, WD 0.04 -> 0.2 over the cooldown; the branch stops exactly at the
   cooled step (StopAtIter hook; snapshot + model_last there). Check: lr32 cooled from epoch 3 with
   20% (cd3) and 50% (cd3L, 1.5 epochs) must give the same ordering / a small gap.
2. LR is read AFTER cooling (uncooled checkpoints are biased against high LR). Cooling each LR cell at
   epoch 1 and epoch 3 gives the optimum at two horizons from the same runs; the long run takes the
   rate that wins at the longest cooled horizon (the uniform optimum fell as ~D^-0.5).
3. Warm-up 1,560 steps (6% of the C/12 run = the cosine C/12 cells' warm-up) for LR, mask size /
   ratio and teacher temperature; constant LR / momentum 0.994 / WD 0.04 in the stable phase.
4. Data pipeline = the uniform fit cells (asis labels, drop_cosmics 0.9, seed 0, same event order).
   Cosmic fraction / vertex anchoring / ghost removal are NOT varied: the knee comparison with the
   uniform ladder at matched images needs identical inputs.
5. Batch changes keep the teacher horizon fixed in IMAGES: momentum per step = 0.994^(B/48)
   (ga4 pilots 2026-11-15: the EMA horizon in images sets the probe). Under DOS the target is
   per cloud, so batch is a pure optimiser knob and gradient accumulation is a faithful stand-in.
6. One GPU per S cell (gpu|blackwell, submit_pretrain_1gpu.sbatch); 1-GPU B200/H200 cells are
   fit-comparable (BW1 verdict 2026-11-12). Pretraining never on A100.

## Runs

| phase | cells | run | reads | GPU-h |
|---|---|---|---|---|
| 1 LR | `P5E.Sc12.lr{16,32,64,128}dosw` (batch 48) | stable to 3 epochs; branches `.cd1` (epoch 1, 1,732 steps), `.cd3` (epoch 3, 5,196); lr32 also `.cd3L` (12,990) | LR optimum at C/36 and C/12 + slope; uncooled-probe = annealed-cell check vs the cosine `P5E.Sc12.lr32dos` (0.563) | ~60 |
| 2 batch | 24 / 96 / 192 at the phase-1 rate x sqrt and x linear co-scaling, momentum 0.994^(B/48); one batch-96 control at 0.994 | same | batch + momentum recipe at two horizons | ~100 |
| 3 knobs (REFOCUSED 2026-11-17, see 'Phase 3 plan' below) | 3a: EMA horizon x2 / x4 at batch 48, lr16 (momentum 0.997 / 0.9985) at C/12; 3b (optional): zipf_alpha 1.0 / 1.6 at C/12. WD, temperatures, K, mask ratio, softmap_num_iter DROPPED (not needed for the knee question) | stable to 3 epochs + cd1 and cd3 branches | horizon rule for the C run (read COOLED at C/12, reading 10) | ~50 (3a) + ~50 (3b) |
| 4 ladder (PI) | the winning recipe | resume its phase-1/2 run from epoch 3 and continue to 9, 18, 36, 72 with branches at each | DOS loss law and probe curve past the knee | 125+ per 36 epochs |
| 5 control (PI) | uniform WSD `P5E.Sc2.lr8wsd` | continue from `model/epoch_14.pth` (5.8M images) to 36 / 72 with branches | paired uniform-WSD comparison at matched images past 9M | 125+ |

Phases 1-3 are S at C/36 and C/12 under the cap (launchable by the session); phases 4-5 are the PI's call.

## Phase 3 plan (2026-11-17, after phase 2 COMPLETE; PI: focus on reaching the knee test with DOS as designed)

Goal of phase 3 = fix the two settings that phase 2 left open and that change the C-run recipe; everything else
is tabled (long-range pretext ideas: LONG_RANGE_PRETEXT_NOTES_2026-11-17.md).

Recipe fixed by phases 1-2: S width, DOS objective as designed (visible / softmap / Zipf 1.3, K 4096, temps
0.04 -> 0.07 / student 0.1, mask 15 cm @ 0.7), batch 48 (batch-independent 24..192 at C/12 once LR and momentum
scale; 48 keeps the step count of the uniform cells), WD 0.04 stable, warm-up 1,560 steps, data pipeline = fit cells.

**3a. EMA horizon (launch first; PI's word).** Two cells, 1 GPU each, C/12 (3 epochs, ~9 h), each with cd1 and
cd3 branches (~0.6 h + ~2 h); uncooled ladders probed by the pacer:
  - `P5E.Sc12.lr16m997dosw`: momentum 0.997 = horizon 333 steps = 16k images (x2; the phase-2 m994-at-b96 result at batch 48)
  - `P5E.Sc12.lr16m9985dosw`: momentum 0.9985 = horizon 667 steps = 32k images (x4; at C/4 the ga4 x4 cells never caught up,
    but those also had 4x fewer steps; this isolates the horizon at the base step count)
  Read COOLED at C/12 (cd3) against lr16dosw 0.5718 / m994 0.5799 (reading 10); cd1 gives the early cost. Decision:
  x2 confirmed at batch 48 -> C run at 0.997 (and a x4 branch test inside the C run); x4 >= x2 at C/12 -> C run at 0.9985.
  Generator: `_dosw_cell(..., momentum="0.997")` / `"0.9985"` + `_dosw_branch` cd1 / cd3; add to PROBE_FIRST.
**3b. Zipf alpha (optional, same wave if the cap allows).** `P5E.Sc12.lr16a10dosw` (zipf_alpha 1.0) and `...a16dosw`
  (1.6) at batch 48 / lr16 / momentum per 3a's expectation (0.994 to stay comparable to phase 1-2), cd3 branches. Only
  objective knob kept because the prior IS the DOS difference; read on probe / prototype occupancy by class.
Cap: 4 cells + branches + probes fit under 12 GPUs with MAX_CELLS=3 (two waves if 3a+3b together).

**Phase 4 (PI's call) recipe as of 2026-11-17:** fresh S run at batch 48 with WSD stable phase to 36 epochs (C = 15.0M
images; ~108 h on one H200/B200, ~4.5 days), momentum from 3a, LR: the optimum drifts down with compute (lr32 at C/36 ->
lr8-lr16 at C/12; the uniform optimum fell as D^-0.5 and sat at lr8 at C) -> lr8 (0.8e-3), with lr4 as the hedge if a
second GPU is free. Branches cd9 (C/4, 15,588 steps), cd18, cd36 (C, 62,352 steps) as the epochs land; probes/LDA on the
uncooled ladder (snapshots at 24k x 2^i and every epoch). Knee read-out per 'Knee criterion'. The cd36 branch's
model_last is the DOS backbone for larformer retraining. Phase 5 = the uniform WSD control continued past 9M images.

## Knee criterion
- Within the DOS family: its own cooled held-out power law over the branch points C/36, C/12, C/4, C
  (does the C point fall below the small-tier extrapolation by less than the uniform family's 0.18?).
- Across families: probe / LDA ladders at matched images vs uniform S at C (`P5E.Sc1.lr8`, plateau
  +0.0045 from 9.2M to 15M). A DOS probe still climbing past 9M images = the knee has moved.
- Prototype occupancy by class (`analyze_prototype_class_map.py`) at matched images.

## Mechanics (added 2026-11-15, all default-identical)
- `WSDLR(stable_end=)` (pointcept/utils/scheduler.py), `WeightDecaySchedular(cooldown_start=)` and
  `StopAtIter(stop_iter=)` (pointcept/engines/hooks/misc.py), `Sonata(momentum_cooldown_start=)`;
  unit test `lartpc/pretraining_studies/test_wsd_branch.py` (container, CPU).
- Generator: `_dosw_cell` / `_dosw_branch` in gen_p05_configs.py (`DOSW_CELLS`, token `HOOKS_EXTRA`);
  cells in `--tier-cells`, so the pacer probes their snapshots (P5E.S*).
- Main cell: `sbatch --parsable --export=ALL,RESUME=0 --job-name=p1g_<cell>_1 submit_pretrain_1gpu.sbatch <cfg> <run dir>`.
- Branch: when `<parent>/model/epoch_<E>.pth` exists,
  `sbatch --export=ALL,RESUME=0 --job-name=p1g_<cell>.cd<E>_1 submit_pretrain_1gpu.sbatch <branch cfg> <branch run dir> resume=True weight=<parent>/model/epoch_<E>.pth`.
- Continuation: a config with more epochs (same stable settings), resumed from `epoch_N.pth`
  (`extend_scheduler=False`; WSD phases are absolute steps, so the stable phase simply extends).
- Cooled read-outs: `pretext_val_loss.py --weight snapshot/snapshot_iter<stop>_img<N>.pth` and the
  per-class decomposition; probes/LDA via the pacer.

## Log
- 2026-11-15 08:29: plan agreed (PI); mechanics + 13 configs committed; phase 1 launched (7240814-17); branch smoke 7240818 passed 08:35.
- 2026-11-15 17:45: phase-1 main cells done (9 h each); all 9 branches done by 22:23 (cd1 38 min, cd3 1.9 h, cd3L 4.6 h).
- 2026-11-16 01:30: phase-1 RESULT in P5E_GRID_RESULTS.md. Probe optimum lr32 (C/36) -> lr16 (C/12, lower edge of the bracket);
  cooled loss monotone to lr128 at C/36 (+0.08) but flat within noise at C/12; eff. prototypes ~2950 -> ~1950 for every LR;
  cd3 = cd3L (20 % cooldown enough); WSD+branch = cosine DOS at matched images. PI: launched P5E.Sc12.lr8dosw (7251371) to
  bracket from below; phase 2 waits for its cd1 probe (~07:00), base lr16 unless lr8 wins at C/36. Recipe on probe/occupancy.
  Branch run dirs need config.py written by hand (trainer skips the dump on resume) before pretext_val_loss.py can run.
- 2026-11-16 09:20: lr8dosw cd1 RESULT: cooled probe 0.540 < lr16 0.551 < lr32 0.554 (C/36 optimum interior at lr32); at C/12 lr8 trails
  lr16 at every snapshot (831k: 0.560 vs 0.563, gap closing with images) -> lr16 bracketed from below. lr8 cd1 held-out 3.472
  (loss monotone in LR at C/36 continues: lr8 is the worst), eff. prototypes 2948.
- 2026-11-16 09:24: PHASE 2 LAUNCHED (PI 'Go ahead'): 7 cells on one GPU each, base lr16 -> P5E.Sc12.{b24lr11,b24lr8,b96lr23,b96lr32,
  b96lr32m994,b192lr32,b192lr64}dosw = jobs 7255482-88 (scratchpad dosw_phase2_jobs.txt). Conventions: micro-batch = cfg.batch_size
  (b192 = 2 x 96 gradient accumulation), LR sqrt / linear from 1.6e-3 at 48, momentum 0.994^(B/48) (0.997 / 0.988 / 0.976), one
  batch-96 control at 0.994, warm-up fixed at 74,880 images, stable 3 epochs, cd1 / cd3 branches at 20 % (watcher submits them
  and writes the branch config.py). Generator: _dosw_cell(ga=, warmup=) and _dosw_branch divide loader iterations by ga for the
  optimizer-step quantities (scheduler stable_end / cooldown, WD cooldown_start, momentum_cooldown_start); StopAtIter and
  snapshot_at_iters stay in loader iterations. A ga=2 cooldown branch has NOT been smoke-tested (first one = b192 cd1, ~12:00).
- 2026-11-16 20:05: phase-2 main cells all COMPLETED (18:04-20:00); watcher submitted all 14 branches with config.py written; cd1 all done
  by 14:43, b96 cd3 done 19:51, b192 cd3 ~20:40, b24 cd3 ~22:15. First ga=2 cooldown (b192lr32.cd1) verified: LR 1-sqrt over 433
  optimizer steps = 866 loader iters, WD hook at step 2165, StopAtIter at loader 5196. Held-out/decomposition array 7271889 (50 tasks).
- 2026-11-16 21:45: PHASE 2 INTERIM (block "DOS study phase 2 INTERIM" in P5E_GRID_RESULTS.md): momentum control b96@0.994 is +0.25
  cooled held-out at C/36 (+0.04 at C/12), all H(q) -> 0.994^(B/48) confirmed; at C/36 the cooled loss picks the higher LR of every
  pair and rises with batch at fixed LR (step-clock concentration, eff. prototypes 2796/2828/2958 at lr32 for B 48/96/192); at C/12
  b96 = b48 on loss within noise. Probe: b192 -0.011 at C/36, level with lr16 at C/12 (cd3 0.574 at 27 evals vs 0.572); the C/36
  deficit is proton/michel/delta, pion/gamma unchanged. lr8 cd3 cooled 3.190 (+0.033 vs lr16). b24/b96 probe ladders overnight.
- 2026-11-16 22:25: all 14 phase-2 branches done; cd3 held-out complete (array 7274604): best-LR cooled loss at 1.50M images 3.159 / 3.157 /
  3.169 / 3.168 for B 24 / 48 / 96 / 192 -> batch-independent within noise at C/12 with LR + momentum scaled; eff. prototypes ~2000 for
  every cell (momentum control 2607, +0.05 loss). b192lr32 cd3 probe 0.5765 at 50 evals vs lr16 0.5718. Pacer reordered (branches first).
- 2026-11-17 12:20: PHASE 2 PROBE AXIS (block renamed "DOS study phase 2 RESULT"): cooled probe at 1.50M images 0.5736 / 0.5729 / 0.5725 /
  0.5736 for B 24 / 48 / 96 / 192 = batch-independent within noise (all per-class IoU within 0.01); at 499k batch 192 is -0.007 (proton /
  michel / delta), batch 24 = 48 -> critical batch grows with training, >= 192 at C/12. No rare-class (pion / gamma) effect of the Sinkhorn
  population 24..96. LR rule: higher LR of each pair wins at C/36, lower at C/12 (lr8 cd3 0.5729 = lr16 0.5718) -> per-image LR drifts
  down with compute at every batch; sqrt vs linear is not the question. Momentum control (0.994 at b96, 2x teacher horizon) LEADS the
  uncooled probe at 1.25M (0.5754 vs 0.5653) despite +0.04 loss -> EMA horizon x2 = first phase-3 knob if its cooled probes confirm.
  Incident: m994 branch run ids are 67 chars -> wandb.init rejected the tag, pacer requeued ~180 times and starved the b24 ladders;
  fixed in train.py (tag[:64], commit 50035e9).
- 2026-11-17 15:00: PHASE 2 COMPLETE. Momentum control (0.994 at b96, 2x teacher horizon) cooled probes: cd1 0.5359 (-0.015 vs twin, proton /
  michel) and cd3 **0.5799** (+0.008 vs twin, best cooled probe of the study; michel / gamma / pion). Slow teacher costs early (local classes),
  pays late (context classes); fast cells regress in pion after 416k. EMA horizon = phase-3 knob #1, read at C/12 cooled, and a function of
  run length for the C run (ga4: 4x too slow at C/4). Feature rank (array 7300968) does NOT carry the effect: rank rises monotonically in the
  stable phase in every cell, the slow teacher has LOWER rank and HIGHER LDA / prototype-class MI -> read the knob on probe / LDA / MI.
- 2026-11-17 16:05: PHASE 3 LAUNCHED (PI): 3a `P5E.Sc12.lr16m997dosw` (7307213, momentum 0.997 = horizon x2) and `lr16m9985dosw`
  (7307214, 0.9985 = x4); 3b `lr16a10dosw` (7307215, zipf_alpha 1.0) and `lr16a16dosw` (7307216, 1.6); all batch 48 / lr16 / 1 GPU
  (blackwell), stable to 3 epochs; cd1 / cd3 branches by watcher (--cpus-per-task=14 num_worker=12), branch config.py by
  probe_orchestration/dump_run_config.py (new, committed). Generator: `_dosw_cell(zipf_alpha=)`, default byte-identical. Pacer
  PROBE_FIRST: phase-3 cd3, cd1, main cells prepended. Decision = cooled cd3 probe vs lr16dosw 0.5718 / m994 0.5799 -> phase-4 recipe.
- 2026-11-18 01:35: PHASE 3 INTERIM. All 4 main cells COMPLETED (~9 h each); cd1 branches done (7313791/7313863/7313939/7314022),
  cd3 branches running (7323486/7323526/7323553/7323743, ~2 h). Cooled cd1 (C/36) probes: m997 0.5380 (-0.013 vs lr16 0.5506),
  m9985 0.5217 (-0.029), a10 0.5496, a16 0.5499 (alpha = null at C/36). Uncooled 831k: m997 0.5692 (59 evals) vs lr16 0.5632 /
  m994@b96 0.5658 -> the x2 horizon at batch 48 already leads before 1M images; m9985 0.5566 (-0.007) still behind. Held-out cd1
  array 7323786 (cmds_dosw_phase3_cd1_2026-11-18.txt); cd3 analyses + the 8 cooled probes awaited by a scratchpad waiter.
- 2026-11-18 07:30: PHASE 3 RESULT (block "DOS study phase 3 RESULT" in P5E_GRID_RESULTS.md). Cooled C/12 probe: horizon x2 (0.997 at
  batch 48) **0.5817**, x4 (0.9985) **0.5798** vs base 0.5718 and the batch-96 x2 control 0.5799 -> x2 = x4 at C/12, both +0.008..0.010
  (the two best probes of the study); x2 at batch 48 = the batch-96 control on EVERY axis (loss 3.211 / 3.210, effP 2584 / 2607, MI
  0.076 / 0.075) -> the horizon-in-images convention is exact. Early cost scales with the horizon (cd1 -0.013 / -0.029, proton / michel)
  and the x4 ladder is still climbing at 1.25M (+0.018 per 831k -> 1.25M vs +0.009 for x2), best pion of any cell (0.300). Zipf alpha
  1.0 / 1.6: probe 0.5745 / 0.5745 (= base + 0.003 = noise) while effP spans 3003 / 1973 / 1112 -> not a probe lever, alpha stays 1.3.
  Loss + prototype statistics again run opposite to the probe (slower teacher: +0.05 / +0.22 loss, more prototypes, more class MI).
  PHASE 4 DRAFTED (configs committed, NOT launched): (a) continuations `pretrain-sonata-p5e-sc12-lr16m{997,9985}dosw-e9-*.py` (same run
  dir, epoch 9 = C/4, ~18 h each) + cd9 branches -> settles x2 vs x4 at C/4 for ~40 GPU-h; (b) fresh C runs `P5E.Sc1.lr8m9985dosw`
  (recommended: x4) and `P5E.Sc1.lr8m997dosw` (x2) at lr 0.8e-3, batch 48, 36 epochs (~108 h = 3 chain links of 47.5 h), branches
  cd9 / cd18 / cd36. Recommendation: launch (a) now and (b) with 0.9985 now; (a)'s C/4 read-out (~2026-11-19 evening) arrives at the
  C run's epoch 3-4, early enough to switch momentum on continuation if x2 wins there. LDA array 7332237 on the phase-3 probe dirs.

- 2026-11-18 10:41: PHASE 4 (a) LAUNCHED (PI): continuations `P5E.Sc12.lr16m997dosw` (7343607) and `lr16m9985dosw` (7343608) from
  model/epoch_3.pth to epoch 9 (C/4) with the -e9 configs (same run dir, same stable settings), 1 GPU each (blackwell pax184, resumed
  at epoch 4/9 within 2 min, ~1.3 s/it -> done ~2026-11-19 05:30). cd9 branches 7343622 / 7343629 queued as SLURM `--dependency=afterok`
  on their continuation (--time=08:00:00 --cpus-per-task=14 num_worker=12, config.py written by dump_run_config.py), so they run without
  a live session; if a continuation FAILS its branch stays PENDING (Dependency) and must be resubmitted by hand. (b) C run NOT yet
  launched: multi-GPU timing tests of the drafted `pretrain-sonata-p5e-sc1-lr8m9985dosw` config first (7343299 4x B200, 7343300 2x B200,
  45 min, scratch run dirs sonata/p5e/_timetest_b200x{4,2}_lr8m9985dosw, WANDB offline); DDP is exact for DOS (softmap target + loss
  per cloud, mean over clouds; no global Sinkhorn). Reference: 4x H200 uniform S at C 0.73 s/it (12 clouds/GPU) vs 1x B200 1.29 s/it.
- 2026-11-18 11:00: PHASE 4 BATCH-192 TEST LAUNCHED + CONDITIONAL C RUN (PI: "with 4 GPUs the B200 memory is barely used -> scale
  the batch and co-scale lr / momentum; run the 3-h horizon-at-192 test and, if it passes, the full C job on the 4 B200s").
  Basis: phase 2 (cooled C/12 probe batch-independent 24..192 with momentum 0.994^(B/48); b192lr32 cd3 0.5736 at 0.976) + the
  uniform ga4 pilots at C/4 (batch 192 = S9); untested = the x4 horizon at batch 192 and the LR at C for batch 192 (sqrt vs linear
  tie at C/12; sqrt scored best at 192). Test cell `P5E.Sc12.b192lr32m994dosw` (7344029): TOTAL batch 192 = 48 per rank on 4 B200
  (`NGPU=4 --gres=gpu:4 --cpus-per-task=56 num_worker=52` on submit_pretrain_1gpu.sbatch; DDP exact for DOS), lr 3.2e-3 (sqrt of
  the C/12 base), momentum 0.994 = 0.9985^4 (x4 horizon in images), warm-up 390 steps, 3 epochs = 6,495 steps; branches cd3
  (7344030, afterok) and cd1 (7344033, afterany:cd3), config.py written; held-out analyses array afterok on both
  (cmds_dosw_b192_2026-11-18.txt). PASS criterion (decider job 7344061, `dosw_b192_decider.sbatch`, batch partition, 47.5 h):
  cooled cd3 probe >= 0.5770 = keeps >= half of the x4 gain (0.5798 at batch 48 vs 0.5736 at batch 192 / 0.976). On PASS the
  decider launches `P5E.Sc1.b192lr16m994dosw` (configs ...sc1-b192lr16m994dosw-{,cd9-,cd18-,cd36-}mc-lm-416k.py: lr 1.6e-3 =
  sqrt of the C rate lr8, momentum 0.994, 36 epochs = 77,940 steps, ~30 h on 4 B200 at ~1.4 s/it) as two chain links (link 2
  afternotok) and submits cd9 / cd18 / cd36 (3,897 / 7,794 / 15,588-step cooldowns) as the epoch checkpoints appear; on FAIL it
  writes probe_orchestration/dosw_b192_decision.txt and launches nothing. `scancel 7344061` withdraws the conditional launch.
  Generator: batch-192 block in gen_p05_configs.py (no existing config changed). Pacer PROBE_FIRST: b192 test cells + C cells.
- 2026-11-18 13:50: batch-192 test cell 7344029 COMPLETED (2 h 44 min, mean 1.46 s/step of 192 images = 131 img/s on 4 B200 sharing
  the node with two 1-GPU cells; Data 0.014 avg, 33-42 GB per GPU, no traceback); cd3 branch 7344030 running (1,299 cooldown steps,
  ~33 min). Six uncooled ladder probes of the cell are running (48k-1.25M); the cd3 probe (PROBE_FIRST) follows when a probe slot
  frees -> verdict by the decider (7344061, log probe_orchestration/logs/dosw_b192_decider.7344061.log, verdict file
  probe_orchestration/dosw_b192_decision.txt) expected ~17:00-18:00. At 1.46 s/step the C run = 77,940 steps = 32 h (one link).
- 2026-11-18 14:30: cd3 branch 7344030 COMPLETED (36 min, rc=0, snapshot_iter0007794_img1496448.pth; the 4 "Traceback" blocks in its
  .err are DataLoader worker-shutdown messages at exit, one per rank, when StopAtIter ends the run mid-epoch -- benign, the
  decider's abort check uses the sacct state). Cooled cd3 probe 7349955 PENDING (Priority); cd1 branch 7344033 running; held-out
  array 7344094 waits on both branches. Decider 7344061 waiting. This session's allocation ends 15:43; verdict + any C launch are
  recorded by the decider in probe_orchestration/dosw_b192_decision.txt.
- 2026-11-18 18:30: BATCH-192 TEST RESULT = PASS (marginal) and the batch-192 C RUN LAUNCHED. P5E.Sc12.b192lr32m994dosw cooled cd3
  probe **0.5773** (64 evals, 16:55) vs the criterion 0.5770; comparators: lr16m9985dosw.cd3 (x4 at batch 48) 0.5798, b192lr32dosw.cd3
  (batch 192 at the step-clock momentum 0.976) 0.5736, base lr16 0.5718. Per-class cd3 pion/gamma/proton/michel/delta
  .295/.499/.730/.366/.586 = the batch-48 x4 cell (.300/.500/.736/.367/.585) within 0.006 on every class -> the x4-horizon
  feature set is reproduced at batch 192; the 0.0025 probe gap to 0.5798 is below the seed SD. cd1 0.5103 (vs m9985 cd1 0.5217,
  b192lr32 cd1 0.5427: the early cost of horizon x batch adds up, as expected at C/36). Uncooled ladder 24k..1.25M:
  .227/.295/.382/.441/.495/.502/.546/.550/.571 (1.25M 0.5706 vs m9985 0.5743). Held-out cd3 loss 3.424 / effP 3134 / I 0.086 /
  H(q) 5.894 (cd1 3.967 / 2803 / 0.134 / 6.788) -- the slow-teacher pattern again (higher loss, more prototypes, more class MI).
  DECIDER BUG: 7344061 read the probe and wrote PASS at 16:55 but its two sbatch calls failed ("Invalid --mem specification":
  RESUME=0 was appended to --mem=400G by my option string) and the branch loop then died on `${#DONE[@]}` under set -u, so NOTHING
  was launched until the session restart. Fixed in dosw_b192_decider.sbatch (RESUME in --export; scalar counter; branches-only
  mode via --export=ALL,L1=,L2=). C RUN launched by hand 18:28 under the PI's conditional: `P5E.Sc1.b192lr16m994dosw` link 1
  7356235 (RUNNING, 4 B200 pax184), link 2 7356236 (afternotok); branch watcher 7356245 (branches-only mode) submits
  cd9 / cd18 / cd36 as epoch_9/18/36.pth appear. Expected end ~2026-11-20 03:00 at ~1.5 s/step (77,940 steps).

- 2026-11-19 13:25 — Status (PI asked for the C run's probe evolution). C run P5E.Sc1.b192lr16m994dosw (7356235, 4 B200): epoch 21/36, 1.48 s/step mean, ends ~2026-11-20 02:45 in one link. Phase 4(a) continuations 7343607/8 COMPLETED 05:27/06:12, their cd9 branches 7343622/9 COMPLETED 10:59/11:45; cooled C/4 probes running (x4 0.5855 at 31/64, x2 0.5760 at 59/64); held-out array 7371493 (cmds_dosw_cd9_2026-11-19.txt) queued for both cd9 snapshots. **Uncooled C-run ladder peaks and then falls**: 0.5991 at 4.16M images, 0.5906 at 6.65M (complete probes; partial 7.07M/7.48M read 0.595/0.597 at eval 62/61, inside the ±0.005 eval-to-eval scatter). Same shape in the batch-48 x4 continuation: peak 0.5870 at 2.49M, 0.5792 at 3.74M. Per class the fall is gamma (0.515 -> 0.486) and pion (0.289 -> 0.273); proton/muon/delta/led flat, michel still rising. The uniform cosine C cell passes the DOS run at ~7M images and ends at 0.606. Figures exp/probes/analysis/dosw_c_probe_ladders{,_zoom}_2026-11-19.png (plot_probe_ladders.py). PACER: the 4-GPU cd9 branch 7363932 (submitted 02:47) and cd18 7368800 (10:44) sat PENDING QOSMaxGRESPerUser for 10 h because probe_target only subtracts RUNNING non-probe GPUs (C 4 + probes 8 = 12) -> pacer.conf MAX_PROBE=4 (C 4 + branch 4 + probes 4) until cd36 has run, then back to 8.
- 2026-11-19 14:20 — PI: "representation quality peaks and then crashes; can we see muon/ghost taking over the prototypes? capacity or objective?" and (later) "all three loss terms have been going up; could be a temporary local minimum the model gets out of". Facts from the logs: (1) the C run's TRAINING loss (last-ninth mean per epoch) falls to 3.168 at epoch 13 (5.4M images) and then rises monotonically to 3.270 at epoch 21, all three terms together (mask 2.965 -> 3.084, roll 3.013 -> 3.119, unmask 3.348 -> 3.438); the probe peaked 3 epochs earlier (epoch 10, 4.16M). (2) Same pattern in the batch-48 x2-horizon continuation (lr16m997dosw): loss minimum at epoch 6 (3.188, 2.5M images), 3.241 by epoch 9, probe peak at 1.66-2.08M (0.580) then 0.5667 at 3.74M; the x4-horizon continuation (lr16m9985dosw) had NOT turned by epoch 9 (3.163, still falling) although its probe fell from 0.5870 (2.49M) to 0.5792 (3.74M). Onset scales with the EMA horizon (x2 at ~2.5M, x4-equivalent at ~5.5M), so it is teacher-student dynamics, not a capacity floor (a capacity-limited model plateaus at constant LR, it does not climb). (3) Uniform cosine C cell prototype ladder (existing jsons, raw_hard plurality): muon 402 -> 1306 and ghost 421 -> 819 prototypes by 384k images while michel 734 -> 175, delta 682 -> 293, led 350 -> 109; from 7.7M on flat (muon 1331-1363, ghost 577-612, rare group ~870), i.e. the muon/ghost takeover in uniform is an EARLY redistribution that then stops, and its probe never fell. Figure exp/probes/analysis/prototype_ladder_uniform_c_2026-11-19.png (prototype_ladder.py). QUEUED (analysis only): C-run ladder array 7371879 (cmds_dosw_c_ladder_2026-11-19.txt: held-out loss + per-class/prototype tables at 9 snapshots 0.83M..8.31M, feature rank/LDA on 7 probe dirs), uniform C gap snapshots 7371898 and x2-continuation snapshots 7371909 (afterany the ladder), held-out for the batch-48 cd9 branches 7371493 (held until the cd9 branch runs). BRANCH SCHEDULING: after the QOS fix the cd9/cd18 branches were still pending for B200 nodes (pax184: C run 4 + another user 3, pax185 full) -> updated the pending jobs to Partition=gpu,blackwell Features=h200|b200 (first node with 4 free GPUs of either type; B200 = H200 within noise, PI 2026-11-12); pacer MAX_PROBE=3 until a branch runs.
- 2026-11-19 16:05 — PI asked for the prototype ladder of DOS vs its Sonata twin (the C/12 pair P5E.Sc12.lr32dos / P5E.Sc12.lr32; the DOS cell at C/12 = uniform S at C/4 on the probe). DOS snapshots analysed (array 7372043), figure exp/probes/analysis/prototype_ladder_dos_vs_uniform_c12_2026-11-19.png. raw_hard plurality at 1.25M: DOS muon 782 / ghost 257 / rare group 1,610 vs uniform 1,544 / 672 / 930; effective prototypes per rare class roughly doubled under DOS (michel 1,030 vs 490, delta 1,440 vs 730, led 330 vs 180, proton 1,760 vs 1,120). TRAJECTORY: in uniform the muon takeover is early (24k-192k) and the rare group then sits flat; in DOS the rare group grows to 384k and holds, while from 192k on muon GAINS prototypes (519 -> 789) at the expense of GHOST (506 -> 257), and I(class;prototype)/H(class) FALLS monotonically after 96k (0.200 -> 0.138) while uniform's rises (0.177 -> 0.253): the DOS head keeps reorganising along a non-class axis after 100k images even though its loss and H(q) fall smoothly. That is the prototype-level statistic to read along the C-run ladder (array 7371879, task 18/25). cd9 branch 7363932 of the C run ran on 4 H200 (pax011) 14:08-15:48 (1 h 40), snapshot_iter0023382_img4489344.pth written; its held-out analysis 7378279 chained after the ladder, then uniform-gap 7371898, then x2 7371909 (one GPU at a time); pacer MAX_PROBE=3 until cd18 runs (watcher), cd36 will be opened to h200|b200 when the decider submits it. NOTE pretext_val_loss.py writes an untagged pretext_loss_asis_seed0.json -> the C run's copy is overwritten by each ladder task (the by_class jsons carry the same held-out loss per snapshot); rename after the array.
- 2026-11-19 17:00 — C-run prototype ladder (array 7371879 DONE; figure exp/probes/analysis/prototype_ladder_dosw_c_2026-11-19.png, 9 snapshots 0.83M-8.31M, fill array 7378485 for the other 20 queued): effective prototypes (raw_hard, all classes) 1,782 -> 2,804 at 2.08M (peak) -> 2,262 at 4.16M (probe peak) -> 1,435 at 8.31M, every class falling after 2.08M incl. muon/ghost; plurality shows NO muon/ghost takeover (muon 627-790 flat, ghost 513 -> 156 at 4.16M then back to 286, rare group 1,640 -> 1,480); I/H(class) 0.196 -> 0.081 monotone; held-out loss min 3.179 at 4.99M (3.264 at 8.31M); H(q) min 5.43 at 5.8M then rising (not teacher over-sharpening). Feature effective rank RISES throughout (59.8 / 80.8 / 89.9 / 94.7 / 98.6 / 102.6 / 106.2 at 0.83M..6.65M) while LDA peaks at 3.3M (0.5351) and falls to 0.5250 at 6.65M, tracking the probe: rank up + separability down = the representation is spreading along non-class directions while the head concentrates -> head-driven collapse, not representation collapse, not capacity. PI reads it as collapse; remedies listed (reply 16:40): cooldown triggered on the prototype count (cd9 cooled probe 7378756 + held-out 7378279 running = test), lower/stepped stable LR, batch-level usage term (me-max / global uniform Sinkhorn fraction), alpha anneal to 1.0, longer horizon (delays only), dead-prototype re-seeding, KoLeo (not indicated: rank rises). Proposed decisive test = three 2-epoch branches from epoch_5 (2.08M): LR x0.5, alpha 1.0, momentum 0.997, read effP / I/H / probe vs the main run at 2.9M -> PI call. PI: does the collapse coincide with the mask ramps? NO: schedule_warmup_iters=390 -> mask size/ratio/teacher temp at base from 75k images (snapshot logs confirm), collapse onset ~2M. C run's untagged pretext_loss_asis_seed0.json renamed _img8313600 (last ladder task).
- 2026-11-19 19:35 — C-run ladder COMPLETE (29 snapshots, 24k..9.56M; fill array 7378485 done) and the cd9 cooled branch result. (1) Full prototype ladder (figure exp/probes/analysis/prototype_ladder_dosw_c_2026-11-19.png, C run solid vs uniform cosine C dashed): effective prototypes 86 (24k) -> 39 (96k, the warm-up floor) -> 528 (384k) -> 1,782 (0.83M) -> peak 2,804 at 2.08M -> 2,262 (4.16M) -> 1,937 (5.82M) -> 1,435 (8.31M) -> 1,229 (9.56M), every class falling together after 2.08M; I(class;prototype)/H(class) peaks EARLIER, 0.213 at 416k, then falls monotonically (0.134 at 2.08M, 0.110 at 4.16M, 0.073 at 9.56M) while uniform rises to 0.308 — so class information per prototype is lost from 0.4M on, well before the probe peak at 4.16M; H(q) minimum 5.429 at 5.82M then rising (5.519 at 9.56M); held-out loss minimum 3.179 at 4.57-5.40M then rising (3.303 at 9.56M). Ghost plurality dips from 525 (0.83M) to ~130 (4-6M) and recovers to ~300 by 9.5M; muon holds ~650-780; the rare group (proton+michel+delta+led) 1,690 at 2.9M -> 1,430 at 9.56M. Training loss keeps rising: epoch 24-26 last-ninth 3.300/3.310/3.320. (2) Probe ladder (figure dosw_c_probe_ladders_2026-11-19.png + zoom): complete points now 7.48M .5917, 7.90M .5917, 8.31M .5901, 8.73M .5899, 9.14M .5885, 9.98M .5862 (peak .5991 at 4.16M); 10.8M probe running (0.5666 at 10/64, early evals read low). (3) cd9 COOLED branch (7363932, 20% cooldown from epoch 9 = 4.16M to 4.49M, 4 H200): probe 0.6089 at 59/64 vs uncooled 0.5987 at 4.57M (+0.010) and vs uniform cosine C final 0.6061 at 15M -> the cooled DOS run at 4.5M images is ABOVE the uniform C cell at 15M. Per class (cooled vs uncooled 4.57M): led 0.564 vs 0.543, michel 0.463 vs 0.451, delta 0.618 vs 0.610, pion 0.295 vs 0.288, proton 0.783 vs 0.777, muon 0.916 vs 0.914, gamma 0.502 vs 0.505. Held-out (7378279): loss 3.156 vs 3.179, H(q) 5.450 vs 5.451, I/H 0.106 vs 0.105, effective prototypes 2,313 vs 2,187 (4.57M) / 2,262 (4.16M) — the cooldown stops the prototype loss and recovers ~130 of it, as expected (halts, does not undo); the probe gain is the usual cooldown gain plus the halt. Expectation stated earlier (cooling halts but does not re-spread) holds for I/H and H(q); effP recovered slightly. cd18 (7368800) still pending (Priority) on gpu,blackwell h200|b200; cd36 after the C run ends (~02:45 Nov 20). plot_probe_ladders.py now carries the C-run cooled branches (cd9/cd18/cd36) as a diamond series.
- 2026-11-19 20:30 — cd9 cooled probe COMPLETE (7378756): final 0.6042 (64/64; last six evals 0.6089/0.6048/0.6106/0.6071/0.6095/0.6042, the usual low last eval) vs uncooled 0.5987 at 4.57M (+0.0055 on finals) and uniform cosine C 0.6061 at 15M -> the cooled DOS run at 4.5M images matches the uniform C cell at 15M within the eval scatter (the 19:35 entry quoted the 59/64 value 0.6089; finals are the quoted numbers). Uniform-gap (7371898) and x2-continuation (7371909) protomap arrays DONE; prototype_ladder_uniform_c_2026-11-19.png regenerated with 16 snapshots (unchanged reading: muon/ghost take prototypes before 384k, then flat). x2-horizon continuation ladder (new figure prototype_ladder_x2_continuation_2026-11-19.png; P5E.Sc12.lr16m997dosw, batch 48, m0.997, 1.25M..3.74M): effP 2,566 (1.25M) -> 2,224 (2.08M) -> 1,867 (2.91M) -> 1,508 (3.74M), I/H 0.144 -> 0.098, held-out loss min 3.206 at 2.08M then 3.264 at 3.74M, H(q) min 5.452 at 2.91M. The C run (batch 192, m0.994 = the same per-image horizon as batch-48 m0.9985, i.e. x4) reaches effP 1,613 only at 7.48M and its loss minimum at 4.6-5.4M: the x2 run collapses at HALF the images of the C run on every indicator -> onset scales with the EMA horizon in images, confirmed on the prototype axis (not just on the probe). x4 continuation (lr16m9985dosw) has no prototype jsons yet (its loss had not turned by epoch 9). C run at epoch 28/36; probes 10.4M (18/64 0.5758), 10.8M (42/64 0.5851), 11.2M (31/64 0.5862) running.
- 2026-11-20 01:20 — GRAM ANCHORING IMPLEMENTED (PI: "please proceed with the implementation"; DINOv3 arXiv 2508.10104 Sec. 4, Eq. 2). Model (pointcept/models/sonata/sonata_v1m1_base.py, default path byte-identical, no new checkpoint keys): kwargs gram_loss_weight (0 = off), gram_teacher_refresh_iters (None = frozen anchor), gram_start_iter. When on, the mask branch runs a Gram teacher = a copy of the EMA teacher backbone taken at the first anchored step (after CheckpointLoader, so a branch anchors to the loaded teacher; held in a list, not a registered submodule; optionally replaced by the current EMA teacher every N optimizer steps in after_step) on a fresh Point of the global views, matches the student's up-cast points to it 1:1 by coordinate (match_neighbour), and adds w x mean over clouds of ||X_S X_Sᵀ - X_G X_Gᵀ||²_F / n² on L2-normalised PRE-HEAD point features (the features the heads and the probe read) = the mean squared difference of within-cloud pairwise cosine similarities; computed through ||XᵀX||² + ||YᵀY||² - 2||XᵀY||² (d x d, d = 352; no n x n matrix), fp32 matmuls / fp64 norms, outside autocast; training mode only (held-out scripts unchanged). Unit test (CPU): identity = explicit n x n form to 1.3e-6 in value and 1.5e-6 in gradient, empty and single-point clouds handled. SMOKE TEST (7393249, one H200, batch 48, 40 steps from epoch_5 of the C run, refresh every 10 steps): runs, logs gram_loss 0.004-0.009 (train mode: masked student vs full-cloud teacher + drop path set this floor), 1.54 s/it (the x4 continuation at batch 48 ran 1.32 s/it on one B200 -> roughly +17 %). SIZING (gram_drift.py 7393248, gram_grad_ratio.py 7393314; jsons in the C run dir): Gram drift between the epoch-5 and epoch-10 TEACHERS 7.1e-3 +- 1.9e-3 (student-vs-teacher 2.4e-4 at either checkpoint; 20 val batches, match fraction 1.000); at the branch start the term's gradient on the student backbone per unit weight = 3.2 % +- 1.0 % of the weighted distillation gradient (6 train-mode batches). Both criteria give w ~ 10-30: w 10 = 0.07 penalty for the full epoch-5->10 drift (vs the 0.15-nat training-loss gain of that drift) and a 0.3 gradient share at zero drift; w 30 = 0.21 and 1.0. CONFIGS (gen_p05_configs.py _gram_branch, five files pretrain-sonata-p5e-sc1-b192lr16m994dosw-{g5f,g5r,g10f,g10r,g5f30}-mc-lm-416k.py): resume from epoch_5 (2.08M, effP peak) or epoch_10 (4.16M, probe peak) at the parent's constant LR / momentum / WD, w 10 (g5f30: w 30), Gram teacher frozen (f) or refreshed every 500 steps (r; DINOv3 refreshes every 1 % of the run), 2 more epochs (StopAtIter), snapshots at both epoch boundaries -> read effP / I/H / probe at matched images against the parent ladder (2.9M: 2,629 / 0.117 / 0.5947; 4.16M: 2,262 / 0.110 / 0.5991; 4.57M: 2,187 / 0.105 / 0.5987; 4.99M: 2,108 / 0.102 / 0.5981) and against cd9 cooled (0.6042). LAUNCHER drafted, NOT run: probe_orchestration/launch_gram_branches.sh (dry run by default; GO=1 submits; 4 GPUs h200|b200 per branch, ~2.2 h each, 5 branches = 20 GPU-slots queued under the 12 cap next to cd18 / cd36). Launch = PI call. Smoke-test dir exp/smoke removed. Committed 9a654ff + this entry.
- 2026-11-20 01:11 — PI: "go ahead and launch the gram runs" -> LAUNCHED all five Gram-anchoring branches (launch_gram_branches.sh GO=1; 4 GPUs h200|b200 each, 3.5 h limit, resume=True weight=<C run>/model/epoch_{5,10}.pth, config.py dumped): g5f 7393452, g5r 7393453, g10f 7393454, g10r 7393455, g5f30 7393456 (probe_orchestration/gram_branches_launched.txt). All pending on Priority behind cd18 (7368800); the C run (4 GPUs, epoch 35/36) ends ~02:45 and its cd36 branch is then submitted by the decider -> the branches run in sequence under the 12-GPU cap (probes limited by MAX_PROBE=3). Read-outs per branch: uncooled snapshots at the two epoch boundaries (probe ladder via the pacer, pretext_loss_by_class.py for effP / I/H / H(q), feature_stats.py for rank / LDA) vs the parent at matched images; gram_loss in the train log (expected ~0.006 at the start; frozen-anchor branches should show it rise if the head keeps pulling the features, refreshed-anchor branches should stay near the floor).
- 2026-11-20 02:45 — C run P5E.Sc1.b192lr16m994dosw (7356235) COMPLETED 02:31 (1d 8h, 36 epochs = 77,940 steps = 14.96M images, model/epoch_36.pth written; spare link 7356236 left PD DependencyNeverSatisfied -> cancelled 02:55 on the PI's word). Train-log epoch means kept rising to the end: ep 25 3.300, 28 3.323, 31 3.339, 34 3.345, 36 3.351 (min 3.168 at ep 13). Probe ladder finals (64/64) past the 9.98M point: 10.4M .5851, 10.8M .5847, 11.2M .5851, 11.6M .5843, 12.1M .5841, 12.5M .5849, 13.3M .5856 -> the fall FLATTENS at ~0.585 from 10M on (peak 0.5991 at 4.16M, -0.014), while the loss keeps rising; 12.9M / 13.7M / 14.5M / 15.0M probes running. cd18 (7368800) started 02:33 on pax184 (watcher set MAX_PROBE=4); the decider submits cd36 next. The five Gram branches are PD (Priority) and need 4-GPU slots: set pacer MAX_PROBE=0 (02:40; the 4 running probes finish, no new ones) so two branches run beside cd18 (4+4+4), three once cd18 ends ~07:30; scratchpad watcher gram_probe_restore.sh raises MAX_PROBE to 4 when all Gram branches have started and to 8 once cd36 has started.
- 2026-11-20 08:30 — Gram branch g5f (7393452; frozen epoch-5 anchor, w 10) COMPLETED 08:03 (2h10m on 4 B200, 1.75 s/step = +19% over the parent's 1.46; no errors). gram_loss FLAT over both epochs: 0.0056 at step 1, 0.0043-0.0049 at every 500-step sample, epoch-7 mean 0.0048 (the train-mode masked-student floor seen in the smoke test) -> at w 10 the anchor holds the student's within-cloud Gram structure at the epoch-5 teacher's for 4,330 steps (the unanchored parent's teacher drifted 7.1e-3 over epochs 5->10). Snapshots 2.49M / 2.91M; probe 2.49M running (pacer auto-submitted), held-out + by-class readouts queued (7400800, cmds_dosw_c_g5f_2026-11-20.txt). Parent at the matched images: 2.49M loss 3.270 / H(q) 5.594 / I/H 0.124 / effP 2,746 / probe (ladder); 2.91M 3.228 / 5.537 / 0.117 / 2,629 / 0.5947. g5r (7393453) started 07:55 on pax184; g10f/g10r/g5f30/cd36 PD on cluster contention (Priority/Resources), not the QOS.
- 2026-11-20 08:30 — cd18 cooled branch (7368800) COMPLETED 05:45 (3h13m), snapshot 8.98M: held-out loss 3.216 (parent uncooled 3.287 at 8.73M / 3.290 at 9.14M -> -0.07, same as cd9's -0.023..-0.05 at 4.5M), H(q) 5.445 (parent 5.49), I/H 0.076 (parent 0.078/0.077, UNCHANGED), effP 1,506 (parent 1,388/1,330: +~150, far below cd9's 2,313) -> as at cd9 the cooldown lowers the loss and sharpens the teacher but does not recover the lost prototype structure; the I/H loss is baked in. Probe running (final = the cooled-ladder point at 8.98M vs cd9 0.6042 and uniform C 0.6061).
- 2026-11-20 08:45 — cd18 cooled PROBE FINAL 0.5975 (64/64) at 8.98M vs uncooled parent 0.5899 (8.73M) / 0.5885 (9.14M): +0.008 from the cooldown, but -0.007 below cd9 cooled (0.6042 at 4.49M) and -0.009 below uniform C (0.6061) -> the cooled ladder ALSO falls past the ~4-5M peak (cd9 .6042 -> cd18 .5975; cd36 at 15M pending). g5f by-class readouts at matched images = PARENT within noise: 2.49M effP 2,738 vs 2,746, I/H 0.127 vs 0.124, H(q) 5.606 vs 5.594, loss 3.279 vs 3.270; 2.91M effP 2,622 vs 2,629, I/H 0.120 vs 0.117, H(q) 5.554 vs 5.537, loss 3.236 vs 3.228 (held-out 3.236 vs the parent's by-class val loss 3.228). The prototype decline over epochs 5->7 (2,804 -> 2,629) proceeds unchanged under the frozen anchor at w 10. Reading: the gram_loss sat at its masking floor the whole time, i.e. the student's within-cloud pairwise-cosine structure did NOT drift measurably over the two epochs (the parent's own 5-epoch teacher drift, 7.1e-3, is at the floor too), while effP fell 6%: the lock-in is NOT a within-cloud feature-geometry change of the kind the Gram anchor constrains. A Gram matrix of L2-normalised features is invariant to any orthogonal rotation of feature space, so a rotation of the features relative to the prototype head (or motion of the prototype vectors themselves) is invisible to it -- consistent with rank rising while effP falls (head-side lock-in). g5f30 (w 30, share 1.0) is the remaining sensitivity point; g5r/g10f/g10r are expected null as well. Probe 2.49M at 46/64 0.586 (parent final 0.5901), 2.91M probe started. NOTE pretext_val_loss.py writes the UNTAGGED json by default -> two snapshots in one array overwrote each other (2.49M lost, rerun 7401261); future cmdfiles pass --out <run>/pretext_loss_asis_seed0_img<N>.json.
- 2026-11-20 09:40 — PI (09:00): the g5*/g10* branches test the wrong thing. In DINOv3 the Gram anchor is a REFINEMENT applied to the late, degraded model with an EARLY checkpoint as the Gram teacher, restoring the dense-prediction-friendly features; at epoch 5 the degradation had not started in the losses, so g5f = parent is expected. g5f probe FINAL 2.49M 0.5894 vs parent 0.5901 (null, as the prototype readouts). Late Gram DRIFT measured (gram_drift.py, eval mode, 20 x 48 events, teacher-vs-teacher squared Gram distance per point pair; jsons gram_drift_ep*_ep*.json in the C run dir): 5->10 0.0071, 5->18 0.0137, 5->36 0.0177, 10->36 0.0095, 18->36 0.0053, 30->36 0.0010 (SD 0.001-0.003) -> the within-cloud structure DOES drift over the run, monotonically and with diminishing increments (RMS pairwise-cosine change ~0.13 over 5->36 vs ~0.07 for the train-mode masking floor of 0.005); over g5f's 2-epoch horizon the expected drift (~0.003) was below the floor, which is why the anchor had nothing to pull on. Yesterday's rotation-invariance remark is therefore premature: the Gram structure of the late model differs from the early one by 3.5x the floor. IMPLEMENTED (atomic replace, default path unchanged, g5r running unaffected): Sonata kwarg gram_teacher_weight=None -> path of a checkpoint whose 'teacher.backbone.*' state becomes the Gram teacher (Sonata.gram_teacher_state_dict strips 'module.'; unit-tested on synthetic checkpoints); gen_p05_configs.py _gram_branch(..., gram_teacher_epoch=E) writes it; launch_gram_branches.sh knows the tags. RESTORATION configs (NOT launched, PI call): r36t5 (resume epoch_36 = 14.96M, probe 0.585; Gram teacher epoch_5 = effP peak), r36t10 (teacher epoch_10 = probe peak), r18t5 (mid-run model), r36t5w30 (w 30); 2 epochs each at the parent's constant schedules, snapshots at both epoch boundaries, 4 GPUs ~2.2 h. Initial gram_loss ~0.018+0.005 at w 10 = 0.23 nats of anchoring pressure (vs 0.05 at the floor). Read-outs: probe / effP / I/H at 15.4M and 15.8M vs the parent's end (0.585 / ~1,100) and vs the early teacher's own ladder point (2.08M: 0.5865 / 2,804; 4.16M: 0.5991 / 2,262); cooled branches can follow. Pending g10f / g10r / g5f30 (prevention at the branch point; 2 h of 4 GPUs each) = PI's call to keep or cancel.
- 2026-11-20 09:41 — PI: "hold the prevent cells for now and run the restoration cells" -> g10f 7393454 / g10r 7393455 / g5f30 7393456 put on user hold (scontrol hold; the pacer releases only p05_ chain heads and probe_ jobs, so they stay held); LAUNCHED r36t5 7404110, r36t10 7404113, r18t5 7404114, r36t5w30 7404115 (launch_gram_branches.sh GO=1; 4 GPUs h200|b200, 3.5 h, resume=True weight=<C run>/model/epoch_{36,18}.pth, Gram teacher = epoch_{5,10} teacher backbone via gram_teacher_weight; config.py dumped). g5r (7393453, refreshed-anchor prevention control) keeps running to its end ~10:05.
