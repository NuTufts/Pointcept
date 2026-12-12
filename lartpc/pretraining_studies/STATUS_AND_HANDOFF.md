# Program status & Tufts hand-off (2026-07-23, post-Isambard)

**Read this first.** The Isambard allocation ended 2026-07-22 (~98% of 2,400
node-hours used; queue drained). All orchestration moves to Tufts. The
preservation archive (575 files / 273 GB: every snapshot, every run's
`model_last.pth` resume state, train logs, tfevents, configs, registry) is
at Tufts — verify with
`probe_orchestration/check_transfer.py` → must print `TRANSFER COMPLETE`.

Document map (all under `lartpc/pretraining_studies/`):

| doc | what it holds |
|---|---|
| `microboone_sonata_experiment_plan.md` | master study list + dated STATUS log + P5E grid + P6 future work |
| `phase0_phase05_implementation_plan.md` | Phase 0/0.5 infrastructure + decisions + results log |
| `probe_orchestration/ORCHESTRATION.md` | probe sweep protocol (frozen budget, mappings, gotchas) |
| `probe_orchestration/RESULTS_WAVE_A_DECISION.md` | Wave A probe verdict + frozen probe budget tokens |
| `p5a_scaling_study_plan.md` | data-scaling design (dual-row) |
| `input_dist_study/README.md` + `P05B5_IMPLEMENTATION_HANDOFF.md` | P05F verdict + asinh implementation record |
| this file | run-by-run state + take-over sequence |

## 1. Headline results already in hand

- Supervised ceilings (val, matched split): **A.1 log 0.8576** (pion 0.773,
  proton 0.933); A.2 charge-zeroed 0.8152 → charge = **+0.114 pion / +0.087
  proton IoU**; A.3 free-rotations 0.8596 (null); **A.5 asinh 0.8549 (null —
  as predicted; makes B.5/B.6 probes the decisive asinh test).**
- Wave A probe verdict (mid-training): composition dominates (C.5 +7.7 mIoU,
  +10 pion, +20 proton over B.1); detsym +2.4; prototype count dead; 2×crops
  hurts; sum-charge a wash.
- P05F: log input scaling ranks last on every μ/π/p pair; 1000 ADC clip is a
  non-issue; asinh(50,1000) adopted for B.5/B.6/P5E.
- lm_score naming bug found+fixed (opt-in `larmatch_score_keys`); v8 is
  retroactively an asymmetric mixture.

## 2. Run-by-run state (extracted from train logs 2026-07-23)

**COMPLETE (full budget; ready for full probe curves + analysis):**

| run | note |
|---|---|
| P05A.1/.2/.3/.5 | supervised ceilings (results above) |
| P05B.1/.2/.4, P05C.1/.3/.4/.5/.6 | Wave A SSL, 11 snapshots each |
| P05B.5/.6 | **asinh SSL pair — probe these first** (vs B.1: the asinh verdict; B.6 vs B.5: jitter strength) |
| P5E.S5/.S6/.S7, M3, L1 | complete C/4 compute tier incl. S-width LR sweep → first width-scaling fit is possible NOW |

**PAUSED at allocation end (resume state verified; % of budget):**

| run | progress | snaps |
|---|---|---|
| P1A.1-mc_clean | 40% (ep 15/36) | 9 |
| P1A.2-mc_ghosts | 52% (ep 19/36) | 11 |
| P1A.3-extbnb_full | 45% (ep 17/36) | 10 |
| P1A.4-extbnb_larmatch | 43% (ep 16/36) | 10 |
| P1A.4b-mc_larmatch | 47% (ep 18/36) | 10 |
| P5B.1/.2/.3 mixtures | 43–47% (ep 8–9/18) | 10 each |
| P5E.S1/S2/S3/S4 (S width, C) | 66–69% | 12 each |
| P5E.M1/M2 (M width, C) | 60–61% | 11 each |
| P5E.L0 (grid anchor, C) | 46% (ep 17/36) | 10 |
| P5A row-M ×3 + row-E ×3 | 28–29% | 8 each |
| (v8 legacy combined) | 73% (ep 37/50) | — |

## 3. Take-over sequence (priority order)

**P0 — verify the archive** (once): `python3 check_transfer.py` → TRANSFER
COMPLETE. The per-epoch `epoch_*.pth` piles were deliberately NOT archived
(redundant; 2.6 TB); everything needed to resume/probe/analyze is present.

**P1 — probe backlog (GPU, biggest science per hour).** Frozen budget
(WP3.5-calibrated, do not change):
`epoch=1 eval_epoch=1 optimizer.lr=0.001 "scheduler.max_lr=[0.001]"`,
batch 64 on `--constraint=a100`. Run
`launch_probe_sweep.py --budget-opts "<tokens above>"` — the PROBE_MAP
handles all families automatically (width-matched configs for P5E.S/M,
asinh config for B.5/B.6, sum-charge for B.4, prototype overrides for
C.1/C.3, standard for the rest). Probe-first order:
1. **P05B.5/B.6 full curves** → the asinh SSL verdict (compare to B.1;
   supervised was null, so any probe gain is SSL-specific).
2. Wave A curve completion (the ~46 cancelled curve-filling probes; the
   `.submitted` markers were already cleared).
3. Complete C/4 P5E tier (5 runs × 9 snapshots) → fit loss & probe vs
   width at fixed C/4 (first scaling-law readout).
4. Partial curves for the paused families (their snapshots are valid
   curve points regardless of resumption).

**P2 — analyses needing no training:** the P5B embedding/domain study
(diag1k sets are frozen and archived; mixtures have matched ~45% snapshots
vs P1A.2/P1A.3 at the same images-seen anchors); the P0.2 bootstrap-CI
utility (still pending — required before any result enters the paper);
M1/M2 prototype tooling adaptation; write-ups mirroring
`RESULTS_WAVE_A_DECISION.md` for each finished comparison.

**P3 — resume paused pretraining on Tufts A100s** (as GPU time allows).
No pretraining sbatch exists for Tufts yet — build one from
`submit_probe_tufts.sbatch` (same container `pointcept_cuml.sif`,
`--bind /cluster:/cluster`) with N-GPU srun and
`tools/train.py --num-gpus N --options resume=True weight=<run>/model/model_last.pth`.
Notes: batch 48 total = 12/GPU fit in 96 GB on GH200; A100-80 should hold
it (calibrate before committing; A100-40 likely needs num-gpus 8 or grad
accumulation). Mid-epoch resume + snapshot machinery is config-driven and
works unchanged. Resume priority: **P1A five cells** (the paper's core
table) → P5B mixtures → P5E.L0 + M1/M2 + S1–S4 (S cells are ~2/3 done and
cheap to finish) → P5A rows. Expect the ~50-iteration replay seam in wandb
at each resume (known artifact, documented 2026-07-19).

**P4 — deferred backlog:** E.1 (config exists, on hold by PI); P05B.3
wire-projections (needs WP7); P05A.4 class-balanced ceiling; P5E XL column
(next allocation); P6 emergence suite (§6.5 of the experiment plan — pure
analysis over the growing checkpoint array).

## 3b. Tufts completion tracking (post-handoff; §2 above is preserved as
## the allocation-end snapshot — update THIS section as runs finish)

Pretraining resumed on Tufts H200 nodes (4 GPUs/node, batch 48 = 12/GPU,
`probe_orchestration/submit_pretrain_tufts.sbatch`, chained 48 h jobs).

**COMPLETED at Tufts (full configured budget, full snapshot ladder):**

| run | finished | note |
|---|---|---|
| P5B.3-mix_larmatch-s0 | 2026-08-05 | resumed first (PI decision: lm-filtered mixture is the flagship space for physics-facing domain studies) |
| P5B.1-mix_raw-s0 | 2026-08-06 | ghost-mismodeling instrument for the domain studies |
| P1A.2-mc_ghosts-s0 | 2026-08-10 | 36/36 epochs |
| P1A.1-mc_clean-s0 | 2026-08-11 | 36/36; two pax009 GPU-fault crashes en route (see node note), finished on the excluded relaunch |
| P5E.L0-mc_lm_416k-s0 | 2026-08-14 | 36/36; full-C grid anchor |
| P5E.M1-mc_lm_416k-s0 | 2026-08-15 | 36/36 |
| P5E.M2-mc_lm_104k-s0 | 2026-08-17 | 144/144 |
| P5E.S1-mc_lm_416k-s0 | 2026-08-21 | 36/36; first attempt died on the corrupted h5 files (§3c), clean after repair |
| P5E.S2-mc_lm_104k-s0 | 2026-08-22 | 144/144 |
| P5E.S3-mc_lm_26k-s0 | 2026-08-24 | 576/576 |
| P5E.S4-mc_lm_6k5-s0 | 2026-08-26 | 2304/2304 |
| P1A.4b-mc_larmatch-s0 | 2026-10-08 | 36/36; resumed 2026-10-03 from ep18 (5 chained 24 h H200 links, link 1 lost to the loader-edit race, link 4 waited ~21 h for H200 nodes); probe curve complete, plateau 0.575-0.579 from 6.1M images |

**P5E SCALING GRID COMPLETE (2026-08-26)** — all 12 cells verified
(final epoch reached to the last iteration, `model_last.pth` epoch field
matches the configured budget, snapshot ladders full): the seven full-C
cells above (15 snapshots each, last anchor img13824000 = MATCHED_BUDGET)
plus the C/4 tier finished on Isambard (L1, M3, S5, S6, S7 — 9/9 epochs,
9 snapshots each, last anchor img3072000). Width × unique-data × compute
fits (loss and probe vs width/data/compute) are now unblocked; per §4
gotcha 7 use within-grid comparisons only.

Node note (2026-10-04): pax007 (A100-80G) killed 5 probes in <25 s with
"CUDA-capable device(s) is/are busy or unavailable" (one bad GPU; other
probes on the node ran fine) — `submit_probe_tufts.sbatch` now excludes it;
the pacer requeues probes whose job died.

Node note (2026-08-09): pax009 (H200) produced repeated `CUDA illegal
instruction` faults at random iterations (two P1A.1 crashes; identical
code clean on pax011) — likely a flaky GPU. Consider `--exclude=pax009`
until the node is fixed.

**Queued ahead of the resumes (PI priority 2026-10-09):** P5E.S8 (lr 8e-4)
and P5E.S9 (lr 1.6e-3), S-width C/4 LR-sweep extension cells
(`probe_orchestration/launch_s_lr_extension.sh`, ~19 h each on 4xH200),
because the S6/S5/S7 probes (0.445/0.481/0.529 at 1e-4/2e-4/4e-4) show the
frozen 2e-4 is far from the S optimum; the width trend cannot be fitted
until the LR confound is bounded. P1A.3 keeps running; its later links are
held until the S cells have started.
*2026-10-11 update:* S8 and S9 both completed cleanly (15.0 h / 15.6 h on
4xH200) and are fully probed: best mIoU at 3.07M images 0.546 / 0.562
(S6/S5/S7: 0.445/0.481/0.529) with epoch-9 train loss 4.25 / 4.18
(S7 4.24) -- still monotone in LR at 8x the L LR, so the S optimum is NOT
bracketed and the SP "4x" post-diction already under-predicts it. P5E.S10
(3.2e-3, jobs 5098622->5098623) and P5E.S11 (6.4e-3, 5098624->5098625)
queued held, first in pacer CHAINS; P1A.3 link 4 (4842820, ~10 h of work
left) put on hold so S10 takes its cell; P1A.4 link 1 is running.
*2026-10-12 update:* S10 (3.2e-3) completed cleanly (15.1 h) and is fully
probed: best mIoU 0.554 at 3.07M, epoch-9 loss 4.21 -- below S9 on both
metrics, so the S optimum at C/4 is bracketed at ~1.6e-3 (8e-4 0.546 <
1.6e-3 0.562 > 3.2e-3 0.554; loss 4.25 / 4.18 / 4.21), i.e. ~8x the L
LR. S11 (6.4e-3) left HELD and moved to the end of the pacer CHAINS (run
it only if the basin shape matters); P1A.3 link 4 is next. Note: a
finished cell's spare resume link sits PD(Resources) and counts as an
active cell until it runs its 1-minute no-op -- cancel it once link 1
has written epoch_9.pth (done for S10).
*2026-10-12 muP check queued (PI: "queue those up with priority"):*
relative muP implemented (`pointcept/utils/mup.py`, backbone
`mup_base_head_dim`, Sonata `mup_rel`, optimizer/scheduler group
splitting; commit ee72499) with the SP S width as the base, so the
S-tuned base_lr 1.6e-3 transfers by rule (hidden/output matrices lr/m_in,
init rescaled, attention d_base^-1/2*d_base/d_head). Verified: at S width
the model/optimizer are byte-identical to SP; GPU coord check
(`tools/mup_relative_check.py`, job 5121739) shows head-embedding RMS
after 7 steps at lr 1.6e-3 of 11 / 16 / 58 for S/M/L under SP vs
11 / 8.7 / 8.7 under muP. Cells: P5E.M4 (jobs 5121763-65, ~1.5 d) and
P5E.L2 (5121766-69, ~2.5 d), C/4, vs M3 / L1 at 2e-4. Pacer CHAINS now
M4 L2 P1A.3 P1A.4 P5B.2 P05A.1x S11; P1A.4 link 2 held so L2 takes the
slot when link 1 times out (P1A.3 link 4 was already running, ~10 h left).
Probes for M4/L2 pass `model.backbone.backbone.mup_base_head_dim=8`
(PROBE_MAP). Plan after these: tuned S/M/L full-C grid (~14 node-days),
second seeds (~3.5), XL at C/4 (~7) -- see session notes 2026-10-12.

*2026-10-13 update:* P5E.M4 (muP, M width, C/4, transferred S base rate
1.6e-3) completed cleanly (18.5 h, pax011) and is fully probed: best
0.578 @3.07M vs M3 0.543 and tuned S9 0.562; epoch-9 loss 4.11 vs M3
4.26. The muP gate at M is passed; see P5E_GRID_RESULTS.md. P5E.L2 link 1
is running on pax008 (epoch 4/9 at 09:00 h; link 2 will carry it over the
24 h limit), ahead of L1 at every probed snapshot (0.518 vs 0.504 @768k).
M4's spare links 2/3 started after epoch_9.pth existed and exited in ~90 s
without touching `model/` (the trainer sees start_epoch == max_epoch), so
a spare link is harmless to the run -- it only occupies a pacer cell slot
while pending. P1A.3 (EXTBNB full) finished 36/36 epochs on 2026-10-12
16:10; final probe 0.5845 @13.8M (P1A.4b MC-larmatch final 0.5751;
P1A.4 EXTBNB-larmatch at 21/36 epochs, 0.589 @7.68M, link 2 waiting for
an H200). Probe backlog empty (461 done). wongjiradlabnu 1.3 TB free.
Next after L2: cancel L2's spare links once epoch_9.pth exists, then the
tuned full-C grid at transferred rates (S/M/L) and the M/L brackets.

*2026-10-14 update:* P5E.L2 finished (link 1 timed out at 24 h in epoch
9, link 2 wrote epoch_9.pth in 46 min; links 3/4 no-op). Loss 4.04 (L1
4.14) but probe 0.598 vs L1 0.609 -- see P5E_GRID_RESULTS.md: led early,
lost after 1.5M images, like S10 vs S9. muP gate: passed at M, mixed at
L (loss yes, probe no). Do NOT start the tuned full-C grid at L on the
transferred rate; options are (a) paired bootstrap CI on L1/L2 heads
first (cheap), (b) L at half the base rate (0.8e-3 base), (c) L with
muP rates but SP attention scale 0.25 to isolate the attention rule.
P5B.2 resumed (link 1 on pax010, 7.68M probe 0.593); P1A.4 link 2 on
pax011 at epoch 25/36. Pacer self-resubmitted (5200660). 466 probes.
*2026-10-14 bootstrap (P0.2 done):* new tools
`probe_orchestration/probe_per_event_eval.py` (+ `per_event_eval.sbatch`,
1 A100, ~65 s per backbone: re-runs frozen backbone + saved head over
val with pointcept's worker seeding so all backbones see identical
crops, stores per-event intersection/union/target) and
`bootstrap_probe_ci.py` (event-level bootstrap, one multiplicity matrix
shared by all inputs => paired CIs). Result for the muP gate
(`exp/probes/analysis/bootstrap/c4_mup_gate_seed0.md`): L2-L1 = -0.011
[-0.014,-0.008], M4-M3 = +0.034 [+0.031,+0.036]; marginal SE 0.0045,
paired SE 0.0013. The L deficit is real w.r.t. val sampling. Also found:
head_best == head_last in every probe (best is tracked at epoch end
only), so quote `final_mIoU`, not `best_mIoU` (+0.007..0.010 selection
bias). Still unmeasured: probe-fit seed (refit heads with seeds 1,2;
~2.3 h A100 each) and pretraining seed.

*2026-10-15 muP brackets queued (PI: "schedule the M and L quarter-budget
brackets"):* P5E.M5 (base 0.8e-3, jobs 5256238-40), P5E.M6 (3.2e-3,
5256241-43), P5E.L3 (0.8e-3, 5256244-47), P5E.L4 (0.4e-3, 5256248-51),
all C/4, same muP recipe as M4/L2, submitted held; pacer CHAINS now
`P5E.M5 P5E.M6 P5E.L3 P5E.L4 P1A.4 P5B.2 P05A.1x P5E.S11`. P1A.4 link 4
(4842824) and P5B.2 link 3 (4842827) are HELD so the brackets take the
two cell slots when the running links (P1A.4_3 on pax011, P5B.2_2 on
pax008) end; the pacer releases them in CHAINS order afterwards. PROBE_MAP
has M5/M6/L3/L4 (mup_base_head_dim=8) and L2a (NO mup option; listed
before "P5E.L2"). P5E.L2a (muP rates, SP attention scale; isolates the
1/d attention rule at L) has a generated config and launcher entry but is
NOT queued; a seed replicate of S9 would need a @SEED@ placeholder in the
SSL template (seed is hard-coded 0). Decision rule for the brackets: an
interior optimum = middle point above both neighbours by > 2 paired SE
(~0.003, probe_per_event_eval + bootstrap_probe_ci), loss reported too;
an edge maximum => extend one more factor of 2. After the brackets: tuned
full-C S/M/L at their optima, loss fit (primary, standard practice) and
Zhai-style probe fit, L0 post-diction.

**Still paused** (remaining Sonata pretraining, ~41 node-days on 4xH200):

| run | progress | remaining | node-days |
|---|---|---|---|
| P1A.3-extbnb_full | 17/36 | 7.9M img | 3.4 |
| P1A.4-extbnb_larmatch | 16/36 | 8.3M | 3.6 |
| P5B.2-mix_clean | 9/18 | 7.5M | 3.3 |
| P5A rows x6 (1m/1e, 2m/2e, 3m/3e) | 28-29% | ~10.6M each | 4.6 each (27.7) |

Launchers: `probe_orchestration/launch_p1a_resumes.sh` (the four cells
above; per-cell filelists, subset args, `--avail` to check free H200 GPUs,
DRY_RUN=1 to preview) and `launch_p5e_resumes.sh` (pattern for P5A).
v8 legacy (73% at handoff) has NO run dir at Tufts — it was not in the
preservation sync and is deprecated anyway (retroactively an asymmetric
mixture after the lm_score fix); resuming it would need a fresh pull.

Extensive domain-shift analyses on the ~45% snapshots are documented in
`domain_shift/README.md` (tier decomposition, cross-model, point-level
CLT, DCTR closure); wandb note: resumes log online to
`pointcept_p1_pretrain` (the first two Tufts segments were offline and
were synced retroactively).

*2026-10-19 brackets + S9P done; all chains finished, H200s idle:* M5/M6/L3/L4
(10-16..10-18), S9P (10-17), S11, P05A.1x (mIoU 0.8134, expanded protocol),
P5B.2 (18/18), P1A.4 (36/36) all complete; 53 probes ran 10-18/19 after
MAX_CELLS=2 (pacer.conf, now git-tracked; PROBE_FIRST="P5E.S9P" put S9P
first). Paired bootstrap (brackets_s9p_2026-10-19.md; P5E_GRID_RESULTS.md
"verdicts"): S9P-S9 = -0.0037 [-0.0056,-0.0018] -> data version is
subleading on the probe, but loss differs by -0.062 (not comparable across
versions; Isambard cells sit ~0.06 lower). M bracket: interior optimum at
the transferred 1.6e-3 (M4-M5 +0.0099, M4-M6 +0.0054). L: monotone to
1.6e-3 (L2-L3 +0.0116, L3-L4 +0.0180), not bracketed above; SP L1 still
beats muP L2 by +0.0109 [+0.0083,+0.0135] on the probe. S: S9-S10 +0.0067,
S11 lower still -> S sweep closed at 1.6e-3. NOTHING IS QUEUED. Candidates
(PI decision): L5 (muP 3.2e-3, closes the L bracket) and L2a (muP rates +
SP attention scale; L is the only width where the 1/d attention rule
differs from SP, head_dim 16 vs 8), ~2.5 d each on 4xH200, both fit under
MAX_CELLS=2; S9r seed replicate (needs @SEED@ in the SSL template) for the
seed yardstick; decide label_version for future pretraining configs.
*2026-10-19 12:00 PI: L2a and L5 queued* (launch_s_lr_extension.sh L2a L5;
L2a jobs 6055034-37, L5 6055038-41, 4 links each, held heads; CHAINS now
starts `P5E.L2a P5E.L5`; MAX_CELLS=2 so both run at once, ~2.5 d each on
4xH200; PROBE_MAP has L5 with mup_base_head_dim=8, L2a without). Readout:
L5 < L2 on the probe => L optimum at the transferred 1.6e-3 (bracket
closed); L5 > L2 => optimum drifts with width. L2a vs L2 (same rate) =>
the attention rule's effect; L2a ~ L1 => the rule explains the SP-L1 gap.
*2026-10-19 PI: L6 queued* (jobs 6055169-6055172, held; CHAINS `L2a L5 L6`, so
it starts when L2a or L5 ends unless MAX_CELLS=3; *12:05 PI: MAX_CELLS=3*,
so L6 starts as soon as the 4 running probes free their GPUs, and snapshot
probes of all three L cells wait until the first cell ends ~10-22). L6 = "standard" muP width
scaling: S's head COUNT (2,4,8,16,20) kept, channels exactly 3x S
(48,96,192,384,480; 512 is not divisible by 20), head_dim 8 -> 24, 86.9M
encoder params vs L's 90.8M; muP recipe and base_lr 1.6e-3 as L2. Our S->M
step scales heads at fixed head_dim 8 and M->L doubles head_dim at fixed
heads, so L2 is a mixed scaling; L6 is the pure one. Probe config
linearprobe-sonata-p5e-lfixheads-tufts.py (head_in 1056, out 1200; PROBE_MAP
"P5E.L6" with mup_base_head_dim=8). Readout: L6 vs L2 at the same rate =
head-geometry effect; L6 vs L1 = whether pure muP L reaches SP L.
*2026-10-20 PI: compute-tier configs prepared, NOT launched.* L2a/L5 at
epoch 8: loss L3 4.098 / L2 4.069 / L2a 4.068 / L5 4.107 -> L loss minimum
interior at 1.6e-3, attention rule irrelevant for loss; muP recipe taken as
valid. 22 configs generated (gen_p05_configs.py "Compute tiers below C/4"):
C/36 (1 epoch) and C/12 (3 epochs), each: S lr8/16/32/64 (SP), M and L
lr8/16/32 (muP); L<tier>sp cells DROPPED 2026-10-25 (PI: consistent muP; 20 cells); label_version asis (PI,
revised from precomplete the same day: same inputs as every tuned C/4
cell, so the fit spans one data version with no reruns). Launcher `launch_p5e_tier_cells.sh` (held heads; add cells to CHAINS
in pacer.conf before the pacer will release them); PROBE_MAP entries added.
Plan: Sc36 sweep -> Sc12 sweep -> M/L at each tier's S optimum (+-2x at L)
-> full C. L6 head released 2026-10-19 12:08 but still PD (Priority): no
H200 node with 4 free GPUs (other users on pax008).
*2026-10-20 10:30 PI: P5E.XS1 queued* (jobs 6111394 -> 6111395, held;
CHAINS `L2a L5 L6 XS1 ...`; ~14 h): XS width (8,16,32,64,80), heads
(1,2,4,8,10), 2.43M backbone, relative muP from the S base at 1.6e-3 --
pointcept/utils/mup.py now applies the ratio rules for m < 1 too (hidden/
output lr x2, init std x1.41; verified by building XS1 and M4 in the
container: M4's layer classification unchanged). Purpose: 4th point of
the width fit at C/4 (floor form vs pure power law differ by 0.11 in loss
at XS; pins alpha ~3x tighter than an intermediate 181M point would).
Probe config linearprobe-sonata-p5e-xswidth-tufts.py (head_in 176, out
200; PROBE_MAP "P5E.XS", no mup option needed: head_dim 8 = base).

*2026-10-22/23: L2a, L5, L6 DONE; L bracket closed on both axes.* L2a/L5
link 1 hit the 24 h TIMEOUT on 10-20 and link 2 waited two days for a free
H200 node (10-22 10:14, <30 min to finish); L6 ran 10-21 10:22 -> 10-22
10:14 on pax010. The seven leftover dependency links were counted by the
pacer as active cells (PD Priority != held) and blocked probes + XS1 until
the PI cancelled them 10-22 12:30 -- after a cell completes, cancel its
remaining links in ONE scancel (afterany makes a dependent runnable when
its parent is cancelled). Final loss: L4 4.165 / L3 4.079 / L2 4.043 /
L2a 4.041 / L5 4.068 / L6 4.080. Probe 3072k (precomplete): L2 0.5901,
L2a 0.5960, L5 0.5944, L6 0.6040; paired bootstrap
`exp/probes/analysis/bootstrap/l_bracket_2026-10-23.md`: L2a-L2 +0.0056,
L5-L2 +0.0044, L6-L2 +0.0094, L6-L1 -0.0015 (n.s.), L2a-L1 -0.0053.
Reading: loss optimum at 1.6e-3 with the attention rule irrelevant; the
probe dislikes the 1/d attention rule and likes the fixed-heads geometry,
which closes the SP-L1 probe gap. L tier recipe (1/d vs SP-attn vs
fixed-heads) is a PI decision before Lc36/Lc12 launch. XS1 started
10-22 23:52 on pax010 (epoch 7/9 at 09:50 on 10-23, ETA ~13:00); its
probes run as snapshots land (1536k 0.4838 vs S9 0.5200).

*2026-10-23 "L puzzle" analysis campaign (PI request).* Three measurements to
explain why lower-loss L cells probe worse (loss vs probe scatter:
`exp/probes/analysis/loss_vs_probe_2026-10-23.png`, r = -0.93 across 26 cells
but scrambled inside the L cluster; L3 and L6 have equal loss 4.08 and probe
0.577 vs 0.604). Driver `probe_orchestration/launch_l_puzzle_analysis.sh`:
(1) `pretext_val_loss.py` -- Sonata loss of each FINAL checkpoint, eval mode,
end-of-schedule mask/temp params, batch 48 (= training global batch; the
Sinkhorn targets depend on it, bs 12 reads +0.4), on the 5,000 val events and a
fixed 5,000-event train subset, inputs label_version=asis for every cell (so
the Isambard cells S5-S7/M3/L1 get their common-input loss too) -> 
`sonata/p5e/<run>/pretext_loss_asis_seed0.json`; 19 checkpoints, array
6235136 (%3, ~50 min each). (2) `feature_stats.py` -- 3072k backbone features
on the probe val set: effective rank / participation ratio, class centroid
separability, shrinkage-LDA readout (optimiser-free linear probe) ->
`exp/probes/<run>/img003072000/feature_stats_seed0.json`; 10 backbones, array
6235137 (%2, ~3 min each). (3) expanded-label protocol probes
(label_version=expanded, first ever) of L1/L2/L2a/L6/M4/S9 at 3072k, jobs
6235053-58 -> `exp/probes_expanded/`, heads in `probe_heads_expanded/`
(submit_probe_tufts.sbatch now switches HEAD_ROOT for that save root; without
it the expanded heads would have overwritten the precomplete ones).
`launch_probe_sweep.py --images` filters snapshots. Generic A100 job script
`analysis_gpu.sbatch` (single command or --cmdfile array). Smoke tests passed
(`exp/probes/analysis/smoke/`). Note: all probes so far are the precomplete
protocol; no expanded-protocol probe existed before this.
Campaign DONE and tabulated 2026-10-23 15:30: report
`exp/probes/analysis/l_puzzle_2026-10-23.md` + figure `.png`
(`lartpc/pretraining_studies/plot_l_puzzle.py`, reads the json files; rerun
after new pretext/feature evaluations). 27 checkpoints have a common-input
held-out loss (second batch `cmds_pretext_loss_2.txt`: XS1, L0/M1/S1,
S2/S3/S4/M2); the eval-mode loss is 0.35-0.5 above the train-log final with
an lr-dependent offset (unexplained; see report §1) -- PI must pick the fit
axis. Expanded-protocol per-event eval (job 6242444, HEAD_ROOT passthrough
added to per_event_eval.sbatch) -> bootstrap. Results summary in
P5E_GRID_RESULTS.md ("L-PUZZLE CAMPAIGN RESULT").
XS1 finished 2026-10-23 (final loss 4.339; probes 2304k 0.5107, 3072k 0.5208);
4-pt floor form E 3.925 alpha 0.35 (max resid 0.003), figure updated.

*2026-10-23 geometry family decided; in-family L cells L7/L8/L9 queued (PI).*
The width fit keeps ONE family: head_dim 8, heads grow with channels (XS, S,
M and all Isambard S/M cells are in it). New L cells, 90.75M params like
L1-L5 but heads (6,12,24,48,64): L7 base_lr 1.6e-3 (the fit's L point), L8
0.8e-3 and L9 3.2e-3 (bracket). Generator block `WIDTH_L_HD8` + probe config
`linearprobe-sonata-p5e-lhd8-tufts.py` (head_in 1088, heads (6,12,24,48,64))
in `gen_p05_configs.py`; `launch_probe_sweep.py` PROBE_MAP entries P5E.L7/L8/L9
(mup_base_head_dim=8, a no-op at d_head 8); `launch_s_lr_extension.sh L7 L8 L9`
submitted 3-link chains 6241430-32 / 6241433-35 / 6241436-39 (heads held);
`pacer.conf` CHAINS now starts "P5E.L7 P5E.L8 P5E.L9". MAX_CELLS stays 3, so
all three can start together (12 GPUs) and probes wait until a cell ends
(~1 d); set MAX_CELLS=2 to keep 4 GPUs for probes. L2-L6 become the
head-geometry side study; Lc36/Lc12 tier configs still carry the L2 geometry
and need regenerating in the L7 geometry (gen_p05_configs.py tier loop uses
`{}` = default L heads) before any L tier launch.
  C/36 S SWEEP DONE 2026-10-25 02:40: last-ninth mean loss lr8/16/32/64 = 5.172 / 5.045 / 4.986 / 5.008
  (the log's whole-run "Train result" 5.820 / 5.675 / 5.600 / 5.605 is NOT the C/4 axis, gotcha 13). Parabola
  in log-lr: minimum 3.8e-3, within 0.0003 of the lr32 cell -> C/36 S optimum = lr32 (3.2e-3, 2x the C/4
  optimum), bracket interior (lr64 +0.022). Held-out pretext loss (job 6405310, done 03:03) val lr8/16/32/64 = 5.484 / 5.364 / 5.312 / 5.322, train-subset
  0.02 lower, parabola 4.0e-3 -> confirms lr32; PROBES DONE 09:00: final 415.68k lr8/16/32/64 = 0.4094 / 0.4237 / 0.4239 /
  0.4177 (flat lr16-lr32, consistent);
  S probes via the pacer (lr16 + lr32 24k/48k running 03:00, lr8/lr64 queued). lr64 M/L tier configs
  generated (TIER_LR_TAGS full; 24 tier cells). LAUNCHED 2026-10-25 09:03 (PI): Mc36.lr32 6491191, Lc36.lr32 6491192, Lc36.lr16
  6491193, Lc36.lr64 6491194 (held heads, first in CHAINS; three start together under MAX_CELLS 3 and the
  Sc36 lr8/lr64 probes wait until a cell ends).
  Mc36/Lc36 DONE 2026-10-25 14:10: last-ninth loss Mc36.lr32 4.9120; Lc36 lr16/lr32/lr64 = 4.8807 / 4.8402 /
  4.9154 -> interior at the transferred lr32, muP transfer holds at C/36 (parabola 2.88e-3). C/36 column
  S/M/L 4.986 / 4.912 / 4.840 has the SAME width gaps as C/4 (0.07 each) and a uniform 0.80 tier gap: the
  additive fit form is supported on the train-log axis. Held-out (job 6494696, done 14:31) val Mc36 5.256, Lc36
  lr16/32/64 5.226 / 5.191 / 5.246 (interior at lr32); held-out width gaps are smaller at C/36 (0.06) than at
  C/4 (0.09-0.11), so additivity is not exact on that axis; PROBES DONE 20:00: Mc36 0.4368, Lc36 lr16/32/64 0.4650 / 0.4598 /
  0.4590 -> C/36 column at lr32 S/M/L 0.424 / 0.437 / 0.460 = the C/4 column (0.556 / 0.568 / 0.592) minus 0.132 at
  every width. Sc12 SWEEP LAUNCHED 2026-10-26: jobs 6507045-48 (held, first in CHAINS), ~5 h each; then Mc12/Lc12
  at the Sc12 optimum (no L bracket unless off-grid). Disk 449 GB free; Sc12 SWEEP DONE 20:40: last-ninth loss
  lr8/16/32/64 = 4.633 / 4.549 / 4.487 / 4.480 (last-third 4.651 / 4.572 / 4.518 / 4.521): optimum at the top of
  the grid, lr32 = lr64 within 0.007, parabola 4.8-5.9e-3 by axis (between lr32 and lr64, nearer lr64) -- NOT bracketed
  above. Held-out (job 6527348, done 21:15) val lr8/16/32/64 = 5.045 / 4.987 / 4.955 / 4.968: interior at lr32,
  parabola 3.8e-3 = C/36 -> RECOMMEND Mc12.lr32 + Lc12.lr32, no bracket (`launch_p5e_tier_cells.sh P5E.Mc12.lr32
  P5E.Lc12.lr32`, add to CHAINS); alternatives lr64 or an Sc12.lr128 cell (needs TIER_LR_TAGS + lr128). Probes via
  the pacer (lr8 still running 21:15). LAUNCHED 2026-10-26 21:30 (PI): Mc12.lr32 6528580 + Lc12.lr32 6528581, no
  bracket, first in CHAINS. When done: last-ninth + epoch-3 means, pretext_val_loss.py on the finals, probes via the
  pacer; then the C/12 column joins C/36 and C/4 for the first 3-tier surface fit (C not configured). DONE 2026-10-27
  07:00: Mc12 last-ninth 4.4472 (epoch-3 4.4759), Lc12 4.3760 (4.4020); M->L gap 0.071 = other tiers, S->M gap
  0.040 = HALF of C/36 and C/4 (S gained 0.035 more than M/L from C/36 -> C/12; suspect the train-log axis flatters
  the S cell whose train-log optimum is >= lr32). Held-out job 6549825 (cmds_pretext_loss_7.txt) submitted 07:05 --
  decides whether the S->M shortfall survives on the schedule-independent axis. Probes: Mc12 0.4996 final; Lc12
  0.5133 at 768k (final running); Sc12 lr16/32/64 = 0.4896 / 0.4823 / 0.4738 (probe optimum lr16, loss optimum
  lr32); lr8 0.4769 (08:00) -> probe parabola 2.03e-3, bracketed. Cells json updated. HELD-OUT DONE 07:15: Mc12 4.874, Lc12 4.783 (Sc12 4.955) -> width gaps
  0.081 / 0.091, between C/36 (0.056/0.065) and C/4 (0.088/0.109): the train-log S->M anomaly is a train-log
  artefact (S eval-minus-log offset 0.47 vs M 0.43, L 0.41). C/12 LOSS COLUMN COMPLETE. PROBES DONE 09:25: Lc12 0.5244 (M->L +0.025 = other
  tiers). C/12 TIER COMPLETE on all axes. SURFACE FIT DONE 2026-10-27 10:00 (`fit_compute_surface.py`,
  `exp/probes/analysis/compute_surface_2026-10-27.{png,json}`): train-log axis separable, E 3.26 alpha 0.38 beta 0.35
  (rms 0.007, N* ~ C^0.48, L@C 3.83); held-out axis NOT separable (width gaps grow with tier, E 0.41 unphysical,
  structured resid 0.02); probe linear in logs, +0.042/decade N, +0.136/decade D, no saturation. PI must pick the
  axis; candidate next cells: XS at C/36 and C/12 (configs needed), full-C tier unconfigured. L0 (full C, untuned SP, Isambard) sits
  on the train-log and probe extrapolations (3.847 / 0.6675) but not the held-out one; held-out val-minus-trainsub
  gap 0.01-0.04, flat in epochs -> no overfitting. Per-class probe scaling: `plot_probe_per_class.py` +
  `exp/probes/analysis/probe_per_class_2026-10-27.{png,json}` (proton/michel fast, electron/gamma/pion slow; supervised
  A.1 per-class ceilings from exp/logs_isambard/p05.P05A_1-*.err).
  FULL-C TIER + XL IMPLEMENTED 2026-10-27 (report "Full-C tier and XL width"): tier c1 (36 ep) cells
  P5E.{S,M,L,XL}c1.{lr4,lr8,lr16} in gen_p05_configs.py (XL = (96,192,384,768,960)/(12,24,48,96,120), 347.5M enc,
  muP m=6; probe config xlhd8), PROBE_MAP entries, launcher link counts by width (XL 13 x 24 h), Sc1 sweep first
  in CHAINS. XL SMOKE TEST (6564751): 2.21 s/iter -> 191 h (8 d) per XL cell, peak 55 GB/GPU (fits); XL links set
  to 9. muP COORD CHECK with XL at matched lr (6566183): XL activations within ~20% of M/L at step 7 (head_embed
  7.2 vs 8.7; L SP 58.9) -> relative muP holds at m = 6. Sc1 SWEEP LAUNCHED 2026-10-27 16:50 (PI): lr4 6567436,
  lr8 6567439, lr16 6567442 (+2 resume links each; ~60 h per cell, 3 in parallel). When done (~10-30): last-ninth
  (last 4 epochs = 34,640 iters) + epoch-36 means, pretext_val_loss.py on the finals, parabola in log-lr -> add
  P5E.Lc1.<tag> + P5E.XLc1.<tag> to CHAINS and launch them (L ~98 h, XL ~191 h). Delete sonata/p5e/_smoke_XLc1
  (15 GB, throwaway). The 3-tier surface fit -- recommend the held-out axis as primary (regular gaps on all
  LAUNCHED 2026-10-31 (PI): P5E.Lc1.lr8 (L at C, lr8, jobs 6698687-91, 5 links, ~4.5 d), P5E.Sc12.lr32z (Zipf-Sinkhorn
  prior) and P5E.Sc12.lr32ng (ghost-free inputs) -- 3 cells = the cap, first in pacer CHAINS; probes of the C/12
  cells run when they end (~5 h). DOS flags implemented (commit f29406f; report "DOS-objective ablation"): defaults
  byte-identical (CPU bit-identity + GPU run-noise checks). Ablation cells P5E.Sc12.lr32v / lr32sm / lr32dos:
  smokes queued (jobs 6698658-60); launch held behind the three cells once the smokes pass (add to CHAINS). Compare
  on probe / LDA / occupancy, not the loss. Smoke run dirs under sonata/p5e/_smoke_zipf (deletable). No Sc1.lr2.
  Sc12.lr32z DONE 2026-10-31 (report "Sc12.lr32z RESULT"): the Zipf prior in assignment mode collapsed the teacher's
  targets (2-5 raw-argmax prototypes at iters 100-200, 287 occupied / 28 effective post-Sinkhorn at the end vs the prior's
  59; targets steeper than the prior after 3 Sinkhorn iterations), I(class;proto)/H 0.13 vs 0.21, rank 67 vs 88, LDA mIoU
  0.397 vs 0.433 (= uniform at ~0.5M images, ~2.5x compute penalty); feature std identical -> prototype/target collapse,
  not backbone collapse; the loss (1.84 vs 4.43) only reflects the prior's 4.08-nat entropy. lr32dos (Zipf in softmap
  mode) launch = PI call; lr32v / lr32sm unaffected. Ad-hoc feature_stats configs under exp/probes/_adhoc/ (not the pacer's
  probe dirs); `analyze_zipf_cell.py` prints the comparison.
  ABLATION CELLS SUBMITTED HELD 2026-10-31 (PI: test the DOS objective): lr32sm 6708100 > lr32v 6708101 > lr32dos 6708102 in
  CHAINS after lr32ng. The visible/dos smokes (6699546/47) had not run when these were submitted (cap full); if lr32v or
  lr32dos dies at iteration 2 with the DDP unused-parameter error, the all-False-mask fix (ee30a35) did not take -- check the
  first link's log when the pacer releases it.
  SMOKES PASSED 2026-11-01: visible 6699546 (2282 iters) and dos 6699547 (2314 iters) trained to their 20-min limit with finite
  losses and no DDP error -> the ee30a35 fix holds; lr32v / lr32dos can be released as is. lr32sm released 2026-11-01 09:45
  (job 6708100, pax010), training normally. NOTE for softmap cells: pretext_loss_by_class.py's loss / H(q) / KL columns are
  NOT a decomposition in softmap mode (the recorded loss is per-prototype CE over points / K, the entropy is of the
  row-normalised softmap; the "KL" column goes negative) -- use only its occupancy / class x prototype outputs there.
  lr32ng / lr32sm DONE 2026-11-01 (report "Sc12.lr32ng + Sc12.lr32sm RESULTS"): ghost-free inputs = null on the LDA proxy
  (0.4333 vs 0.4326); SOFTMAP TARGET +0.043 LDA (0.4758; probe-equivalent ~0.527 vs 0.482 = more than the S->L width gap at
  C/12), every class up, proton +0.11; rank 87 = uniform, separability 0.064 vs 0.051. Probe ladders of z/ng/sm run when a
  cell slot frees (lr32v ends ~17:30, lr32dos ~17:30 on 2026-11-01). lr32sm occupancy rerun at --batch-size 12 (6747969;
  batch 48 OOMs on A100 in softmap mode: N x K float32 matrices; batch size does not affect softmap targets, the Sinkhorn
  is per cloud). lr32v / lr32dos finals: feature_stats + by-class auto-submitted by a session waiter when the cells end
  (adhoc configs under exp/probes/_adhoc/). PI decision pending: softmap objective at C/4 and C as a second family.
  lr32v / lr32dos DONE 2026-11-01 (report "Sc12.lr32v + Sc12.lr32dos RESULTS"): visible alone null (0.4322; proton +0.06,
  led -0.05, rank 75); DOS (visible + softmap + Zipf) LDA 0.5082 = +0.076 over uniform (+0.032 over softmap alone), every
  class up, proton 0.66, michel 0.25; probe-equivalent ~0.56 = the uniform S cell at C/4. DOS probe ladder running first
  (final point 6751065, ~2 h); z/ng/sm ladders follow. Softmap-mode occupancy columns are not interpretable (row argmax of a
  column-normalised target). All 5 ablation cells + analyses done; nothing of the DOS programme is launched beyond C/12.
  NEXT = PI: (a) 2nd seed of dos + uniform at C/12 (noise floor), (b) K 1024 / alpha variants, (c) DOS family at C/4, C and
  M/L on the scaling surface. Configs come from gen_p05_configs.py (MODEL_EXTRA flags), launcher launch_p5e_tier_cells.sh.
  lr32dos DIRECT PROBE DONE 2026-11-01 (report "Sc12.lr32dos DIRECT PROBE LADDER"): 0.3227/0.4115/0.4571/0.4992/0.5408/
  0.5561/0.5629 vs uniform 0.2986/.../0.4823 -> final +0.081 (LDA predicted 0.561: calibration holds); proton .722 vs .495,
  michel .353 vs .214, led flat. DOS S at C/12 beats uniform S at C/4 (0.556) and L at C/12 (0.524); it matches the uniform
  cell's final probe at 192k images (~6.5x fewer). Gap flat +0.08..0.10 from 48k on. Entry added to the cells json
  (tier "c12_dos", not a fit cell). Remaining ladders (ng running, sm/z/v queued) fill in as the pacer frees slots.
  ALL ABLATION LADDERS DONE 2026-11-02 (report "ALL FIVE ABLATION PROBE LADDERS DONE"): final probes uniform 0.4823, zipf
  0.4445 (-0.038), noghost 0.4862 (+0.004), visible 0.4865 (+0.004), softmap 0.5264 (+0.044), dos 0.5629 (+0.081); LDA
  predicted all six within 0.007. Visible-alone leads early and converges; zipf leads to 96k then falls behind. Cells json
  has all five (tier c12_<flag>). Lc1.lr8 probes through 6144k: 0.6218 vs S@C 0.5908 at the same images; link 2 -> 3
  handover ~2026-11-02 12:30. Session was reset 2026-11-02 10:50 (compute job restarted); no work lost -- the pacer is a
  SLURM job and finished everything. NEXT = PI (unchanged): 2nd seed dos+uniform at C/12; K/alpha variants; DOS at C/4, C, M/L.
  PROTOTYPE-CLASS MAP DONE 2026-11-02 (report "PROTOTYPE <-> CLASS MAP ACROSS OBJECTIVES"; PI asked for a prototype-class
  assignment valid across Sonata and DOS): pretext_loss_by_class.py now writes raw_hard / raw_soft / loss_joint / counts
  (class x prototype) tables, analyze_prototype_class_map.py aggregates (exp/probes/analysis/prototype_class_map_2026-11-02.*).
  Result: the raw-similarity argmax is the valid cross-objective map, but its class information does not track the probe
  across objectives (softmap/dos have the least, r -0.33) and in the fit family it moves with D only. What tracks the probe
  across the six objective cells is the prototype capacity given to proton/michel/delta/led (plurality 939 uniform -> 1544
  softmap -> 1572 dos, r +0.94, n=6), which runs the other way with compute (rare classes get fewer, tighter prototypes).
  Only DOS reweights the loss mass (michel 1.38x, led 1.73x, proton 0.89x); softmap with the uniform prior does not.
  Paper figures: not regenerated (no fit-cell input changed). NEXT = PI unchanged.
  TEACHER-TEMPERATURE SCAN 2026-11-05 (PI): P5E.Sc12.lr32tt04 / tt10 / tt14 (jobs 6901467 / 6901469 / 6901470), S at the C/12
  optimum with teacher_temp_base 0.04 (constant) / 0.10 / 0.14 vs 0.07; tests whether the target-entropy floor H(q) sets the
  bend. Read via pretext_loss_by_class.py (H(q) vs KL) + probe/LDA, never the raw loss. Queued after the unique-event scan.
  UNIQUE-EVENT SCAN 2026-11-05 (PI): P5E.Sc4u104k.lr16 (6889415) + P5E.Sc4u26k.lr16 (6889416), S9 recipe at C/4 on the 104k /
  26k lists, held, first in CHAINS. Tests whether the full-C bend is repeated data (law: train-log 4.67 / 5.39 vs S9 4.18) or a
  saturation in steps (all equal; the Isambard S1-S4 scan at 13.8M images was flat). Pending that, the write-up must call the
  D_eff form a parametrisation of a saturation in images seen, not a repeated-data penalty.
  UNIQUE-EVENT SCAN RESULT 2026-11-06: both cells DONE (16 h / 15 h). Train-log 4.230 / 4.186 vs S9 4.183; held-out 4.627 /
  4.622 vs 4.615 (law as a unique-event penalty: 4.98 / 5.54); H(q)/KL/occupancy/purity identical. D_eff(R*) = saturation in
  IMAGES SEEN, confirmed at the tuned recipe; "repeated-data penalty" wording retired in PAPER_FINDINGS, P5E_GRID_RESULTS,
  DOS handoff. Probes of both cells follow via the pacer sweep. 26k cell: 144 epoch checkpoints (~45 GB) to prune (PI call).
  TEACHER-TEMP RAMP 2026-11-06 (PI): tt04 ladder done -- gain early only (+0.016 probe at 96k, final 0.4785 vs 0.4823, rank falls
  in the anneal). tt02 / tt03 CANCELLED; P5E.Sc12.lr32ttramp (6956320; linear teacher 0.04 -> 0.07 over the whole run) launched
  with tt04s057 (6949514) at the head of pacer CHAINS. Read on probe / LDA / rank vs the 0.07 cell and tt04; tt14 still held.
  tt04s057 DONE 2026-11-07: final probe 0.5065 vs 0.4823 baseline / 0.4785 tt04 (+0.024, LATE gain: at/below baseline
  through 192k, +0.022 at 768k) -> the student cap spent tt04's gain; ratio = collapse pressure, scale = target hardness.
  ttramp (6956320) DONE, early ladder tracks tt04 (0.2987/0.3344/0.3759/0.4147); 384k+ probes running. feature_stats 6984295.
  LAUNCHED 2026-11-07 (PI): tt03s021 / tt02s014 (fixed 0.7 ratio) + tt04s057m08 / m09 (final mask ratio 0.8 / 0.9 at 0.04/0.057),
  jobs 6985867/68/69/71, S at C/12 on ONE GPU (batch 48) on gpu OR blackwell via submit_pretrain_1gpu.sbatch (cu128, p1g_ prefix);
  pacer now sees both partitions (QOS_CAP=12). Checkpoint target-sharpness diagnostic still only proposed.
  2026-11-07 16:30: tt03s021 / tt02s014 COLLAPSED to ln 4096 at lr32 (student curvature ~1/temp^2 -> stable LR shrinks); cancelled
- 2026-11-08 04:30 STABILISERS: tt03s021/tt02s014 collapsed at EVERY LR (init de-peaking + inverted ratio: student sharper than teacher). Corrected pairs 0.03/0.043, 0.02/0.029; student_temp_start warm-up + freeze_prototypes_iters implemented (c381116, defaults unchanged); 8 tests 6998681-88 (75 min); warm-start tests 6997349-51/6997556-57 in flight. Pass -> relaunch the two C/12 cells with the working recipe.
- 2026-11-08 05:50 m08/m09 DONE: final probe 0.5079 / 0.5017 vs s057 0.5065 (LDA 0.459/0.456 vs 0.461) -> final mask ratio 0.8/0.9 is a null knob; ladders = s057 within 0.005 (1-GPU cu128 cells reproduce the 4-GPU cell).
- 2026-11-08 07:15 STABILISER TESTS DONE: all 8 corrected-pair cells learn (plain ones never within 0.25 nats of ln K) -> the collapse was the inverted ratio, not the scale. Prototype freeze ends 0.03/0.29 nats lower at step 3000 (same temps); warm-up redundant. LAUNCHED full C/12: tt03s043 7001028, tt03s043f 7001029, tt02s029 7001030, tt02s029f 7001031 (1 GPU each, ~10.5 h, pacer probes). w/wf not launched (PI call).
- 2026-11-08 22:40 SCALE STEPS DONE: final probe tt03s043 0.5003 / tt03s043f 0.5069 / tt02s029 0.5032 / tt02s029f 0.5042 vs s057 0.5065 (LDA 0.4515/0.4602/0.4569/0.4600 vs 0.4608) -> temperature scale FLAT below 0.04 at ratio 0.7 (gain all in 0.07->0.04); prototype freeze = +0.004..0.012 early, +0.007/+0.001 at the end (noise level). tt04s057 stays the best C/12 recipe. Next = PI: saturation test at C/4 and C with 0.04/0.057; cleanup of _collapsed_/_lrtest_ dirs + lrtest configs.
- 2026-11-08 23:00 PI: tt14 (6901470, held since 2026-11-06) CANCELLED; never ran, no run dir; config kept.
- 2026-11-09 PI: SATURATION TEST launched -- S at C/4 (P5E.Sc4.lr16tt04s057, 7023676->77, ~31 h) and S at C (P5E.Sc1.lr8tt04s057, 7023678->79->80, ~125 h) with teacher/student 0.04/0.057, 1 GPU each on gpu|blackwell; configs = S9 / Sc1.lr8 + temperatures (fd352a7). Compare probe/LDA/rank ladders vs S9 (0.556) and Sc1.lr8 (0.606); never the raw loss. 4th link for the C cell only on shortfall.
- 2026-11-09 10:30 BW1 link 2 (6978898) resumed mid-epoch 14 OK, re-imported the live module, loss continuous; B200 = H200 whole-epoch loss within 0.003 through epoch 14; 3 links suffice (~17 h margin). Saturation cells running on H200s (Sc4 ends ~11-10 09:00; Sc1 slowed to 2.3 s/iter by node contention on pax008 -> 4th link 7035138 added).
- 2026-11-09 13:30 PI: supervised-ceiling gap vs Panda/PiLArNet analysed (SUPERVISED_CEILING_GAP.md, semseg_confusion_eval.py, job 7044523): P05A.1 reproduces 0.8552; merged to the PiLArNet 5 classes mIoU 0.852 / macro F1 0.915 vs Panda-paper PTv3 F1 98.2 -- shower/track within 1 F1 point, the whole gap is michel 90 / delta 90 / led 80 F1 vs 97-98 (label-defined small classes); pion/mu/p split is not the gap; Panda numbers are F1 not IoU.
  with their probes, dirs renamed _collapsed_*; 8 LR stability tests (50 min each, jobs 6988048-55) running; m08/m09 running.
  BLACKWELL TEST 2026-11-06 (PI): the cu124 container FAILS on the B200 partition (no sm_100 kernels in torch / spconv / flash-attn /
  pointops; smoke_blackwell.sbatch, job 6966956). Test jobs cancelled; PI builds a cu128 container in a SEPARATE session. Until
  then nothing goes to blackwell; a working container must pass the smoke script first, and B200 cells need a cross-arch study.
  DOS HAND-OFF 2026-11-05 (PI): the DOS objective (visible + softmap + Zipf) moves to a SEPARATE session that optimises it on
  S/C12 cells (LR, batch size, mask ratio, cosmic drop / nu anchoring / ghosts / transforms, alpha / K) and tests transfer to
  M width and C/4 before any large run: DOS_OPTIMIZATION_HANDOFF_2026-11-05.md. Established there: batch size is decoupled
  from the softmap objective (per-cloud target; the uniform Sinkhorn normalises over the global batch), the Zipf prior sets
  prototype BREADTH not population (head prototypes 2.5-6x over-occupied on muon+ghost, 4086/4096 used, purity = uniform),
  the loader uses unbiased crops (prob_random 1.0) with drop_cosmics_prob 0.9. THIS session: the uniform-Sonata scaling write-up.
  PENALISED-LAW TEST 2026-11-05 (PI): refit on 11 cells with L@C held out predicts L@C train-log 3.956 / held-out 4.307 /
  probe 0.648 vs measured 3.917 / 4.286 / 0.639 (resid -0.039 / -0.021 / -0.009; no-penalty law missed by +0.137 / +0.250 /
  -0.033). fit_compute_surface.py: repeat()/repeat_probe() take exclude=, json key test_LatC, figure _testLatC.png.
  Lc1.lr8 DONE 2026-11-04 21:04: train-log 3.9141 (last-ninth 3.9174), held-out 4.2857 (job 6869597; byclass + protomap jsons
  written), final probe 0.6390 (job 6869416; plateau from ~10M images). vs the no-penalty 10-cell law: train-log +0.137, held-out
  +0.250, probe -0.033 (S@C: +0.192 / +0.298 / -0.027). PI 2026-11-05: THE REPEAT PENALTY IS PART OF THE LAW -- full-C cells are
  fit points; fit_compute_surface.py now fits D_eff(R*) on all 12 cells per axis (solid curves; dotted = old separable law) and
  the probe with D_eff too; outputs compute_surface_2026-11-05.{png,json}. R* 6.1 / 9.0 / 21.1 epochs (train-log / held-out /
  probe). Predictions at C: M train-log 4.013 probe 0.619; XL 3.882 / 0.667. Cells json Lc1 entry complete. NEXT = PI: XL at C
  (the law now predicts 0.667, +0.028 over L), M at C (fills the width column at C), DOS family beyond C/12, 2nd seeds.
  Lc1.lr8 LINK 5 RUNNING 2026-11-04 18:17 (6698691, pax008): link 4 timed out at 36/36 iter 35 after 24 h (epoch-35 train-log mean
  3.9148, epoch 34 3.9172); link 5 resumed from the mid-epoch checkpoint, 36/36 iter 1330 at 18:45, ~2.3 h left (done ~21:05).
  Probes 12288k 0.6396, 13824k 0.6392: plateau 0.639-0.640 since 10752k, final will land ~0.64 vs law 0.67-0.68 (miss ~-0.03
  = the Sc1 probe miss -0.027). After the cell ends: held-out loss on model_last (pretext_val_loss.py, asis, fit pipeline),
  final probe via the pacer, cells json (replace RUNNING note), make_paper_figures.py in the container, PAPER_FINDINGS.
  Lc1.lr8 LINK 4 RUNNING 2026-11-03 18:12 (6698690, pax008): resumed from the mid-epoch checkpoint at epoch 26 iter 2350
  (fast-skip sampler, per_resume seed), no errors, 27/36 iter 3800 at 18:42, loss 3.97, lr 1.5e-4, ~26 h remaining -> link 5
  (6698691) carries the last ~2 h. Probe 10752k final 0.6390 (best-eval 0.6488); 9216k -> 10752k +0.002 = plateau like Sc1's
  (~9.2M images); law expects 0.67-0.68 at 14.96M. Remaining snapshots 12288k, 13824k, final. Cells json updated.
  EXTERNAL V6LR ADDENDUM 2026-11-03 (PI: wandb 2.528 vs held-out 3.94): 2.528 = stage-1 epoch 42; stage-2 epoch-42 train log 2.308.
  Held-out protocol (drop_path / autocast) changes < 0.02. Label version does: the in-place expansion rewrites hasmatch (v6 ghost
  removal) -> precomplete: own 3.304, common 3.288 vs L0 common 3.777 (ranking flips vs the asis 3.872 > 3.821 quoted below).
  v6's v2_expandedclasses training files are gone from Tufts storage (13 kpv2 downstream configs point at them too). Generic fit-cell
  train-log -> held-out offset (+0.33..0.44) still unexplained. Report section E, PROVENANCE.md, results-file ADDENDUM. NEXT = PI unchanged.
  EXTERNAL V6LR DONE 2026-11-03 (report "EXTERNAL CHECKPOINT V6LR MEASURED WITH THE P5E PROTOCOL"; PI asked for every
  scaling-study metric on the deployed MicroBooNE reco backbone pointcept/sonata/lartpc_v6_h200_noghosts_pretrain_logspace_resume/
  model/epoch_42.pth, for internal documentation). Traced: L architecture, 50 ep lr 2e-3 (linear-space charge jitter) + 42 ep lr 2e-4
  (log-space fix) of 390k ghost-free prod4 events, cosmics kept, rotations, 2x H200 bs 64 = 35.88M images. Probe 0.6791 (L0 0.6672,
  law at 35.9M 0.725), LDA 0.6247, eff. rank 256. Held-out pretext loss is pipeline-specific (7.46 on the fit pipeline, 3.87 on a common
  pipeline where L0 gets 3.82): flips+u/v swap and larmatch/cosmic filtering each break it; targets much sharper (H 2.0 vs 3.0) with KL
  2.4 vs 1.1. Run dir sonata/ext/V6LR-mc_prod4_390k_noghost-s0 (PROVENANCE.md); analyze_external_v6lr.py ->
  exp/probes/analysis/external_v6lr_2026-11-03.{md,json,png}; cells json entry tier "external". NEXT = PI unchanged.
  BEND INVESTIGATIONS DONE 2026-10-31 (report "Full-C bend investigations"; PI asked for the per-class loss + feature-rank scan):
  (A) per-class held-out loss (pretext_loss_by_class.py, 21 cells): the loss axis is teacher-target sharpening (H(q) 4.85 ->
  3.65 across S tiers) while the student's KL to the targets RISES (0.54 -> 0.85); the C/4 -> C decrease is 82% muon + ghost
  (the dominant classes keep sharpening), the rare classes' loss is flat while their probe IoU gains the most -> the
  class-imbalance hypothesis is inverted on the loss axis and the pretext loss does not see the late learning. Electron
  targets have the highest entropy; michel the lowest. Qualitative motivation for a Zipf-prior (DOS, arXiv 2512.11465)
  follow-up. PROTOTYPE OCCUPANCY DONE (job 6697585, S9/Sc1.lr8/L7/L0): the teacher's prototype assignment carries only
  22-27% of the class entropy; ghost points (46% of pretraining points) and muons are spread over ~3700 / ~3100 of the 4096
  prototypes like the overall occupancy (no prototypes of their own), rare classes are concentrated and concentrate further
  with compute and width (michel KL to occupancy 1.5 -> 2.0 at C, 2.7 at L0). Motivation paragraph for a Zipf prior; cheaper
  lever = the ghosts' 46% weight in the objective (ghost_keep_frac / true_points_only).
  (B) feature scan (feature_stats.py on 103 snapshots): rank collapses to 14-28 in the first 200k images and recovers;
  peaks mid-run (S 98-110 on every schedule, M 114, L 163 at C/4, 219 at C) and FALLS through the anneal while class
  separability rises and the probe plateaus (9.2M) -> S fills its usable dimensions by ~5M images (capacity reading).
  TOOLING: closed-form LDA mIoU = trained probe (r 0.9988, rms 0.006 over 103 snapshots) -> feature_stats.py (2.5 min)
  can replace 2-h probes for ladders/sweeps. Figures bend_investigations_2026-10-31_{byclass,features}.png, tables in the md.
  Sc1 PROBES DONE 2026-10-31 (report "Full-C S PROBES DONE"): final-snapshot lr4/lr8/lr16 = 0.5880 / **0.6061** / 0.5942,
  parabola 0.86e-3 -> probe axis brackets lr8 (= train log; only held-out prefers lr4) -> full-C rate = lr8 on 2 of 3
  axes. Out of sample the 10-cell probe law over-predicts S@C by only 0.027 (0.6335 vs 0.6061): the probe realised 65% of the
  predicted C/4->C gain while both losses realised 28% -> compute still buys representation quality after the pretext loss
  stalls (L-puzzle decoupling along the data axis). S@C 0.606 > L7@C/4 0.5915. Plateau from ~9.2M images (anneal adds <0.005
  on the probe); gains on michel (+0.18), proton (+0.08), pion (+0.05). L0 (lr2, old inputs) 0.667 already = the law's L@C 0.672
  -> L bends less than S on the probe axis; expect Lc1.lr8 ~0.67-0.68, XLc1 ~0.69-0.70. Cells json probes filled; fit script
  AXES["probe"] has ("S","c1"); figures compute_surface_2026-10-31.*; harvest_probe_results.py rerun (probe_curves.csv/png).
  Probe checkpoints already stripped (147 MB per ladder). No jobs running except the pacer. PI CALLS unchanged: rate for L/XL
  (lr8 now favoured by 2 axes), Lc1/XLc1 launch, which bend investigations to run (teacher-entropy floor, rank-vs-images on the
  Sc1 ladder, branch anneals from the 36 Sc1 epoch checkpoints, Mc1, WSD cell).
  Sc1 SWEEP DONE 2026-10-30 08:27 (report "Full-C S sweep RESULT"): last-ninth lr4/lr8/lr16 = 4.1100 / **4.1057** /
  4.1907 (epoch-36 4.1059 / 4.0976 / 4.1784); bracket interior at lr8, parabola 0.6e-3 -> **full-C rate = lr8
  (0.8e-3)**; S optimum falls ~D^-0.5 across tiers (C/36 4e-3 -> C 0.6-0.8e-3). OUT-OF-SAMPLE MISS: the 10-cell law
  predicted S@C 3.913 (correct D; the 10-27 json's "@C" used 27 epochs = 11.2M by mistake, fixed), measured 4.106
  (+0.19): the data axis saturates (same 416k events repeated 36x); repeat-penalised refit R* = 5.7 epochs, revised
  L@C 3.96 / XL@C 3.91 (fit_compute_surface.py, compute_surface_2026-10-30.*). HELD-OUT (job 6663001, done 10:32): lr4 **4.497** < lr8 4.523 < lr16 4.584 -> the
  held-out axis prefers lr4 (parabola 0.34e-3, NOT bracketed below; train-log brackets lr8) and also saturates
  (law 4.199, miss +0.30); rate for L/XL = lr4 (held-out) vs lr8 (train-log) = PI call, or add Sc1.lr2 (~64 h);
  RETRACTED the repeated-data reading the same day: the old S1/S2/S3/S4 unique-data scan (13.8M images seen, 416k/104k/26k/6.5k
  events) has held-out 4.490/4.465/4.481/4.602 -> flat in unique count down to 26k events (576 epochs), gap 0.02 even at 2304
  passes: the C-tier bend is in STEPS at fixed width, not in events. More unique data will not help S at this compute; suspects
  = objective floor (teacher entropy), schedule, rate; width still pays (L0 held-out 4.272). Augmentations L0 == Sc1 (flips+swap, no
  free rotations). Sc1 probes (running) now matter: does the probe bend with the loss (S1 0.5565 at C vs S9 0.5562 at C/4)? Sc1 probes via the pacer (lr16 ladder running). PI CALL:
  launch L/XL at lr8 (`./launch_p5e_tier_cells.sh P5E.Lc1.lr8 P5E.XLc1.lr8`, add to CHAINS first) knowing the
  expected L@C is 3.96 not 3.78, and/or prioritise the fresh-vs-repeated S test (1.25M NEW events, one pass, vs Sc12).
  tiers), train-log last-ninth as the secondary check. Disk now 5.8 TB free (repack); probes via the pacer. NEXT: Sc12 sweep (4 cells,
  ~5 h each) -- `launch_p5e_tier_cells.sh Sc12`, add to CHAINS. DISK: 144 GB free (100%) after the C/36
  cells; each tier cell dir holds 6 snapshots + epoch/last checkpoints -- clean before C/12 L cells. Disk 168 GB free (99%): each L cell writes ~6 snapshots of
  ~1 GB plus probes; extract probe heads first if it gets tight.
  L9 GEOMETRY DONE 2026-10-25: rank 148.8, PR 59.9, LDA 0.5462, probe 0.5974 = L5 twin (147.5 / 0.5441 /
  0.5944); 10 L cells r(rank) -0.89, r(LDA) +0.96. Figure l_puzzle_2026-10-25.png, report §5, cells json.
  C/36 S SWEEP LAUNCHED 2026-10-25 (PI): P5E.Sc36.lr8/lr16/lr32/lr64 = jobs 6317627/32/33/34, one 24 h link
  each, heads held, first in pacer CHAINS (MAX_CELLS 3 -> three start together, the fourth when one ends;
  ~2 h per cell on 4xH200). Plan agreed 2026-10-25: per tier, S sweep -> parabola in log-lr -> M and L at that
  rate; L bracket (lr8/lr32) at C/36 as the transfer check, at C/12 only if C/36 is off-centre. If the
  optimum is 6.4e-3, M/L lr64 tier configs must be generated. Probes via the generic P5E.S map entry.
  Disk: wongjiradlabnu at 99% (173 GB free) at launch -- watch it.
  L7 PROBE/GEOMETRY DONE 2026-10-24 21:00: L7 probe 0.5915 = L2 (paired +0.0007, CI straddles 0), rank 155.0 = L2,
  held-out 4.418 = L2; L8 0.5806 = L3. Head count at fixed width is a no-op; L6's +0.009 is the wide-head end.
  Width figure now uses L7 (loss + probe; fit unchanged E 3.928 alpha 0.35). L9 probes still running (pacer);
  then feature_stats line 3 of cmds_feature_stats_2.txt + per_event_eval for L8/L9 if wanted. Report §5.
  DONE 2026-10-24 15:08: L7 4.0435 / L8 4.0800 / L9 4.0604 (L2/L3/L5: 4.0430 / 4.0790 / 4.0677) --
  head width 8 = width 16 on the loss axis, in-family optimum interior at 1.6e-3. Held-out loss
  job 6273952 (array of 3); L7 probes launched by the pacer 14:17 (24k-192k running); feature_stats
  for L7-L9 (cmds_feature_stats_2.txt) after their 3072k probes. Lc36/Lc12 tier configs REGENERATED
  in the L7 geometry (probe map -> lhd8 config); L<tier>sp cells stay in the L2a geometry (head_dim 16),
  since at head_dim 8 the attention rule is a no-op. PI 2026-10-25: sp tier cells dropped (consistent muP). plot_width_scaling.py: L loss = L7, L probe = L2 until L7's lands.
  EARLIER STATUS 2026-10-24 13:50: all three cells in epoch 9/9 on link 1 (started 13:40 10-23); each hits the 24 h walltime inside the epoch, link 2 resumes (L7 link 2 started 13:56). Epoch-8 train loss L7 4.0712 / L8 4.0972 / L9 4.1000 vs L2 4.0691 / L3 4.0976 / L5 4.1068 (L6 4.1036): head width 8 = width 16 on the loss axis. Expanded-protocol bootstrap done (job 6242444; exp/probes/analysis/expanded_bootstrap_2026-10-24.md). When L7-L9 finish: pretext_val_loss.py + feature_stats.py at 3072k, probes via the pacer, fit L point -> L7.


## 3c. Dataset reprocessing event (2026-08-19) — READ BEFORE RESUMING RUNS

A label-completion production (owner twongj01, concurrent `lf-slicer-*`
jobs) is rewriting the `v3_larmatch` MC tree IN PLACE: as of 2026-08-19,
215,643/415,680 train-list files modified since 08-15 (~100 files/hour
ongoing), with a SCHEMA change — new `triplet_data` keys
`hasmatch_precomplete` (the original hasmatch) and `label_completed`;
`hasmatch` itself is recomputed.

Consequences:
- P5E.S1 crashed twice (ep 28) reading files mid-rewrite.
- Production declared COMPLETE 2026-08-19; full integrity check of all
  421,680 MC files run same day (`lartpc/filelists/check_h5_integrity.py`,
  job 2646652): **5 files permanently broken** (3 truncated, 2 corrupted
  heap — all interrupted rewrites), all in the TRAIN list only (val and
  diag1k clean); 219,791 files (52.12%) carry the new `label_completed`
  key, matching the modified-file count exactly. Broken paths:
  `lartpc/filelists/h5_integrity_broken.txt` (Tufts) and
  `h5_integrity_broken_isambard.txt` (squashfs paths for retrieval).
- RESOLVED 2026-08-21: all 5 files re-verified healthy and now carry
  `label_completed`, i.e. they were RE-PRODUCED by the slicer (not
  restored from Isambard, whose copies predate the completion) — so the
  MC tree is intact AND schema-uniform. S1-S4 subsequently ran clean.
  The Isambard pull path remains available if ever needed:
  `isambard/pull_repair_files.sh` + `install_repair_files.sh`.
- The list files are unchanged but their CONTENT is not frozen anymore:
  runs/probes/domain-shift results that touch truth (`hasmatch` cleaning,
  ssnet labels) are pre-change measurements; post-change reruns are a new
  dataset version. Treat pre/post checkpoints accordingly. Pre-change
  bytes survive only in the Isambard squashfs shards.

### 3c-bis. Expansion also hit the probe VAL split (found 2026-10-03)

The 219,791 expanded files are exactly the nue / pi0filter / chargedpiplus
samples of the LANTERN enriched subsample, and they were rewritten IN
PLACE in the tree the Tufts probe split points at. The "val and diag1k
clean" line above refers to BROKEN files only. Expanded-in-place overlap:

| list | files | expanded |
|---|---|---|
| `h5list_v3_mc_only_train_tufts.txt` | 415,680 | 216,645 (52.1%) |
| `h5list_v3_mc_only_val_tufts.txt` | 5,000 | 2,656 (53.1%) |
| `h5list_v3_mc_diag1k_tufts.txt` | 1,000 | 490 (49.0%) |

Expansion rewrites `trackid/pid/origin/hasmatch` (originals kept as
`*_precomplete`; provenance in `label_completed`: 0 original, 1 adopted,
255 unlabeled) and leaves `ssnet_label` untouched (adopted points keep
ssnet 0). Every probe / ceiling config is `label_mode="ssnet"` +
`true_points_only=True` (hasmatch) + `drop_cosmics` (origin), so after
2026-08-19 the adopted periphery points enter the probe INPUT as
ignore-labelled points on ~half the files, train and val alike. The 33
July probes and the P05A.1 ceiling are pre-change measurements.

Affected paused pretraining: P5B.2 only (its MC half uses
`true_points_only`). P1A.3/.4 carry no truth; P1A.4b and the P5A m-rows
filter on `lm_score`, which is untouched. P5E S1-S4 and M2 crossed the
change with origin-based cosmic dropping (adopted cosmic periphery points
are now also dropped) -- small, documented, not corrected.

Resolution: `LArTPCDataset(label_version="precomplete")` (added
2026-10-03) reads the `*_precomplete` keys when present and restores the
frozen protocol exactly, with no data processing (regression 2026-10-04: B.1
img1536000 re-probed at 0.5070 vs July 0.5072). ALL backlog probes and
the P5B.2 resume use it. The expanded labels are a SECOND protocol
(`label_version="expanded"`), run as a bounded study on reference
checkpoints with its own re-measured ceiling -- see
`docs/label_expansion_handoff_for_semseg_probe.md` for the data and
`lartpc/pretraining_studies/label_expansion_probe_plan.md` for the plan.

## 4. Gotchas (each cost real time once — don't repeat them)

1. Isambard ssh (if the archive needs re-pulling): clifton cert ~12 h;
   `./clifton auth` (human-interactive) on failure.
2. SLURM opens `--output` before the script runs: `mkdir -p logs` before
   first sbatch or every job dies instantly with exit code 53.
3. `base_lr` is parse-time-resolved: LR overrides must set BOTH
   `optimizer.lr` and `scheduler.max_lr=[...]`.
4. Checkpoint head sizes must match probe configs: C.1/C.3 need
   `model.backbone.head_num_prototypes` overrides; P5E.S/M need the
   width-matched probe configs; B.5/B.6 need the asinh probe config;
   B.4 the sum-charge config (all wired in PROBE_MAP).
5. Probe numbers are ceiling-comparable ONLY on the Tufts-remapped matched
   split (`*_tufts.txt` lists) — never the old prod4 lists.
6. Do not "fix" the legacy log_space jitter (±13% effective — intentional
   for pre-asinh comparability) or the loader's double +0.01 offset.
7. P5E absolute numbers are cross-recipe vs P1A (nu-focused composition);
   scaling fits use within-grid comparisons only.
8. The registry syncs to `exp/registry_isambard.csv` at Tufts (alias known
   to `check_transfer.py`); keep appending new Tufts runs to the Tufts
   registry rather than editing the Isambard snapshot.
9. Jobs run the LIVE repo code (not a frozen copy): DDP `spawn` and
   dataloader workers re-import `pointcept/` from disk when they start.
   Editing `pointcept/datasets/lartpc.py` while a job was in its first
   minutes killed P1A.4b link 1 on 2026-10-03 (workers unpickled a dataset
   built by the old `__init__` into the new class). Edit loaders only
   when no job is starting, keep new attributes `getattr`-guarded, and
   expect chained links to self-heal from `model_last.pth`.
10. The gpu partition's `normal` QOS caps each user at **12 GPUs**
    (`sacctmgr show qos normal`: gres/gpu=12). 1-GPU probes backfill
    into every freed slot and starve the 4-GPU pretraining chains, so
    `probe_orchestration/pace_gpu_queue.sbatch` (job name `gpu_pacer`,
    self-resubmitting 1-CPU batch job) enforces MAX_CELLS=1 pretraining
    chain + MAX_PROBE=8 probes: chain heads are submitted on hold and
    released in order (P1A.4b, P1A.3, P1A.4, P5B.2, P05A.1x); probes are
    released/submitted to fill the quota. Throughput at this split:
    ~8 probes / 2.5 h = ~75 probes/day; ~3.5 node-days per cell.
    `scancel -n gpu_pacer` stops pacing (held jobs stay held).
    2026-10-15 (PI request): MAX_CELLS=3 -- three 4-GPU cells = the whole
    12-GPU cap, so probes get 0 GPUs while 3 chains are active (running
    OR waiting for H200 nodes; 4 GPUs are reserved per active link). Four
    4-GPU cells (16 GPUs) cannot fit. Settings live in
    `probe_orchestration/pacer.conf`, sourced on every 5-min pass and
    overriding the pacer job's environment: set MAX_CELLS=2 there to give
    probes 4 GPUs again (snapshot probes of finished cells queue up
    otherwise). History: 3 (10-15) -> 2 (10-18, 53 probes waiting) -> 3
    (10-19, L2a+L5+L6 all running; no finished cell waiting on probes). Probe quota = cap - reserved cell GPUs - other GPU jobs;
    pending probes are held only while a link is blocked by the cap
    (reason QOSMaxGRESPerUser), not while it waits for nodes.
    2026-10-16 (PI request): P5E.S9P queued at the HEAD of CHAINS (jobs
    5327008 -> 5327009, head held; pacer releases it before L4). S9P = the
    S9 recipe with `label_version="precomplete"` (config
    p05/pretrain-sonata-p5e-s9p-mc-lm-416k-c4-lr16-precomplete.py, run dir
    sonata/p5e/P5E.S9P-mc_lm_416k_c4_lr16_precomplete-s0): same 415,680
    files, pre-expansion origin labels, so it reproduces the Isambard-era
    pretraining inputs. S9P vs S9 (asis) measures the 08-19 data-version
    effect (B200_MIXING_TEST_PLAN.md T0 results) and decides whether the
    Isambard-vs-Tufts grid comparisons (S5-S7 vs S8-S11, M3 vs M4, L1 vs
    L2) must be rerun. M5 finished 2026-10-16 13:52 (9/9, loss 4.152); its
    margin links M5_2/M5_3 are no-ops but hold the third cell slot until
    each has started and exited -- `scancel 5256239 5256240` frees it now.
11. Probe runs save THREE full-model checkpoints (epoch_1 / model_best /
    model_last, 787 MB each: the frozen backbone is embedded) -- 190
    probes = 456 GB, which filled wongjiradlabnu on 2026-10-06 01:19 and
    killed 6 running probes mid-write. The only new content is the
    9,864-parameter linear head. `submit_probe_tufts.sbatch` now runs
    `extract_probe_head.py` after a successful probe (heads ->
    `/cluster/tufts/wongjiradlab/twongj01/probe_heads/<run>/<img>/head_{best,last}.pth`,
    one line per head in `probe_heads/extracted_heads.txt`) and then
    deletes `model/*.pth`. Heads are needed for the P0.2 bootstrap-CI
    per-event evaluation; nothing else reads the probe checkpoints.
    `extract_probe_head.py --all` is idempotent for bulk/catch-up runs.
12. Pretraining runs ONLY on H200 (PI decision 2026-10-06): hardware-
    dependent random effects have been seen at inference, so moving a
    resume to A100 for throughput would confound the comparison; cross-
    architecture behaviour needs its own study first. When the H200 nodes
    are saturated by other groups, leave the chains queued.
13. For ONE-EPOCH cells (C/36 tier) the log's "Train result: loss" is the
    mean over the whole run (it starts near 8), not a final loss: Sc36.lr32
    reads 5.600 there but 4.986 over the last ninth of its iterations. The
    C/4 cells' loss axis is the last-epoch mean = the last ninth of the run,
    so for tier cells average the per-iteration "Train:" lines over the
    last 1/9 of the iterations (or use pretext_val_loss.py on the final
    checkpoint). Found 2026-10-25 on the Sc36 sweep.
- 2026-11-09 19:05: 1-GPU memory probes (memtest_1gpu.sbatch, jobs 7059979-81): L at batch 48 peaks 107 GB (H200) / 116 GB (B200), M 73 GB, S 51-56 GB -> M/S fit one GPU of either kind, L fits one H200 with ~25% headroom (B200 or 2 GPUs safer), XL needs >=2 GPUs (4 to be safe). 1-GPU L 2.45 s/iter. Throwaway dirs sonata/p5e/_memtest_{L_b200,L_h200,M_b200} (5.5 GB) await deletion with the other _ dirs. PI is weighing a denser low-compute grid (seeds + tiers) on 1-2 GPU cells; nothing launched.
- 2026-11-10 10:10: SATURATION TEST C/4 cell DONE (P5E.Sc4.lr16tt04s057, 32 h on one H200, all 9 probes done): final probe 0.5710 vs S9 0.5562 (+0.015; +0.024 at C/12 -> gain shrinks with compute), late-gain time course again, gain in proton/michel/gamma/pion, led -0.016. feature_stats array 7081753 (9 snapshots). Full-C cell at epoch 9/36, 1.45 s/iter, 3 links suffice (4th spare), ends ~2026-11-14. LDA/rank ladder DONE: final LDA 0.521 vs 0.509, rank 100.5 vs 90.8; same crossover at 384k.
- 2026-11-10 13:45: session host job 6946143 hit its 4-day limit; new session job 7088985 (pax077). SLURM jobs unaffected (BW1 link 2 at epoch 22/36, link 3 PD; Sc1.lr8tt04s057 link 1 at epoch 10/36, links 2-4 PD; H(q)/KL decomposition array 7085709 at 50/124, 6.1 min/task -> done ~15:30). Watchers restarted. BW1 vs H200 per-epoch train loss is NOT a constant offset: -0.02 at epochs 6-8, 0.000 at 12-14, +0.016..0.022 at 17-21 -> the cross-arch verdict rests on the END-OF-RUN held-out loss + probe, not on epoch means. Plot script lartpc/pretraining_studies/plot_hq_kl_vs_images.py (H(q), KL vs images seen, all tier cells + 0.04/0.057 cells read at 0.07) ready; figure after the array.
- 2026-11-10 17:20 PI: WSD SCHEDULE TEST LAUNCHED -- P5E.Sc2.lr8wsd (S at C/2 = 18 epochs = 7.48M images, lr8, one H200,
  links 7095586 -> 7095587, ~62 h at 1.43 s/iter): warm-up / stable / decay schedule (Hagele et al. 2024) with FIXED-LENGTH
  phases in steps: 3,840-step warm-up (LR, teacher temp, mask size/ratio), constant LR 0.8e-3 / momentum 0.994 / WD 0.04 to
  step 123,880 (5.95M images), 32,000-step cooldown (LR 1-sqrt -> lr/1e5, momentum cosine -> 1, WD cosine -> 0.2). Snapshots at
  the standard anchors + 123,880 (cooldown start) + 155,880 (end). Question: is the images-seen saturation of H(q) a property of
  the run-proportional schedules? The cosine tiers already show H(q) at a given image count is schedule-phase independent
  (S C/4 annealed end 3.866 vs S at C unannealed at 3.07M 3.846; the C/4 anneal and the C run's high-rate phase both drop
  H(q) by 0.2 over 1.5M -> 3M) and the per-doubling drop shrinks while the rate is >65% (-0.21, -0.15, -0.11, +0.02), so the
  slowdown precedes the anneal. Verdict: compare H(q)/KL (pretext_loss_by_class.py, same as the hq_kl ladder) and probe/LDA/rank
  at matched images vs P5E.Sc1.lr8 (H(q) 3.764 @4.6M, 3.697 @6.1M, 3.672 @7.7M, 3.674 end; probe 0.606): lower entropy /
  higher probe at the same image count = schedule is part of the saturation; same curve = floor is data x objective.
  Code: WSDLR in pointcept/utils/scheduler.py (new registered class), Sonata kwargs schedule_warmup_iters /
  momentum_cooldown_iters (default None = byte-identical), WeightDecaySchedular cooldown_iters (default None); generator tokens
  SCHEDULER_BLOCK / WD_HOOK_EXTRA (all existing configs regenerate byte-identically). Probes come from the pacer (prefix P5E.S).
  Entropy/KL figure (partial, 87/124 tasks) sent to the PI: H(q) is ~a function of images seen alone (widths = vertical offset,
  tiers overlap); the flattening is visible on S at C; KL rises then falls in the anneal.
- 2026-11-10 22:30: H(q)/KL figure now also has the 0.04/0.057 cells read at their training temperature 0.04 (PI request;
  cmds_hq_kl_tt04_native.txt, array 7110282 DONE, default-named JSONs). Native H(q) ~1.15 nats below the uniform cells at
  matched images (C/4 end 2.72 vs 3.87; C run 2.58 @4.6M), per-doubling drop larger in absolute terms; the C cell decides
  whether it flattens at the same image count. Figure + CSV sent to the PI and committed. WSD cell 7095586 still PD (Priority).
- 2026-11-11 10:00: BW1 link 2 (6978898) TIMEOUT at 47.5 h; link 3 (6978899) resumed cleanly mid-epoch (epoch 27 iter 4500,
  pax184), epoch 28 at 10:00, Remain 28 h -> BW1 ends ~2026-11-12 14:30 (inside link 3). Per-epoch train-loss offset vs the
  H200 twin, epochs 20-27: +0.016 +0.016 +0.012 +0.010 +0.016 +0.014 +0.017 +0.010 (consistently above after the sign changes
  at epochs 6-14) -> end-of-run held-out loss + probe decide. Saturation C cell (tt04s057): link 1 (7023678) TIMEOUT 01:30,
  link 2 (7023679) resumed cleanly (epoch 13 iter 3800), epoch 16/36 at 10:00, Remain 68 h -> ends ~2026-11-14 06:00 (link 3
  needed, link 4 spare); snapshots 4.6M and 6.1M present (decompositions at 0.07 and 0.04 for 6.1M onward still to run;
  batch them when the cell ends). WSD cell (7095586) epoch 2/18 on pax011, 1.44 s/iter, stable-phase rate 0.0008 confirmed,
  no errors; link 2 (7095587) PD on it.
- 2026-11-12 13:30 PI: CHINCHILLA-WITH-FLOOR vs SATURATING FORM compared on the 12 loss cells (chinchilla_vs_saturation.py,
  figure exp/probes/analysis/chinchilla_vs_saturation_2026-11-11.png, P5E_GRID_RESULTS.md block): the floor E is unidentified
  (rms flat for E in 0..3.5), one power law in D cannot make the C/4->C knee (successive-drop test: beta 0.04 then 1.07 on S
  held-out), the two forms differ only beyond C (S@4C held-out 4.34 vs 4.46). PI 2026-11-12: "lack of points and error bars"
  is the alternative reading -> LAUNCHED on the PI's call (all 1-GPU H200, submit_pretrain_1gpu.sbatch, RESUME=0):
  (a) seed repeats of the S fit points: P5E.Sc36.lr32-...-s1/s2/s3 = 7150260/7150261/7150262 (3.5 h each) and
  P5E.Sc12.lr32-...-s1/s2/s3 = 7150257/7150258/7150259 (10.5 h each); configs via the new SEED template token
  (gen_p05_configs.py, default 0 = every existing config byte-identical); the pacer probes their snapshots automatically
  (P5E.S prefix) -> per-tier error bars on train-log / held-out / probe. Combine with fit_compute_surface.py NOISE.
  (b) WSD cooldown BRANCH P5E.Sc2.lr8wsd.cd7 (7150255, spare link 7150256): resume=True weight=<WSD run>/model/epoch_7.pth
  (step 60,620 = 2.91M images, full optimizer + scheduler state; the WSDLR lambda takes its phases from the NEW config, so
  last_epoch 60,620 = the new stable_end -> cooldown starts on the first step; CPU check: lr 7.96e-4 at 60,621, 8e-9 at
  95,260), 34,640-step cooldown to epoch 11 (95,260 steps = 4.57M images; the main run's cooldown is 32,000 steps from
  123,880 = 5.95M, a 2.04x doubling at the cooldown start). Snapshots 64,000 / 80,000 / 95,260. VERDICT: cooled-down
  loss (train-log tail + pretext_val_loss.py held-out) and H(q) of the branch end vs the main run's end (155,880):
  power law (Chinchilla beta 0.4-0.6) predicts -0.07..-0.10 per doubling, the saturating form < 0.02. ~14 h once it
  starts. Also queued: analysis array 7150166 (12 tasks: tt04s057 C-cell 7.68M/9.2M at both reads + all 8 WSD snapshots at
  0.07) -> then regenerate plot_hq_kl_vs_images.py (WSD cell added as kind "wsd", dotted pentagons).
- 2026-11-12 16:00 BW1 CROSS-ARCH VERDICT (P5E.Sc1.lr8BW1, S at C on ONE B200 in the cu128 container, 36 epochs, job chain
  6978897-99, COMPLETED 2026-11-12 14:06) vs the 4x H200 cell P5E.Sc1.lr8 (same seed 0, same config): B200 = H200 WITHIN
  NOISE on every axis. Held-out pretext_val_loss.py (5000 events, eval mode): 4.5118 vs 4.5232 (-0.011; an LR factor of 2
  moves this axis by 0.026). Train-log last-4-epoch mean 4.1053 vs 4.1057 (-0.0004; single epochs differ by up to 0.018 in
  either sign, epochs 28-36). End-snapshot decomposition (pretext_loss_by_class.py, 0.07, n_points-weighted over the three
  terms): H(q) 3.656 / KL 0.911 / loss 4.567 vs 3.674 / 0.896 / 4.570; at 9.2M images 3.679 / 0.979 / 4.658 vs 3.657 /
  0.969 / 4.626 -> |dH| <= 0.02, the same size as the H200 trajectory's own snapshot-to-snapshot wiggle (3.643 -> 3.674 ->
  3.675 across 10.75M-13.8M). Probe ladder (15 snapshots 24k..13.8M, final_mIoU, head_last): B200 - H200 = +0.0009 +0.0006
  +0.0003 +0.0032 +0.0011 +0.0026 +0.0043 +0.0026 -0.0029 -0.0025 -0.0025 +0.0010 +0.0003 +0.0013 +0.0012 (mean +0.0008,
  paired-bootstrap SE 0.0013; 13.8M: 0.6074 vs 0.6062); final 14.96M probe (7150794, done 2026-11-13 01:12) 0.6073 vs 0.6061 (+0.0012): 16 of 16 snapshots agree.
  Analysis array 7150864 (3 tasks, no tracebacks). CONSEQUENCE: 1-GPU B200 cells ARE fit-comparable with the H200 grid at
  S/batch 48 (the PI's cross-arch study is done for this config; the 1-GPU vs 4-GPU difference is covered by the same
  pair). Caveat: one pair, same seed -> the residual differences (nondeterministic kernels + arch) are at or below the
  assumed seed noise; the seed repeats (7150257-62) will put a measured SD next to them. Blocks: memory
  pretraining-stays-on-h200.md updated; P5E_GRID_RESULTS.md block "Blackwell cross-arch verdict".
- 2026-11-13 01:30 SEED REPEATS RESULT (C/36 s1-s3 7150260-62 DONE 2026-11-12 ~17:00-19:00, C/12 s1-s2 7150257-58 DONE
  00:28; s3 7150259 running to ~04:00; held-out array 7161654 DONE 01:20, no tracebacks): held-out SD 0.016 (C/36, n=4) /
  0.025 (C/12, n=3), train-log SD 0.021 / 0.009; fit cells s0 sit -0.9 SD (C/36) and +1.1 SD (C/12) off the seed means.
  Refit with seed means: Chinchilla beta 0.43->0.46, saturating R* 9.0->8.6 ep (held-out), early drops become a clean
  power law (beta 0.23) and the C/4->C step still needs beta ~0.9 -> the knee is NOT seed noise (0.18 nats vs 0.02 SD).
  fit_compute_surface.py NOISE loss 0.01 -> 0.02 (MC error bars only). Table + refit in P5E_GRID_RESULTS.md "Seed repeats
  RESULT". Probe SD pending (pacer probing seed snapshots). Main WSD run link 2 (7095587) resumed mid-epoch 14 at 00:02.
- 2026-11-13 03:05 C/12 s3 (7150259) DONE 02:36, held-out 4.8913 / train-log tail 4.4813 -> C/12 n=4: held-out mean 4.9176 SD 0.027
  (s0 +1.4 SD, highest of four), train-log 4.4789 SD 0.007. Refit with seed means unchanged in substance (held-out beta 0.27
  early, 0.86 late). Tables in P5E_GRID_RESULTS.md updated. pacer.conf PROBE_FIRST = seed cells (final snapshots first).
- 2026-11-13 04:10 WSD COOLDOWN BRANCH RESULT (7150255 DONE 03:37, 14.1 h; analyses 7162646): cooled S at 4.57M held-out
  4.5455 (law 4.585-4.610, S9 at 3.74M 4.615), train-log tail 4.187 (law 4.156-4.185), H(q)/KL 3.767/0.857 (= cosine S-at-C
  3.764 at 4.61M unannealed). Constant-LR train-loss slope in the main run: -0.083/doubling (2.9M->4.6M) then -0.036/doubling
  (4.6M->5.95M); cooldown worth -0.107 at 4.57M. Verdict pending the main run's cooled end at 7.48M (7095587, ~15:00):
  drop from 4.5455 < 0.04 = saturation faster than both fits, ~0.075 = law holds. Block in P5E_GRID_RESULTS.md; figure
  hq_kl_vs_images_2026-11-13.png. GOTCHA: resume=True runs don't dump config.py (defaults.py) -> write it with
  Config.fromfile(<generated config>).dump(<run dir>/config.py) in the container before pretext_val_loss.py /
  pretext_loss_by_class.py (array 7162636 failed on this; 7162646 OK). CORRECTION to a 03:40 verbal note: S at C/4 (S9)
  train-log is 4.1832 (4.339 is XS at C/4), so the branch is NOT 0.15 below S9 on train-log; it is +0.004.
- 2026-11-13 15:30 WSD MAIN RUN RESULT (7095587 COMPLETED 15:15; analyses 7193174): cooled S at 7.48M held-out 4.5031 (law
  4.533/4.512; cosine C cell at 14.96M 4.497-4.523 -> equal at HALF the images), train-log tail 4.1288 (on the Chinchilla law),
  H(q)/KL 3.709/0.861 (cosine at 7.68M 3.672/0.970: H(q) schedule-independent, gain all KL). Branch->end -0.060/doubling vs law
  -0.075 vs cosine S line -0.049: same late slope as cosine, constant -0.06 offset -> the knee is NOT a cosine-schedule artefact.
  Probes: WSD lead +0.03..0.07 below 1M images shrinks to +0.002 by 4.6-6.1M; cooled branch 0.5750 vs uncooled main 0.5803 at
  4.6M (cooldown: loss -0.107, probe -0.005). Final 7.48M probe running (7193135). Block "WSD main run RESULT" in
  P5E_GRID_RESULTS.md; hq_kl_vs_images_2026-11-13.png regenerated.
- 2026-11-13 15:10 GRADIENT ACCUMULATION = STEPS-VS-IMAGES TEST (PI): batch 192 would change points per prototype (Sinkhorn is
  global over the batch), so the test is 4 x 48 accumulation. Sonata hooks + WeightDecaySchedular now tick per optimizer step
  (commit 4e536ad; before: EMA 4x per step, schedules ending at 1/4 run); unit test test_grad_accum_hooks.py PASS (A=1 identical,
  A=4). Six ga4 configs drafted (Sc4 lr16/lr32/lr64, Sc4 lr32 m976, Sc1 lr16/lr32), launch = PI. Pending link 7035138 HELD
  (scontrol hold) during the edit; GPU smoke 7193058 (+resume 7193059) on the Sc4.lr32ga4 config -> release after it passes.
- 2026-11-13 16:30 GRADIENT ACCUMULATION VERIFIED on GPU (smoke 7193058 fresh 35 min + 7193059 resume 25 min, one B200,
  config pretrain-sonata-p5e-sc4-lr32-ga4-mc-lm-416k.py, run dir sonata/p5e/_smoke_ga4_Sc4.lr32ga4 = deletable): no tracebacks;
  TensorBoard params/lr steps every 4 micro-batches (1504/1508/1512...), params/momentum|teacher_temp|wd|mask_ratio n = 367 for
  1,464 micro-batches (link 1) and resume from micro-batch 1500 continues at optimizer step 376 (WD log "WD at step 375:
  0.040146", continuous with link 1); snapshots at the image anchors (iter 500/1000/2000 = 24k/48k/96k images); peak memory
  42-46 GB (= the batch-48 cells' per-step footprint); 1.38 s per micro-batch on B200 -> the C/4 ga4 cells take ~30 h on a
  B200 (~60 h on an H200), the C-images ga4 cells ~120 h / ~240 h (3 / 5+ chain links). Loss per IMAGE is behind S9 early
  (iter 2500: 6.85 vs 5.47) while per optimizer STEP it is ahead (500 steps: 7.14 vs S9's 7.55 at 500 steps) -- the
  steps-vs-images question itself, as expected in the warm-up. Held link 7035138 RELEASED 16:30. Launch of the ga4 cells = PI.
- 2026-11-13 16:45 C/4 GRADIENT-ACCUMULATION PILOTS LAUNCHED (PI: "run the C/4 pilots first, in order to make sure the C is
  correct"): P5E.Sc4.lr16ga4 7199569/70, Sc4.lr32ga4 7199571/72, Sc4.lr64ga4 7199573/74, Sc4.lr32ga4m976 7199575/76 (two
  afterany links each, 1 GPU on gpu|blackwell, submit_pretrain_1gpu.sbatch, RESUME=0 then 1; ~30 h on B200 / ~60 h on H200).
  Reference = S9 (C/4 cosine, lr16, batch 48: held-out 4.615, train-log 4.1832, probe 0.5562, H(q)/KL 3.866/...). Decide the
  LR (sqrt scaling predicts lr32) and the momentum convention for the C-images cells (Sc1.lr16ga4 / lr32ga4 drafted, not
  launched). Compare on held-out (pretext_val_loss.py), train-log tail, H(q)/KL and probe at matched IMAGES; the pacer probes
  P5E.S* snapshots automatically. The 0.07/0.1 temperatures are unchanged, so the loss IS comparable to S9.
- 2026-11-14 00:03 WSD 7.48M PROBE (7193135) DONE: 0.5995 vs cosine Sc1.lr8 0.5991 at 7.68M -> the cooled WSD end is on the
  cosine probe curve at matched images (block updated). Seed-cell final-snapshot probes all done: C/36 lr32 s0-s3
  0.4239/0.4199/0.4246/0.4258 (SD 0.0026), C/12 lr32 0.4823/0.4819/0.4855/0.4691 (SD 0.0074) -> probe seed SD 0.003-0.007
  (table in the seed RESULT block; NOISE probe 0.005 unchanged).
- 2026-11-14 06:18 FULL-C TEMPERATURE CELL COMPLETE (P5E.Sc1.lr8tt04s057, 7023680 link 3, 125 h; link 4 7035138 exited in 23 s).
  Final probe (7214663) 0.6137 vs Sc1.lr8 0.6061: gain +0.0076 at C after +0.024 (C/12) and +0.015 (C/4); ladder flat from
  9.2M like the uniform cell -> temperature lifts the plateau by a shrinking offset and does NOT move the knee (block
  "Full-C temperature cell COMPLETE"). Analyses (held-out native + H(q)/KL at native and 0.07 for 10.75M/12.29M/13.82M/14.96M):
  array 7220150, cmds_tt04s057_final_2026-11-14.txt, submitted 15:50.
- 2026-11-14 13:28 host allocation 7088985 TIMEOUT (background watchers died); new host 7220089 (pax077, 4 d) from 15:43.
  The pacer re-submitted itself (7216846 from 10:18, 994 probes). Watchers restarted for array 7220150 and the pilot chains.
- 2026-11-14 15:50 GA4 PILOTS INTERIM (epoch 7/9, 2.88M images, end ~23:00 inside link 1): loss per image behind S9 by
  0.08-0.16 nats, LR order monotone (lr64 best); m976 probe ON the S9 curve at 1.54M/2.30M (0.5191/0.5464 vs 0.5200/0.5450)
  while the 0.994 cells are 0.02-0.04 below -> EMA horizon in images sets the probe at matched images (block interim table).
- 2026-11-14 16:15 tt04s057 FINAL ANALYSES DONE (array 7220150, 9/9 COMPLETED, ~7 min each on A100): held-out native 3.670;
  H(q) flat from 9.2M at both read-out temperatures (0.07: 4.683 -> 4.680; 0.04: 2.358 -> 2.321) like the uniform cell -> the
  temperature recipe does not move the knee (table in the block "Full-C temperature cell COMPLETE"); figure
  hq_kl_vs_images_2026-11-14.png regenerated and sent. Temperature axis CLOSED at S on all three tiers.
- 2026-11-15 00:30 C/4 GA4 PILOTS RESULT (all 8 links COMPLETED 2026-11-14 22:50-23:37; analyses 7232211 12/12): held-out
  lr16/32/64 ga4 4.770/4.749/4.703, m976 4.634 vs S9 4.615; train-log 4.368/4.313/4.271/4.253 vs 4.183; probe 3.07M
  0.5161/0.5227/0.5358/0.5566 vs 0.5562; H(q) 4.145/4.096/4.054/3.954 vs 3.850 with KL LOWER (0.63-0.74 vs 0.787).
  Readings: loss mostly follows images (0.994 cells 75-85 % of the way from the steps to the images prediction, m976 within
  1 seed SD of S9); the residual is all H(q) (less sharpening at 4x fewer steps); the teacher horizon in images sets the
  probe (m976 = S9 at every anchor); LR bracket monotone to lr64 (sqrt co-scaling wrong); momentum convention matters more
  than LR. Block "C/4 gradient-accumulation pilots RESULT". C-images cells: use m976 at lr >= lr64 = PI call, NOT launched.
- 2026-11-15 08:29 DOS STUDY STARTED (PI: sweep LR and batch on small cells with the DOS objective, then an optimal
  DOS run at C to see if the knee is reduced; WSD instead of cosine so the run can be continued and branched). Plan:
  lartpc/pretraining_studies/DOS_STUDY_PLAN_2026-11-15.md. Mechanics (default-identical): WSDLR(stable_end=),
  WeightDecaySchedular(cooldown_start=), StopAtIter hook, Sonata(momentum_cooldown_start=); unit test
  test_wsd_branch.py PASSES (container). Generator: _dosw_cell / _dosw_branch, token HOOKS_EXTRA; 13 configs (4 main
  + 9 branches), 146 existing configs byte-identical. PHASE 1 LAUNCHED: P5E.Sc12.lr16dosw 7240814, lr32dosw 7240815,
  lr64dosw 7240816, lr128dosw 7240817 (1 GPU gpu|blackwell, 24 h limit, 3 epochs stable, no cooldown). Branches
  (.cd1 at epoch_1.pth, 1,732 steps; .cd3 at epoch_3.pth, 5,196; lr32 .cd3L 12,990) are submitted by a watcher once
  the checkpoints exist and the branch smoke (7240818: uniform WSD epoch_1 + stable_end/cooldown_start/StopAtIter,
  200-step cooldown, run dir sonata/p5e/_smoke_wsdbranch, deleted 2026-11-15 on PI call) has passed. Read-outs: cooled held-out +
  decomposition on the branch snapshots; probes/LDA via the pacer (uncooled epoch snapshots + branch snapshot).
- 2026-11-15 08:40 WSD BRANCH SMOKE PASSED (7240818, 6 min on H200, started with the main cells at 08:29): resume of the uniform WSD
  epoch_1.pth under a branch config -> WD at step 8660 = 0.04, LR 0.00074 -> 0 (1-sqrt over 200 steps), momentum 0.994 -> 1.0,
  WD 0.04 -> 0.2, teacher temp / mask ratio constant, StopAtIter saved snapshot_iter0008860_img425280.pth + model_last and
  stopped before after_epoch; no tracebacks. Branch mechanics are GO; the phase-1 branch watcher released (smoke_ok).
  Run dir sonata/p5e/_smoke_wsdbranch, config configs/lartpc/p05/_smoke_wsdbranch.py and the job logs were deleted 2026-11-15 09:45 (PI call).
- 2026-11-16 01:30 DOS PHASE 1 RESULT (P5E_GRID_RESULTS.md block 'DOS study phase 1 RESULT'): probe optimum lr32 at C/36 -> lr16 at
  C/12 (0.572 cooled, unbracketed below; lr64/lr128 probes fall with training); cooled held-out monotone to lr128 at C/36 (+0.08)
  but flat within seed noise at C/12 -> the high-LR loss gain is target concentration (fewer effective prototypes, steeper Zipf),
  a step-clock effect; eff. prototypes ~2950 -> ~1950 C/36 -> C/12 for every LR. 20 % cooldown = 50 % (cd3L). WSD stable+branch
  reproduces cosine lr32dos. PI 2026-11-16: P5E.Sc12.lr8dosw launched (7251371, B200, 00:56; watcher submits cd1/cd3 and writes
  the branch config.py); phase 2 (batch sweep) waits for the lr8 cd1 probe (~07:00), base lr16 unless lr8 wins at C/36.
  Write-up framing agreed in discussion: probe/LDA as the primary law, loss law within a fixed (probe-selected) recipe, one
  panel showing loss-optimal vs probe-optimal LR diverging at C/36 and converging at C/12.
  Branch run dirs (resume=True) get no config.py from the trainer: written by hand for the 9 lr16-lr128 branches; durable
  fix in default_config_parser (dump when config.py is absent) pending a window with no job starting.
- 2026-11-16 09:24 DOS PHASE 2 LAUNCHED (PI): batch sweep at base lr16, 7 one-GPU cells P5E.Sc12.{b24lr11,b24lr8,b96lr23,b96lr32,
  b96lr32m994,b192lr32,b192lr64}dosw (7255482-88, 10-12 h each) + cd1/cd3 branches via watcher. lr8dosw (7251371) bracketed the
  probe optimum from below at both tiers (cd1 0.540 vs lr16 0.551 / lr32 0.554; C/12 lr8 < lr16 at every snapshot); its cd3
  branch follows epoch 3 (~09:50). Read-outs when the branches land: cooled held-out + decomposition (cmdfile per batch), probes
  via pacer; compare the three batch sizes at matched images on probe / occupancy, and the batch-96 momentum control vs 0.988.
  ga=2 branch (b192 cd1) is the first gradient-accumulation cooldown branch: check its log (LR / momentum / WD at stable_end, stop
  at loader iter 5196) before trusting the b192 points.
- 2026-11-16 09:55 QOS CPU CAP: QOS normal also caps cpu=250 per user. Seven 1-GPU cells x 26 CPUs (182) + 3 pacer probes x 16 + pacer
  + host job = 235 -> the lr8dosw.cd3 branch (7255747) and new probes pended on QOSMaxCpuPerUserLimit. Fix: branch jobs now ask
  --cpus-per-task=14 with num_worker=12 (data time is 1 % of the step); 7255747 updated in place to 14 CPUs (num_worker 24 on 14
  cores, harmless). Phase-2 watcher restarted with the 14-CPU submission. Probes (16 CPUs) still queue behind the cells.
- 2026-11-16 21:45 DOS PHASE 2 INTERIM: all 7 cells + 14 branches done/submitted (watcher), ga=2 cooldown branch verified, held-out
  array 7271889 done. Momentum control (b96 @0.994) +0.25 cooled held-out at C/36, all H(q) -> momentum 0.994^(B/48) confirmed; C/36
  cooled loss prefers the higher LR of every pair and rises with batch at fixed LR (step-clock concentration), flat at C/12 (b96 = b48).
  Probe: b192 (2x96 GA) -0.011 at C/36, = lr16 at C/12; b24/b96 probe ladders overnight; cd3 analysis for b24/b192 auto-submits.
  Block 'DOS study phase 2 INTERIM' in P5E_GRID_RESULTS.md; lr8 cd3 cooled 3.190 (+0.033 vs lr16).
- 2026-11-17 12:20 DOS PHASE 2 RESULT (probe axis): cooled probe at 1.50M batch-independent 24..192 (0.5725-0.5736), -0.007 at batch
  192 at 499k; no rare-class effect of the Sinkhorn population; LR per image drifts down with compute at every batch (lr8 = lr16 at C/12);
  momentum control (2x teacher horizon) leads the uncooled 1.25M probe by +0.010 despite +0.04 loss -> EMA horizon = phase-3 knob #1,
  cooled m994 probes pending. INCIDENT: 67-char branch run ids broke wandb.init -> pacer requeued 2 probes ~180x overnight and starved
  the b24 ladders; fixed (train.py tag[:64], 50035e9). Keep run ids <= 64 chars or the probe fails at start.
- 2026-11-17 15:00 DOS PHASE 2 COMPLETE (readings 10-11 in the results block): momentum control cooled probes cd1 0.5359 (-0.015 vs
  twin) / cd3 0.5799 (+0.008, best cooled probe of the study): 2x teacher horizon costs early in the local classes and pays late in
  pion / gamma / michel, fast cells regress in pion after 416k -> EMA horizon = phase-3 knob #1, read at C/12 cooled, scale with run
  length for the C run. Feature rank does not carry it (slow teacher: lower rank, higher LDA) -> read on probe / LDA / prototype MI.
  Running: pacer + b24 uncooled ladders only. Phase 3 drafts wait for the PI.
- 2026-11-17 16:05 DOS PHASE 3 LAUNCHED (PI): 7307213-16 = P5E.Sc12.{lr16m997,lr16m9985,lr16a10,lr16a16}dosw (EMA horizon x2 / x4,
  Zipf alpha 1.0 / 1.6; batch 48, lr16, 1 GPU each on blackwell, ~9 h); cd1 / cd3 branches follow by watcher; probes by the pacer
  (PROBE_FIRST). Long-range pretext ideas TABLED: LONG_RANGE_PRETEXT_NOTES_2026-11-17.md. Phase 4 (C run) recipe in the plan file
  waits on 3a (momentum) and the PI's launch call; LR for C = lr8 (drift), lr4 hedge.
- 2026-11-18 01:35 DOS PHASE 3 INTERIM: main cells + cd1 branches done, cd3 branches running (~03:30). cd1 cooled probes: horizon x2
  -0.013, x4 -0.029 at C/36 (early cost as predicted); alpha 1.0 / 1.6 = null at C/36. Uncooled 831k: x2 at batch 48 LEADS (0.5692 vs
  0.5632). Decision = cd3 cooled probes (mid-morning). Held-out: cd1 array 7323786; cd3 array submitted by waiter when branches end.
- 2026-11-18 07:30 DOS PHASE 3 RESULT: cooled C/12 probe horizon x2 0.5817 / x4 0.5798 vs base 0.5718 (x2 = x4, both best of the study;
  x4 still climbing, early cost scales with horizon); x2 at batch 48 = batch-96 control on every axis (horizon-in-images exact). Zipf
  alpha 1.0 / 1.6 null on the probe (effP 3003 / 1112) -> alpha stays 1.3. PHASE 4 DRAFTED, NOT launched (PI call): continuations of the
  two horizon cells to epoch 9 (+cd9) and fresh C runs P5E.Sc1.lr8m{9985,997}dosw (36 epochs, lr8, batch 48, cd9/cd18/cd36); recommended
  = continuations + the 0.9985 C run. Running: pacer, a16 uncooled ladder probes, LDA array 7332237. Phase 3 is COMPLETE.

- 2026-11-18 10:45 DOS PHASE 4 (a) LAUNCHED (PI) + MULTI-GPU TIMING. Continuations P5E.Sc12.lr16m997dosw (7343607) and
  lr16m9985dosw (7343608) from model/epoch_3.pth to epoch 9 (C/4) with the committed -e9 configs (same run dir), 1 B200 each
  (pax184), resumed at epoch 4/9 within 2 min at ~1.3 s/it -> done ~2026-11-19 05:30. cd9 cooldown branches 7343622 / 7343629
  queued with `sbatch --dependency=afterok:<continuation>` (branch config.py written by dump_run_config.py), so they run without a
  live session; a FAILED parent leaves its branch PENDING (Dependency) -> resubmit by hand. PI question "would more GPUs help?":
  timed the drafted DOS C config (pretrain-sonata-p5e-sc1-lr8m9985dosw) on B200, 45-min tests 7343299 (4 GPU) / 7343300 (2 GPU),
  cancelled after ~1,200 / 800 iters, scratch dirs removed: 1x 1.316 s/it (51 GB) / 2x 0.877 (20 GB per GPU) / 4x 0.615 (11 GB per
  GPU) -> 4 GPUs give 2.1x wall speed for 1.9x GPU-hours; DDP is exact for DOS (softmap target + loss per cloud, mean over clouds,
  prototypes/teacher identical on every rank). C run = 311,760 steps: 114 h (3 links) / 76 h (2) / 53 h (2; partition limit 2 days).
  LDA array 7332237 DONE, addendum in the phase-3 RESULT block: LDA orders cells like the probe, x4 ahead of x2 at C/12 on LDA
  (0.5265 / 0.5208) where the probe ties them; rank runs the other way. NEXT = PI: phase 4 (b) C run (recommended
  P5E.Sc1.lr8m9985dosw on 4 B200 via NGPU=4 --gres=gpu:4 on submit_pretrain_1gpu.sbatch, 2 chain links). Running: pacer, probes,
  continuations; host allocation ends 2026-11-18 15:43.
- 2026-11-18 11:00 DOS PHASE 4 BATCH-192 TEST + CONDITIONAL C RUN (PI). Test cell P5E.Sc12.b192lr32m994dosw (7344029, 4 B200
  DDP, total batch 192, lr 3.2e-3 sqrt rule, momentum 0.994 = x4 horizon in images, 3 epochs ~2.5 h) with cd3 (7344030) / cd1
  (7344033) branches as SLURM dependencies and held-out analyses after them. Decider job 7344061 (dosw_b192_decider.sbatch):
  if the cooled cd3 probe >= 0.5770 it launches the C run P5E.Sc1.b192lr16m994dosw on 4 B200 (lr 1.6e-3, momentum 0.994,
  77,940 steps ~30 h, 2 links afternotok) and its cd9/cd18/cd36 branches as checkpoints appear; otherwise it writes
  dosw_b192_decision.txt and stops. Verdict expected ~16:00-16:30 (after the host allocation ends at 15:43). Details in the DOS
  plan log. Continuations 7343607/8 running beside it (node pax184 fully allocated: 4+1+1 GPUs).
- 2026-11-18 18:30 DOS BATCH-192 TEST PASSED (cooled cd3 probe 0.5773 >= 0.5770; per-class = the batch-48 x4 cell within 0.006)
  and the batch-192 DOS C RUN P5E.Sc1.b192lr16m994dosw LAUNCHED on 4 B200 (link 1 7356235 running, link 2 7356236 afternotok,
  ~32 h; cd9/cd18/cd36 branches by the watcher job in branches-only mode, ids in probe_orchestration/dosw_b192_decision.txt).
  The decider 7344061 had written PASS at 16:55 but its sbatch calls failed on an option-string bug (fixed), so the launch was
  done by hand at the session restart. Continuations 7343607/8 at epoch ~8/9 (done ~05:30), cd9 branches pending on them.
