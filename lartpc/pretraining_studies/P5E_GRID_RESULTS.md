# P5E scaling grid — results table (updated 2026-10-12)

Frozen linear-probe protocol (`label_version=precomplete`, A100, 1 epoch,
lr 1e-3); "probe" = best val mIoU of the probe at the run's final snapshot
(single seed; neighbouring cells differ by ~0.01, bootstrap CI pending).
"loss" = epoch-mean Sonata train loss of the last epoch. Supervised ceiling
P05A.1 = 0.858. Images: 1 image = 1 crop; full C = 36 epochs x 415,680 =
14.96M (last snapshot 13.82M); C/4 = 9 epochs = 3.07M with its own
OneCycle schedule. Width S=(16..160) 14.3M params, M=(24..256) 28.1M,
L=(48..512) 98.4M (as logged, Sonata student+teacher).

## Full compute C, lr 2e-4

| cell | width | unique files | probe @13.8M | probe @3.07M (mid-schedule) | loss |
|---|---|---|---|---|---|
| P5E.L0 | L | 416k | **0.678** | 0.620 | 3.85 |
| P5E.M1 | M | 416k | 0.609 | 0.538 | 4.01 |
| P5E.M2 | M | 104k | 0.607 | 0.536 | 4.02 |
| P5E.S1 | S | 416k | 0.563 | 0.498 | 4.10 |
| P5E.S2 | S | 104k | 0.572 | 0.511 | 4.10 |
| P5E.S3 | S | 26k | 0.566 | 0.502 | 4.08 |
| P5E.S4 | S | 6.5k | 0.539 | 0.476 | 4.10 |

## C/4 tier (own 9-epoch schedule), 416k files

| cell | width | lr | probe @3.07M | loss |
|---|---|---|---|---|
| P5E.L1 | L | 2e-4 | **0.609** | 4.14 |
| P5E.M3 | M | 2e-4 | 0.543 | 4.26 |
| P5E.S6 | S | 1e-4 | 0.445 | 4.66 |
| P5E.S5 | S | 2e-4 | 0.481 | 4.40 |
| P5E.S7 | S | 4e-4 | 0.529 | 4.24 |
| P5E.S8 | S | 8e-4 | 0.546 | 4.25 |
| P5E.S9 | S | 1.6e-3 | **0.562** | **4.18** |
| P5E.S10 | S | 3.2e-3 | 0.554 | 4.21 |
| P5E.S11 | S | 6.4e-3 | held, not run | |
| P5E.M4 | M | muP from S base (1.6e-3) | **0.578** | **4.11** |
| P5E.L2 | L | muP from S base (1.6e-3) | 0.598 | **4.04** |
| P5E.M5 | M | muP, base 0.8e-3 | done 2026-10-16, probes pending (bracket) | 4.15 |
| P5E.S9P | S | 1.6e-3, label_version=precomplete | queued 2026-10-16 (data-version replicate of S9; see B200_MIXING_TEST_PLAN.md T0) | |
| P5E.M6 | M | muP, base 3.2e-3 | queued 2026-10-15 (bracket) | |
| P5E.L3 | L | muP, base 0.8e-3 | queued 2026-10-15 (bracket) | |
| P5E.L4 | L | muP, base 0.4e-3 | queued 2026-10-15 (bracket) | |
| P5E.L2a | L | muP, base 1.6e-3, SP attention scale | config only, not queued | |

## P5A (older composition: drop_cosmics off; L width; paused on Isambard 2026-07-21)

Mid-schedule snapshots at 3.07M images of full-C schedules; not comparable
to the C/4 tier (different composition, un-annealed schedule).

| cell | data | unique files | progress | probe @3.07M |
|---|---|---|---|---|
| P5A.1m | MC | 104k | 42/144 ep | 0.555 |
| P5A.1e | EXTBNB | 104k | 41/144 ep | 0.552 |
| P5A.2m | MC | 26k | 170/576 ep | 0.557 |
| P5A.2e | EXTBNB | 26k | 167/576 ep | 0.554 |
| P5A.3m | MC | 6.5k | 671/2304 ep | 0.554 |
| P5A.3e | EXTBNB | 6.5k | 668/2304 ep | 0.554 |

## Reading

- Width dominates at fixed lr 2e-4: S 0.563 < M 0.609 < L 0.678 (full C);
  S 0.481 < M 0.543 < L 0.609 (C/4). The C/4 -> C gain is ~0.07 at every
  width.
- Unique-file count barely matters down to 26k (S: 0.563/0.572/0.566;
  M: 0.609/0.607); only 6.5k drops (0.539). Same in P5A.
- The fixed lr is the confound: S tuned (1.6e-3) reaches 0.562 at C/4,
  i.e. the untuned C/4 width gap S->L (0.128) shrinks to 0.047, and tuned
  S at C/4 matches untuned S at full C (0.563). M and L have not been
  LR-tuned; L's 2e-4 is likely also below its optimum (SP predicts the S
  optimum at ~4x L's, observed >= 8x), so no width-scaling fit should be
  made from the 2e-4 column alone. Next: muP demonstration / L C/4 at
  4e-4 (see STATUS_AND_HANDOFF.md 2026-10-12 note).
- **muP gate at M passed (2026-10-13).** M4 (relative muP, S base rate
  1.6e-3 transferred, nothing re-tuned) probes 0.578 at 3.07M vs M3 0.543
  (+0.035) and vs tuned S9 0.562 (+0.016); epoch-9 loss 4.11 vs M3 4.26
  and L1 4.14. M4 leads M3 at every snapshot (24k: 0.290 vs 0.266; 768k:
  0.495 vs 0.451; 1.54M: 0.548 vs 0.505) and leads S9 from 384k on.
  Per-class gains are largest for proton (+0.063), michel (+0.067) and
  gamma (+0.043). The SP ordering inversion (tuned S > untuned M at C/4)
  is gone: at C/4 the tuned column reads S 0.562 < M 0.578 < L2 (pending).
- L2 (same recipe at L) is ahead of L1 at every snapshot so far (24k
  0.316/0.312, 192k 0.414/0.383, 384k 0.473/0.434, 768k 0.518/0.504) with
  loss 4.39 vs 4.52 at epoch 3. Final at ~3.07M expected 2026-10-14.
- **muP gate at L is mixed (2026-10-14).** L2 final: loss 4.04 (L1 4.14,
  the best loss of any C/4 cell) but probe 0.598 vs L1 0.609 (-0.010,
  every class 0.004-0.018 lower). L2 led L1 through 768k (0.518 vs 0.504),
  tied at 1.54M (0.570/0.570), then fell behind (2.30M 0.591/0.601). This
  "lead early, lose late" shape is the same as S10 (3.2e-3) vs S9
  (1.6e-3), i.e. the signature of a rate above the probe optimum. L is
  also the only width where the relative rule changes the attention scale
  (0.177 vs SP 0.25, head_dim 8 -> 16), so the attention rule is a
  second candidate. Loss and probe disagree at L: the self-distillation
  loss keeps improving while the frozen-feature probe does not. The
  0.010 gap is single-seed and of the same size as the S-sweep
  neighbour gaps, so a paired bootstrap CI on the saved heads is the
  first thing to compute before any new L cell.
- **Paired event-level bootstrap (2026-10-14, `exp/probes/analysis/bootstrap/c4_mup_gate_seed0.md`).**
  The four 3.07M heads were re-evaluated on identical val crops (eval
  seed 0; 5,000 events, 37.1M points) and bootstrapped over events
  (B=5000): L1 0.605 [0.596,0.613], L2 0.594 [0.585,0.603], M3 0.539
  [0.531,0.547], M4 0.573 [0.564,0.581] (marginal SE 0.0045). Paired
  differences on the same event draws (SE 0.0013, zero sign flips in
  5,000 draws for every pair): L2-L1 = -0.011 [-0.014,-0.008], M4-M3 =
  +0.034 [+0.031,+0.036], L1-M4 = +0.032, L2-M4 = +0.021. L2 is below L1
  in 7 of 8 classes with CIs excluding zero (led is the exception). So
  the L deficit is NOT validation-sampling noise; what remains untested
  is probe-fit and pretraining-seed variance.
- Protocol note found on the way: `head_best == head_last` for all four
  probes (CheckpointSaver tracks the best metric only at epoch end), so
  the harvested `best_mIoU` column (max over ~65 mid-epoch evals, each
  on freshly random crops) carries a selection bias of +0.007 to +0.010
  relative to `final_mIoU` (L1 0.6085/0.6014, L2 0.5984/0.5901, M3
  0.5425/0.5342, M4 0.5775/0.5678). The bias is near-uniform so the
  table orderings stand, but `final_mIoU` (the saved head) is the
  unbiased statistic and should be the one quoted in write-ups.

## Parameter counts (measured 2026-10-15, student branch)

| width | enc_channels | backbone | DINO head | student total (= "params" in train logs) |
|---|---|---|---|---|
| XS (not run) | (8,16,32,64,80), head_dim 8 | 2.43M | 3.88M | 6.3M |
| S | (16,32,64,128,160), head_dim 8 | 9.68M | 4.60M | 14.3M |
| M | (24,48,96,192,256), head_dim 8 | 22.71M | 5.39M | 28.1M |
| L | (48,96,192,384,512), head_dim 16 | 90.75M | 7.61M | 98.4M |

Use the backbone column as N in any scaling fit (the head is fixed-size
apart from its input layer). Per-iteration time at C/4 on 4xH200 (48
crops/iter, late in training): S 0.67 s, M 0.78 s, L 1.09 s, with
dataloader wait <= 0.05 s -- a ~0.6 s/iter floor independent of width, so
an XS cell would cost ~14 h vs S's 15 h.
