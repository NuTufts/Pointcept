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
| P5E.S11 | S | 6.4e-3 | 0.5335 final (best 0.5393) | 4.288 |
| P5E.M4 | M | muP from S base (1.6e-3) | **0.578** | **4.11** |
| P5E.L2 | L | muP from S base (1.6e-3) | 0.598 | **4.04** |
| P5E.M5 | M | muP, base 0.8e-3 | 0.5572 final (best 0.5657) | 4.152 |
| P5E.S9P | S | 1.6e-3, label_version=precomplete | 0.5525 final (best 0.5575); S9 final 0.5562 | 4.121 (S9 4.183) |
| P5E.M6 | M | muP, base 3.2e-3 | 0.5626 final (best 0.5710) | 4.129 |
| P5E.L3 | L | muP, base 0.8e-3 | 0.5771 final (best 0.5867) | 4.079 |
| P5E.L4 | L | muP, base 0.4e-3 | 0.5599 final (best 0.5685) | 4.165 |
| P5E.L2a | L | muP, base 1.6e-3, SP attention scale | DONE 2026-10-22 (link 1 TIMEOUT at 24 h, link 2 waited 2 d for an H200 node): final loss 4.041 vs L2 4.043 (attention rule has no loss effect); probe 3072k 0.5960 vs L2 0.5901, paired +0.0056 [+0.0039,+0.0073] -> the 1/d rule costs probe, not loss | |
| P5E.L5 | L | muP, base 3.2e-3 | DONE 2026-10-22: final loss 4.068 vs L2 4.043 -> L loss minimum bracketed, interior at 1.6e-3; probe 3072k 0.5944, paired vs L2 +0.0044 [+0.0025,+0.0063] (probe prefers the higher rate despite the worse loss) | |
| P5E.L6 | L fixed-heads: ch (48,96,192,384,480) = 3x S, heads (2,4,8,16,20) as S, head_dim 24, 86.9M enc params (L 90.8M) | muP, base 1.6e-3 | DONE 2026-10-22 (ran 2026-10-21 10:22 -> 10-22 10:14 on pax010): final loss 4.080 (worst of the 1.6e-3 trio, = L3 level) but BEST probe of all muP L cells: 3072k 0.6040, paired vs L2 +0.0094 [+0.0075,+0.0113], vs L2a +0.0038 [+0.0018,+0.0057], vs SP L1 -0.0015 [-0.0040,+0.0011] (closes the L1 probe gap within noise) | |
| P5E.XS1 | XS (8,16,32,64,80), heads (1,2,4,8,10), head_dim 8, 2.43M enc params | muP from S base, 1.6e-3 (hidden/output lr x2, init std x1.41 since m_in = 0.5) | DONE 2026-10-23 (job 6111394, ~1 d incl. queue): final (epoch-9) loss 4.339; probes 2304k 0.5107, 3072k 0.5208 (precomplete protocol, head last). 4th point of the width fit: 4-pt floor form E 3.925, alpha 0.35, max residual 0.003 | |
| P5E.L7 | L IN-FAMILY: ch (48,96,192,384,512), heads (6,12,24,48,64), head_dim 8 (the fixed-head_dim family of XS/S/M), 90.75M enc params (= L1-L5) | muP, base 1.6e-3 (1/d attention rule is a constant at head_dim 8) | DONE 2026-10-24 (jobs 6241430-31, 25.5 h incl. a mid-epoch-9 walltime resume): per-epoch loss 5.3208 4.5700 4.3827 4.2794 4.2081 4.1553 4.1104 4.0712 **4.0435** = L2 (4.0430) to 0.0005 at every epoch (max |diff| 0.006): head width 8 vs 16 does not move the loss. New L point of the width fit (fit unchanged). Probe 3072k 0.5915 (= L2 0.5901: paired bootstrap +0.0007 [-0.0009, +0.0024]); held-out val 4.418 (L2 4.421); eff. rank 155.0 (L2 154.8), LDA 0.5406: head width 8 vs 16 is a no-op on every axis. L6 - L7 = +0.0087 [+0.0067, +0.0107] | |
| P5E.L8 | as L7 | muP, base 0.8e-3 | DONE 2026-10-24: final loss 4.0800 (L3, same lr in the L2 geometry: 4.0790). Lower bracket: +0.037 above L7. Probe 3072k 0.5806 (L3 0.5771); held-out val 4.433; eff. rank 159.8 (L3 161.1) | |
| P5E.L9 | as L7 | muP, base 3.2e-3 | DONE 2026-10-24: final loss 4.0604 (L5, same lr in the L2 geometry: 4.0677). Upper bracket: +0.017 above L7 -> in-family L optimum interior at 1.6e-3, muP transfer holds at head_dim 8. Probe 3072k 0.5974 (L5 0.5944), rank 148.8 / PR 59.9 / LDA 0.5462 (L5 147.5 / 59.4 / 0.5441): the lr32 twin reproduces too (2026-10-25) | |

Rows filled 2026-10-19 quote the FINAL-epoch probe mIoU with the best-epoch value in parentheses (best carries +0.005..0.010 selection bias; earlier rows quote best: S9 best 0.5622 / final 0.5562, M4 0.5775 / 0.5678, L2 0.5984 / 0.5901). S9P ran on H200 with pre-expansion labels; all other Tufts cells on expanded (asis) labels.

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

## Bracket and data-version verdicts (2026-10-19; paired event bootstrap, head_last, 3.07M images; exp/probes/analysis/bootstrap/brackets_s9p_2026-10-19.md)

| pair | d mIoU | 95% CI | verdict |
|---|---|---|---|
| S9P - S9 (precomplete vs expanded inputs, same recipe) | -0.0037 | [-0.0056, -0.0018] | inside the +-0.01 margin: data version is subleading on the probe; loss is NOT comparable across versions (S9P 4.121 vs S9 4.183, -0.062) |
| M4 - M5 (1.6e-3 vs 0.8e-3) | +0.0099 | [+0.0081, +0.0117] | M interior optimum at the transferred 1.6e-3 (both neighbours > 2 SE below); loss agrees (4.112 vs 4.152 / 4.129) |
| M4 - M6 (1.6e-3 vs 3.2e-3) | +0.0054 | [+0.0034, +0.0075] | as above |
| M5 - M3 (muP 0.8e-3 vs SP 2e-4) | +0.0237 | [+0.0212, +0.0261] | even the low muP bracket beats SP M3 |
| L2 - L3 (1.6e-3 vs 0.8e-3) | +0.0116 | [+0.0097, +0.0134] | L monotone in lr up to 1.6e-3 on probe and loss (4.043 / 4.079 / 4.165): NOT bracketed from above; needs L5 at 3.2e-3 |
| L3 - L4 (0.8e-3 vs 0.4e-3) | +0.0180 | [+0.0161, +0.0200] | as above |
| L1 - L2 (SP 2e-4 vs muP 1.6e-3) | +0.0109 | [+0.0083, +0.0135] | SP L1 beats every muP L cell on the probe while losing on loss (4.140 vs 4.043; ~4.20 vs 4.043 after the data-version offset). Not explained by data version (<= 0.004). L is the only width where the muP 1/d attention rule changes the model (head_dim 16 vs 8 at S and M): L2a (muP rates, SP attention scale) isolates it |
| S9 - S10 (1.6e-3 vs 3.2e-3) | +0.0067 | [+0.0045, +0.0088] | S optimum at 1.6e-3; S11 (6.4e-3) final 0.5335 / loss 4.288 closes the S sweep (per-event eval pending) |
| L2a - L2 (SP attn vs 1/d attn, both muP 1.6e-3) | +0.0056 | [+0.0039, +0.0073] | 2026-10-23, `bootstrap/l_bracket_2026-10-23.md`: the 1/d attention rule costs probe at zero loss cost (loss 4.041 vs 4.043) |
| L5 - L2 (3.2e-3 vs 1.6e-3) | +0.0044 | [+0.0025, +0.0063] | probe prefers the higher rate; loss prefers 1.6e-3 (4.068 vs 4.043). Loss and probe optima differ at L |
| L6 - L2 (fixed heads 86.9M vs L 90.8M, both 1.6e-3) | +0.0094 | [+0.0075, +0.0113] | fixed-heads geometry (head_dim 24, S head counts) probes best of all muP L cells while having the worst loss of the trio (4.080); gains in proton/gamma/michel |
| L6 - L1 (fixed heads muP vs SP 2e-4) | -0.0015 | [-0.0040, +0.0011] | the SP-L1 probe advantage is gone with the fixed-heads geometry (P flip 0.13); L2a - L1 still -0.0053 [-0.0081,-0.0024] |

Loss-axis consequence: Isambard cells (S5-S7, M3, L1; pre-expansion inputs) sit ~0.06 LOWER in loss than the same model would on the Tufts (expanded) inputs. CONFIRMED 2026-10-23 by re-evaluating every final checkpoint in eval mode on common asis inputs (`pretext_val_loss.py`, 5k val + 5k train-subset events, bs 48): eval-val minus train-log final is 0.395 +- 0.031 over 13 Tufts asis cells and 0.455 +- 0.011 over the 5 Isambard cells (+0.06); S9P on common inputs = S9 + 0.012. Common-input held-out losses (val): L0 4.272, L2 4.421, L2a 4.419, L3 4.431, L6 4.452, L5 4.481, L4 4.511, L1 4.599, M1 4.442, M4 4.527, M5 4.530, M6 4.563, M3 4.713, S1 4.490, S9 4.615, S8 4.626, S10 4.652, S7 4.674, S11 4.706, S5 4.858, S6 5.126, XS1 4.779; subsets S2 4.465, M2 4.456, S3 4.481, S4 4.602 (6.5k x 2304 repetitions cost 0.11 held-out while the train log reads equal to S1). Full table + figure: `exp/probes/analysis/l_puzzle_2026-10-23.md` / `.png`. CAVEAT: eval-mode loss sits 0.35-0.50 above the train-log final and the offset grows with lr (L4 0.35 .. L5 0.41); cause not understood; the held-out axis keeps the cell ordering but is steeper in width (XS1/S9/M4/L2 4.779/4.615/4.527/4.421). Decide the fit axis before L7-L9 land. A loss-primary fit must not mix the two groups without that offset (or a common-input re-evaluation of the checkpoints); probe comparisons across clusters stand.

## Compute tiers C/36 and C/12 (configs 2026-10-20; Sc36 S sweep DONE 2026-10-25)

L loss bracket at C/4, final (epoch-9) train loss, all done 2026-10-22:
L4 0.4e-3 4.165 / L3 0.8e-3 4.079 / L2 1.6e-3 4.043 / L2a 1.6e-3 SP-attn
4.041 / L5 3.2e-3 4.068 / L6 fixed-heads 1.6e-3 4.080. The minimum is
interior at the transferred 1.6e-3 and the attention rule does not move
the loss (L2a == L2 to 0.002), so the relative-muP recipe holds on the
loss axis at S, M and L. Probe axis (3072k, 2026-10-23 bootstrap) orders
the 1.6e-3 trio the other way: L6 0.6040 > L2a 0.5960 > L2 0.5901, and
L5 (3.2e-3) 0.5944 > L2 -- so for the L TIER cells the probe favours the
fixed-heads (L6) or SP-attention (L2a, = Lc36sp/Lc12sp configs) recipe
over the 1/d rule; the loss is indifferent. DECISION (PI 2026-10-23): the
width fit uses ONE geometry family, head_dim fixed at 8 with the head count
growing with the channels (XS/S/M already are; the PTv3/Sonata, ViT, LLaMA
convention; keeps every Isambard S and M cell in-family). The L point of
the fit is therefore a NEW cell L7 = (48,96,192,384,512) with heads
(6,12,24,48,64) at the transferred 1.6e-3, bracketed by L8 (0.8e-3) and L9
(3.2e-3) -- queued 2026-10-23 as the first CHAINS entries. L2-L6 (head_dim
16/24) leave the fit and become the head-geometry side study: at equal loss
(L3 vs L6, 4.08) the probe differs by 0.027, reported as a measured bound on
what a loss-based law can say downstream; wider heads are future work (the
field moves head_dim up at scale, and 64/80/120 heads at d=8 for L/LL/XL
are expected to be kernel-inefficient). L tier configs (Lc36/Lc12) are
still in the L2 geometry and must be regenerated in the L7 geometry before
launch.
L-PUZZLE CAMPAIGN RESULT (2026-10-23, report `exp/probes/analysis/l_puzzle_2026-10-23.md`):
(1) memorisation ruled out -- train-subset minus val held-out loss is -0.02..-0.05 for every
cell and SMALLEST for L2/L6; the held-out ordering equals the train-log ordering. (2) The probe
tracks feature geometry, not loss: over the 7 L cells the 3072k probe correlates -0.89 with the
effective rank of the features and +0.96 with a closed-form shrinkage-LDA readout; the best
probers (L6 148, L1 138 effective dims) are more compact and better class-separated
(muon/pion/proton pairs) than L2/L2a (155) and L3/L4 (161/168). (3) Expanded-label probes
(first ever; L1/L2/L2a/L6/M4/S9) cost ~0.035 mIoU, nearly all in the led class (0.56 -> 0.36),
with proton/pion/electron/gamma within 0.01 -- the precomplete protocol does not mask dE/dx
information. Expanded ordering (probe log): L2a 0.5609 = L6 0.5606 > L1 0.5567 > L2 0.5558 > M4 0.5361 >
S9 0.5215 (L1 loses most, -0.045). Paired event bootstrap 2026-10-24 (per-event re-eval, same crops,
SE 0.001 per pair): L6 - L2 +0.011 [+0.009, +0.013], L6 - L2a +0.005 [+0.003, +0.007], L2a - L2 +0.005
[+0.004, +0.007], L1 - L2 +0.001 [-0.002, +0.004] (zero within noise); L6 gains in proton/pion/michel/gamma,
led identical across L cells; width steps S9 -> M4 -> L2 = +0.014, +0.018. Verdict: objective decoupling -- lower Sonata loss means
finer prototype matching and higher-rank features, which the linear class readout does not
reward; the head geometry (L6) is the largest single lever at fixed loss. L7/L8 ADDENDUM (2026-10-24): the in-family head_dim-8 cells reproduce their head_dim-16 twins on every axis (L7 = L2: loss, held-out loss, rank 155, LDA, probe +0.0007 paired), so head count at fixed width is irrelevant and the L6 effect is specific to WIDE heads (16 -> 24: -0.035 loss, +0.009 probe, rank 155 -> 148). The fit family is probe-equivalent to the L2 recipe. Report §5. L9 (2026-10-25): rank 148.8, LDA 0.5462, probe 0.5974 = its head_dim-16 twin L5 (147.5 / 0.5441 / 0.5944); over the 10 L cells r(rank) = -0.89, r(LDA) = +0.96 (figure `exp/probes/analysis/l_puzzle_2026-10-25.png`). PI 2026-10-20:
build the images-seen axis as a 4-point S LR sweep per tier, then M and L
at the transferred rate with a +-2x bracket as the per-tier check; start
with the cheap tiers, full C last. Tiers = integer epoch counts with their
own OneCycle schedule; last snapshot = the final iteration (annealed).
All tier cells use the loader's default `asis` labels (the shared tree as
of 2026-08-21, ~52% of files label-completed) -- the SAME inputs as every
tuned C/4 cell (S sweep, M4-M6, L2-L6), so the fit spans one data version
with no reruns (PI 2026-10-20, revised from precomplete the same day).
precomplete stays confined to S9P as the data-version check.

| tier | epochs | images | snapshots (images) | cells (cell id = P5E.<W><tier>.<lrtag>) | wall per cell on 4xH200 |
|---|---|---|---|---|---|
| C/36 | 1 | 415,680 | 24k 48k 96k 192k 384k 415.7k | Sc36 lr8/lr16/lr32/lr64 (SP = muP base) DONE 2026-10-25, optimum lr32; Mc36 lr8/lr16/lr32/lr64 (muP); Lc36 lr8/lr16/lr32/lr64 (muP) | S,M ~2 h; L ~3 h |
| C/12 | 3 | 1,247,040 | 24k .. 768k, 1,247k | Sc12 lr8/lr16/lr32/lr64; Mc12 lr8/lr16/lr32/lr64; Lc12 lr8/lr16/lr32/lr64 | S ~5 h; M ~6 h; L ~8 h |
| C/4 | 9 | 3,741,120 (last anchor 3,072,000 = 82%) | existing | S9, M4, L2/L2a/L5/L6 (asis) -- usable as is; S9P = data-version check | S 15 h; M 18 h; L ~2 d |
| C | 36 | 14,964,480 | existing anchors | not configured; S sweep first (2.5 d/cell), M ~3 d, L ~8 d | |

Sc36 S SWEEP DONE 2026-10-25 02:40 (jobs 6317627/32/33/34, ~1 h 45 each on 4xH200, 8660 iters):

| cell | lr | whole-run mean ("Train result") | last-ninth mean (iters 7699-8660 = the C/4 last-epoch axis) | mask / roll / unmask (last ninth) |
|---|---|---|---|---|
| Sc36.lr8 | 0.8e-3 | 5.8201 | 5.1720 | 4.756 / 5.084 / 5.424 |
| Sc36.lr16 | 1.6e-3 | 5.6745 | 5.0448 | 4.613 / 4.957 / 5.305 |
| Sc36.lr32 | 3.2e-3 | 5.5997 | **4.9858** | 4.543 / 4.900 / 5.250 |
| Sc36.lr64 | 6.4e-3 | 5.6054 | 5.0077 | 4.563 / 4.922 / 5.273 |

LOSS AXIS for one-epoch cells: the log's "Train result" is the mean over the WHOLE run (it
starts near 8), so it is NOT the C/4 cells' last-epoch mean. Use the mean of the per-iteration
"Train:" lines over the last ninth of the iterations (962 of 8660 = what one epoch is of a
9-epoch run); tail-500 and tail-200 means agree within 0.004. Held-out eval-mode loss
(pretext_val_loss.py, final checkpoints, 5k val + 5k train events, bs 48) submitted as job
6405310 (cmds_pretext_loss_4.txt) for a second, schedule-independent axis -- DONE 03:03: val / train-subset
lr8 5.484 / 5.467, lr16 5.364 / 5.345, lr32 5.312 / 5.291, lr64 5.322 / 5.302 (gap +0.02, one pass over the
data memorises nothing; val minus last-ninth train-log = +0.33, vs +0.35..0.50 at C/4). Same ordering, parabola
minimum at 4.0e-3: the held-out axis confirms lr32.
Parabola in log2(lr) through the four points: minimum at 3.8e-3 on the last-ninth axis (4.4e-3
on the whole-run axis; 3-point fits through lr16/32/64 agree), residuals <= 0.002; the fitted
minimum 4.9855 is within 0.0003 of the measured lr32 cell. The C/36 S optimum is therefore the
lr32 grid point (3.2e-3), 2x the C/4 optimum of 1.6e-3: the one-epoch schedule wants a higher
rate (fewer steps), as expected. Bracket interior: lr64 +0.022, lr16 +0.059 above lr32.
First images-seen pair at S width on the last-ninth / last-epoch axis: 4.986 at 415k images
(C/36) vs 4.183 at 3.74M (S9, C/4).
LAUNCHED 2026-10-25 (PI): Mc36.lr32 (job 6491191), Lc36.lr32 (6491192) and the L bracket Lc36.lr16 /
Lc36.lr64 (6491193 / 6491194), held heads first in pacer CHAINS (MAX_CELLS 3: three start together, the
fourth when one ends; M ~2 h, L ~3-5 h on 4xH200). Then the Sc12 sweep.
Mc36/Lc36 DONE 2026-10-25 14:10 (jobs 6491191-94; M 2 h 05, L 2 h 45-2 h 55 on 4xH200):

| cell | lr | whole-run mean | last-ninth mean | note |
|---|---|---|---|---|
| Mc36.lr32 | 3.2e-3 | 5.5445 | **4.9120** | transferred rate |
| Lc36.lr16 | 1.6e-3 | 5.5248 | 4.8807 | bracket -2x |
| Lc36.lr32 | 3.2e-3 | 5.4620 | **4.8402** | transferred rate |
| Lc36.lr64 | 6.4e-3 | 5.5277 | 4.9154 | bracket +2x |

TRANSFER CHECK PASSED at C/36: the L minimum is interior at the S-derived lr32 (lr16 +0.040, lr64 +0.075
above it; parabola in log-lr at 2.88e-3, i.e. the lr32 grid point). muP transfer therefore holds
at the one-epoch tier as it did at C/4, so the C/12 tier needs no L bracket unless its S optimum
moves off-grid. C/36 column at the tier optimum (last-ninth axis): S 4.9858 / M 4.9120 / L 4.8402, width
gaps 0.074 / 0.072 -- the same as at C/4 (S9/M4/L7 4.183 / 4.112 / 4.0435: 0.071 / 0.069), and the tier
gaps C/36 - C/4 are 0.80 / 0.80 / 0.80 at S / M / L. The width and data terms are additive to 0.005 over a
9x range in images seen, which is exactly the separable form E + A/N^alpha + B/D^beta assumes. Held-out
losses for the four cells (job 6494696, done 14:31; val / train-subset): Mc36.lr32 5.256 / 5.226; Lc36 lr16
5.226 / 5.200, lr32 5.191 / 5.163, lr64 5.246 / 5.227 -- same ordering, interior at lr32 on the held-out axis
too. Held-out C/36 column S/M/L 5.312 / 5.256 / 5.191 (gaps 0.056 / 0.065) vs C/4 held-out S9/M4/L7 4.615 /
4.527 / 4.418 (0.088 / 0.109): the held-out axis is steeper in width at C/4 than at C/36 and its tier gap grows
with width (0.70 / 0.73 / 0.77), so the additivity seen on the train-log axis is NOT exact on the held-out axis
(the eval-mode offset above the train log is 0.33-0.35 at C/36 vs 0.37-0.43 at C/4, lr- and width-dependent).
Mc36/Lc36 PROBES DONE 2026-10-25 20:00 (final 415.68k, head last): Mc36.lr32 0.4368; Lc36 lr16 0.4650, lr32
0.4598, lr64 0.4590 (curves 24k..384k: M 0.338/0.365/0.387/0.420/0.437; L16 0.353/0.377/0.403/0.444/0.465;
L32 0.357/0.376/0.408/0.446/0.460; L64 0.362/0.377/0.412/0.442/0.459). At L the probe prefers lr16 by 0.005
over lr32 (the loss-optimal rate), the usual loss/probe decoupling at the 0.005 level. C/36 column at lr32 on
the probe axis: S 0.424 / M 0.437 / L 0.460, width gaps 0.013 / 0.023 vs C/4 (S9/M4/L7 0.556 / 0.568 / 0.592:
0.012 / 0.024) and a tier gap of 0.132 / 0.131 / 0.132 at S / M / L -- the probe is additive in width and
images seen to 0.002 as well, i.e. the C/36 column is the C/4 column shifted by a constant on both axes.
Sc12 SWEEP LAUNCHED 2026-10-26 (PI): P5E.Sc12.lr8/lr16/lr32/lr64 = jobs 6507045/46/47/48, held heads first in
pacer CHAINS (3 start together, ~5 h each; 3 epochs = 25,980 iters, snapshots 24k..768k + 1,247k). Loss axis
for 3-epoch cells: the epoch-3 'Train result' is a last-third mean; quote ALSO the last-ninth mean (2887 iters)
for consistency with C/36 and C/4. Disk 449 GB free at launch (PI freed ~200 GB; merged_sp repack running on
the kpv2 tree, which the 416k list does not touch).
Sc12 S SWEEP DONE 2026-10-26 20:40 (jobs 6507045-48, ~5 h each on 4xH200, 25,980 iters):

| cell | lr | epoch means 1 / 2 / 3 | last-third (= epoch 3) | last-ninth (2887 iters) | tail-500 |
|---|---|---|---|---|---|
| Sc12.lr8 | 0.8e-3 | 5.724 / 4.814 / 4.651 | 4.6507 | 4.6327 | 4.6295 |
| Sc12.lr16 | 1.6e-3 | 5.605 / 4.748 / 4.572 | 4.5718 | 4.5493 | 4.5462 |
| Sc12.lr32 | 3.2e-3 | 5.503 / 4.716 / 4.518 | **4.5177** | 4.4872 | 4.4830 |
| Sc12.lr64 | 6.4e-3 | 5.458 / 4.729 / 4.521 | 4.5206 | **4.4804** | 4.4741 |

The C/12 S optimum is at the TOP of the grid: lr32 and lr64 are within 0.003 (last-third) / 0.007 (last-ninth)
of each other and the two axes pick opposite members of the pair. Parabola in log2(lr): last-ninth
5.8e-3, last-third 4.8e-3, whole-run 5.9e-3 -- i.e. between lr32 and lr64 (log-midpoint 4.5e-3), nearer lr64
on two of the three axes, and NOT bracketed above (no S cell at 1.28e-2). Tier optima so far: C/4 1.6e-3 (S sweep), C/36 3.2-3.8e-3, C/12 4.8-5.9e-3:
the one- and three-epoch schedules want 2-4x the C/4 rate, but the C/36 < C/12 ordering rests on 0.007 between
two cells, which is at the noise level of a single run. Held-out eval-mode loss for the four finals (job 6527348, done 21:15; val / train-subset): lr8 5.045 / 5.010,
lr16 4.987 / 4.947, lr32 **4.955** / 4.913, lr64 4.968 / 4.924 -- on the schedule-independent axis the C/12
optimum IS bracketed: interior at lr32, lr64 +0.013, parabola 3.8e-3 = the C/36 value (3.8e-3 last-ninth /
4.0e-3 held-out). The train-log tail axes lean to lr64 because the eval-minus-train-log offset grows with lr
(0.41 at lr8 -> 0.49 at lr64 here; same pattern at C/4): the annealed train loss flatters the high-rate cell.
Held-out S column by tier: 5.312 (C/36) / 4.955 (C/12) / 4.615 (C/4, S9), steps -0.36 / -0.34 per 3x data.
Probes via the pacer (lr16/32/64 done by 21:15, lr8 running).
S width images-seen axis (last-ninth / last-epoch): 4.986 (415k, C/36) -> 4.487 (1.25M, C/12, lr32) -> 4.183
(3.74M, C/4): steps -0.50 and -0.30 per 3x in data, i.e. not a pure power law in D over this range.
RECOMMENDATION (2026-10-26 21:20): Mc12.lr32 and Lc12.lr32 -- the held-out axis brackets lr32 at C/12 with the
same parabola optimum as C/36, and the train-log axes put lr32 within 0.007 of their minimum; no L bracket
(the C/36 transfer check passed). Alternatives: lr64 (train-log parabola) or an Sc12.lr128 cell to extend the
train-log bracket (5 h) -- PI decision.
LAUNCHED 2026-10-26 21:30 (PI): Mc12.lr32 (job 6528580) and Lc12.lr32 (6528581), no bracket, held heads first
in pacer CHAINS (M ~6 h, L ~9 h on 4xH200; 3 epochs, 25,980 iters). Disk 6.0 TB free.
Mc12/Lc12 DONE 2026-10-27 (Mc12 5 h 50, Lc12 8 h 08; both 25,980 iters). Epoch means / last-third (= epoch 3) /
last-ninth (2887 iters) / tail-500:
  Mc12.lr32  [5.4192, 4.6563, 4.4759]  4.4759  **4.4472**  4.4437
  Lc12.lr32  [5.3159, 4.5834, 4.4020]  4.4020  **4.3760**  4.3731
  (Sc12.lr32 [5.5025, 4.7156, 4.5177]  4.5177  **4.4872**  for reference)
Width gaps at C/12 (last-ninth): S->M 0.040, M->L 0.071 (C/36: 0.074 / 0.072; C/4: 0.071 / 0.069). The M->L gap
matches the other tiers; the S->M gap is HALF the C/36 and C/4 values. Tier step C/36 -> C/12 by width:
S -0.499, M -0.465, L -0.464 -- so S gained ~0.035 more than M/L in going to 3 epochs. Candidate causes: the Sc12
train-log optimum sits above lr32 (lr32 = lr64, parabola ~5e-3) while M/L were run at the held-out optimum lr32, so
on the annealed train-log axis S may be closer to its own optimum than M is; the held-out axis (job 6549825,
pending) is the test -- if the S->M gap is restored there, the train-log S->M shortfall is the lr-flattering
offset, not a width effect. Tier step C/12 -> C/4 (last-ninth vs last-epoch mean): S 4.487 -> 4.183 (-0.30),
M 4.447 -> 4.112 (M4, -0.34), L 4.376 -> 4.043 (L2/L7, -0.33).
HELD-OUT (job 6549825, done 07:15, eval mode, 5k val / 5k train-subset): Mc12.lr32 **4.874** / 4.839, Lc12.lr32
**4.783** / 4.750 (Sc12.lr32 4.955 / 4.913). Width gaps on the held-out axis at C/12: S->M 0.081, M->L 0.091
(C/36: 0.056 / 0.065; C/4 S9/M4/L7: 0.088 / 0.109). So the S->M shortfall seen on the train-log axis (0.040)
does NOT survive on the schedule-independent axis: there the C/12 S->M gap (0.081) sits between the C/36 and C/4
values, and both width gaps grow monotonically with the data tier. Eval-minus-train-log offset at C/12 by width:
S 0.468, M 0.427, L 0.407 -- the train log flatters the S cell by ~0.04 more than M/L, which is the whole
train-log anomaly. Held-out tier steps: S 5.312 -> 4.955 -> 4.615 (-0.357, -0.340); M 5.256 -> 4.874 -> 4.527
(-0.382, -0.347); L 5.191 -> 4.783 -> 4.418 (-0.408, -0.365). The held-out axis is the one on which the
width and data effects behave regularly across all three tiers; recommended as the primary fit axis (PI call).
C/12 PROBES (final snapshot 1,247,040, head last; curves 24k/48k/96k/192k/384k/768k/1247k):
  Sc12.lr8   0.280/0.326/0.348/0.379/0.424/0.465/**0.4769**
  Sc12.lr16  0.292/0.323/0.354/0.396/0.440/0.479/**0.4896**
  Sc12.lr32  0.299/0.331/0.363/0.401/0.440/0.470/**0.4823**
  Sc12.lr64  0.308/0.341/0.372/0.399/0.431/0.457/**0.4738**
  Mc12.lr32  0.317/0.346/0.374/0.411/0.450/0.486/**0.4996**
  Lc12.lr32  0.336/0.370/0.395/0.442/0.482/0.513/**0.5244** (done 09:25)
Probe optimum at S is lr16 (0.4896), -0.013 at lr8, -0.007 at lr32 and -0.016 at lr64 (all four done 08:00;
parabola in log-lr 2.03e-3, interior): the probe prefers a LOWER rate than the
loss (lr32) at this tier, as at C/36 (flat lr16-lr32) but now with a clear slope. Probe is the secondary axis; the
M/L rate was fixed by the loss. Width gaps on the probe axis at C/12 (lr32 column): S->M +0.017 (C/36 +0.013,
C/4 +0.012); M->L +0.025 (C/36 +0.023, C/4 +0.024). Tier step C/36 -> C/12 on the probe axis: S +0.058,
M +0.063, L +0.065; C/12 -> C/4: S +0.074 (S9), M +0.068 (M4), L +0.067 (L7). Probe column C/12 S/M/L =
0.4823 / 0.4996 / 0.5244. C/12 TIER COMPLETE on all three axes (2026-10-27 09:25).

### First 3-tier compute surface fit (2026-10-27; `fit_compute_surface.py`, figure `exp/probes/analysis/compute_surface_2026-10-27.png`, json alongside)
10 points, one per cell at the end of its own annealed run at the tier-tuned muP rate: C/36 S/M/L (lr32), C/12 S/M/L
(lr32), C/4 XS1/S9/M4/L7. N = encoder params 2.43M / 9.68M / 22.7M / 90.8M; D = images seen 415,680 / 1,247,040 /
3,741,120. Form E + A/N^alpha + B/D^beta (Chinchilla), 5 params; 68% bands from a Monte Carlo with 0.01 loss noise
(0.004 probe) per point; LOO = leave-one-out range.
  TRAIN-LOG TAIL AXIS (last-ninth / last-epoch mean): E 3.257, alpha 0.38 [0.33, 0.44], beta 0.35 [0.32, 0.39];
    rms 0.007, max |resid| 0.015 (Sc12, the lr-flattered cell); LOO alpha 0.32..0.41, beta 0.31..0.37. Width gaps
    equal at every tier (0.074/0.072, 0.040*/0.071, 0.071/0.068) = separable. Compute-optimal allocation
    N* ~ C^(beta/(alpha+beta)) = C^0.48, i.e. Chinchilla-like equal scaling of N and D. Predictions: L at full C
    (11.2M images) 3.83, XL (363M) at C 3.79, XL at C/4 4.01.
  HELD-OUT AXIS: the separable form FAILS. Best fit E 0.41 (unphysical), beta 0.08, rms 0.012 with a STRUCTURED
    residual (Sc36 +0.021, Lc36 -0.022, S9 -0.015, L7 +0.018): the width gaps grow with the tier (S->M 0.056 ->
    0.081 -> 0.088; M->L 0.065 -> 0.091 -> 0.109), which an additive width + data form cannot produce. A Kaplan-type
    form with interaction, E + [(Nc/N)^(aN/aD) + Dc/D]^aD, fits worse still (rms 0.03). So the two axes disagree on
    the STRUCTURE, not just the numbers: train-log is additive but carries an lr-dependent offset; held-out is
    clean per cell but the width effect strengthens with data. Possible reading: in eval mode (no augmentation,
    teacher = student EMA at the end of the anneal) a larger model's advantage shows more the longer it trained;
    on the train-log tail the anneal equalises. Which axis to fit is a PI decision; the fit script takes both.
  PROBE AXIS: the saturating form P_inf - a/N^a - b/D^b is degenerate (beta pinned at the bound) -- there is still
    no curvature in either variable over this range. Linear in logs: mIoU = -0.64 + 0.042 log10 N + 0.136 log10 D,
    rms 0.003: a decade of data is worth 3.2x a decade of width on the probe. Extrapolation (no saturation
    assumed) L at C 0.657, XL at C 0.68. Probe width gaps are tier-independent (S->M 0.013/0.017/0.012, M->L
    0.023/0.025/0.024) = additive, like the train-log axis.
  Open: the full-C tier (36 epochs) is not configured (S ~2.5 d, L ~8 d per cell); without it the data exponent
    rests on a 9x range. Next cheapest point: XS at C/36 and C/12 (XS tier cells do not exist yet; ~1 h / ~3 h).
  L0 CROSS-CHECK (full C = 36 epochs, L width, untuned SP 2e-4, Isambard inputs; NOT a fit point): train-log final
    3.847 vs fit 3.83; held-out 4.272 vs 4.12 (held-out form wrong); probe 0.6675 at 13.8M vs 0.657 linear-in-logs
    at 11.2M. Held-out generalisation gap (val minus train-subset, same eval mode) is 0.01-0.04 on every cell and
    flat in epochs (1 -> 36) and width: no memorisation; the 0.35-0.5 held-out-minus-train-log offset is the
    measurement mode, not overfitting.
  PER-CLASS PROBE SCALING (`plot_probe_per_class.py`, `exp/probes/analysis/probe_per_class_2026-10-27.{png,json}`;
    width-on-x versions: `probe_per_class_2026-10-27_vsN.png` and `compute_surface_2026-10-27_vsN.png`, one line per tier;
    final snapshots, C/4 at the 3.07M snapshot; linear in log N, log D; supervised A.1 ceiling overlaid):
      class    /dec N  /dec D   L7@3.07M  supervised   D at L width to reach supervised (no saturation)
      mIoU     0.041   0.150    0.5915    0.858        3e8 (800 epochs)
      electron 0.025   0.065    0.698     0.947        3e10
      muon     0.019   0.079    0.911     0.975        2e7 (50 epochs)
      pion     0.040   0.141    0.319     0.773        5e9
      proton   0.076   0.390    0.745     0.933        8e6 (20 epochs)
      gamma    0.038   0.117    0.495     0.909        1e10
      michel   0.067   0.224    0.411     0.818        3e8 (L0 already 0.659 at 13.8M, above the line)
      delta    0.044   0.139    0.590     0.816        1.5e8
      led      0.019   0.042    0.564     0.691        3e9
    Proton and michel scale fastest with data (0.39 / 0.22 per decade) and are where the frozen probe is closing on
    the supervised ceiling; electron, gamma and pion are the slow classes (<0.15 per decade, 0.25-0.45 below
    supervised). Width buys 3-5x less per decade than data in every class. Iso-mIoU (surface law, D at end of run):
    0.65 needs L x 24 epochs or XL x 16; 0.70 needs L x 57 or XL x 37; the supervised 0.858 would need ~800 epochs
    at L if nothing saturates -- a frozen linear probe is not the right comparison for that target (fine-tuning is).

### Full-C tier and XL width: IMPLEMENTED 2026-10-27 (PI: "launch an XL model at C")
Protocol (tier rule): S sweep at C -> L at the S optimum (transfer check + the L point of the C tier) -> XL at the
same rate; M at C optional for the fit. The S optimum fell 3.2e-3 (C/36, C/12) -> 1.6e-3 (C/4), so the C sweep
brackets DOWNWARD: lr4 / lr8 / lr16 (0.4 / 0.8 / 1.6e-3).
  gen_p05_configs.py: tier "c1" (36 epochs = 14,964,480 images, own OneCycle schedule; snapshots = the L0/P1A anchors
    24k..768k, 1.536M x 1..9, plus the final iteration 311,760 = 14.96M); cells P5E.{S,M,L,XL}c1.{lr4,lr8,lr16}
    (12 configs). XL width = head_dim-8 family, channels 6x S exactly (96,192,384,768,960), heads (12,24,48,96,120),
    relative muP from the S base (m = 6): 347.5M encoder params (CPU count; the report's earlier "363M" was 4x L
    rounded), 718.6M in the full Sonata student. Probe config linearprobe-sonata-p5e-xlhd8-tufts.py (head_in 2112,
    out 2400). TIER_LR_TAGS_BY_TIER / TIER_MUP_WIDTHS tables select the tags and widths per tier.
  launch_probe_sweep.py PROBE_MAP: P5E.Mc1 / P5E.Lc1 / P5E.XLc1 (mup_base_head_dim=8); S via the generic entry.
  launch_p5e_tier_cells.sh: c1 cells get afterany resume links by width (S 3, M 4, L 5, XL 9 x 24 h) unless
    N_LINKS is set; prefix "Lc1" also matches Lc12 -> use "Lc1." / "Sc1." / "XLc1.lr8". (XL links 13 -> 9 after the smoke test.)
  pacer.conf CHAINS: P5E.Sc1.lr4 P5E.Sc1.lr8 P5E.Sc1.lr16 first (3 cells = the 12-GPU cap; probes wait).
  XL SMOKE TEST DONE (smoke_xl.sbatch, job 6564751, 45 min on 4xH200 pax010, 1150 iters of the XLc1.lr8 config):
    2.21 s/iter steady (data 0.15 s), i.e. 311,760 iters = 191 h = 8.0 days for the full cell; peak GPU memory
    55 GB of 144 GB (nvidia-smi, 1-min samples) -> 12 events/GPU fits with 2.6x headroom. Loss 7.80 -> 7.05 over
    the warmup. Launcher XL link count set to 9 x 24 h. Throwaway run dir sonata/p5e/_smoke_XLc1 (15 GB) to delete.
  muP COORDINATE CHECK incl. XL (tools/mup_relative_check.py --widths S+M+L+XL, jobs 6566183; 8 synthetic steps at
    base_lr 1.6e-3 for every width): activation RMS at step 7, enc3 / enc4 / head_embed --
    S SP 6.77 / 3.07 / 11.0; M muP 6.33 / 3.53 / 8.72; L muP 6.58 / 3.32 / 8.74; XL muP 6.60 / 2.96 / 7.22
    (vs L SP 8.96 / 10.5 / 58.9). XL stays within ~20% of M and L on every stage: the relative-muP rules hold at
    m = 6. (At init head_embed shrinks 0.49 / 0.42 / 0.27 / 0.18 with width -- the muP output-layer init rule,
    std x 1/m_in, as intended.) First pass (job 6564772/6564790) ran XL at its own 0.8e-3 and was not comparable.
    Wall-time plan at measured rates: S ~60 h each (3 in parallel = ~3 d), L ~98 h, XL 191 h (9 links), M ~70 h.
    Disk: an L cell at C writes ~16 snapshots (~1 GB each) + epoch checkpoints; XL ~2.9 GB per weights-only
    snapshot + ~8.6 GB model_last -> plan ~150 GB for XL.
  LAUNCHED 2026-10-27 16:50 (PI): Sc1 sweep -- lr4 6567436->37->38, lr8 6567439->40->41, lr16 6567442->43->45
    (3 x 24 h links each, heads held, pacer 6559453 releases them; ~60 h per cell, all three in parallel = the
    12-GPU cap, probes wait). Disk 5.9 TB free. When the sweep is in (~2026-10-30): last-ninth + held-out losses,
    parabola in log-lr, then add the L and XL cells at the optimum to CHAINS and
    `./launch_p5e_tier_cells.sh P5E.Lc1.<tag> P5E.XLc1.<tag>`.

### Full-C S sweep RESULT (2026-10-30 08:27; 36 epochs = 311,760 iters = 14,964,480 images; 3 x 24 h links each, ~64 h per cell)

| cell | lr | epoch-36 mean | last-third (12 ep) | last-ninth (4 ep) | tail-500 | whole-run | held-out val / train-subset |
|---|---|---|---|---|---|---|---|
| Sc1.lr4 | 0.4e-3 | 4.1059 | 4.1375 | 4.1100 | 4.1029 | 4.3094 | **4.4971** / 4.4919 |
| Sc1.lr8 | 0.8e-3 | **4.0976** | **4.1368** | **4.1057** | **4.1019** | **4.2755** | 4.5232 / 4.5207 |
| Sc1.lr16 | 1.6e-3 | 4.1784 | 4.2470 | 4.1907 | 4.1799 | 4.3418 | 4.5841 / 4.5729 |

Bracket interior at lr8 on every train-log axis: lr4 is +0.004 (last-ninth; +0.008 epoch-36, +0.001 last-third)
and lr16 +0.085 (+0.081 / +0.110) above lr8. Parabola in log2(lr): 0.59e-3 last-ninth, 0.60e-3 epoch-36, 0.57e-3
last-third, 0.72e-3 whole-run -- the optimum sits between lr4 and lr8, nearer lr8; the grid point is **lr8**.
Last four epoch means (lr8) 4.1164 / 4.1077 / 4.1011 / 4.0976, still falling slowly through the anneal.
Tier optima for S are now C/36 3.2-4.0e-3, C/12 3.8e-3 (held-out), C/4 1.6e-3, C 0.6-0.8e-3: the optimum falls
roughly as D^-0.5 over the 36x range (the 2026-10-29 extrapolation from the three lower tiers predicted ~1.0e-3;
the last step was steeper). S1 (S width at C, the untuned 2e-4, Isambard-era inputs that read ~0.06 lower) ended at
4.104 ~ Sc1.lr8: on the asis inputs the tuned rate is worth ~0.07 at C.

**The data axis saturates at C (first out-of-sample test of the surface fit).** The 10-cell separable law (train-log)
predicts S@C = 3.913 at the correct D = 14,964,480 (the 2026-10-27 json quoted 3.958 / L@C 3.83 / XL@C 3.79 because its
"@C" used 11,223,360 = 27 epochs by mistake; corrected 2026-10-30, the old law at 36 epochs gives S/M/L/XL 3.913 /
3.849 / 3.781 / 3.740); measured 4.106, i.e. **+0.19**. S column train-log: 4.986 -> 4.487 -> 4.183 -> 4.106, steps
-0.50 / -0.30 / -0.08 per x3 / x3 / x4 images. Every tier repeats the SAME 415,680 events (1 / 3 / 9 / 36 epochs), so
D in the fit is repeated data; the 4th tier returns a fifth of what fresh-data scaling would. Refit with all 11 cells
(`fit_compute_surface.py`, `exp/probes/analysis/compute_surface_2026-10-30.{png,json}`): the separable law breaks
(rms 0.028, alpha 0.20 / beta 0.60); the data-constrained form of Muennighoff et al. 2023, D_eff = U + U R* (1 -
exp(-R/R*)), R = epochs - 1, fits at rms 0.011 with **R* = 5.7 epochs** (36 epochs ~ 6.6 effective epochs ~ 2.7M
fresh images) -- caveat: E lands on its 0 bound, so the width extrapolation leans on the three widths per tier.
Revised predictions at C: S 4.09 (meas. 4.11), M 4.03, L 3.96, XL 3.91 -- the width gaps (0.07 S-M, 0.07 M-L, tier-
independent) survive; the data gain does not. Open S circle in the figures = this out-of-sample point; dotted = the
S law with the repeat penalty -- R* is FITTED to that point (the lower tiers barely constrain it), so the dotted curve
describes the bend, it does not predict it; the only prediction tested is the solid 10-cell law. With the language-
model value R* = 15 (Muennighoff 2023) and no fitting, S@C would be ~4.00, still 0.1 above the measurement -- the
penalty here is stronger than in LLMs. R* from one cell also assumes the same penalty for M/L/XL (what an L cell at C
would test); a fresh-data S cell (one pass over new events) should land on the solid line if repetition is the cause. Consequences: (i) L/XL at C still measure width scaling at C and whether R* depends on
N (do bigger models extract more from repeats?), but the expected L@C is 3.96, not 3.78; (ii) more UNIQUE events, not
more epochs, is what the next compute buys (the 2026-10-29 fresh-vs-repeated test -- one S cell, one pass over 1.25M
new events vs Sc12 -- becomes the key measurement for the proposal); (iii) held-out and probe axes to be checked the
same way (job 6663001; Sc1.lr16 probe at 3072k 0.5610 vs S9 final 0.5562, later snapshots still running).

HELD-OUT AXIS (job 6663001, DONE 10:32): val lr4 **4.4971** < lr8 4.5232 < lr16 4.5841 (train-subset 4.4919 / 4.5207 /
4.5729; generalisation gap +0.005 / +0.003 / +0.011 -- 36 passes over 416k events still memorise nothing). The two
axes DISAGREE on the rate: the schedule-independent axis prefers lr4 by 0.026 and its parabola (0.34e-3) sits at or
below the lr4 grid point, i.e. the held-out optimum at C is NOT bracketed below; the train-log axis brackets lr8 (lr4
+0.004). Same pattern as C/12 (train-log leaned lr64, held-out picked lr32), one grid step lower here. Eval-minus-
train-log offset 0.39 / 0.42 / 0.39. Held-out S column by tier 5.312 -> 4.955 -> 4.615 -> 4.497: steps -0.36 / -0.34 /
-0.12 -- the saturation is as clear on this axis (10-cell law predicted 4.199, miss **+0.30**). Options for the rate
of the L/XL cells: lr4 (held-out best; the axis recommended as primary on 10-27) or lr8 (train-log best, 0.026 worse
held-out); an Sc1.lr2 cell (0.2e-3, ~64 h) would close the held-out bracket -- note S1 ran at exactly 2e-4 and its
train-log final (4.104, inputs ~0.06 easier) says lr2 is worse than lr4 on the train-log axis, so the held-out
optimum most likely lies between lr2 and lr4. Held-out refit with the 11 cells (lr4 point): separable rms 0.037 (broken); repeat-
penalised rms 0.023, R* = 8.6 epochs (36 -> 9.5 effective), revised held-out S/M/L/XL@C 4.47 / 4.40 / 4.31 / 4.24 (the
10-cell law said 4.20 / 4.12 / 4.04 / 3.98). Both axes agree: ~0.07-0.09 per width step survives, the 4th data tier is
worth ~0.1, not ~0.3.

**RETRACTION of the repeated-data reading (2026-10-30, same day; PI question on the dotted curve).** The old Isambard
unique-data scan at FIXED images seen (13.8M = 36 ep x 416k = 144 x 104k = 576 x 26k = 2304 x 6.5k; S width, lr 2e-4,
Isambard-era inputs, identical augmentations) already has held-out losses (pretext_loss_asis_seed0.json):

| cell | unique events | epochs | held-out val | train-subset | gap | train-log final |
|---|---|---|---|---|---|---|
| S1 | 415,680 | 36 | 4.490 | 4.473 | +0.017 | 4.104 |
| S2 | 103,920 | 144 | **4.465** | 4.448 | +0.017 | 4.104 |
| S3 | 25,980 | 576 | 4.481 | 4.460 | +0.021 | 4.082 |
| S4 | 6,495 | 2304 | 4.602 | 4.580 | +0.022 | 4.104 |
| M1 / M2 | 415,680 / 103,920 | 36 / 144 | 4.442 / 4.456 | | +0.018 / +0.017 | 4.008 / 4.020 |

Held-out loss is FLAT in the unique count from 26k to 416k events (16x fewer events, 576 epochs: +0.00 to -0.03) and
only moves at 6.5k (+0.11); the generalisation gap stays 0.02 even at 2304 passes. The train-log curves at matched
schedule fractions coincide within 0.03 for all four. So the bend between C/4 and C is NOT a shortage of unique
events: a Muennighoff D_eff with R* ~6 would put S3 ~0.3 above S1. The bend is in images seen (steps) at fixed width
whatever the event count -- an optimisation / schedule / objective-floor effect (random sphere crops, prob_random=1,
make each pass a different 20k-point crop of each event, so "unique images" is crops, not events). The repeat-
penalised fit (R*) in `compute_surface_2026-10-30.*` is therefore only a curve through the point, with the wrong
mechanism attached; keep its numbers (S/M/L/XL@C) as an empirical bend, not as a data-repetition law. Consequences
flip: more UNIQUE EVENTS at this compute will not lower the S loss (S2/S3 = S1); what might are the objective floor
(teacher-temperature entropy), the schedule (one-cycle anneal vs WSD / branch anneals), the rate (optimum falls ~D^-0.5),
and width (L0 held-out 4.272 at lr2 / old inputs, 0.22 below S1 at the same budget). Augmentations: the L0 and Sc1
configs are IDENTICAL (RandomFlipAxis y/z with the (0,1) charge-column swap, jitter, multiplicative jitter; no free
rotations; prob_random=1.0 crops) -- L0 is directly comparable, and it sits on the bent curve, not the old law.

HELD-OUT LOSS COMPONENTS by tier (val; weights mask 2/8, roll_mask 2/8, unmask 4/8):

| width | tier | total | mask | roll_mask | unmask |
|---|---|---|---|---|---|
| S | C/36 / C/12 / C/4 / C(lr4) / C(lr8) | 5.312 / 4.955 / 4.615 / 4.497 / 4.523 | 4.892 / 4.526 / 4.403 / **4.491** / **4.458** | 5.278 / 4.969 / 4.795 / **4.845** / **4.831** | 5.539 / 5.162 / 4.631 / 4.326 / 4.402 |
| M | C/36 / C/12 / C/4 / C(M1, lr2, old) | 5.256 / 4.874 / 4.527 / 4.442 | 4.800 / 4.485 / 4.390 / 4.394 | 5.205 / 4.908 / 4.769 / 4.742 | 5.509 / 5.052 / 4.474 / 4.316 |
| L | C/36 / C/12 / C/4 / C(L0, lr2, old) | 5.191 / 4.783 / 4.418 / 4.272 | 4.720 / 4.438 / 4.230 / **4.179** | 5.130 / 4.851 / 4.612 / 4.530 | 5.456 / 4.922 / 4.415 / 4.189 |

The bend is component-specific: from C/4 to C the S masked-prediction terms get WORSE (mask 4.403 -> 4.46-4.49,
roll_mask 4.795 -> 4.83-4.85) while the unmasked view-consistency term keeps falling (4.631 -> 4.33); M's mask term is
flat (4.390 -> 4.394); L's keeps improving (4.230 -> 4.179 even at the untuned lr2). I.e. at C the S student trades
masked-point prediction for view consistency -- a capacity signature on the harder term, which predicts that Lc1/XLc1
bend LESS than S did (the width gap at C should widen on the mask term). Zero-cost analysis; recorded 2026-10-30.

### Full-C S PROBES DONE (2026-10-31; 16-snapshot ladders x 3 rates, head last, final eval; cells json + `compute_surface_2026-10-31.*`)

| rate | final probe (14.96M) | 9.22M | 3.07M (mid-run) | parabola |
|---|---|---|---|---|
| lr4 (0.4e-3) | 0.5880 | 0.5873 | 0.5347 | |
| lr8 (0.8e-3) | **0.6061** | 0.6016 | 0.5536 | vertex 0.86e-3, peak 0.6063 |
| lr16 (1.6e-3) | 0.5942 | 0.5837 | 0.5610 | |

1. The probe axis BRACKETS lr8 at C (interior, parabola 0.86e-3), the same grid point as the train log; only the held-out
   loss prefers lr4. Two of three axes -> **full-C rate = lr8**. Rate matters a lot on this axis at C: S1 (lr2, old inputs)
   0.5565 -> lr4 0.5880 -> lr8 0.6061 (+0.05 from the rate alone; the input-version effect is 0.004).
2. OUT OF SAMPLE: the 10-cell probe law (saturating form 0.6335, linear-in-logs 0.6326) over-predicts S@C by **0.027**
   (measured 0.6061). The probe bends much less than the loss: of the C/4 -> C gain the law predicted, the probe realised
   65% (+0.050 of +0.077) while the train-log loss realised 28% (-0.077 of -0.270) and the held-out loss 28% (-0.118 of
   -0.416). S at C (0.606) is above L7 at C/4 (0.5915) and M4 (0.568): compute still buys representation quality after
   the pretext loss has stalled -- the L-puzzle decoupling (probe follows feature rank, not loss) reappears along the
   data axis.
3. The probe plateaus from ~9.2M images in all three ladders (lr8 0.6016 -> 0.6061 over the last 40% of the run, incl.
   the anneal; lr4 0.5873 -> 0.5880; S1 0.5519 -> 0.5565). The one-cycle anneal, which produces the train log's final
   drop (4.139 -> 4.098 over the last 6 epochs), adds <0.005 on the probe. Matched images: Sc1.lr8 mid-run at 3.07M
   (0.5536) = S9's annealed C/4 final (0.5562); lr16 mid-run 0.5610 > S9.
4. Per-class IoU at the final snapshot (S9 C/4 -> Sc1.lr8 C): electron 0.676 -> 0.701, muon 0.899 -> 0.913, pion 0.286 ->
   0.336, proton 0.701 -> 0.784, gamma 0.463 -> 0.499, michel **0.332 -> 0.510**, delta 0.554 -> 0.576, led 0.539 ->
   0.530. The C gain sits on the rare classes (michel +0.18, proton +0.08, pion +0.05); led is flat/noise. L0 (C, lr2,
   old inputs) for reference: michel 0.659, proton 0.859, mIoU 0.6672.
5. L0 already sits ON the probe law: the 10-cell law gives L@C 0.672 (linear 0.674) and L0 measured 0.667 at an
   untuned rate (lr2, 4x below the S optimum at C). If L bent like S (-0.027) at its optimum it would reach ~0.645 at
   best at lr2 -- it reached 0.667 -> on the probe axis L bends less than S at C, consistent with the capacity reading
   of the loss components above. Expected Lc1.lr8 probe: 0.67-0.68; XLc1: 0.69-0.70 (law 0.690/0.699).
6. Probe-vs-loss at C, S width: three rates, three axes: lr4/lr8/lr16 train-log 4.110/4.106/4.191, held-out
   4.497/4.523/4.584, probe 0.588/0.606/0.594. Within the sweep the held-out loss and the probe are ANTI-ordered between
   lr4 and lr8 (lower loss, worse probe), so the held-out axis is not the probe's proxy at C either.

### Full-C bend investigations (2026-10-31; PI request): per-class pretext loss + feature-rank scan
Tools: `probe_orchestration/pretext_loss_by_class.py` (21 cells, job 6696355; jsons `sonata/p5e/<run>/pretext_loss_byclass_asis_seed0[_img<N>].json`),
`probe_orchestration/feature_stats.py` on 100 probe snapshots (job 6696313), `analyze_bend_investigations.py` ->
`exp/probes/analysis/bend_investigations_2026-10-31.{md,_byclass.png,_features.png}` (full tables in the md).

**A. Per-class held-out loss (val; each term split by the ssnet class of the matched teacher point; loss = H(q) + KL(q||p)).**
Point mix of the PRETRAINING inputs (mask term): ghost 0.46, muon 0.33, electron 0.07, gamma 0.05, proton 0.04, pion 0.02,
delta 0.02, led 0.01, michel 0.005 (include_ghosts=True; the probe val set has no ghosts and 61% muons).
1. The loss axis is teacher sharpening, not student fit. Combined pointwise loss / H(q) / KL by S tier: C/36 5.396 / 4.853 /
   0.543; C/12 5.007 / 4.357 / 0.649; C/4 4.617 / 3.857 / 0.759; C(lr8) 4.499 / 3.651 / 0.848. Every tier step lowers the
   entropy of the teacher's targets and RAISES the student's KL to them. The C/4 -> C bend (-0.118) is where H(q) flattens
   (-0.206 vs -0.500 for C/12 -> C/4) while KL rises +0.088. Width lowers H(q) further (L7 C/4 3.624, L0 C 3.281).
2. The class-imbalance hypothesis (PI 2026-10-31: muons/ghosts saturate early, late learning on rare classes) is INVERTED
   on the loss axis. C/4 -> C change of the combined loss | KL | H(q): muon -0.146 | +0.138 | -0.284; ghost -0.107 | +0.087 |
   -0.194; proton -0.182 | +0.026 | -0.209; electron -0.118 | -0.019 | -0.099; gamma -0.062 | +0.015 | -0.078; delta -0.055 |
   +0.008 | -0.063; led -0.060 | +0.017 | -0.077; michel -0.019 | +0.025 | -0.044. Muon + ghost carry 82% of the pointwise
   decrease (frac x d: -0.048 - 0.049 of -0.118); the rare classes' loss is flat while their probe IoU gains the most
   (michel loss -0.02, IoU +0.18). The pretext loss does not see the late learning the probe measures.
3. Per-class target entropy at C (lr8, mask term): electron 4.46 (highest; showers get the most diffuse targets and the
   highest loss, 5.35), ghost 3.75, muon 3.58, led 3.49, proton 3.28, michel 3.14 (lowest). From C/4 to C the dominant
   classes keep sharpening (muon -0.28, ghost -0.19) while the rare classes' targets stopped at C/4 (michel -0.04): under
   Sinkhorn equipartition (4096 prototypes, uniform marginal) the frequent structure keeps being subdivided. This is the
   over-segmentation the DOS paper (arXiv 2512.11465, Zipf-Sinkhorn, alpha 1.3) attributes to the uniform prior, seen as
   entropy; qualitative support for a Zipf-prior follow-up, not a proof.
   PROTOTYPE OCCUPANCY (job 6697585; class x prototype counts of the teacher's argmax target on the val list, npz next to
   the jsons): all 4096 prototypes are used almost uniformly (occupancy entropy 0.99 of ln 4096, as equipartition demands),
   but the assignment carries only 22-27% of the class entropy (I(class; prototype)/H(class): S9 0.250, Sc1.lr8 0.272, L7
   0.232, L0 0.225; raw purity 0.52-0.53 vs the class-independent null 0.46). Ghost points (46% of the pretraining points)
   are spread over the prototypes exactly like the overall occupancy (KL(class histogram || occupancy) 0.03-0.05 nats,
   ~3700 effective prototypes of 4096) and muons nearly so (0.24-0.29, ~3100 effective): the two dominant classes do not
   form prototypes of their own; the prototypes subdivide them by something other than class, and that subdivision is
   what keeps sharpening through C. The rare classes are concentrated (michel 1.5-2.7 nats, led 2.8, proton 1.3-1.9) and
   concentrate further with compute (michel S9 1.54 -> Sc1.lr8 2.01; proton 1.40 -> 1.94) and width (michel L7 1.59 -> L0
   2.69; top-10-prototype mass 0.05 -> 0.31) -- the rare-class gains the probe sees are also visible here. Reading for the
   DOS/Zipf question: the uniform marginal spends most of the 4096-prototype vocabulary on class-agnostic subdivision of
   ghost and muon points; a power-law marginal would let a few heavy prototypes absorb that homogeneous mass. Caveat: ghost
   points are reconstruction artefacts with little structure to cluster, so the cheaper lever may be their 46% weight in
   the objective (true_points_only / ghost_keep_frac, cf. the P1A / P2A ghost studies) rather than the prior.
4. Sc1.lr8 ladder: H(q) reaches its minimum at 9.2M images (3.633) -- where the probe plateaus -- and rises slightly in the
   anneal (3.651) while KL falls from 0.914 to 0.848: the anneal improves student fit, the mid-run improves targets.
5. DOS's other change (no supervision on masked tokens; the student still sees the masked points' jittered coordinates in
   Sonata) is the term that regresses at C for S (mask / roll_mask), while the visible-only unmask term keeps falling.

**B. Feature geometry vs images seen (103 snapshots; probe val set, frozen teacher + up-cast features).**
1. Transient collapse: the effective rank falls to 14-28 within the first 100-200k images of every schedule (deepest for
   the slowest warmups: Sc1 cells 14-16, L0 12; Sc36 does not dip) and recovers by ~1M images.
2. Rank peaks mid-run and FALLS through the anneal in every ladder: Sc1.lr8 105 (6.1M) -> 82; lr16 110 -> 85; lr4 98 -> 78;
   S9 98 -> 91; M4 114 -> 105; L7 163 -> 155; L0 219 (7.7M) -> 174. Over the same span tr(Sb)/tr(Sw) and the mean class
   separability RISE (Sc1.lr8 0.057 -> 0.110, 2.58 -> 3.25) and the probe plateaus (9.2M): the end of training consolidates
   the representation (fewer directions, better-separated classes) rather than adding to it.
3. Peak rank is set by width, not images: S peaks at 98-110 on every schedule (C/4 or C, any rate), M at 114, L at 163
   (C/4) and 219 (C). S fills its usable dimensions by ~5M images and only consolidates afterwards; L at C is still
   expanding rank at 7.7M images. This is the width-limited (capacity) reading of the S bend, from the feature side.
4. Rate at C: the end-of-run probe order lr8 > lr16 > lr4 (0.606 / 0.594 / 0.588) follows the end separability and LDA
   mIoU (3.25 / 3.21 / 2.88; 0.546 / 0.535 / 0.535), not the peak rank (lr16 highest).
5. TOOLING: the closed-form shrinkage-LDA mIoU tracks the trained probe across all 103 snapshots: probe = 1.073 x LDA + 0.016,
   r 0.9988, rms 0.006 (rms 0.003 above LDA 0.5; final-snapshot residuals -0.006..+0.004). A 2.5-min A100 job reproduces
   the 2-h probe to within its own noise -> use feature_stats.py for ladders and rate sweeps; keep trained probes for the
   points that go into the fit.
6. r(probe, effective rank) along the ladders is +0.79 (rise phase); at the end of each run rank and probe move in opposite
   directions. The L-puzzle anti-correlation (r -0.89 across L cells at fixed images) is a different regime (cells differ
   by rate/geometry at one snapshot).

### DOS-objective ablation at C/12 and the full-C L cell: LAUNCHED 2026-10-31 (PI plan)
PI decisions 2026-10-31: L at C at the S optimum (`P5E.Lc1.lr8`, jobs 6698687-91, 5 x 24 h links, ~95 h of
compute at 1.1 s/iter -> ~4.5 d with link overheads); no Sc1.lr2 for now (two of three axes bracket lr8; the
held-out optimum below lr4 only matters if the held-out loss becomes the C-tier fit axis); the three free slots
go to L@C + two one-change S cells at the C/12 optimum (lr32, 5 h each on 4xH200): `P5E.Sc12.lr32z` (Zipf-Sinkhorn
marginal, alpha 1.3) and `P5E.Sc12.lr32ng` (ghost-free inputs: true_points_only=True, include_ghosts=False).
IMPLEMENTATION (commit f29406f, `pointcept/models/sonata/sonata_v1m1_base.py`, config flags, defaults = Sonata):
  sinkhorn_prior='zipf' (prototype k gets pi_k ~ 1/(k+1)^1.3, fixed by index; non-persistent buffer so checkpoint
  keys are unchanged); student_input='visible' (masked points leave the student input instead of becoming mask
  tokens with jittered coordinates; each view keeps >= 1 point); target_mode='softmap' (DOS Alg. 1: per prototype a
  softmax over the points of each cloud at teacher_temp, Zipf-Sinkhorn rows/columns within the cloud, per-prototype
  cross-entropy over points averaged over K and clouds; student = log-softmax over points at student_temp;
  softmap_num_iter=3 as in Sonata's Sinkhorn). The assignment path keeps its exact ops under the default flags.
  CHECKS: Sinkhorn with prior=None bit-identical to the original formula on 20 random CPU inputs; the 3-batch
  held-out loss of Sc1.lr8 under the new code differs from the pre-change reference by <5e-4 on every term, the
  same spread as two runs of identical code (GPU run noise); Zipf smoke (`sonata/p5e/_smoke_zipf/train_zipf`,
  1,249 iters in 16 min, loss finite) and its 1000-iter snapshot's occupancy = 48 of 4096 prototypes claimed
  (H/lnP 0.30, slope -3.1 vs 4096 / 0.99 / -0.4 for the uniform cells) -> the prior is in effect.
  Note: with 3 Sinkhorn iterations the Zipf marginal is approached, not reached (head prototype 0.16 vs 0.27).
ABLATION CELLS (configs generated, smoke-tested, launched held behind the three above when the smokes pass):
  `P5E.Sc12.lr32v` (visible input only), `P5E.Sc12.lr32sm` (softmap loss only, uniform prior, masked tokens),
  `P5E.Sc12.lr32dos` (visible + softmap + Zipf; local-crop term kept). COMPARISON AXES: probe / LDA mIoU
  (feature_stats.py) / per-class occupancy; the pretext loss is NOT comparable across objectives or input mixes.
  The uniform-prior A/B at matched images is Sc12.lr32 (probe 0.4823, LDA 0.4326, held-out 4.955).
Sc12.lr32z RESULT 2026-10-31 (job 6698692, 4 h 59 min; analysis job 6707464 = feature_stats.py + pretext_loss_by_class.py on
the 384k / 768k / 1247k snapshots, 6707505 = occupancy for the uniform A/B; `analyze_zipf_cell.py`): the Zipf prior as
implemented (alpha 1.3, K 4096, assignment mode, 3 Sinkhorn iterations) DEGRADES the representation -- a prototype/target
collapse, not a backbone collapse. (1) Loss: 8.3 -> 1.84 (uniform 4.43) is the prior's doing: the prior's own entropy is
4.08 nats (59 effective prototypes, 27% of all mass on prototype 1), so the losses are not comparable. Held-out terms:
loss 2.07 = H(q) 1.50 + KL 0.21 (uniform 4.96 = 4.20 + 0.55). (2) Prototype monitor (argmax of the RAW head logits, every
10 iters): the Zipf teacher used 2-5 prototypes at iters 100-200 (entropy 0.6 nats; uniform run: ~3700 used, 7.4 nats)
and recovered slowly to ~160 used / 23 effective at the end -- 0.39 of its prior's effective count, the same ratio the
uniform run ends at (1600 / 4096 = 0.39). (3) Post-Sinkhorn teacher targets (val, mask term): 287 of 4096 prototypes
occupied, occupancy entropy 3.33 nats = 28 effective (prior 59), top-1 0.26 / top-10 0.69 / top-59 0.93 (prior 0.27 /
0.63 / 0.81), rank-occupancy slope -2.7 vs the prior's -1.3 -> 3 Sinkhorn iterations leave the targets STEEPER than the
prior; I(class;prototype)/H(class) 0.13 vs 0.21 uniform. Every class sits on ~17-55 effective prototypes (led 6, muon 17,
michel 51); no class owns a prototype set (plurality counts 7-53). (4) Backbone: feature std trajectories identical to the
uniform run (no variance collapse); effective rank 67 vs 88 (PR 31 vs 49, dims90 82 vs 93); LDA mIoU 0.397 vs 0.433
(-0.035; probe-equivalent ~0.44 vs 0.482): the Zipf cell at 1.25M images = the uniform cell at ~0.5M images (uniform LDA
0.382 @384k, 0.417 @768k) -> ~2.5x compute penalty. Per-class LDA IoU losses: proton 0.425 -> 0.311, pion 0.176 -> 0.125,
led 0.418 -> 0.382, michel 0.158 -> 0.143, electron/muon/gamma/delta -0.02. Trajectory 384k -> 768k -> 1247k: occupied
189 -> 257 -> 287, I/H 0.114 -> 0.128 -> 0.132, LDA 0.371 -> 0.388 -> 0.397 (recovering, but far behind).
  READING: Sonata's uniform equipartition is what prevents the head from satisfying the marginal with a bias; a prior
  that puts 27% on one index lets the teacher collapse in the first 200 iterations and the backbone then learns on
  ~20-30 effective targets. DOS applies its Zipf prior to softmaps (column-normalised over points, observable
  supervision, K 1024, plus an unspecified "sharpness modulation"), not to per-point assignments, so this cell does not
  test DOS itself; it says the prior cannot be dropped into Sonata's assignment loss as is. Options if the Zipf line is
  pursued: flatter alpha (1.0-1.1) or smaller K, more Sinkhorn iterations (reach the marginal; the slope -2.7 shows the
  targets overshoot the prior), warm-start from a uniform-prior checkpoint, or test the prior only in softmap mode
  (lr32dos). The lr32dos ablation cell's value is therefore in question (PI call before launch); lr32v / lr32sm (no
  Zipf) are unaffected. The pacer's Sc12.lr32z probe ladder will still run and gives the direct probe number.
  PI 2026-10-31: test the DOS objective -> the three ablation cells were submitted held (jobs 6708100 lr32sm, 6708101 lr32v,
  6708102 lr32dos; CHAINS order ng > sm > v > dos, softmap-only first because its smoke passed; the visible/dos re-smokes
  6699546/47 are still queued behind the cap). lr32dos keeps K 4096 / alpha 1.3 / 3 iterations so it differs from lr32sm
  by exactly visible input + Zipf prior; a K 1024 variant (DOS's K) would be a further cell. Why the softmap mode is not
  exposed to the lr32z failure: its target per prototype is a softmax over the POINTS of the cloud, so a per-prototype
  bias cancels and the head cannot meet the Zipf marginal trivially; the prior enters only through the row/column coupling.
  Sc12.lr32z PROBE LADDER, first two points 2026-11-01 (jobs 6708013/14; remaining 5 wait for the cap): 24k 0.2802 vs
  uniform 0.2986 (-0.018), 48k 0.3330 vs 0.3308 (+0.002; per class within +-0.01 of uniform, michel 0.059 vs 0.061, led
  0.453 vs 0.432). So the early-collapse phase itself costs little on the probe; the LDA ladder says the gap opens later
  (384k -0.011, 1247k -0.035, probe-equivalent ~0.44 vs 0.482): the Zipf cell plateaus early rather than starting low.
Sc12.lr32ng + Sc12.lr32sm RESULTS 2026-11-01 (both 25,980 iters clean; ng 4 h 60 min, sm 4 h 44 min; analysis 6745028 =
feature_stats.py on the final snapshots, probe ladders pending behind the cap). LDA mIoU on the probe split (uniform A/B
0.4326, Zipf 0.3973):
  cell     effrank   PR  dims90  Sb/Sw   LDA mIoU  acc    elec  muon  pion  prot  gamma michel delta led
  uniform    88.5  49.1    93   0.0509   0.4326  0.808   .594  .879  .176  .425  .371  .158  .440  .418
  zipf       67.3  31.4    82   0.0553   0.3973  0.789   .579  .867  .125  .311  .350  .143  .422  .382
  noghost    90.7  50.4    96   0.0472   0.4333  0.809   .592  .879  .180  .451  .372  .167  .429  .396
  softmap    87.4  38.5   112   0.0641   0.4758  0.829   .616  .894  .232  .539  .402  .190  .476  .456
  GHOST-FREE INPUTS: +0.0007 -> a null. Removing the ghosts' 46% share of the objective (and 17% of the mask-term loss
  budget) changes nothing on the probe proxy; proton +0.026 is offset by led -0.022. The "cheaper lever" reading of the
  occupancy study (ghost weight) is closed. (Its held-out loss / occupancy stats are on ghost-free inputs and not
  comparable: val fraction 'unlabelled' 0.155 appears because the ghost bin is gone.)
  SOFTMAP TARGET (DOS Alg. 1 with uniform prior, masked tokens kept): +0.043 LDA mIoU, every class up, largest on proton
  (+0.11), pion (+0.06), led (+0.04), michel (+0.03), gamma (+0.03); separability tr(Sb)/tr(Sw) 0.064 vs 0.051 at the
  same effective rank (87 vs 88; variance spread over more dims, dims90 112 vs 93, PR 38 vs 49). Probe-equivalent via the
  LDA calibration (1.073 x LDA + 0.016, fitted on uniform-assignment cells; the sm probe ladder must confirm): ~0.527 vs
  0.482 -- larger than the S -> L width gap at C/12 (0.482 -> 0.524) at 1/9 the parameters. If the probe confirms, the
  per-prototype-over-points target is the single largest lever found in this programme at fixed compute, and the Sonata
  scaling law's constant term is objective-limited. CAVEATS: one seed; C/12 only; the LDA->probe map may differ across
  objectives; feature std / rank are not collapsed (87) so the gain is not a degenerate-feature artefact. NEXT: lr32dos
  (softmap + visible + Zipf) running, lr32v half done; then the probe ladders; then decide whether the softmap objective
  moves to the C/4 and C tiers (a 2nd family on the scaling surface) -- PI call.
Sc12.lr32v + Sc12.lr32dos RESULTS 2026-11-01 (v 4 h 16 min, dos 4 h 19 min, both 25,980 iters clean; analysis 6750613;
visible mode is ~15% faster per iteration since the student sees fewer points). Full C/12 S table, LDA mIoU on the probe split:
  cell     effrank   PR  dims90  Sb/Sw   LDA mIoU  acc    elec  muon  pion  prot  gamma michel delta led   train-log loss
  uniform    88.5  49.1    93   0.0509   0.4326  0.808   .594  .879  .176  .425  .371  .158  .440  .418   4.428
  zipf       67.3  31.4    82   0.0553   0.3973  0.789   .579  .867  .125  .311  .350  .143  .422  .382   1.841
  noghost    90.7  50.4    96   0.0472   0.4333  0.809   .592  .879  .180  .451  .372  .167  .429  .396   (ghost-free inputs)
  visible    75.3  41.4    82   0.0615   0.4322  0.814   .599  .885  .167  .485  .367  .164  .419  .370   4.998
  softmap    87.4  38.5   112   0.0641   0.4758  0.829   .616  .894  .232  .539  .402  .190  .476  .456   3.911
  dos        72.5  33.9    89   0.0807   0.5082  0.845   .627  .907  .247  .660  .423  .253  .493  .454   3.206
  VISIBLE INPUT alone: null on the mean (-0.0004) but it reshapes the classes (proton +0.06, led -0.05) and lowers the
  rank (75 vs 88) while raising separability (0.062 vs 0.051) -- the same signature as the softmap cells, weaker.
  DOS = visible + softmap + Zipf(1.3): +0.076 LDA mIoU over uniform, +0.032 over softmap alone; every class up; proton
  0.425 -> 0.660, michel 0.158 -> 0.253, pion 0.176 -> 0.247. Probe-equivalent via the LDA calibration ~0.561 -- the
  uniform S cell at C/4 (S9, 3x the compute) is 0.556 and L at C/12 is 0.524. The DOS probe ladder is running NOW
  (pacer took it first; final point job 6751065) and gives the direct number within ~2 h. The Zipf prior that collapsed
  the assignment-mode cell HELPS in softmap mode (+0.032 over the uniform-prior softmap): there the prior shapes how many
  points each prototype's column claims and a per-prototype bias cannot satisfy it (column softmax over points).
  NOTE on the occupancy columns for softmap cells: the hook's "assignment" is the argmax of the row-normalised softmap,
  which is not a per-point assignment in that objective (I/H 0.05, eff 2700-3950); do not read class-prototype structure
  from it. The train-log losses in the last column are objective-specific and not comparable.
  READING: at fixed S width and C/12 compute, the target definition moves the probe proxy by more than width (S -> L,
  +0.042) or 3x compute (C/12 -> C/4, +0.074). Uniform-assignment Sonata is leaving most of the representation quality on
  the table; the Sonata scaling law's intercept is objective-limited and its exponents may be too. Open: seed noise at C/12
  (LDA proxy rms 0.006 vs probe; a 2nd seed of dos and uniform would settle it), K (DOS uses 1024), alpha, and whether
  the gain holds at C/4 / C and at M / L (a DOS family on the surface = the natural next programme). PI call.
Sc12.lr32dos DIRECT PROBE LADDER DONE 2026-11-01 (7 snapshots, head last, final eval, best == final at every point;
jobs 6751064/65 last two; probe dirs exp/probes/P5E.Sc12.lr32dos-mc_lm_416k_c12_lr32_dos-s0/img*):
  images     24k     48k     96k    192k    384k    768k   1247k
  dos      0.3227  0.4115  0.4571  0.4992  0.5408  0.5561  0.5629
  uniform  0.2986  0.3308  0.3625  0.4012  0.4398  0.4702  0.4823
  delta    +0.024  +0.081  +0.095  +0.098  +0.101  +0.086  +0.081
  Final 0.5629 vs 0.4823 = +0.081 on the probe axis; the LDA calibration predicted ~0.561 (residual +0.002, so the
  LDA-to-probe map fitted on uniform cells holds for a softmap cell). Per-class probe IoU at 1247k (dos / uniform):
  electron .686/.650  muon .903/.862  pion .266/.215  proton .722/.495  gamma .479/.405  michel .353/.214  delta .565/.490
  led .530/.527 -- every class up except led (flat); proton +0.23, michel +0.14.
  Placement on the surface (probe axis): DOS S at C/12 (0.563) > uniform S at C/4 (S9, 0.556) > L at C/12 (0.524) > M at
  C/12 (0.500); below M at C/4 (0.568) and L at C/4 (0.590). The DOS cell passes the uniform cell's FINAL probe (0.482)
  at its 192k point (0.499): the same probe quality for ~6.5x fewer images; its 384k point (0.541) already beats L at C/12.
  The gap opens by 48k (+0.08) and is roughly flat (+0.08..0.10) thereafter, i.e. it is not an early-training effect that
  the uniform cell catches up on within this budget; whether it persists at C/4 and C is exactly the open question.
  z/ng/sm/v probe ladders: ng running (6 points on GPUs, 1247k pending), sm 24k pending, z 24k/48k done (see above),
  v not yet submitted; the pacer runs them as slots free. Caveats unchanged: one seed, C/12 only.
ALL FIVE ABLATION PROBE LADDERS DONE 2026-11-02 (pacer ran ng/sm/v/z overnight 2026-11-01 22:40 -> 11-02 07:57; 7 points each,
head last, final eval, best == final at every point). Direct probe mIoU vs the LDA-calibrated prediction (1.073 x LDA + 0.016):
  cell      24k     48k     96k    192k    384k    768k   1247k | LDA-pred  resid | vs uniform
  uniform  0.2986  0.3308  0.3625  0.4012  0.4398  0.4702  0.4823 |  0.480   +0.002 |
  zipf     0.2802  0.3330  0.3694  0.3956  0.4220  0.4342  0.4445 |  0.442   +0.003 | -0.038
  noghost  0.3013  0.3322  0.3622  0.4021  0.4397  0.4726  0.4862 |  0.481   +0.005 | +0.004
  visible  0.3032  0.3543  0.3892  0.4148  0.4472  0.4734  0.4865 |  0.480   +0.007 | +0.004
  softmap  0.3152  0.3923  0.4385  0.4721  0.4957  0.5174  0.5264 |  0.527   -0.001 | +0.044
  dos      0.3227  0.4115  0.4571  0.4992  0.5408  0.5561  0.5629 |  0.561   +0.002 | +0.081
  Per-class probe IoU at 1247k (elec muon pion prot gamma michel delta led):
  uniform  .650 .862 .215 .495 .405 .214 .490 .527
  zipf     .636 .842 .182 .360 .384 .177 .472 .505
  noghost  .646 .865 .221 .524 .406 .220 .487 .521
  visible  .648 .876 .218 .560 .413 .212 .471 .494
  softmap  .675 .886 .247 .620 .451 .259 .530 .543
  dos      .686 .903 .266 .722 .479 .353 .565 .530
  READING: the LDA proxy predicted every cell to within 0.007 (worst: visible), so feature_stats LDA is a valid probe
  substitute for these objectives too. Ordering and sizes are as the LDA table said: zipf-in-assignment-mode -0.038,
  ghost-free and visible-alone nulls (+0.004 each, inside the ~0.005 seed/proxy noise), softmap +0.044, DOS +0.081.
  Curve shapes: the zipf cell LEADS uniform at 48k-96k (+0.007) and then falls behind from 192k on (collapsed targets stop
  teaching; proton .360 vs .495); visible-alone leads by +0.02-0.03 through 384k and converges to uniform by 1247k (it
  learns faster, not further, at this budget); softmap and DOS open their gap by 48k and hold it. Proton is the class every
  non-null variant moves most (visible .560, softmap .620, DOS .722 vs .495); DOS is the only one that moves michel (.353).
  Cells json: ng/sm/v/z/dos entries added (tier "c12_<flag>", not fit cells).
Lc1.lr8 (L at C) PROBE LADDER so far (2026-11-02, link 2 at ~22.5 h of 24 h, snapshots to 6144k probed):
  images   24k    48k    96k    192k   384k   768k   1536k  3072k  4608k  6144k
  L@C     .2948  .3131  .3315  .3555  .3828  .4669  .5284  .5849  .6086  .6218
  S@C     .2524  .2765  .2929  .2995  .3559  .4294  .4988  .5536  .5774  .5908
  L leads S by +0.031 at 6144k (michel .519 vs .450, pion .339 vs .317, proton .783 vs .765); S's final was 0.6061 at 14.96M.
  The L cell passes the S cell's final probe between 4608k and 6144k (~1/3 of the images). Final expected ~2026-11-04.
Lc1.lr8 (L at C) DONE 2026-11-04 21:04 (5 chained 24 h H200 links; links 3 and 4 timed out mid-epoch and resumed from the
    IterCheckpointSaver mid-epoch checkpoints, no loss of work). Train-log epoch-36 mean 3.9141, last-ninth 3.9174 (epoch means
    3.934 / 3.928 / 3.923 / 3.917 / 3.915 / 3.914 over epochs 31-36). Held-out (job 6869597, 5k val, bs 48) 4.2857, train-subset
    4.2749. Probe ladder tail: 7680k .6298, 9216k .6369, 10752k .6390, 12288k .6396, 13824k .6392, FINAL 14964k **0.6390**
    (plateau from ~10M images, like Sc1's from ~9M). Per class: electron .719, muon .923, pion .359, proton .810, gamma .533,
    michel .575, delta .621, led .571. vs S@C (0.6061): +0.033 = the C/4 S->L gap (+0.035): the probe width gap is tier-independent.
  Against the 10-cell separable law (no repeat penalty): train-log +0.137 (S@C was +0.192), held-out +0.250 (S +0.298), probe
    -0.033 (S -0.027). Both full-C points miss the no-penalty law by the same sign and similar size on every axis; L misses by
    slightly less on the loss axes (S-L gap at C 0.188 train-log vs 0.14 at the lower tiers: the bigger model extracts a little
    more from repeated epochs, a weak N-dependence of R* that is within the residual scatter).
  PI DECISION 2026-11-05: the repeated-data penalty IS part of the scaling law. The full-C cells are fit points, not out-of-sample
    tests; the law is fitted on all 12 cells with D_eff = U + U R* (1 - exp(-(epochs-1)/R*)), U = 415,680 unique events
    (`fit_compute_surface.py`, `exp/probes/analysis/compute_surface_2026-11-05.{png,json}`; solid = penalised law, dotted = the
    old separable law for reference; the probe uses the linear-in-logs form with D replaced by D_eff, 4 parameters).
    Fits (12 cells): train-log E 0 (bound) alpha 0.29 beta 0.11 R* 6.1 ep, rms 0.013 (S@C -0.026, L@C +0.017); held-out E 0
    (bound) alpha 0.22 beta 0.09 R* 9.0 ep, rms 0.023; probe +0.040/dec N, +0.146/dec D_eff, R* 21.1 ep, rms 0.0038 (vs 0.0081
    for the plain linear-in-logs on the same 12 cells). 36 epochs count as 7.1 (train-log) / 9.8 (held-out) / 18.1 (probe)
    effective epochs. Predictions at C from the penalised law: train-log S/M/L/XL 4.080/4.013/3.935/3.882, held-out
    4.467/4.391/4.295/4.223, probe 0.604/0.619/0.643/0.667 (XL@C probe ~0.667, not 0.699 as the no-penalty law said).
    READING UPDATED 2026-11-06 (unique-event scan, section below): the D_eff(R*) term is a saturation in IMAGES SEEN, not a
    penalty on repeated unique events -- S9-recipe cells on 104k / 26k events (same 3.74M images) land at held-out 4.627 /
    4.622 vs S9 4.615 where the unique-event reading predicts 4.98 / 5.54. The fit and its predictions are unchanged; the
    word "repeated-data penalty" is replaced by "images-seen saturation" in the write-up.
  NEW METHODS FINDING: R* differs by axis -- 6 epochs for the train-log loss, 9 for the held-out loss, 21 for the probe. The
    pretext loss saturates on repeated events after ~6 passes, but the representation (probe) keeps improving for ~3x longer:
    repeated epochs stop lowering the loss long before they stop improving the features. This is the loss/probe decoupling of
    the L puzzle seen along the data axis. Caveats as before: E sits on its zero bound on both loss axes (no irreducible-loss
    estimate; width extrapolation rests on the per-tier width gaps), the one-epoch tier has R = 0 and says nothing about R*,
    and "epochs" is confounded with schedule length because the tiers are separate one-cycle schedules, not truncations.
  OUT-OF-SAMPLE TEST OF THE PENALISED LAW (PI request 2026-11-05; `compute_surface_2026-11-05_testLatC.png`, json key
    test_LatC): refit on 11 cells (lower tiers + S@C, which sets R*), L@C held out. Predicted vs measured L@C: train-log
    3.956 vs 3.917 (resid -0.039; R* 5.7 ep, alpha 0.33 beta 0.11), held-out 4.307 vs 4.286 (-0.021; R* 8.6), probe 0.648
    vs 0.639 (-0.009; R* 25.1). The penalised law transfers across width at C to 0.04 / 0.02 / 0.01 on the three axes, against
    misses of +0.137 / +0.250 / -0.033 for the no-penalty law; the residual sign (L slightly BETTER than predicted on the loss
    axes) is the weak N-dependence of R* noted above. First genuine prediction test of the penalised form.
EXTERNAL CHECKPOINT V6LR MEASURED WITH THE P5E PROTOCOL (2026-11-03; PI request: the deployed MicroBooNE reco backbone,
    with every metric the scaling cells get; internal documentation, NOT for the scaling paper)
  Checkpoint: pointcept_env/pointcept/sonata/lartpc_v6_h200_noghosts_pretrain_logspace_resume/model/epoch_42.pth (= model_last;
    loaded by every kpv2 LoRA-deghost / larformer config). L architecture (model section identical to the L family). History from the
    saved configs / train.log / wandb: stage 1 = 50 epochs at lr 2e-3, 2x H200, global batch 64, MultiplicativeRandomJitter sigma
    0.05 in LINEAR space on the log10 strength (the "too large charge jitter"), LogTransform max 500; stage 2 = fresh optimizer from
    stage-1 epoch_50, 42 of 50 epochs at lr 2e-4 (div 100 / final 20), jitter log_space=True, LogTransform max 1000. Total 92 epochs x
    390,000 prod4 events = 35.88M images, 560,556 steps. Inputs: ghost-free (true_points_only), cosmics KEPT (no drop_cosmics flag,
    default False), no larmatch filter, nu-anchored crops (90%), 3-axis RandomRotate + RandomFlip. Run dir sonata/ext/V6LR-mc_prod4_390k_noghost-s0
    (PROVENANCE.md, config_v6_training.py, eval config = L0 data pipeline + this weight, symlinked model/ and snapshot/).
  Probe (frozen protocol, job 6834549): final 0.6791, best 0.6885; LDA 0.6247; effective rank 256.0 (largest of any cell; L0 173.6).
    vs L0 (L at C, 13.8M images): +0.012 probe, +0.013 LDA. vs the linear-in-logs law at L width and 35.9M images (0.725): -0.046, i.e.
    2.4x the images of C buy +0.012 over L0, consistent with "the bend is in steps, not unique events" (repeated epochs of 390k events).
    Per class (V6LR / L0): electron .721/.726, muon .937/.931, pion .396/.395, proton .842/.859, gamma .550/.547, michel .685/.659,
    delta .721/.645, led .581/.575: the gain is delta (+0.076) and michel (+0.026); proton is lower (-0.017).
  Held-out pretext loss is PIPELINE-SPECIFIC (new methods finding): V6LR on the fit-cell pipeline 7.46 (KL 2-4 nats on EVERY class,
    not only ghosts); L0 on the v6 pipeline 7.74. One-factor ablations (V6LR, fit pipeline with ghosts removed, val, bs 64): 7.31 base;
    nu-anchored crops 7.36 (no effect); no larmatch/cosmic filtering 6.57; no flip + u/v column swap 6.11; all three 3.87 = its own
    pipeline (3.94). L0 is only hurt by the rotations (v6 pipeline without rotations 3.84). Mechanism: on out-of-distribution inputs the
    student softmax concentrates while the Sinkhorn target is forced to equipartition the batch, so KL explodes; the loss measures
    pipeline match, not representation quality. Common pipeline (fit-cell inputs, ghosts removed, no larmatch/cosmic drop, no flips,
    nu-anchored = v6 pipeline without rotations to 0.001): V6LR 3.872 (bs 64) / 3.957 (bs 48); L0 3.821 (bs 64) / 3.837 (bs 48).
    L0 is LOWER by 0.035-0.05 with 2.4x fewer images; per term V6LR wins unmask (2.94 vs 3.47) and loses both masked terms
    (mask 4.42 vs 4.08, roll 4.60 vs 4.22).
  Decomposition on the common pipeline (mask term, val): V6LR H(q) 2.01 / KL 2.41; L0 H(q) 3.02 / KL 1.06. The 92-epoch model has
    targets with ~7.5 effective prototypes per point against L0's ~20 and the student is 2.4 nats away from them: the sharpen-then-
    KL-rise dynamic of the fit ladders taken to 2.4x the images (and a second full LR/EMA anneal). Every class shows it. Prototype
    partition (raw_hard, common pipeline): I/H(class) 0.343 vs 0.308, purity 0.723 vs 0.708, eff. prototypes 3699 vs 3488, all 4096
    occupied; on the fit pipeline V6LR 0.268 / 0.516 / 2982 (OOD features, not comparable).
  Files: exp/probes/analysis/external_v6lr_2026-11-03.{md,json,png} (analyze_external_v6lr.py); probe exp/probes/V6LR-mc_prod4_390k_noghost-s0/
    img035880000 (+feature_stats_seed0.json); held-out jsons sonata/ext/V6LR-.../pretext_loss_asis_seed0{,_v6pipeline,_xeval_*}.json;
    per-class/protomap jsons+npz _protomap (fit pipeline) and _xeval_{v6lr,L0}_fitng_all3 (common pipeline); cells json entry
    V6LR-mc_prod4_390k_noghost-s0 (tier "external"); probe_curves.csv row. Harvest + figures regenerated (no fit-cell input changed).

  ADDENDUM 2026-11-03 (PI: wandb train loss 2.528 vs held-out 3.94). (1) 2.528 is STAGE 1 at its epoch 42 (train.log 2.5283); the
    deployed checkpoint is stage-2 epoch 42, train-log epoch mean 2.308 (mask 2.19 / roll 2.42 / unmask 2.31). (2) The held-out
    protocol itself is not the gap: model.train() (drop_path on) 3.928, DropPath-only 3.928, eval+autocast 3.944, train+autocast 3.928
    (L0: eval 4.272 / train 4.289); schedule values verified flat after warm-up; within-epoch drift < 0.01. (3) LABEL VERSION IS:
    the in-place expansion rewrites `hasmatch`, which true_points_only uses, so under asis the v6 pipeline keeps points v6 never saw
    as "true". precomplete: V6LR own pipeline 3.304 (asis 3.943), common 3.288 (asis 3.872); L0 own 4.174 (asis 4.272), common
    3.777 (asis 3.821). Shift 0.64 vs 0.10 -> the common-pipeline ranking above FLIPS: with pre-expansion labels V6LR 3.288 < L0
    3.777 (per term 3.94/4.09/2.56 vs 4.05/4.17/3.45); decomposition V6LR H(q) 1.81 / KL 2.11 (mask), L0 3.02 / 1.06 (sharper
    targets, larger KL, as before). External or pre-2026-08-19 checkpoints must be evaluated with --label-version precomplete.
    (4) v6 trained on the v2_expandedclasses production (390k pointceptdata_dlmerged files, zero overlap with v3_larmatch); that
    directory is GONE from Tufts storage, so the held-out loss on v6's own distribution is not reproducible; the remaining
    3.30 - 2.31 = 1.0 is the fit cells' generic train-log -> held-out offset (+0.33..0.44, L0 precomplete 4.174 vs 3.847, Sc1.lr8
    4.523 vs 4.098; NOT drop_path / autocast / schedule / labels / mix_prob - still unexplained) plus ~0.6 attributed to the v2 -> v3
    production change (masked terms +1.7, unmask +0.3: the OOD-concentration signature). pretext_val_loss.py gained --model-mode
    {eval,train,droppath} and --amp (defaults unchanged). Report section E; cells json V6LR/L0 entries carry the precomplete values.

PROTOTYPE <-> CLASS MAP ACROSS OBJECTIVES (2026-11-02; PI question: a prototype-class assignment valid across the Sonata
assignment objective and the DOS softmap objective, to correlate feature structure with the probe; `pretext_loss_by_class.py`
now writes four (class x prototype) tables per term, `analyze_prototype_class_map.py` aggregates; outputs
`exp/probes/analysis/prototype_class_map_2026-11-02.{md,json,png}`; 17 cells, val list, mask term, model_last):
  Tables (all from the same matched teacher points): raw_hard = argmax of the RAW teacher prototype similarity (no balancing;
  the head's partition of feature space, identical construction in both objectives); raw_soft = softmax of the raw similarity
  at a fixed 0.07; loss_joint = the joint each loss integrates over (assignment q_ik with point mass 1; softmap S_T n_cloud/K,
  cloud mass n_cloud), collapsed onto the class of the point; counts = legacy argmax of the balanced target. Statistics:
  I(class; prototype)/H(class) over labelled classes, purity, effective prototypes, per-class effective prototypes and
  plurality counts (class-normalised share), and the loss-joint class marginal / class frequency.
  1. A valid cross-objective map exists (raw_hard), but the class information it carries does NOT track the probe across
     objectives: I/H uniform 0.253, zipf 0.151, noghost 0.455, visible 0.270, softmap 0.100, dos 0.138 (r with probe -0.33,
     n=6). The two best objectives have the LEAST class-informative prototype partitions; noghost's 0.455 is trivial (the
     hardest 50% of points removed). Purity 0.49-0.55 everywhere but noghost (0.78).
  2. In the fit family I/H moves with D only, not with N: C/36 0.250/0.248/0.249 (S/M/L), C/12 0.253/0.248/0.248, C/4
     0.300/0.297/0.294/0.270 (XS/S/M/L), C 0.308 (S), L0 0.258. The fit-cell correlations (+0.49 raw_hard, +0.79 loss_joint)
     are the data axis; width gains are invisible to the partition and the held-out loss does far better (r -0.98). I/H is
     not a probe proxy; the LDA proxy stays the substitute (r +1.00 on the 12 cells that have it).
  3. What separates the objectives is WHERE the prototype capacity goes, not how pure it is. Prototypes won (plurality of the
     class-normalised share) by proton+michel+delta+led: uniform 939, zipf 90, noghost 754, visible 891, softmap 1544, dos
     1572 (r with probe +0.94 over the 6 cells); muon+ghost fall from ~2200 to ~1000 in the two softmap cells. Per class
     (raw_hard plurality): michel 175 -> 467 (dos), led 94 -> 337, gamma 83 -> 354, muon 1541 -> 760. Effective prototypes of
     the rare classes: uniform 2586, softmap 6345, dos 3975. The over-points normalisation alone (softmap, uniform prior)
     does the redistribution; the Zipf prior then re-concentrates the rare classes (6345 -> 3975) and adds the loss-mass
     reweighting.
  4. The loss-joint class marginal / class frequency is exactly 1 for every assignment-mode cell and for softmap with the
     uniform prior (<= 1.03); only DOS moves it: proton 0.89, michel 1.38, delta 1.30, led 1.73, gamma 1.04, pion/muon 0.94,
     ghost 1.03. So the DOS - softmap gap (+0.037 probe) is where the Zipf prior acts, as a reweighting of the loss toward
     michel/delta/led, and the softmap - uniform gap (+0.044) is the normalisation axis alone.
  5. The same capacity quantity runs the OTHER way in the fit family (r -0.51 / -0.69 for rare eff.P): with more data the
     head gives the rare classes fewer, more specific prototypes (rare eff.P ~2850 at C/36 -> ~2600 at C/4 -> ~2200 at C)
     while the probe rises. Two mechanisms: compute tightens the rare-class clusters, softmap enlarges them. A single
     prototype-level statistic does not order both axes; n=6 objective cells, one seed, so the +0.94 is indicative only.
  6. Zipf in assignment mode: 26 effective prototypes (raw_hard; 68 under the loss joint) -- the collapse is in the occupancy,
     not in I/H (0.151), confirming the target-collapse reading.
  Mechanics: the soft tables are reduced in 8192-row chunks (a full (n, 4096) float64 softmax OOMs a 40 GB A100; the first
  array lost 15/17 tasks to that and was rerun; `analysis_gpu.sbatch` now sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments);
  the softmap cells were run at batch 12 (per-cloud balancing, batch size does not change the target); protomap outputs are
  a separate suffix so the earlier byclass jsons are untouched.
Sc36 PROBES DONE 2026-10-25 09:00 (final snapshot 415.68k, head last): lr8 0.4094, lr16 0.4237, lr32 0.4239,
lr64 0.4177 (curves 24k..384k: lr8 0.311/0.346/0.362/0.386/0.409; lr16 0.316/0.347/0.369/0.403/0.424; lr32
0.324/0.350/0.374/0.402/0.424; lr64 0.334/0.356/0.370/0.397/0.418). Probe optimum flat over lr16-lr32 (0.0002
apart), -0.006 at lr64, -0.014 at lr8: consistent with the loss optimum at lr32. At S width the C/36 point is
0.424 vs 0.556 at C/4 (S9, 3072k) on the probe axis.
Launch order proposed: Sc36 sweep (4 cells, ~8 h total) -> Sc12 sweep ->
Mc36/Lc36 at the Sc36 optimum (+-2x at L) -> Mc12/Lc12 at the Sc12 optimum.
Launcher: `probe_orchestration/launch_p5e_tier_cells.sh <cell|prefix> ...`
(configs and run dirs from `gen_p05_configs.py --tier-cells`; held heads,
add the cells to CHAINS in pacer.conf). Probe map: S via the generic S
entry; Mc36/Mc12/Lc36/Lc12 with mup_base_head_dim=8 (no-op at head_dim 8). Lc36sp/Lc12sp DROPPED 2026-10-25 (PI: tiers use muP consistently; 20 tier cells remain); lr64 M/L bracket configs added 2026-10-25 (24 tier cells).
Width fit from the tuned C/4 column (2026-10-20, S9/M4/L2 loss 4.183 /
4.112 / 4.043 at N 9.68M / 22.7M / 90.8M): E + A/N^alpha exactly determined
with E 3.968, alpha 0.47, gaps to E 0.215 / 0.144 / 0.075, XL (363M) pred
4.007; but +-0.01 on one loss moves alpha over 0.2..0.7. Monte Carlo (0.01
noise/point): a 4th point at XS pins alpha to [0.39,0.55], an intermediate
181M point only to [0.26,0.70] (floor form vs pure power law differ by 0.11
at XS, 0.02 at 181M, 0.05 at XL). Probe column (0.556 / 0.568 / 0.590) has
no curvature at all (gains rising per log N) -> no saturating fit exists;
straight line in log N gives XL ~0.61. Hence XS1 queued.
XS1 RESULT (2026-10-23): final loss 4.339, probe 3072k 0.5208. The 4-point
least-squares floor form (XS/S/M/L, 3 parameters, 1 dof) is E 3.925 +
A/N^0.35 with residuals -0.000 / +0.003 / -0.003 / +0.001 (all inside the
+-0.01 loss noise); the S/M/L-exact form (E 3.969, alpha 0.48) over-predicted
XS by 0.043 and the pure power law under-predicted it by 0.076, so the
floor form with a lower floor and a shallower exponent is selected.
Predictions: LL (155M) 4.022, XL (363M) 3.997. Probe column 0.521 / 0.556 /
0.568 / 0.590: the XS->S gain (0.035 per 0.6 decade) is larger than S->M
(0.012 per 0.37) and M->L (0.022 per 0.6), still no saturating form.
Figure `exp/probes/analysis/scaling_loglog_2026-10-24.png` (L = L7; the 10-23 file is the L2 version)
(`plot_width_scaling.py`). NOTE the L point will move to L7 (in-family
geometry) when it finishes; the fit also needs a decision on the loss axis
(train-log final vs eval-mode held-out loss; see the L-puzzle report
`exp/probes/analysis/l_puzzle_2026-10-23.md` §1). L7 RESULT (2026-10-24): final loss 4.0435 vs L2 4.0430 -- the fit's L point moves to L7 with no change in E / alpha / predictions (per-epoch curves identical within 0.006). In-family bracket L8/L7/L9 = 4.0800 / 4.0435 / 4.0604 (L2 geometry: 4.0790 / 4.0430 / 4.0677): interior optimum at the transferred 1.6e-3 in both geometries.
Fit note: the C/4 column's probe point (3.07M) is mid-schedule; the
annealed C/4 model is model/epoch_9.pth (3.74M) and should be probed for
the tier fit (symlink it into snapshot/ as snapshot_iter0077940_img3741120.pth).

## Parameter counts (measured 2026-10-15, student branch)

| width | enc_channels | backbone | DINO head | student total (= "params" in train logs) |
|---|---|---|---|---|
| XS (P5E.XS1 queued 2026-10-20) | (8,16,32,64,80), head_dim 8 | 2.43M | 3.88M | 6.3M |
| S | (16,32,64,128,160), head_dim 8 | 9.68M | 4.60M | 14.3M |
| M | (24,48,96,192,256), head_dim 8 | 22.71M | 5.39M | 28.1M |
| L | (48,96,192,384,512), head_dim 16 | 90.75M | 7.61M | 98.4M |

Use the backbone column as N in any scaling fit (the head is fixed-size
apart from its input layer). Per-iteration time at C/4 on 4xH200 (48
crops/iter, late in training): S 0.67 s, M 0.78 s, L 1.09 s, with
dataloader wait <= 0.05 s -- a ~0.6 s/iter floor independent of width, so
an XS cell would cost ~14 h vs S's 15 h.

### Unique-event scan at C/4: LAUNCHED 2026-11-05 (PI) -- direct test of the repeated-data reading of the bend
The 12-cell penalised law fits D_eff = U + U R* (1 - exp(-R/R*)) with every cell on the same 416k list, so epochs and
optimiser steps are confounded and D_eff(R*) is indistinguishable from any saturation in images seen. The Isambard S1-S4
scan (13.8M images, SP lr 2e-4, pre-expansion inputs) already found held-out loss FLAT in the unique count (4.490 / 4.465 /
4.481 at 416k / 104k / 26k; +0.11 only at 6.5k) where the law with R* 9.0 predicts 4.47 / 4.97 / 5.54 (train-log 4.06 /
4.67 / 5.39 vs measured 4.104 / 4.104 / 4.082) -- the retraction of 2026-10-30, not revisited when the penalty became the
law on 2026-11-05. Rerun at the tuned recipe: two S cells with the S9 recipe (SP S width, lr16 = 1.6e-3, 3,741,120 images,
C/4 snapshot schedule) on truncated lists: `P5E.Sc4u104k.lr16` (103,920 events x 36 epochs, job 6889415) and
`P5E.Sc4u26k.lr16` (25,980 events x 144 epochs, job 6889416), ~16 h each, submitted held, first in pacer CHAINS. S9 is the
416k anchor (train-log 4.183, held-out 4.62 predicted by the law at C/4, probe 0.556). Same R*, no free parameter:
repeated-data reading predicts train-log 4.67 / 5.39 and held-out 4.98 / 5.54; a steps-only saturation predicts all three
equal within ~0.03. Configs from gen_p05_configs.py (block "Unique-event scan at C/4"); launch_p5e_tier_cells.sh now maps
each config's train list to its *_tufts.txt remap instead of hard-coding the 416k list. Note the 26k cell writes 144
epoch checkpoints (~300 MB each at S width, ~45 GB): prune to the last few after the held-out eval. Probes: the pacer's
sweep picks the S-width probe config by the P5E.S prefix.


### Teacher-temperature scan at C/12: LAUNCHED 2026-11-05 (PI) -- does the target-entropy floor set the bend?
Mechanism under test: the pretext loss is a cross-entropy to the EMA teacher's Sinkhorn target, loss = H(q) + KL(q||p). H(q)
is fixed by the teacher temperature (0.04 -> 0.07 cosine warm-up over 6% of every run, then constant), the EMA momentum
reaches 1.0 at the end of every schedule, and the loss fall across tiers is mostly H(q) falling (C/36 -> C: 4.853 -> 3.651)
while KL rises (0.543 -> 0.848). A temperature-limited target floor would saturate in steps, independent of unique data,
with a width-independent S -> L gap -- which is what the tiers show. Three S cells at the C/12 optimum (lr32 = 3.2e-3)
changing ONLY teacher_temp_base against P5E.Sc12.lr32 (0.07; held-out 4.955, probe 0.482, LDA 0.433):

| cell | teacher temp | job | expectation if the floor is H(q) |
|---|---|---|---|
| P5E.Sc12.lr32tt04 | constant 0.04 (= warm-up start) | 6901467 | sharper targets: H(q) and the loss FALL, KL rises |
| P5E.Sc12.lr32tt10 | 0.04 -> 0.10 | 6901469 | softer targets: H(q) and the loss RISE |
| P5E.Sc12.lr32tt14 | 0.04 -> 0.14 (above the student's 0.1) | 6901470 | softest; teacher no sharper than the student |

Yes, a higher temperature is expected to raise the loss on its own: the loss is bounded below by H(q), so comparing the
loss across these cells says nothing by itself. Read them through pretext_loss_by_class.py (H(q) and KL separately):
(a) if the loss shifts by the H(q) shift with KL unchanged, the temperature only moves the floor; (b) if KL also moves,
the temperature changes what the student can fit. The question that matters for the law is whether the probe / LDA /
effective rank change -- if not, the bend is a property of the objective's floor and not of the features, and the probe
law (R* 21 epochs) is the one to quote. A later ladder (same temperature at C/36, C/4) would say whether the bend moves.
Cells ~4 h 20 min each, submitted held, queued in pacer CHAINS after the two C/4 unique-event cells (one runs beside them
under the 3-cell cap). Generator: `TEACHER_TEMP_START` / `TEACHER_TEMP_BASE` placeholders (defaults render every existing
config byte-identically; verified by regeneration). Configs pretrain-sonata-p5e-sc12-lr32-tt{04,10,14}-mc-lm-416k.py.
Not a fit cell. Probe ladder: the pacer's sweep picks the S-width probe config by the P5E.S prefix.

**Target floor in the EXISTING runs (PI question 2026-11-05).** The decomposition (val, loss-weight combined) shows the floor
with the opposite sign to "KL shrinks faster than H(q)": KL never shrinks with compute. S tiers loss / H(q) / KL: C/36
5.396 / 4.853 / 0.543; C/12 5.006 / 4.357 / 0.649; C/4 4.617 / 3.857 / 0.759; C(lr8) 4.498 / 3.651 / 0.848. Every tier step
is dloss = dH + dKL with dH < dloss < 0 and dKL > 0 (S: -0.390 = -0.496 + 0.106; -0.390 = -0.500 + 0.110; -0.118 = -0.207 +
0.088; M and L the same pattern). The bend at C/4 -> C is H(q) flattening (-0.50 -> -0.21 per 3-4x) while KL keeps rising
at the same rate (+0.09..0.11 per step). The S -> L width gap is H(q) alone (ep 1/3/9/36: -0.122/-0.219/-0.233/-0.309 of
-0.124/-0.204/-0.236/-0.345; dKL within +-0.04): width sharpens the targets, it does not improve the student's match.
Within the Sc1.lr8 run H(q) falls to 3.633 at 9.2M images (where the probe plateaus) and rises to 3.651 in the anneal while
KL falls 0.914 -> 0.848: the only phase where the student's fit improves is the anneal. Effective prototypes per target
exp(H): S 128 / 78 / 47 / 38 by tier, L at C 27 (K 4096). So the loss is 80-90% target entropy at every point in the grid,
and its saturation is the saturation of the teacher's sharpening at temp 0.07 for a given width; the KL part is a
growing, not a shrinking, residual (sharper targets are harder to predict from the masked view). Baseline for the tt cells:
job 6903697 (A100 array) re-evaluates the frozen Sc12.lr32 checkpoint at teacher temperature 0.04 / 0.10 / 0.14
(`pretext_loss_by_class.py --teacher-temp`, outputs *_evaltt{04,10,14}.json) = the pure re-temperature shift of H(q) and KL
with no retraining; the trained tt cells minus this baseline is what training does with the temperature.
RESULT of the re-temperature baseline (job 6903697, frozen Sc12.lr32 checkpoint, val, loss-weight combined):

| eval teacher temp | loss | H(q) | KL | exp(H) |
|---|---|---|---|---|
| 0.04 | 4.036 | 3.037 | 0.999 | 21 |
| 0.07 (as trained) | 5.006 | 4.357 | 0.649 | 78 |
| 0.10 | 6.147 | 5.533 | 0.614 | 253 |
| 0.14 | 7.458 | 6.631 | 0.827 | 758 |

A 0.03 change in the temperature moves H(q) by 1.2-1.3 nats on the SAME weights -- as much as the whole 36x compute range
(S C/36 -> C: 4.853 -> 3.651) and 4x the S -> L width gap at C. The loss axis is dominated by a hyper-parameter; its
absolute value is not comparable across temperatures and the loss floor is, to first order, the temperature. KL is
smallest near the trained temperature (0.07 / 0.10) and rises both ways: sharper targets are harder to match (0.04: 0.999),
and at 0.14 the teacher is softer than the student (0.1), so the student's own sharpness becomes the mismatch (0.827).
No-adaptation predictions for the trained tt cells: tt04 4.04 / tt10 6.15 / tt14 7.46; the deviation from these is what
training does with the temperature, and the probe / LDA say whether the features notice.

**2026-11-06 status.** tt04 (constant 0.04) COMPLETED (5 h 01 min): final-epoch train-log mean 3.246 vs 4.518 for the 0.07 cell
(-1.27; the frozen-weights re-temperature shift was -0.97 on held-out, so training at 0.04 took ~0.3 more). Held-out
decomposition at 0.04 and at 0.07 submitted (job 6941995); probes/LDA wait for a free GPU slot. tt10 (0.04 -> 0.10)
COLLAPSED: loss fell to 7.5 during the temperature warm-up, turned up once the teacher temperature passed ~0.08 (iter ~1000
of the 1559-iter warm-up) and climbed monotonically to 8.27 = ln 4096 (8.318) with all three terms equal: uniform targets,
no learning signal. Teacher must stay sharper than the student (0.1); 0.10 and 0.14 are above the collapse threshold.
tt14 pulled from pacer CHAINS (job 6901470 left held). If a softer-than-0.07 point is wanted, 0.08 is the candidate.
Unique-event cells mid-run (train-log epoch means vs S9 interpolated at epoch midpoints, same schedule so same phase):
104k at epoch 18/36 (1.82M images) 4.405 vs S9 4.377 (+0.03; the repeated-data law predicts +0.36 here); 26k at epoch
86/144 (2.22M) 4.331 vs S9 4.323 (+0.01; law predicts +1.1). Finishing ~15:00 / ~14:00 today.

**tt04 results so far (2026-11-06 12:35).** Held-out decomposition (val, combined), the 2x2 of weights x eval temperature:

| weights \ eval temp | 0.04 | 0.07 |
|---|---|---|
| tt04 (trained at 0.04) | loss 3.361 = H 1.938 + KL 1.423 | 4.700 = 3.749 + 0.952 |
| Sc12.lr32 (trained at 0.07) | 4.036 = 3.037 + 0.999 | 5.006 = 4.357 + 0.649 |

Training at 0.04 sharpens the targets by a further 1.1 nats beyond the re-temperature shift (H 1.94 vs 3.04 at the same
eval temperature; exp(H) 7 vs 21 effective prototypes) while the student's KL grows (1.42 vs 1.00) -- the same
"sharper targets, larger residual" pattern as the compute and width axes. On a common temperature (0.07) the tt04 weights
are -0.31 in loss: -0.61 H(q), +0.30 KL. FEATURES (optimiser-free LDA mIoU / effective rank, tt04 vs the 0.07 cell at
matched images): 24k 0.267/57.9 vs 0.268/56.6; 48k 0.292/50.1 vs 0.279/44.1; 96k 0.329/59.7 vs 0.316/51.3; 192k
0.362/65.5 vs 0.347/60.3. The sharper teacher is AHEAD on the feature axis by +0.013..0.016 LDA from 48k on, with higher
rank -- a real, small feature gain, not a floor-only shift (the earlier same-day "flat" reading used mid-probe values).
Trained probes (still running at 12:35; finals pending): 24k 0.2993 (done) vs 0.2986. 384k / 768k / 1247k pending.

### Lower-temperature extension: CONFIGURED 2026-11-06 (PI), held until the tt04 probe ladder is done
Question: how far down does the teacher temperature keep paying, and what does "too low" look like? Two mechanisms
(results note above): (1) targets become hard, near-tie assignments flip with augmentation / EMA lag, the KL floor is label
noise and the off-argmax "dark knowledge" is gone; (2) the head's weight-norm scale is frozen at 1 and the features are
unit-normalised, so the logits are pure cosines and the student (temp 0.1) cannot represent targets sharper than its own
softmax -- a mechanical KL that grows as the teacher sharpens and pushes the features toward cluster collapse. Cells (S,
C/12 recipe, lr32, constant teacher temperature, start = base):

| cell | teacher | student | tests |
|---|---|---|---|
| P5E.Sc12.lr32tt02 | 0.02 | 0.1 | downward scan point |
| P5E.Sc12.lr32tt03 | 0.03 | 0.1 | downward scan point |
| P5E.Sc12.lr32tt04s057 | 0.04 | 0.057 | the 0.7 ratio of the baseline at the current best teacher temp: does the student cap bind? |

Reading: LDA / probe / rank vs tt04 and the 0.07 cell; decomposition at a COMMON eval temperature. If tt04s057 beats tt04
the student cap binds and the downward scan is rerun at fixed ratio; if not, the one-variable scan stands. Caveat for
tt04s057: a lower student temperature scales the backbone gradient ~1.75x (AdamW normalises a uniform scale; clip_grad
1.0 may bite earlier). Generator: STUDENT_TEMP placeholder (default "0.1", byte-identical regeneration verified).
Submitted held, kept OUT of pacer CHAINS until the tt04 probes (384k / 768k / 1247k) finish; a watcher appends them.

### Unique-event scan at C/4: TRAIN-LOG RESULT 2026-11-06 (held-out eval queued, job 6954610)
Both cells completed (104k: 36 epochs, 16 h 20 min, job 6889415; 26k: 144 epochs, 14 h 55 min, job 6889416). Same
3,741,120 images and S9 recipe as the 416k anchor; the only variable is the unique-event count (repetition 9x / 36x /
144x). Train-log loss, last ninth of the run (S9: epoch 9; 104k: epochs 33-36; 26k: epochs 129-144) and the final epoch:

| cell | unique events | R (epochs) | last-ninth mean | final epoch | penalised-law prediction (R* 6.13) |
|---|---|---|---|---|---|
| P5E.S9 (anchor) | 415,680 | 9 | 4.183 | 4.183 | 4.18 (fit point) |
| P5E.Sc4u104k.lr16 | 103,920 | 36 | 4.230 | 4.224 | 4.67 |
| P5E.Sc4u26k.lr16 | 25,980 | 144 | 4.186 | 4.182 | 5.39 |

The 16x repetition cell lands ON the anchor (+0.003); the 4x cell is +0.047. The repeated-data law missed by 0.44 and 1.2
nats: as a statement about unique events, D_eff(R*) is refuted at the tuned recipe exactly as it was in the Isambard S1-S4
scan. Trajectories: at every matched image count the truncated cells track S9 within +0.01..0.05 (mid-run readings above).
The 26k cell's early epochs are noisier (epoch 9 5.21 vs epoch 8 5.20, a plateau while the teacher temperature warms up)
but the curves merge by ~1M images. What the law's D term parametrises is therefore a saturation in IMAGES SEEN (steps at
fixed batch), not in unique data: the "repeated-data penalty" wording is to be read as "the steps axis bends at
R* x U images", and more unique data is not the lever (the S1-S4 retraction of 2026-10-30 stands). Caveat on the
train-log axis: the 26k cell's training loss is measured on events it has seen 144 times, so a memorisation benefit could
mask a small penalty -- the held-out eval (pretext_val_loss.py on the common val list) and the H(q)/KL decomposition are the
clean comparison and are running (array 6954610). The 26k cell's 144 epoch checkpoints (~45 GB) are to be pruned after
the held-out eval -- PI's call on what to keep.

**HELD-OUT RESULT 2026-11-06 (array 6954610, pretext_val_loss.py + pretext_loss_by_class.py, common val list, 5000 events).**

| cell | unique events | held-out loss | law prediction | loss = H(q) + KL (val, combined) | occupied / purity / Zipf |
|---|---|---|---|---|---|
| P5E.S9 (anchor) | 415,680 | 4.615 | 4.62 (fit) | 4.617 = 3.857 + 0.759 | 4096 / 0.522 / -0.42 |
| P5E.Sc4u104k.lr16 | 103,920 | 4.627 (+0.012) | 4.98 | 4.649 = 3.897 + 0.752 | 4096 / 0.523 / -0.46 |
| P5E.Sc4u26k.lr16 | 25,980 | 4.622 (+0.007) | 5.54 | 4.626 = 3.874 + 0.752 | 4096 / 0.525 / -0.41 |

The held-out axis agrees with the train log: 16x more repetition costs +0.007 nats where the unique-event reading of the
law predicts +0.92. The train-minus-val gap is 0.02-0.03 for all three (no memorisation at 144 passes, as in S1-S4). The
decomposition is unchanged to the second decimal: KL identical (0.75-0.76), H(q) +0.04 / +0.02, prototype occupancy, purity
and Zipf slope identical. Per class, the shifts are < 0.06 everywhere and of mixed sign (104k: electron -0.05, muon +0.06,
ghost +0.035, other -0.08; 26k: all within +-0.04). CONCLUSION: D_eff(R*) in the penalised law is a parametrisation of a
saturation in IMAGES SEEN at a fixed batch (equivalently optimiser steps under the fixed one-cycle schedule); it is not a
penalty on repeating unique events, and more unique data would not move any axis. The write-up must say so (R* in epochs
is a unit choice: R* x 415,680 images = 2.5M / 3.7M / 8.8M images on the train-log / held-out / probe axes). Candidates for
the mechanism remain the schedule (one-cycle anneal confounded with D), the per-tier LR optimum shifting as D^-0.5, and the
target-entropy floor (teacher-temperature scan). Probes of both cells follow via the pacer sweep (expectation: = S9 0.556).

### tt04 FULL LADDER 2026-11-06 (PI observation: the probe gain from the sharper teacher is lost at the latest checkpoints)
Trained probe (final mIoU) / optimiser-free LDA mIoU / feature effective rank, tt04 (constant teacher 0.04) vs Sc12.lr32
(0.07), matched images. Paired probe SE ~0.0013.

| images | probe tt04 | probe 0.07 | d probe | LDA tt04 | LDA 0.07 | d LDA | rank tt04 / 0.07 |
|---|---|---|---|---|---|---|---|
| 24k | 0.2993 | 0.2986 | +0.001 | 0.267 | 0.268 | -0.001 | 57.9 / 56.6 |
| 48k | 0.3379 | 0.3308 | +0.007 | 0.292 | 0.279 | +0.013 | 50.1 / 44.1 |
| 96k | 0.3781 | 0.3625 | +0.016 | 0.329 | 0.316 | +0.013 | 59.7 / 51.3 |
| 192k | 0.4124 | 0.4012 | +0.011 | 0.362 | 0.347 | +0.016 | 65.5 / 60.3 |
| 384k | 0.4437 | 0.4398 | +0.004 | 0.396 | 0.382 | +0.014 | 73.1 / 70.3 |
| 768k | 0.4660 | 0.4702 | -0.004 | 0.421 | 0.417 | +0.003 | 80.7 / 86.8 |
| 1247k (final) | ~0.478 (probe at epoch 56/64 when read) | 0.4823 | -0.005 | 0.430 | 0.433 | -0.003 | 76.7 / 88.5 |

Reading. (1) The sharper teacher is a TIME CONSTANT on the specialisation, not a higher ceiling: the lead builds from 48k,
peaks at 96k-192k (+0.016 probe, +0.013..0.016 LDA, +5..8 rank) and is gone by 768k; the final snapshot is 0.005 BELOW the
baseline on the probe and 0.003 below on LDA while the pretext loss is 1.27 nats lower (3.25 vs 4.52) -- the loss/feature
decoupling of the compute axis reproduced by one knob. (2) The anneal costs tt04 rank: 768k -> final the 0.07 cell's rank
grows 86.8 -> 88.5 while tt04's FALLS 80.7 -> 76.7. This is the cluster-collapse pressure predicted from the frozen-norm
head (results note "Lower-temperature extension"): the student at 0.1 cannot represent targets this sharp (held-out KL
1.42 at the end vs 0.65), and as the EMA momentum -> 1 and the LR anneals the features condense onto fewer prototypes.
(3) Consequence for the held cells: tt02 / tt03 at student 0.1 should show a larger early lead and an equal-or-worse end;
the ratio cell tt04s057 (student 0.057) is the informative one -- if its final rank / probe recover, the student cap is
what spends the gain in the anneal. Candidate recipe after that (PI call, not configured): a teacher-temperature schedule
sharp early and relaxing to 0.07 over the WHOLE run (not the first 6%), to keep the acceleration without the end-state
collapse. Not a fit cell; the loss axis of the tt cells is not comparable to the grid.

### tt04s057 FULL LADDER 2026-11-07 (teacher 0.04 / student 0.057 = the baseline's 0.7 ratio): LATE GAIN, +0.024 final
Run 6949514 finished cleanly (25,980 steps, no NaN; train-log last-ninth loss 3.947, not comparable across temperatures).
Trained probe (final mIoU) at matched images; LDA / rank pending (feature_stats array 6984295). Paired probe SE ~0.0013.

| images | 0.07/0.10 (baseline) | 0.04/0.10 (tt04) | 0.04/0.057 (tt04s057) | d s057 - baseline |
|---|---|---|---|---|
| 24k | 0.2986 | 0.2993 | 0.2985 | 0.000 |
| 48k | 0.3308 | 0.3379 | 0.3289 | -0.002 |
| 96k | 0.3625 | 0.3781 | 0.3570 | -0.006 |
| 192k | 0.4012 | 0.4124 | 0.3990 | -0.002 |
| 384k | 0.4398 | 0.4437 | 0.4471 | +0.007 |
| 768k | 0.4702 | 0.4660 | 0.4921 | +0.022 |
| 1247k (final) | 0.4823 | 0.4785 | 0.5065 | +0.024 |

Reading. (1) The time course FLIPPED relative to tt04: tt04 led early (+0.016 at 96k) and lost it in the anneal; s057 is
at or slightly below the baseline through 192k and then pulls away, +0.022 by 768k and +0.024 at the end -- the largest
single-knob probe gain at C/12 outside the DOS family (0.5065 beats uniform S at C/4, 0.482... see the DOS block for the
comparison cells). The ONLY change between tt04 and s057 is the student temperature, so the student temperature alone
converted an early-gain / late-loss cell into a late-gain cell. (2) Two separate knobs. RATIO (teacher/student) sets the
collapse pressure: logits are cosines in [-1, 1] (frozen-norm head), so at ratio 0.4 the student can never reproduce the
teacher's sharpness, the irreducible KL's gradient pushes cosine gaps to the bound, features condense onto prototypes --
tt04's early speed and its anneal rank loss (80.7 -> 76.7) are the same force seen twice. At ratio 0.7 the pressure is the
baseline's, nothing is lost late. ABSOLUTE SCALE sets target hardness at a given feature geometry (a top-1/top-2 cosine
gap of 0.1 is a 2.5 nat target at 0.04, 1.4 nats at 0.07): a harder clustering objective, which pays in the anneal when
clusters are refined, not early -- matching s057's late-only gain. AdamW normalises the 1/tau gradient scale, so lowering
both temperatures is not a hidden LR change. (3) Prediction to check when feature_stats land: s057's final effective rank
should sit near the baseline's 88, not tt04's 76.7; LDA should track the probe (+0.02 final). (4) Prototype used_count
(wandb) does NOT track the probe: tt04 uses the most prototypes (~3200 vs ~2800 s057, ~2500 ttramp, ~2400 baseline) and
has the worst end probe. (5) Caveat for the cheap-ladder shortcut: an early-snapshot (192k) readout would have ranked
s057 BELOW the baseline; temperature changes need the final snapshot (LDA saves the probe, not the run).

Next step down at fixed ratio (PI call, not configured): 0.03/0.021 and 0.02/0.014 at C/12. Two failure modes bound it,
both measurable on EXISTING checkpoints without training: (a) nothing left to sharpen -- if at 0.04 most teacher targets
are already near one-hot, lower buys nothing (per-point target entropy / argmax changes over a 0.07/0.04/0.03/0.02 sweep
on the s057 and baseline checkpoints); (b) Sinkhorn losing grip -- sinkhorn_knopp uses teacher_temp as its epsilon with
3 iterations, and smaller epsilon needs more iterations to equalise the prototype marginals (report the marginal spread
after 3 iterations at each temperature). Low-side instability is not expected: a near-hard Sinkhorn-balanced teacher is
SwAV. tt10's collapse was the HIGH side.

### tt04s057 LDA / RANK 2026-11-07 (feature_stats 6984295): the rank prediction holds; ttramp FINAL +0.004 only
| images | probe s057 | LDA s057 / 0.07 / tt04 | rank s057 / 0.07 / tt04 |
|---|---|---|---|
| 24k | 0.2985 | 0.268 / 0.268 / 0.267 | 43.1 / 56.6 / 57.9 |
| 48k | 0.3289 | 0.275 / 0.279 / 0.292 | 35.8 / 44.1 / 50.1 |
| 96k | 0.3570 | 0.311 / 0.316 / 0.329 | 41.7 / 51.3 / 59.7 |
| 192k | 0.3990 | 0.349 / 0.347 / 0.362 | 53.0 / 60.3 / 65.5 |
| 384k | 0.4471 | 0.392 / 0.382 / 0.396 | 66.2 / 70.3 / 73.1 |
| 768k | 0.4921 | 0.445 / 0.417 / 0.421 | 88.2 / 86.8 / 80.7 |
| 1247k (final) | 0.5065 | 0.461 / 0.433 / 0.430 | 90.7 / 88.5 / 76.7 |

Reading. (1) The prediction from the ratio story holds: s057's effective rank GROWS through the anneal (88.2 -> 90.7)
and ends above the baseline's 88.5, where tt04's fell to 76.7. LDA tracks the probe (+0.028 final vs +0.024 probe).
(2) The matched sharp pair starts with a LOWER rank than either other cell (43 vs 57 at 24k, 36 vs 44 at 48k): tighter
early clusters, no early probe gain, then the rank overtakes the baseline between 384k and 768k exactly where the probe
gain appears. A sharper matched objective first condenses, then subdivides. (3) ttramp (teacher 0.04 -> 0.07 over the
whole run, student 0.1) final probe 0.4863 vs 0.4823 baseline (+0.004; 384k 0.4450, 768k 0.4741): it kept tt04's early
lead (+0.013 at 96k-192k, rank 57-64 = tt04's) and most of it faded as the teacher relaxed -- the end-temperature is not
the lever, the student temperature is (s057 +0.024 at constant 0.04). ttramp late feature_stats: array 6987775.

### tt03s021 / tt02s014 COLLAPSED at lr32 (2026-11-07, PI): cancelled; LR stability tests launched
Both fixed-ratio steps (0.03/0.021, 0.02/0.014) started at loss 12.0 / 15.8 (student logits cos/0.021, cos/0.014 at
random init are already peaked -> confidently wrong; at 0.057 the start is 8.7), fell to 8.28 by step 100 (the student
flattening its cosine spread, not learning), dipped to 8.23-8.27 at 100-200 steps, then ROSE to 8.32 = ln 4096 on all
three terms by step 500-1000 and stayed: the collapsed fixed point (uniform q and p, zero gradient), i.e. tt10's end state
reached from the sharp side. Not a bound: the loss = H(q) + KL can only fall below ln K when the teacher sharpens.
Reading (corrects two earlier statements): AdamW normalises the gradient MAGNITUDE but not the curvature of the
cross-entropy in feature space, which scales as 1/student_temp^2 -> the stable step shrinks ~7x from 0.057 to 0.021 and
~16x to 0.014. lr32 overshoots and the only flat region is the collapsed one. So the LR optimum is NOT independent of
the temperature pair at the low end, and low-side instability does occur. Jobs 6985867/68 cancelled (PI); their six early
probes cancelled; run + probe dirs renamed with a `_collapsed_` prefix so the pacer's launcher skips them (no probe map).
m08 / m09 (0.04/0.057, the proven-stable pair) started 2026-11-07 ~16:20 on pax010 (gpu partition, 1 GPU each).

LR STABILITY TESTS (PI 2026-11-07): the same configs at lower base_lr (layer-decay groups follow base_lr), 1 GPU, killed
by a 50-min job limit (~1800 steps at ~1.5 s/iter; collapse shows by step 500, s057 was at 7.4 by step 1000). Curvature
prediction: ~lr4 for 0.03/0.021 and ~lr2 for 0.02/0.014. Configs pretrain-sonata-p5e-sc12-lrtest-<tag>-lr<N>-mc-lm-416k.py
(untracked), runs under sonata/p5e/_lrtest_<tag>_lr<N> (underscore prefix: no probes).

| pair (step-1 loss) | lr16 | lr8 | lr4 | lr2 | lr1 |
|---|---|---|---|---|---|
| tt03s021 (0.03/0.021; 12.06) | 6988048 COLLAPSED: 8.57 / 8.29 / 8.313 / 8.318 at 100/300/500/1000 | 6993461 COLLAPSED: 9.29 / 8.30 / 8.310 / 8.318 | 6993462 COLLAPSED: 10.10 / 8.29 / 8.309 / 8.317 | 6993463 COLLAPSED: 10.91 / 8.32 / 8.307 / 8.317 | 6993464 COLLAPSED: 11.32 / 8.69 / 8.304 / 8.317 |
| tt02s014 (0.02/0.014; 15.98) | -- | 6993465 COLLAPSED: 10.23 / 8.28 / 8.304 / 8.319 | 6993466 COLLAPSED: 11.95 / 8.27 / 8.300 / 8.317 | 6993467 COLLAPSED: 13.73 / 8.33 / 8.298 / 8.317 | 6993468 COLLAPSED: 14.51 / 9.15 / 8.291 / 8.317 |

All ten tests end at 8.3177-8.3195 = ln 4096 (8.3178) and stay there to step 2000-3000 (every run reached ~3000 steps in
75 min). None is an LR instability: the descent to ln K is smooth and monotone, and the time to reach it scales with
1/LR (lr16: by step 100-300; lr1: by step 500), i.e. gradient descent at ANY rate finds the uniform-student solution
first and then has no gradient left (p = q = uniform). lr1 is 32x below the proven lr32 and 1/100 of that during the
warm-up at step 300, so the LR axis is exhausted: there is no working learning rate for these pairs from a random init.

2026-11-07 22:30: lr16 for 0.03/0.021 collapsed exactly like lr32 (one step down is not enough). The other seven
tests sat 6 h pending "Priority" although GPUs were free: the binding resource was CPUs (pax184: 1 B200 free, 6 of 112
cores free; pax010: 2 H200 free, 0 of 96 cores free) against the sbatch's 26 cores / 256 GB. Cancelled and
resubmitted (6993461-68) with 6 cores / 64 GB / num_worker=4 / 75 min so they backfill; lr8 started at once on a B200.
m08 / m09 early check (1000 steps): 7.49 / 7.48 vs s057 7.43 -- normal, no NaN.

Readout: loss at 500 / 1000 / 1500 steps per cell; "working" = below ln 4096 and still falling at 1500 (s057 reference
at lr32: 8.08 at 400, 7.43 at 1000). The lowest-loss non-collapsed rate per pair becomes the full-cell rate (PI call).

2026-11-08 02:30 -- WHY (step-1 arithmetic + checkpoint inspection). At a random init the head's 512-d normalised feature has
cosine std sigma ~ 0.058 against the 4096 unit prototypes (1/sqrt(512) = 0.044 for isotropic vectors), so the student's
logit std is sigma / student_temp and the step-1 loss is ln K + Var(logit)/2 = ln K + sigma^2 / (2 temp^2): measured
8.486 (temp 0.1), 8.869 (0.057), 12.06 (0.021), 15.98 (0.014) -- ONE sigma = 0.058 reproduces all four. The excess over
ln K is the "de-peaking" descent available to the student by making its posterior uniform, which needs no information
about the data; the structured signal from the teacher is worth at most ~0.2 nats early on. At 0.1 the de-peaking is
0.17 nats and learning wins; at 0.057 it is 0.55 and the run brushed the fixed point (8.29 / 8.22 / 8.10 at steps
100 / 300 / 500, i.e. within 0.1 of ln K before the loss turned down -- s057 was marginal); at 0.021 / 0.014 it is 3.7 /
7.7 nats, de-peaking dominates and the run lands on the dead point. Checkpoints of the collapsed tests (proto_geom.py,
CPU): the prototype vectors of all four heads are at their INIT values (off-diagonal cosine std 0.0626, effective rank
253, |v| 0.576 -- identical to s057 at step 500 and unchanged between steps 500 and 2000) and the head MLP's last-layer
norm is also at init and shrinking (14.59 -> 14.50, weight decay only), whereas s057's grew 15 -> 42 by step 2000. So
the student did not collapse its prototypes; the uniform posterior must come from the head's feature side (a numerically
zero MLP output -> normalize() returns ~0 -> all logits 0), i.e. a dead head MLP. GPU forward diagnostic
(head_collapse_diag.py, job 6997309) pins this down (hidden-activation fraction, MLP output norm, backbone feature norm).
2026-11-08 02:40 -- GPU forward on the collapsed snapshots (head_collapse_diag.py, 6997309) REFUTES the dead-MLP reading:
the head MLP output is large (norm 130-1000, growing), hidden units 30-40% active. What collapsed is (1) the BACKBONE:
every point's feature entering the head is the same vector (std across points 0.19-0.27 vs 2.9-3.1 in healthy runs;
already 0.96 at step 500), and (2) the PROTOTYPE MATRIX acquired exactly ONE near-null direction
(prototype_null_direction.py: smallest singular value 0.46 at step 500 and 2000, vs 3.03-3.09 for the other 255 and
3.0 for a random unit-row 4096 x 256 matrix), into which the common feature direction is parked: |cos| <= 0.013 against
all 4096 prototypes -> logit std 0.09 at temp 0.021 -> loss = ln K + 0.004. Per-prototype statistics do not show it (each
prototype rotates only slightly; off-diagonal cosine std and |v| stay at init values), which is why the first inspection
read the prototypes as "untouched". Student and teacher are identical at this point, so q is uniform and the gradient is
exactly zero: a self-consistent dead point reached by ordinary descent -- every prototype is pushed away from the
(nearly common) feature direction while the backbone output condenses; both motions reduce the de-peaking excess.
s057 at step 500 had started the same hole (smallest singular value 1.57, the others 2.7-3.0) and climbed out; by
step 2000 its spectrum is structured (max 18, min 1.5). Student-temperature stability condition confirmed as the
de-peaking excess sigma^2 / (2 temp^2) vs the data signal; the geometry adds a third possible remedy: freezing the
prototypes for the first N steps (SwAV's freeze_prototypes_niters) removes the null direction (min singular value
stays 3.0, so a common feature cannot get below ln K + 2.5 nats at temp 0.021) and forces the student to learn instead.
Remedy class: the collapse is an INIT problem, not a rate problem. Options for the PI: (a) student-temperature warm-up
(start the student at 0.1 or 0.057 and anneal to the target over the first 5-10% of steps, teacher at 0.7x throughout;
needs a student_temp scheduler in sonata_v1m1_base.py -- default path unchanged); (b) warm start from an s057 snapshot
(500-2000 steps in) and switch to the sharp pair -- no code change, a 1-h test proves the mechanism; (c) keep the
student at >= 0.057 and lower only the teacher (abandons the fixed-ratio design). s057's gain was late-only, so an early
warm-up at the proven pair should cost nothing.

WARM-START TESTS launched 2026-11-08 02:50 (option (b), 1 GPU, 75 min, 6 cores / 64 GB, lrtest_ prefix, no probes):
the full-cell configs (base_lr 3.2e-3) initialised with `weight=` (no resume; schedulers from step 0) from tt04s057
snapshots. Configs pretrain-sonata-p5e-sc12-lrtest-<tag>-ws<iter>-mc-lm-416k.py (untracked), runs sonata/p5e/_lrtest_<tag>_ws<iter>.

| test | job | init | question |
|---|---|---|---|
| tt03s021_ws2000 | 6997349 | s057 iter 2000 (96k images, head norm 42, loss 7.3) | does a structured head avoid the fixed point at 0.03/0.021? |
| tt03s021_ws500 | 6997350 | s057 iter 500 (24k images, head still ~init, loss 8.10) | how little structure is enough (sets the warm-up length) |
| tt02s014_ws2000 | 6997351 | s057 iter 2000 | same at 0.02/0.014 |
| tt03s021_ws2000_lr8 | 6997556 | s057 iter 2000, base_lr 8e-4 | queued 03:20 after the lr32 warm start began drifting up |
| tt03s021_ws2000_lr2 | 6997557 | s057 iter 2000, base_lr 2e-4 | is the sharp pair rate-limited once the init problem is removed? |

Early read 2026-11-08 03:15 (lr32 warm starts, ~15 min in): ws2000 started at 6.59 (far below the random-init 12),
fell to 5.99 at step 200, then ROSE 6.15 / 6.22 / 6.46 at 300 / 400 / 487 as the OneCycle warm-up raised the rate;
ws500 started at 8.31, dipped to 7.82 at step 50, then rose 7.90 / 8.01 / 8.14 / 8.22 at 100 / 200 / 300 / 448 --
heading back to ln K. So a structured init removes the step-1 excess but the sharp pair may still be driven into the
null-direction dead point once the LR is high -> the lr8 / lr2 warm-start tests separate the init effect from a true
rate limit at this temperature (which the from-scratch tests could not, since de-peaking dominated at every LR).

WARM-START RESULT 2026-11-08 05:15: ALL FIVE collapse. Loss at steps 1 / 500 / 1000 / 1500 / 2000 / 2500:
  tt03s021_ws2000 lr32: 6.59 / 6.50 / 7.82 / 8.25 / 8.31 / 8.316      tt03s021_ws2000 lr8: 6.59 / 6.01 / 7.42 / 8.17 / 8.30 / 8.315
  tt03s021_ws2000 lr2:  6.59 / 5.92 / 6.69 / 7.85 / 8.25 / 8.308      tt03s021_ws500  lr32: 8.31 / 8.23 / 8.31 / 8.317 / 8.318 / 8.318
  tt02s014_ws2000 lr32: 6.72 / 6.06 / 7.55 / 8.21 / 8.30 / 8.315
A structured init removes the step-1 excess (6.6 instead of 12-16) and the loss first falls, but once the OneCycle warm-up
raises the rate every run is driven to the ln-K fixed point; lowering the rate 16x only delays it (lr2 turns at ~step 700).
So the INVERTED pair (student sharper than teacher) is unstable in itself, not just at init -- consistent with the DINO
requirement teacher_temp < student_temp. These five runs close the question for 0.03/0.021 and 0.02/0.014: not a usable
configuration. The corrected pairs 0.03/0.043 and 0.02/0.029 are tested in the stabiliser block above.

Readout: step-1 loss (should be far below the random-init 12 / 16), then whether the loss falls below ln K and keeps
falling to step ~2500. A pass makes a student-temperature warm-up the clean from-scratch recipe (PI call on the code).
Side note: one H200 runs these cells at 1.4-1.6 s/iter, the same as one B200 -> ~11 h per C/12 S cell on either partition.

### Mask-ratio scan at 0.04/0.057 DONE 2026-11-08: final mask ratio 0.8 / 0.9 is a null knob (m08 +0.001, m09 -0.005)
Both 1-GPU cells (pax010 H200, cu128 container) finished cleanly (25,980 steps, no NaN; train-log last-ninth 4.066 / 4.085
vs s057 3.947 -- harder masks raise the loss, not comparable as fit). Probe ladder (final_mIoU) / LDA / rank vs s057 (0.7):

| images | s057 (0.7) | m08 (0.8) | m09 (0.9) | LDA s057 / m08 / m09 | rank s057 / m08 / m09 |
|---|---|---|---|---|---|
| 24k | 0.2985 | 0.2974 | 0.2994 | 0.268 / 0.267 / 0.266 | 43.1 / 41.9 / 40.7 |
| 48k | 0.3289 | 0.3260 | 0.3301 | 0.275 / 0.272 / 0.273 | 35.8 / 32.2 / 31.6 |
| 96k | 0.3570 | 0.3571 | 0.3614 | 0.311 / 0.310 / 0.311 | 41.7 / 37.3 / 37.6 |
| 192k | 0.3990 | 0.4021 | 0.4036 | 0.349 / 0.347 / 0.348 | 53.0 / 47.4 / 47.9 |
| 384k | 0.4471 | 0.4503 | 0.4476 | 0.392 / 0.395 / 0.395 | 66.2 / 62.2 / 62.1 |
| 768k | 0.4921 | 0.4949 | 0.4897 | 0.445 / 0.444 / 0.442 | 88.2 / 84.8 / 85.9 |
| 1247k | 0.5065 | 0.5079 | 0.5017 | 0.461 / 0.459 / 0.456 | 90.7 / 87.8 / 89.6 |

Final: m08 +0.0014, m09 -0.0048 (marginal probe SE ~0.0045; paired ~0.0013) -- 0.8 is indistinguishable from 0.7, 0.9 is
slightly worse; LDA agrees (-0.002 / -0.005). The whole ladder tracks s057 within +-0.005 at every snapshot, rank a few
units lower throughout. Reading: with mask_ratio_start 0.2 and the 6% warm-up unchanged, the final masked fraction between
0.7 and 0.9 does not change what the features learn at C/12; the temperature pair is the lever, the mask ratio is not.
Also the first grid-comparable 1-GPU / cu128 cells: their ladders reproduce the 4-GPU s057 cell within probe noise, a
second cross-stack check (after the B200 epoch-1 loss match). Not fit cells.

MASK-KNOB CODE REVIEW 2026-11-08 06:00 (PI: "make sure the mask knob was implemented correctly"): it is.
  1. Config -> model: the run configs carry mask_ratio_base 0.8 / 0.9 (mask_ratio_start 0.2, warm-up 0.06, mask_size
     unchanged); Sonata stores it as self.mask_ratio_base and the CosineScheduler ramps self.mask_ratio from 0.2 to the
     base over 1559 steps, then holds it. The runs' own tensorboard traces (params/mask_ratio) read 0.2000 at step 1,
     0.3927 / 0.4248 at 501, 0.8000 / 0.9000 from step 1559 to the last step 25980 (s057: 0.7000).
  2. generate_mask (sonata_v1m1_base.py:503): points are binned into cubic patches of edge mask_size (0.0836 in scaled
     units; 24 patches per view, median 133 points, max 1442), int(patch_num x mask_ratio) patches are drawn uniformly,
     all their points are masked. Measured on a real batch (mask_fraction_check.py, 48 views, 214k points): masked POINT
     fraction 0.696 / 0.796 / 0.898 +- 0.01 at ratios 0.7 / 0.8 / 0.9 -- the knob does what it says.
  3. What masking removes (PT-v3m2 embedding, point_transformer_v3m2_sonata.py:634): the masked points' embedded
     FEATURE vector (coord + strength, 6 channels) is replaced by one learned mask token; the points themselves stay in
     the student's cloud with their coordinates jittered by 0.7 mm (mask_jitter = 0.5 grid cells, 1/120 of a patch), so
     serialisation, attention neighbourhoods, pooling and the positional encoding all still see the full geometry.
     Masking hides the per-point charge (and the coordinate-as-feature channel), not the track shape.
  4. The mask and roll-mask losses are taken over ALL matched points of the masked view (masked and visible alike);
     visible points are the easy ones, so a higher ratio removes easy points and raises those two terms -- the small
     rise the PI noticed (last-ninth 4.066 / 4.085 vs 3.947) is the expected signature of a working knob, not a feature
     change.
  Reading of the null: for LArTPC clouds the class information the probe uses is largely geometric (track/shower shape,
  density), which the student sees regardless of the mask; the charge in the 30% -> 10% visible patches is a small part of
  what the masked-token student has to work with. A mask that removes POINTS (student_input="visible", the DOS flag,
  null at 0.7: lr32v) or a much coarser mask_size would be the lever if one wanted to make the masked task harder.

### Fixed-ratio pairs CORRECTED + early-training stabilisers IMPLEMENTED (2026-11-08, PI) -- tests DONE, see the block below
PI 2026-11-08: "These attempts to steer the early behavior towards learning sounds good. Please implement them."

RATIO INVERSION found while designing the warm-up: the proven pairs are teacher/student = 0.07/0.1 and 0.04/0.057, i.e.
teacher = 0.7 x student (teacher SHARPER). The two cells launched 2026-11-07 as "fixed 0.7 ratio", 0.03/0.021 and
0.02/0.014, multiplied the TEACHER by 0.7 to get the student, so the student (0.021, 0.014) was sharper than the teacher
(0.03, 0.02) -- the inverted ratio (1.43), the configuration DINO/Sonata forbid (tt10 collapsed when the teacher got
softer than the student). I generated and launched them literally and did not catch it; the random-init excess (3.7 /
7.7 nats) made the collapse certain either way. The fixed-ratio steps the PI intended are 0.03/0.043 and 0.02/0.029
(random-init excess 0.9 / 2.0 nats vs s057's marginal 0.55), so stabilisers are still warranted at least for the second.

IMPLEMENTATION (sonata_v1m1_base.py, commit c381116; default code path unchanged, verified by building the s057 config
and stepping the schedulers: student_temp 0.057 constant, no hooks):
  * `student_temp_start` (+ optional `student_temp_warmup_ratio`, default = the teacher's): the student temperature
    warms up LINEARLY (CosineScheduler warm-up) from the start value to `student_temp`; with the teacher ramped linearly
    over the same window from 0.07 the teacher/student ratio is 0.7 at every step (checked: 0.700 +- 0.002).
  * `freeze_prototypes_iters`: a gradient hook on the student heads' prototype direction vectors returns zeros while
    the current step < N (AdamW: zero grad + zero moments = no update; weight decay rescales the direction vector only,
    which weight_norm ignores; DDP-safe because the parameter still produces a gradient). Teacher follows by EMA.
    Rationale from the collapse geometry: a random 4096 x 256 unit-row matrix has smallest singular value 3.0, so with
    frozen prototypes a common feature cannot get within 2.5 nats of ln K at temp 0.021 and learning is the only descent.
  * generator: `@EXTRA_MODEL_KWARGS@` appended to the student_temp line (default empty -> every existing config
    byte-identical; checked, 0 modified tracked configs).

TESTS (75 min, 1 GPU, 6 cores / 64 GB, from scratch, lr32, lrtest_ prefix -> no probes):

| cell | job | teacher / student | stabiliser |
|---|---|---|---|
| tt03s043 | 6998681 | 0.03 / 0.043 | none |
| tt03s043w | 6998682 | 0.07->0.03 / 0.10->0.043 over the first 6% | temperature warm-up |
| tt03s043f | 6998683 | 0.03 / 0.043 | prototypes frozen 1500 steps |
| tt03s043wf | 6998684 | warm-up pair | both |
| tt02s029 | 6998685 | 0.02 / 0.029 | none |
| tt02s029w | 6998686 | 0.07->0.02 / 0.10->0.029 | temperature warm-up |
| tt02s029f | 6998687 | 0.02 / 0.029 | prototypes frozen 1500 steps |
| tt02s029wf | 6998688 | warm-up pair | both |

Readout: step-1 loss (plain cells should start at ~8.3 + 0.9 / 2.0; w cells at ~8.49 like the baseline), then whether the
loss leaves ln K downward and keeps falling through steps 1500-3000 (past the unfreeze / end of the ramp). Plan: the
variants that pass become the full C/12 cells for the two pairs (the approved fixed-ratio experiment, relaunched with a
working recipe); the frozen-prototype and warm-up variants are also compared with each other at the end on probe / LDA /
rank. Cells with the stabilisers are not loss-comparable to the plain ones early on (different temperatures in the ramp).

### 2026-11-09 10:30 status: Blackwell link-2 handover OK (B200 = H200 epoch by epoch within 0.003); saturation cells running, C chain gets a 4th link
BLACKWELL REPEAT (P5E.Sc1.lr8BW1, one B200): link 1 (6978897) hit its 47.5-h limit at 09:33 after 13 epochs + 6750 iters of
epoch 14; link 2 (6978898) resumed at 09:34 mid-epoch (FastForwardSampler skip to iter 6750, per-resume seed) and re-imported
the live sonata module (post-c381116 default path): loss continuous across the cut (mean of iters 6600-6699 4.2409, 6800-6899
4.2475, per-iter std ~0.08) -> the stabiliser commit is behaviour-identical in production, as verified offline. Cross-arch
check so far, whole-epoch 'Train result' B200 vs the H200 cell: epoch 12 4.2406 / 4.2412, epoch 13 4.2367 / 4.2398, epoch 14
4.2357 / 4.2341 (|diff| <= 0.003 at every epoch so far; epoch 1 matched to 0.0002). Remaining 22 epochs at 1.45 s/iter = 77 h:
link 2 covers ~13 epochs, link 3 (6978899) the rest with ~17 h margin -> no 4th link needed. Probes of the BW1 snapshots run
as they appear (4608k running 10:20).

SATURATION CELLS: both started on H200s within an hour of submission (Sc4 7023676 pax010 01:23; Sc1 7023678 pax008 01:56);
step-1 loss 8.746 / 8.746 (= the C/12 pair cell's 8.735 + 0.01: same init excess), 8.17 at step 300 and falling. Sc4 at 1.47
s/iter -> ends ~2026-11-10 09:00 (one link). Sc1 ran 1.43-1.58 s/iter for 16k iters, then 2.0-2.3 s/iter from ~08:30 when
two more 1-GPU jobs started on pax008 (8 GPU jobs on the node; Data time stays 0.02 s, so it is GPU-side contention, not our
loader). At 2.3 s/iter the remaining 293k iters need 190 h; the 3 x 47.5-h chain would be ~9 h short -> 4th link 7035138
appended (afterany 7023680; exits at once if the run is complete). A 5th only if the slow rate persists (watcher reports).
### SATURATION TEST LAUNCHED 2026-11-09 (PI): S at C/4 and at C with teacher/student 0.04/0.057, one GPU each, gpu|blackwell
PI 2026-11-09: "prepare the configs for S at C/4 and C with teacher/student temp of 0.04/0.057. launch them with 1 gpu each on
the B200 and H200 machines, which ever can find spots first." Question (PI, same day): is the full-C bend a target-entropy
floor, and would a lower teacher temperature reduce it? Loss-axis answer argued above (temperature shifts the loss curve, the
floor comes nearer); the feature-axis answer is this test: the +0.024 probe gain of the pair at C/12 either persists at C
(ratio sets the anneal end state -> removes most of the -0.027 probe-axis miss) or shrinks (temperature = time constant).

Configs (generator block "Saturation test", commit fd352a7): identical to the uniform-temperature S cells at each tier's rate
optimum (S9: lr 1.6e-3, 9 epochs, C/4 snapshot schedule; P5E.Sc1.lr8: lr 0.8e-3, 36 epochs, c1 schedule) except
teacher_temp_base 0.07 -> 0.04 (start already 0.04 -> constant) and student_temp 0.1 -> 0.057. Diffs checked: header,
save_path and the two temperature lines only; every existing config byte-identical.

| cell | chain (afterany) | tier / lr / epochs | expected (1.42 s/iter on H200 or B200) | compare with |
|---|---|---|---|---|
| P5E.Sc4.lr16tt04s057 | 7023676 -> 7023677 | C/4, 1.6e-3, 9 | 77,940 steps ~ 31 h (link 2 = safety) | S9 probe 0.556 (0.07/0.1) |
| P5E.Sc1.lr8tt04s057 | 7023678 -> 7023679 -> 7023680 | C, 0.8e-3, 36 | 311,760 steps ~ 125 h (3 x 47.5 h) | Sc1.lr8 probe 0.606, law 0.633; BW1 (B200) |

submit_pretrain_1gpu.sbatch (p1g_ prefix, 26 cores / 256 GB, cu128 container, batch 48 on one GPU); the pacer counts them by
real gres and probes the snapshots as they appear. GPU budget at launch: BW1 link 1 (1) + these two (2) + probes under the
12 cap. Readout: probe / LDA / rank ladders at matched images vs S9 and Sc1.lr8 (both have full ladders) and vs the C/12
pair cell; H(q)/KL decomposition only at a common eval temperature; the raw loss is not comparable to the 0.07/0.1 cells.
If the gain persists at C: the temperature pair becomes part of the recipe for any further fit points (PI call; the
existing law stays at 0.07/0.1). If it shrinks: temperature = time constant, the law's saturation stands.

### Temperature-scale steps DONE 2026-11-08 22:40: the scale is FLAT below 0.04/0.057; prototype freeze = small early gain, ~closed by the end
PI 2026-11-08 23:00: the held tt14 cell (0.14/0.10, job 6901470) is removed -- cancelled, never ran. The scan's soft side is closed by tt10's collapse (teacher softer than the student), the sharp side by the flat scale below 0.04.

Final-snapshot (1247k images) probe (final mIoU, last 'Val result'), LDA mIoU and effective rank; feature_stats array 7019858.

| cell (teacher/student) | probe | LDA | rank | probe vs s057 |
|---|---|---|---|---|
| Sc12.lr32 (0.07/0.10, baseline) | 0.4823 | 0.4326 | 88.5 | -0.024 |
| tt04s057 (0.04/0.057) | 0.5065 | 0.4608 | 90.7 | 0 |
| tt03s043 (0.03/0.043) | 0.5003 | 0.4515 | 87.0 | -0.006 |
| tt03s043f (0.03/0.043, prototypes frozen 1500 steps) | 0.5069 | 0.4602 | 87.7 | +0.000 |
| tt02s029 (0.02/0.029) | 0.5032 | 0.4569 | 88.6 | -0.003 |
| tt02s029f (0.02/0.029, prototypes frozen 1500 steps) | 0.5042 | 0.4600 | 87.4 | -0.002 |

Ladders (probe at 24k / 48k / 96k / 192k / 384k / 768k / 1247k):
  s057       0.2985 / 0.3289 / 0.3570 / 0.3990 / 0.4471 / 0.4921 / 0.5065
  tt03s043   0.2982 / 0.3244 / 0.3583 / 0.3957 / 0.4409 / 0.4860 / 0.5003
  tt03s043f  0.3020 / 0.3329 / 0.3677 / 0.4079 / 0.4463 / 0.4929 / 0.5069
  tt02s029   0.2950 / 0.3221 / 0.3578 / 0.4004 / 0.4443 / 0.4907 / 0.5032
  tt02s029f  0.3038 / 0.3369 / 0.3704 / 0.4094 / 0.4521 / 0.4913 / 0.5042
  (LDA ladders agree with the probe ladders within 0.006 at every snapshot; ranks 42-46 -> 87-89 like s057's 43 -> 90.7)

Reading:
  1. SCALE: at the fixed 0.7 ratio the probe is 0.5065 / 0.5003 / 0.5032 at scale 0.04 / 0.03 / 0.02 -- all within the +-0.005
     cell-to-cell spread the m08/m09 twins showed. The whole temperature gain at C/12 (+0.024 over 0.07/0.1) is taken in the
     step 0.07 -> 0.04; below that the targets get harder (train loss 3.95 -> 3.85 -> 3.79 at a common schedule, not
     comparable as fit) but the features do not improve, and the end rank is slightly lower (87-89 vs 90.7). The
     Sinkhorn/hardness floor the PI asked about is reached at ~0.04: no knob left on the scale axis at S, C/12.
  2. PROTOTYPE FREEZE (like-for-like within a pair): +0.004..+0.012 probe through 384k images (LDA +0.005..+0.017), shrinking to
     +0.007 / +0.001 at the end (LDA +0.009 / +0.003); rank +0.7 / -1.2. The same "early gain that the anneal spends"
     pattern as the sharp-teacher tt04 cell, smaller. Reading: a frozen random codebook forces the backbone to spread
     early (higher rank at 96k-192k: 41 / 47 vs 36 / 39), which helps while the features are rank-limited and stops
     mattering once specialisation takes over. Not a recipe gain at the end; a cheap stabiliser if a sharper pair ever
     needs one. The +0.007 at tt03 is at the noise level (seed noise not measured; paired event bootstrap would need
     probe_per_event_eval runs -- not spent).
  3. The 2026-11-07 "two steps down: where does hardness stop paying" question is answered: at 0.04. tt04s057 stays the
     best C/12 recipe (0.5065; tt03s043f ties it with an extra knob). Candidates for the saturation test (S at C/4 and C
     with the best pair) remain 0.04/0.057, PI call.

Housekeeping: probe dirs hold heads only (65 MB per cell); run dirs sonata/p5e/P5E.Sc12.lr32{tt03s043,tt03s043f,tt02s029,tt02s029f}-*
hold 4 checkpoints each (787 MB); _collapsed_* and _lrtest_* dirs and the 21 untracked lrtest configs await the PI's decision.

### Corrected-pair cells TRAINED 2026-11-08 18:20 (all four on H200, 10.5-10.7 h each); final probes in flight
Train-log loss, 1 GPU, cu128 container (pax008 / pax009 / pax008 / pax010):

| cell | job | step 1 | 1500 | 3000 | last-ninth mean | whole-run 'Train result' |
|---|---|---|---|---|---|---|
| tt03s043 (0.03/0.043) | 7001028 | 9.072 | 6.753 | 5.485 | 3.949 | 4.001 |
| tt03s043f (+ prototypes frozen 1500) | 7001029 | 9.073 | 7.238 | 5.321 | 3.912 | 3.966 |
| tt02s029 (0.02/0.029) | 7001030 | 9.995 | 6.520 | 5.336 | 3.846 | 3.901 |
| tt02s029f (+ prototypes frozen 1500) | 7001031 | 9.996 | 6.674 | 5.054 | 3.791 | 3.852 |

Within a pair the temperatures are identical from step 0, so the freeze-vs-plain loss gap IS like-for-like: the frozen
cells end 0.037 (tt03) / 0.054 (tt02) nats lower over the last ninth -- the early 0.03 / 0.29 gap at step 3000 shrinks
but persists. Across pairs (and vs s057's 3.947) the raw loss is NOT comparable (different temperatures). The trajectories
of the full cells reproduce the 75-min tests to 0.02 at every step. Probes: the pacer probed snapshots during training;
the 1247k probes (and tt03s043f's 768k) are running at 18:40; ladders + feature_stats follow in the next block.

### STABILISER TESTS DONE 2026-11-08 07:05: ALL EIGHT corrected-pair cells learn; the four full C/12 cells are LAUNCHED
Train-log loss (`Train: [1/3][N/8660]`), 75-min 1-GPU tests, lr32, from scratch; ln 4096 = 8.318 is the dead point.

| cell | step 1 | 100 | 300 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| tt03s043 (plain) | 9.107 | 8.154 | 8.071 | 7.834 | 7.271 | 6.681 | 6.268 | 5.842 | - | LEARNS |
| tt03s043w (temp warm-up) | 8.456 | 8.281 | 8.246 | 8.109 | 7.456 | 6.497 | 6.158 | 5.796 | - | LEARNS |
| tt03s043f (prototypes frozen 1500) | 9.107 | 8.328 | 7.802 | 7.557 | 7.418 | 7.160 | 6.040 | 5.667 | 5.520 | LEARNS |
| tt03s043wf (both) | 8.463 | 8.307 | 8.123 | 8.022 | 7.784 | 7.228 | 6.096 | 5.702 | - | LEARNS |
| tt02s029 (plain) | 9.996 | 8.022 | 7.924 | 7.652 | 7.158 | 6.798 | 6.222 | 5.817 | 5.553 | LEARNS |
| tt02s029w | 8.463 | 8.280 | 8.241 | 8.084 | 7.340 | 6.237 | 5.978 | 5.658 | - | LEARNS |
| tt02s029f | 9.996 | 8.505 | 7.588 | 7.210 | 7.062 | 6.613 | 5.582 | 5.304 | 5.260 | LEARNS |
| tt02s029wf | 8.457 | 8.307 | 8.114 | 7.993 | 7.681 | 6.735 | 5.674 | 5.388 | 5.272 | LEARNS |

Reading:
  * The step-1 arithmetic holds for the corrected pairs: 9.107 = ln K + 0.79 at student 0.043 (predicted 0.9), 9.996 =
    ln K + 1.68 at 0.029 (predicted 2.0). Both PLAIN cells pass through the de-peaking phase (closest approach to ln K:
    8.07 at step 300 for tt03s043, 7.92 for tt02s029 -- never within 0.25 nats, vs s057's 8.22) and keep descending. So
    the 2026-11-07 collapse was the INVERTED ratio (student sharper than the teacher) plus the 3.7 / 7.7-nat excess, not
    the lower scale as such: at the correct 0.7 ratio an excess of 2 nats is survivable without any stabiliser.
  * Temperature warm-up (w) does what it was built for -- step-1 loss 8.46 = the baseline's, no de-peaking phase -- but
    once the ramp ends (step 1559) its loss is within 0.05 (tt03) / 0.16 (tt02) of the plain cell: the warm-up buys
    nothing that the plain recipe does not get for free at these pairs.
  * Prototype freeze (f) is the one variant with a DIFFERENT trajectory: while frozen (steps < 1500) it descends slower
    (only the backbone/MLP can move: 7.16 vs 6.68 at 1500 for tt03), then drops 1.1 nats in the 500 steps after the
    unfreeze and ends LOWER than the plain cell at matched temperature: 5.52 vs ~5.55 (tt03, step 3000, plain interpolated)
    and 5.26 vs 5.55 (tt02, step 3000, -0.29). Same temperatures from step 0, so within a pair this IS a like-for-like
    loss comparison; whether it is a feature gain or just a different route to the same place is a probe question.
    wf tracks f after the ramp (5.27 vs 5.26 at 3000 for tt02).

LAUNCHED 2026-11-08 07:15 (one GPU each, gpu|blackwell, cu128 container, 26 cores / 256 GB like m08/m09 which completed
in 10.5 h; p1g_ prefix -> pacer counts the real gres and probes the 7 snapshots automatically):

| cell | job | teacher / student | stabiliser | question |
|---|---|---|---|---|
| P5E.Sc12.lr32tt03s043 | 7001028 | 0.03 / 0.043 | none | next scale step at ratio 0.7 (the PI's 2026-11-07 cell, ratio corrected) |
| P5E.Sc12.lr32tt03s043f | 7001029 | 0.03 / 0.043 | prototypes frozen 1500 steps | does the freeze change the features, not just the route |
| P5E.Sc12.lr32tt02s029 | 7001030 | 0.02 / 0.029 | none | two steps down (the PI's second cell, corrected) |
| P5E.Sc12.lr32tt02s029f | 7001031 | 0.02 / 0.029 | prototypes frozen 1500 steps | freeze at the harder pair (largest early loss difference) |

Not launched: the w / wf variants (the warm-up is redundant with the plain recipe here; add on the PI's call). Readout
at the end: probe / LDA / rank ladders vs s057 (0.5065 / 0.4608 / 90.7) and vs each other; never the raw loss across pairs.
Collapsed and test run dirs (sonata/p5e/_collapsed_*, _lrtest_*) and the 21 untracked lrtest configs are kept until the PI
decides.

### 1-GPU memory probes for M / L at the full batch (PI question 2026-11-09 19:00; memtest_1gpu.sbatch, 25 min each, cu128 container)
Real configs, batch 48 on ONE GPU, nvidia-smi 10-s samples over ~700 (L) / ~1090 (M) iterations, throwaway dirs sonata/p5e/_memtest_* (5.5 GB, to delete with the other _ dirs):
| cell | GPU | peak | p95 | s/iter (1 GPU, batch 48) |
|---|---|---|---|---|
| L (Lc1.lr8 config) | B200 183 GB (7059979) | 116 GB | 90 GB | 2.43 |
| L (Lc1.lr8 config) | H200 144 GB (7059981) | 107 GB | 91 GB | 2.49 |
| M (Mc12.lr32 config) | B200 (7059980) | 73 GB | 58 GB | 1.63 |
| S (1-GPU lrtest cells, 85-min samples) | H200/B200 | 51-56 GB | | 1.40 (B200) |
| XL at 12/GPU (4xH200 smoke 2026-10-27) | H200 | 55 GB | | 2.21 (4 GPU) |
Reading: M and S fit one GPU of either kind with >2x headroom; L fits one H200 with ~25% headroom over a 700-iteration
peak (a rarer large event could exceed it: prefer B200 for 1-GPU L, or 2 GPUs = ~60 GB each, which is safe anywhere);
XL at 48 on one GPU (~200 GB extrapolated) does not fit, XL at 2 GPUs (~110 GB each) is marginal on H200.
1-GPU L runs at 2.45 s/iter vs 1.09 s/iter on 4 GPUs: 2.2x the wall time for 1/4 the GPUs (1.8x more GPU-efficient).
Wall-time per 1-GPU cell at these rates (iters C/36 8,660 / C/12 25,980 / C/4 77,940): S 3.4 / 10 / 30 h, M 3.9 / 12 / 35 h,
L 5.9 / 18 / 53 h (C/4 L needs 2 links); XS unmeasured (~S). L at C on one GPU = 212 h (5 links).

### SATURATION TEST, C/4 cell DONE 2026-11-10 09:32 (P5E.Sc4.lr16tt04s057: S at C/4, lr16, teacher/student 0.04/0.057, 1 H200, 32 h)
Train-log: epoch 7/8/9 means 3.7697 / 3.7057 / 3.6664, last-ninth mean 3.6585 (NOT comparable to S9's 0.07/0.1 loss; temperature cells
compare on probe / LDA / rank only). All 9 probes complete (pacer); feature_stats array 7081753 DONE 09:59.
LDA mIoU / effective rank (tt04s057 vs S9): 24k 0.243/42 vs 0.247/50; 48k 0.262/21 vs 0.269/28; 96k 0.270/26 vs 0.285/35;
192k 0.327/38 vs 0.335/51; 384k 0.376/55 vs 0.376/64; 768k 0.453/78 vs 0.427/80; 1.54M 0.498/102 vs 0.473/98;
2.30M 0.510/104 vs 0.498/97; 3.07M 0.521/100.5 vs 0.509/90.8 (dLDA +0.013 final, +0.026 at 768k-1.5M). LDA tracks the probe
ladder (same crossover at 384k, same shrinking late lead); rank starts LOWER (condenses first) and ends HIGHER (+10) as at C/12.
Probe ladder (final mIoU of the completed probe) vs S9 (same config at 0.07/0.1):
| images | 24k | 48k | 96k | 192k | 384k | 768k | 1.54M | 2.30M | 3.07M |
|---|---|---|---|---|---|---|---|---|---|
| tt04s057 | 0.2681 | 0.2998 | 0.3209 | 0.3704 | 0.4329 | 0.4994 | 0.5474 | 0.5601 | **0.5710** |
| S9 | 0.2710 | 0.3034 | 0.3319 | 0.3767 | 0.4295 | 0.4794 | 0.5200 | 0.5450 | **0.5562** |
| diff | -0.003 | -0.004 | -0.011 | -0.006 | +0.003 | +0.020 | +0.027 | +0.015 | **+0.015** |
Same time course as at C/12 (at/below baseline through 192k, gain from 768k): the sharper fixed-ratio pair is a LATE gain again.
Final gain +0.015 at C/4 vs +0.024 at C/12 (0.5065 vs 0.4823): the gain SHRINKS with compute (paired SE ~0.0013, so both are real).
The S cell at 0.04/0.057 lands at 0.571 = the M cell at C/4 (M4 0.568) and above the probe law's S point.
Per-class final IoU (tt04s057 / S9 / diff): electron 0.693/0.676/+0.017, muon 0.902/0.899/+0.003, pion 0.304/0.286/+0.018,
proton 0.733/0.701/+0.032, gamma 0.484/0.463/+0.021, michel 0.371/0.332/+0.039, delta 0.558/0.554/+0.004, led 0.523/0.539/-0.016.
Gain = proton / michel / gamma / pion / electron (the classes that gain most from C/12 -> C/4 compute), led loses 0.016 as at C/12.
Reading for the saturation question: at C/4 (3.07M images, below the ~9M-image knee) the recipe behaves like extra compute worth
roughly one width step; whether it moves the knee is the full-C cell's question (P5E.Sc1.lr8tt04s057, epoch 9/36 at 1.45 s/iter,
~126 h total -> links 1-3 suffice, the 4th (7035138) is spare). Compare its ladder with Sc1.lr8 (0.606) and the law point 0.633.

### Full-C temperature cell COMPLETE (P5E.Sc1.lr8tt04s057, 7023680 link 3 done 2026-11-14 06:18, 125 h on B200): the gain shrinks to +0.008 at C

Probe ladder (pacer, final_mIoU, 64 epochs; 16 snapshots; the final probe 7214663 done 08:29):
| images | 24k | 48k | 96k | 192k | 384k | 768k | 1.54M | 3.07M | 4.61M | 6.14M | 7.68M | 9.22M | 10.75M | 12.29M | 13.82M | 14.96M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S at C, 0.04/0.057 | 0.2501 | 0.2745 | 0.2866 | 0.2883 | 0.3515 | 0.4333 | 0.5224 | 0.5675 | 0.5889 | 0.6024 | 0.6083 | 0.6107 | 0.6122 | 0.6131 | 0.6136 | 0.6137 |
| S at C, 0.07/0.1 (Sc1.lr8) | 0.2524 | 0.2765 | 0.2929 | 0.2995 | 0.3559 | 0.4294 | 0.4988 | 0.5536 | 0.5774 | 0.5908 | 0.5991 | 0.6016 | 0.6049 | 0.6062 | 0.6062 | 0.6061 |
| diff | -0.0023 | -0.0020 | -0.0063 | -0.0112 | -0.0044 | +0.0039 | +0.0236 | +0.0139 | +0.0115 | +0.0116 | +0.0092 | +0.0091 | +0.0073 | +0.0069 | +0.0074 | +0.0076 |

Same time course as at C/12 and C/4 (at or below the baseline through 192k, gain from 768k), and the final gain keeps shrinking
with compute: **+0.024 at C/12, +0.015 at C/4, +0.0076 at C** (0.6137 vs 0.6061; paired SE 0.0013, so still real but one
third of the C/12 value). The ladder is flat from 9.2M images (0.6107 -> 0.6137 over 5.7M images = +0.003) exactly like the
uniform cell (0.6016 -> 0.6061): the sharper fixed-ratio temperature does NOT move the images-seen knee, it lifts the plateau by
a shrinking offset. Temperature is closed as a knee mechanism. Held-out loss (native temperature; not comparable to the 0.07
cells): **3.670** (`pretext_loss_asis_seed0.json`, 5000 val events, eval mode; train subset 3.6704, gap 0.0004). Decompositions
(array 7220150, cmds_tt04s057_final_2026-11-14.txt; val, n_points-weighted) at 0.07 and at the cell's own 0.04, next to the
uniform cell at the same snapshots:

| images | uniform H(q) / KL / loss (0.07) | 0.04/0.057 cell read at 0.07 | 0.04/0.057 cell read at 0.04 |
|---|---|---|---|
| 6.14M | 3.696 / 0.946 / 4.643 | 4.737 / 1.177 / 5.914 | 2.464 / 1.400 / 3.864 |
| 7.68M | 3.672 / 0.970 / 4.642 | 4.709 / 1.183 / 5.892 | 2.401 / 1.421 / 3.822 |
| 9.22M | 3.657 / 0.969 / 4.626 | 4.683 / 1.189 / 5.872 | 2.358 / 1.417 / 3.776 |
| 10.75M | 3.643 / 0.983 / 4.626 | 4.685 / 1.200 / 5.885 | 2.343 / 1.426 / 3.769 |
| 12.29M | 3.674 / 0.937 / 4.611 | 4.680 / 1.162 / 5.842 | 2.331 / 1.371 / 3.702 |
| 13.82M | 3.675 / 0.904 / 4.579 | 4.678 / 1.150 / 5.828 | 2.321 / 1.337 / 3.658 |
| 14.96M | 3.674 / 0.896 / 4.569 | 4.680 / 1.144 / 5.825 | 2.321 / 1.325 / 3.645 |

H(q) of the 0.04/0.057 cell is flat from 9.2M at BOTH read-out temperatures (0.07: 4.683 -> 4.680; 0.04: 2.358 -> 2.321), the
same plateau as the uniform cell (3.657 -> 3.674); the anneal gain is again all KL (-0.045 at 0.07, -0.09 at 0.04) and the
held-out loss moves 3.776 -> 3.645 while the probe moves 0.6107 -> 0.6137. The 0.07 read-out of a 0.04-trained prototype
table is a flatter target (H 4.68 vs 3.67), so the two cells' H(q) values are not on one scale; the shape is. Figure
`exp/probes/analysis/hq_kl_vs_images_2026-11-14.png` (plot labels "(running)" retired).

### Blackwell cross-arch verdict: B200 = H200 within noise (P5E.Sc1.lr8BW1 COMPLETED 2026-11-12 14:06)

The 1-GPU B200 repeat of S at C (cu128 container, batch 48 on one GPU, chain 6978897-99, 3 links with two mid-epoch
resumes) against the 4x H200 fit cell P5E.Sc1.lr8 (same seed, same config, cu124 container, 12 per GPU):

| axis | B200 (BW1) | H200 (Sc1.lr8) | diff | scale of a real effect |
|---|---|---|---|---|
| held-out pretext loss, 5000 events, eval (`pretext_val_loss.py`) | 4.5118 | 4.5232 | -0.011 | LR x2 = 0.026; C/4->C tier step 0.118 |
| train-log, last-4-epoch iteration mean | 4.1053 | 4.1057 | -0.0004 | single epochs differ by <= 0.018 either way |
| H(q) / KL / loss at the end (0.07, n-weighted) | 3.656 / 0.911 / 4.567 | 3.674 / 0.896 / 4.570 | -0.018 / +0.015 / -0.003 | H200 snapshot wiggle 10.75M->13.8M: 3.643 / 3.674 / 3.675 |
| H(q) / KL / loss at 9.2M images | 3.679 / 0.979 / 4.658 | 3.657 / 0.969 / 4.626 | +0.022 / +0.010 / +0.032 | same |
| probe final_mIoU, 15 snapshots 24k..13.8M | mean diff +0.0008, range -0.0029..+0.0043 | | | paired-bootstrap SE 0.0013 |
| probe at 13.8M | 0.6074 | 0.6062 | +0.0012 | |
| probe at the final snapshot 14.96M (7150794, done 2026-11-13 01:12) | 0.6073 | 0.6061 | +0.0012 | 16 of 16 snapshots within 0.0043 |

Per-snapshot probe differences B200 - H200 (24k, 48k, 96k, 192k, 384k, 768k, 1.5M, 3.1M, 4.6M, 6.1M, 7.7M, 9.2M, 10.75M,
12.3M, 13.8M): +0.0009 +0.0006 +0.0003 +0.0032 +0.0011 +0.0026 +0.0043 +0.0026 -0.0029 -0.0025 -0.0025 +0.0010 +0.0003
+0.0013 +0.0012 -- no sign drift, nothing beyond 3.3 SE at any single point and the mean is 0.6 SE from zero.

Verdict: no architecture (or container, or 1-GPU-vs-4-GPU gradient accumulation / BN-free batch split) effect is resolvable
above the noise of a single run. Rule update: 1-GPU B200 cells trained with `submit_pretrain_1gpu.sbatch` are
fit-comparable with the H200 grid (the pacer already places 1-GPU S cells on whichever of gpu/blackwell frees first). What
this pair cannot separate: the -0.011 held-out / +-0.02 H(q) residuals from seed-level noise (same seed, nondeterministic
kernels). The C/36 and C/12 seed repeats (7150257-62) give the measured SD to put next to these numbers; if the held-out SD
comes out >= 0.01 the B200 residual is indistinguishable from a reseed, which is the working assumption now. Loss
numbers: the BW1 held-out 4.5118 is a second measurement of the S@C lr8 point and can be averaged with 4.5232 (4.5175) in
the fit if the PI wants it; the fit currently uses the lr4 value 4.4971 for S@C held-out, unchanged.

### Steps vs images by gradient accumulation: C/4 pilots LAUNCHED 2026-11-13 16:45 (PI) -- S at C/4 IMAGES with 4 x 48 accumulation

Why accumulation and not batch 192: the Sinkhorn-Knopp target is solved per step over all matched masked points of the
GLOBAL batch (all-reduced across ranks; <= 48 x 20,480 x 0.7 ~ 690k points, <= ~170 per prototype), so a bigger batch changes
the objective's per-step statistics. Four micro-batches of 48 per optimizer step keep them identical to every cell and move
only the optimizer / LR schedule / EMA teacher / WD schedule to a 192-image clock (model hooks + WeightDecaySchedular tick per
optimizer step since commit 4e536ad; GPU-verified 7193058/9; snapshots stay at the image anchors).
| cell | lr (optimizer step) | EMA momentum per step | teacher horizon | links | question |
|---|---|---|---|---|---|
| P5E.Sc4.lr16ga4 | 1.6e-3 (= S9) | 0.994 | 167 steps = 32k images | 7199569/70 | LR bracket, low |
| P5E.Sc4.lr32ga4 | 3.2e-3 (sqrt co-scaling) | 0.994 | 32k images | 7199571/72 | LR bracket, predicted optimum |
| P5E.Sc4.lr64ga4 | 6.4e-3 (linear co-scaling) | 0.994 | 32k images | 7199573/74 | LR bracket, high |
| P5E.Sc4.lr32ga4m976 | 3.2e-3 | 0.976 (= 0.994**4) | ~8k images = the cells | 7199575/76 | teacher clock vs optimizer clock |
All: 9 epochs = 3,741,120 images = 19,485 optimizer steps (S9: 77,940), WD 0.04 (exposure int lr*wd = 5.0 like S9 at lr32),
micro-batch 48, one GPU (gpu|blackwell), ~30 h B200 / ~60 h H200. Reference S9 (held-out 4.615, train-log 4.1832, probe
0.5562). Readings at C/4: the best ga4 cell = S9 -> at this tier loss follows images (expected below the knee); ga4 well
above S9 -> step-limited at C/4 (then the C-images run would read "steps"); m976 vs lr32ga4 isolates the EMA horizon.
Then the C-images cells (P5E.Sc1.lr16ga4 / lr32ga4, drafted) at the pilot's LR: ~4.615 = S9 -> loss follows STEPS;
~4.50 = Sc1.lr8 -> follows IMAGES; ~4.33 (early-slope law) -> the extra batch-48 steps hurt. Smoke run dir
sonata/p5e/_smoke_ga4_Sc4.lr32ga4 (3 snapshots) is deletable.

**Interim 2026-11-14 15:50** (epoch 7/9, ~2.88M images, before the anneal; all four chains end ~23:00 today inside link 1):
train-log mean of the last 200 micro-batches lr16 / lr32 / lr64 ga4 = 4.396 / 4.347 / 4.314 at 2.88M images (S9 at the same
images 4.236); m976 4.313 at 2.79M (S9 4.262). Per image the accumulation cells are 0.08-0.16 nats behind S9 and the LR order
is monotone (lr64 best, bracket not closed at the top); m976 matches lr64 at the lower LR. Probes at matched images:
| cell | 768k | 1.54M | 2.30M |
|---|---|---|---|
| S9 (batch 48 cosine) | 0.4794 | 0.5200 | 0.5450 |
| lr16ga4 | 0.4374 | 0.4854 | 0.5068 |
| lr32ga4 | 0.4438 | 0.4873 | 0.5117 |
| lr64ga4 | 0.4492 | 0.4999 | 0.5236 |
| lr32ga4m976 | 0.4562 | 0.5191 | 0.5464 |
The teacher-clock cell (m976: EMA horizon ~8k images like every batch-48 cell) is ON the S9 probe curve at 1.54M and 2.30M
while the three 0.994 cells are 0.02-0.04 below: at matched images the EMA horizon in images, not the optimizer step count,
sets the probe. The loss gap (m976 still +0.05 above S9 per image) is the optimizer-path-length part. Final readings after
the anneal.

### C/4 gradient-accumulation pilots RESULT (2026-11-15 00:30): the teacher clock in IMAGES sets the probe; the loss gap to S9 is all H(q) (less sharpening with 4x fewer optimizer steps) and shrinks with LR and with the shorter EMA horizon

All four chains COMPLETED 2026-11-14 ~22:50-23:37 (link 1 30.5-31.2 h: three on one B200 pax184, m976 on one H200 pax008;
link 2 exited in <= 31 s). 9 epochs = 3,741,120 images = 19,485 optimizer steps (S9: 77,940), WD 0.04, micro-batch 48,
cosine to 0. Held-out = `pretext_val_loss.py` (5000 val events, eval; array 7232211, cmds_ga4_pilots_final_2026-11-14.txt);
train-log = last-ninth mean; probe = pacer final_mIoU at the 3.07M snapshot (the C/4 convention, S9 0.5562); H(q)/KL at 0.07.

| cell | lr / step | EMA per step (horizon) | held-out | mask / roll / unmask | train-log | probe 3.07M | H(q) / KL / loss at 3.74M |
|---|---|---|---|---|---|---|---|
| S9 (batch 48, 77,940 steps) | 1.6e-3 | 0.994 (8k images) | **4.6150** | 4.403 / 4.795 / 4.631 | **4.1832** | **0.5562** | 3.850 / 0.787 / 4.637 |
| Sc4.lr16ga4 | 1.6e-3 | 0.994 (32k images) | 4.7695 | 4.350 / 4.773 / 4.977 | 4.3676 | 0.5161 | 4.145 / 0.634 / 4.779 |
| Sc4.lr32ga4 | 3.2e-3 | 0.994 (32k) | 4.7491 | 4.325 / 4.758 / 4.957 | 4.3130 | 0.5227 | 4.096 / 0.646 / 4.741 |
| Sc4.lr64ga4 | 6.4e-3 | 0.994 (32k) | 4.7031 | 4.294 / 4.717 / 4.901 | 4.2710 | 0.5358 | 4.054 / 0.654 / 4.707 |
| Sc4.lr32ga4m976 | 3.2e-3 | 0.976 (8k images) | **4.6335** | 4.397 / 4.782 / 4.677 | 4.2532 | **0.5566** | 3.954 / 0.735 / 4.690 |
| C/12 fit cell Sc12.lr32 (26k steps, 1.25M images) | 3.2e-3 | 0.994 | 4.9548 | | 4.4873 | 0.4823 | 4.317 / 0.654 / 4.971 |

Probe ladders at matched images (S9 / lr16 / lr32 / lr64 / m976): 768k 0.4794 / 0.4374 / 0.4438 / 0.4492 / 0.4562;
1.54M 0.5200 / 0.4854 / 0.4873 / 0.4999 / 0.5191; 2.30M 0.5450 / 0.5068 / 0.5117 / 0.5236 / 0.5464; 3.07M above.

Readings:
1. **Neither pure rule.** A steps rule puts a 19.5k-step run at or above the 26k-step C/12 cell (held-out >= 4.95, H(q) >= 4.32);
   an images rule puts it on S9 (4.615). The 0.994 cells land at 4.70-4.77, i.e. 75-85 % of the way from the steps prediction
   to the images prediction, and the m976 cell at 4.634 is within one seed SD (0.016-0.027) of S9. Images seen carry most of
   the loss; the residual is an optimizer-clock term.
2. **The residual is all H(q).** Every accumulation cell has a FLATTER teacher than S9 (H(q) +0.10 m976, +0.20 lr64, +0.25
   lr32, +0.30 lr16) and a LOWER KL (0.63-0.74 vs 0.787): with fewer optimizer steps the prototype assignments sharpen less,
   and the student matches the softer targets more easily. The decomposed loss gap (+0.05 to +0.14) is H(q) minus the KL
   relief. This is the same quantity that saturates at the knee: sharpening is a step-clock process, the KL is not.
3. **The teacher horizon in images sets the probe.** m976 (EMA horizon ~8k images like every batch-48 cell, at a quarter of the
   steps) is on the S9 probe at every anchor from 1.54M (0.5191/0.5464/0.5566 vs 0.5200/0.5450/0.5562) while the 0.994 cells
   (horizon 32k images) are 0.02-0.04 below, monotone in LR. The feature quality follows the teacher's image clock, not the
   optimizer step count; the loss still carries a +0.019 held-out / +0.070 train-log step penalty for m976.
4. **LR.** The sqrt co-scaling prediction (lr32) was wrong: the bracket is monotone to lr64 on every axis (held-out 4.770 ->
   4.749 -> 4.703), so the per-step optimum at 4x accumulation is at or above 6.4e-3 (linear co-scaling or more). The m976
   cell at lr32 beats lr64 at 0.994 on every axis: the momentum convention matters more than the LR step.
5. **Term structure.** The 0.994 cells beat S9 on the mask term (4.29-4.35 vs 4.403) and lose it all on the unmask term
   (4.90-4.98 vs 4.631); m976 restores the S9 pattern (4.397 / 4.677). The slow teacher mainly hurts the full-view consistency
   term.

Consequence for the C-images cells (the steps-vs-images test proper, drafted Sc1.lr16ga4 / lr32ga4): the clean test uses the
m976 convention (teacher horizon fixed in images, so only the optimizer clock changes) at lr >= lr64 per step; without it a
4x-slower teacher confounds the reading. Forecast under reading 2: a C-images m976 cell at 4x fewer steps should sit ABOVE
Sc1.lr8 (4.497-4.523) by the H(q) shortfall, which is what the steps-rule knee predicts; the images rule predicts ~4.50.
Launch, LR and momentum = PI call (the C-images cells are ~120 h on a B200 / ~240 h on an H200, 3-5 chain links).

### DOS study phase 2 RESULT (2026-11-16 21:45 loss axis; 2026-11-17 12:20 probe axis): batch sweep at base lr16 -- probe batch-independent 24..192 at C/12, -0.007 at batch 192 at C/36; momentum 0.994^(B/48) confirmed on the loss but the 2x-horizon control LEADS the uncooled probe at 1.25M

Cells `P5E.Sc12.{b24lr11,b24lr8,b96lr23,b96lr32,b96lr32m994,b192lr32,b192lr64}dosw` (7255482-88, 1 GPU each, 9.5 h (b96/b192)
to 10.5 h (b24) for 3 epochs = 1,247,040 images, 2026-11-16 09:24 -> 18:04-20:00). LR from 1.6e-3 at batch 48 by the sqrt rule
(b24lr11 1.131e-3, b96lr23 2.263e-3, b192lr32) or the linear rule (b24lr8, b96lr32, b192lr64); momentum 0.994^(B/48) (0.997 /
0.988 / 0.976) with one batch-96 control at 0.994; warm-up fixed at 74,880 images; b192 = micro-batch 96 x 2 accumulation
(Sinkhorn population 96). Branches `.cd1` (498,816 images) all done 13:20-14:43 (34-43 min); `.cd3` (1,496,448 images) b96 done
19:47-19:51, b192 ~20:40, b24 ~22:15. Analysis array 7271889 (cmds_dosw_phase2_cd1_ep_2026-11-16.txt, 50 tasks, all COMPLETED
21:41); the four remaining cd3 branches: array 7274604 (cmds_dosw_phase2_cd3_rest_2026-11-16.txt, 8 tasks, COMPLETED 22:25). GA branch check (b192lr32.cd1, first ga=2 cooldown
ever run): LR 3.2e-3 -> 1.66e-3 at loader iter 200 (= optimizer step 100 of 433, 1-sqrt(100/433)) -> 0 at loader iter 866,
WeightDecaySchedular started at step 2165, StopAtIter saved at loader iter 5196 -> optimizer-step/loader-iteration split correct.

Held-out loss (`pretext_val_loss.py`), effective prototypes and H(q) (`pretext_loss_by_class.py`), batch-48 rows from phase 1:

| cell | B | lr | mom | ep1 loss | cd1 loss | cd1 effP | cd1 H(q) | ep3 loss | cd3 loss | cd3 effP | cd3 H(q) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr8 | 48 | 0.8e-3 | 0.994 | 3.5383 | 3.4722 | 2948 | 5.983 | - | 3.1897 | 2231 | 5.479 |
| lr16 (base) | 48 | 1.6e-3 | 0.994 | 3.4678 | 3.4034 | 2946 | 5.883 | 3.1985 | 3.1571 | 1973 | 5.454 |
| lr32 | 48 | 3.2e-3 | 0.994 | 3.4206 | 3.3523 | 2796 | 5.812 | 3.2207 | 3.1666 | 1953 | 5.453 |
| lr64 | 48 | 6.4e-3 | 0.994 | 3.3989 | 3.3236 | 2763 | 5.775 | 3.2338 | 3.1766 | 1865 | 5.443 |
| lr128 | 48 | 12.8e-3 | 0.994 | 3.4091 | 3.3204 | 2646 | 5.778 | 3.2353 | 3.1619 | 1960 | 5.429 |
| b24lr8 (linear) | 24 | 0.8e-3 | 0.997 | 3.4736 | 3.4060 | 2961 | 5.892 | 3.2159 | 3.1755 | 1994 | 5.482 |
| b24lr11 (sqrt) | 24 | 1.131e-3 | 0.997 | 3.4372 | 3.3742 | 2913 | 5.839 | 3.2053 | 3.1594 | 1947 | 5.462 |
| b96lr23 (sqrt) | 96 | 2.263e-3 | 0.988 | 3.5033 | 3.4384 | 2939 | 5.925 | 3.2112 | 3.1688 | 2057 | 5.476 |
| b96lr32 (linear) | 96 | 3.2e-3 | 0.988 | 3.4794 | 3.3994 | 2828 | 5.874 | 3.2124 | 3.1721 | 1931 | 5.482 |
| b96lr32m994 (mom ctrl) | 96 | 3.2e-3 | 0.994 | 3.7097 | 3.6466 | 3132 | 6.295 | 3.2744 | 3.2098 | 2607 | 5.547 |
| b192lr32 (sqrt, 2x96) | 192 | 3.2e-3 | 0.976 | 3.5501 | 3.4856 | 2958 | 5.996 | 3.2370 | 3.1856 | 1975 | 5.499 |
| b192lr64 (linear, 2x96) | 192 | 6.4e-3 | 0.976 | 3.5016 | 3.4273 | 2758 | 5.911 | 3.2141 | 3.1675 | 2031 | 5.453 |

Probes so far (final mIoU, 64 evals unless (n)): b192lr32 uncooled 0.5355 @416k, 0.5612 @831k, 0.5637(56) @1.25M; cd1 0.5427;
cd3 0.5765(50, running). b192lr64 uncooled 0.5390 @416k, 0.5616 @1.25M; cd1 0.5469(53); cd3 0.5682(24, running). Batch-48 comparators: lr16 0.5450 / 0.5654 uncooled,
cd1 0.5506, cd3 0.5718; lr32 0.5463 / 0.5579, cd1 0.5541, cd3 0.5651. Per-class cd1 IoU, b192lr32 vs lr16 / lr32: pion 0.267 vs
0.269 / 0.268, gamma 0.473 vs 0.471 / 0.470, electron 0.682 = 0.682, but proton 0.674 vs 0.690 / 0.701, michel 0.293 vs 0.313 /
0.323, delta 0.534 vs 0.551 / 0.558. b24 and b96 ladders: pacer in progress (first snapshots only), ~55 probes queued.

Interim readings (loss axis; probe readings wait for the b24/b96 ladders):

1. **Momentum must follow the batch.** The batch-96 control at 0.994 (teacher horizon 2x longer in images than the 0.988 cell)
   is +0.247 cooled held-out at C/36 and +0.038 at C/12, with H(q) 6.295 vs 5.874 and 3132 vs 2828 effective prototypes (2607 vs
   1931 at cd3). Same signature as the ga4 0.994 pilots (+0.09..0.15, all in H(q)): the flatter teacher is a horizon effect. The
   0.994^(B/48) rule is the right default for the rest of the study; its probe cost is still to be read.
2. **LR rule at fixed batch, C/36 cooled loss:** b24 sqrt (lr11) 3.374 < linear (lr8) 3.406; b96 linear (lr32) 3.399 < sqrt (lr23)
   3.438; b192 linear (lr64) 3.427 < sqrt (lr32) 3.486. At C/36 the loss picks the HIGHER LR of every pair, exactly as the batch-48
   bracket was monotone to lr128: it is the target-concentration (step-clock) gain, not a recipe signal. At C/12 the b96 pair is flat
   (3.1688 vs 3.1721, noise 0.02), as the batch-48 bracket was flat. Loss cannot pick the rule; the probes will.
3. **Batch at matched images and matched LR 3.2e-3 (cooled, C/36):** 3.352 (48) < 3.399 (96) < 3.486 (192 via 2x96), with effective
   prototypes 2796 -> 2828 -> 2958 and H(q) 5.81 -> 5.87 -> 6.00: fewer optimizer steps per image = less concentration = higher
   loss, again the step clock. With the per-batch best LR the ordering is the same (24: 3.374, 48: 3.320, 96: 3.399, 192: 3.427)
   except that batch 24 does NOT gain from its 2x steps. At C/12 b96lr32 cooled (3.1721) = lr32 cooled (3.1666) within noise:
   the batch penalty on the loss vanishes at C/12 the way the LR dependence did. With all cd3 rows in (22:25): best-LR cooled loss
   at 1.50M images is 3.159 (24) / 3.157 (48) / 3.169 (96) / 3.168 (192) -- batch-independent from 24 to 192 within the 0.02 noise
   once LR and momentum are scaled, and every cell has converged to ~1950-2050 effective prototypes (momentum control 2607). The
   only C/12 outlier besides the momentum control is b192 sqrt (lr32) at +0.029, i.e. at C/12 the b192 pair prefers the linear LR
   (6.4e-3) on loss while the b96 pair is flat; sqrt vs linear is undecided on the loss and goes to the probe.
4. **Probe, batch 192 only so far:** -0.011 vs the batch-48 optimum at C/36 (cd1 0.5427 vs lr32 0.5541; b192lr64 cd1 0.5463 at
   33 evals), but at C/12 b192lr32 is level with lr16 uncooled (0.5637 vs 0.5654) and its cooled cd3 is on track to match or beat
   lr16 cd3 (0.5741 at 27 evals vs 0.5718). The batch-192 penalty shrinks with training (critical batch grows), consistent with a
   steps-vs-images reading in which the probe follows images once enough steps have been taken. The C/36 deficit sits in proton /
   michel / delta, not in pion or gamma: no sign yet that the larger gradient batch helps the rare classes (b192 keeps the batch-96
   Sinkhorn population, so the rare-class / Sinkhorn-population hypothesis is tested by b96 vs b48 vs b24, probes pending).
5. **Per-class prototype capacity** (effective prototypes used by each class, cd1): tracks the global concentration (falls with LR:
   pion 2521 lr16 -> 2181 lr128) and is flat in batch at matched LR (pion 2349 lr32 / 2402 b96lr32 / 2571 b192lr32, i.e. the
   step-clock ordering again). Rare-class capacity is not set by the batch at C/36.
6. **lr8 cd3 (C/12):** cooled held-out 3.1897 = +0.033 vs lr16 (worst of the C/12 bracket, just above the 0.02 noise), effective
   prototypes 2231 vs 1973: at C/12 the loss is flat from lr16 to lr128 and falls off below lr16. Probe pending.

**Probe axis (2026-11-17 12:20).** Cooled branch probes (final mIoU, 64 evals) for every cell except the momentum control, whose
two branch probes failed ~180 times overnight (below) and are running now; b24 main-cell 416k / 1.25M snapshots also still queued.

| cell | B | lr rule | cd1 @499k | cd3 @1.50M | uncooled 416k | 831k | 1.25M |
|---|---|---|---|---|---|---|---|
| lr8 | 48 | | 0.5400 | 0.5729 | 0.5333 | 0.5599 | - |
| lr16 (base) | 48 | | 0.5506 | 0.5718 | 0.5450 | 0.5632 | 0.5654 |
| lr32 | 48 | | 0.5541 | 0.5651 | 0.5463 | 0.5597 | 0.5579 |
| lr64 | 48 | | 0.5443 | 0.5429 | 0.5362 | 0.5402 | 0.5352 |
| b24lr8 | 24 | linear | 0.5498 | 0.5736 | queued | queued | queued |
| b24lr11 | 24 | sqrt | 0.5543 | 0.5722 | queued | queued | queued |
| b96lr23 | 96 | sqrt | 0.5476 | 0.5725 | 0.5417 | 0.5600 | 0.5646 |
| b96lr32 | 96 | linear | 0.5510 | 0.5717 | 0.5456 | 0.5636 | 0.5653 |
| b96lr32m994 | 96 | linear, mom 0.994 | 0.5359 | **0.5799** | 0.5322 (51) | 0.5658 | **0.5754** |
| b192lr32 (2x96) | 192 | sqrt | 0.5427 | 0.5736 | 0.5355 | 0.5612 | 0.5646 |
| b192lr64 (2x96) | 192 | linear | 0.5467 | 0.5704 | 0.5390 | 0.5572 | 0.5616 |

Per-class IoU of the cooled probes (cd1 / cd3), pion and gamma = the rare-class test, proton / michel / delta = where b192 lost at C/36:

| cell | pion cd1 | gamma cd1 | proton cd1 | michel cd1 | delta cd1 | pion cd3 | gamma cd3 | proton cd3 | michel cd3 | delta cd3 |
|---|---|---|---|---|---|---|---|---|---|---|
| lr16 | 0.269 | 0.471 | 0.690 | 0.313 | 0.551 | 0.264 | 0.481 | 0.747 | 0.374 | 0.578 |
| lr32 | 0.268 | 0.470 | 0.701 | 0.323 | 0.558 | 0.258 | 0.463 | 0.737 | 0.362 | 0.576 |
| b24lr11 | 0.271 | 0.472 | 0.706 | 0.320 | 0.552 | 0.264 | 0.475 | 0.740 | 0.381 | 0.584 |
| b96lr32 | 0.273 | 0.470 | 0.693 | 0.309 | 0.549 | 0.262 | 0.483 | 0.736 | 0.375 | 0.582 |
| b96lr32m994 | 0.269 | 0.456 | 0.634 | 0.285 | 0.546 | 0.276 | 0.499 | 0.743 | 0.393 | 0.589 |
| b192lr32 | 0.267 | 0.473 | 0.674 | 0.293 | 0.534 | 0.267 | 0.493 | 0.736 | 0.379 | 0.582 |
| b192lr64 | 0.273 | 0.463 | 0.688 | 0.302 | 0.545 | 0.265 | 0.476 | 0.737 | 0.376 | 0.577 |

Readings (probe axis):

7. **Batch at matched images, cooled probe.** C/36 (499k): best per batch 0.5543 (24) / 0.5541 (48) / 0.5510 (96) / 0.5467 (192):
   batch 24 = 48, then -0.003 at 96 and -0.007 at 192 (seed SD 0.003-0.007, so 192 is a real but small loss). C/12 (1.50M): 0.5736 /
   0.5729 / 0.5725 / 0.5736 -- a 0.001 spread from batch 24 to 192, i.e. batch-independent within noise, and every per-class IoU
   within 0.01 of the batch-48 row. The b192 deficit at C/36 (proton -0.027, michel -0.030, delta -0.024 vs lr32) is gone at C/12.
   So the critical batch is ~48-96 at C/36 and >= 192 at C/12: it grows with training, and the batch-192 penalty is a
   too-few-steps effect, not a feature-quality ceiling. Together with the loss (reading 3), at C/12 a 4x larger effective batch
   costs nothing per image on any axis once LR and momentum are scaled -> data parallelism at L/XL is free at matched images.
8. **No rare-class effect of the Sinkhorn population.** Pion IoU is 0.267-0.273 (cd1) and 0.262-0.267 (cd3) for Sinkhorn
   populations of 24, 48 and 96 images; gamma 0.470-0.473 / 0.475-0.493 with no batch ordering; the per-class prototype capacity
   (reading 5) is flat in batch too. At ~50k points per image a 24-image batch still holds ~28k pion and ~5k michel points, so the
   rare classes are never absent from the marginal; the "larger batch sees rare features more regularly" mechanism would need
   batches of a few images or classes far below 0.4 % of points.
9. **LR rule.** At C/36 the probe takes the HIGHER LR of every pair (b24 sqrt +0.0045, b96 linear +0.0034, b192 linear +0.0040), as
   the loss did, and as the batch-48 optimum sat at lr32 in phase 1. At C/12 it takes the LOWER one or ties (b24 linear +0.0014,
   b96 sqrt +0.0008, b192 sqrt +0.0032), as the batch-48 optimum drifted to lr8-lr16 (lr8 cd3 0.5729 = lr16 0.5718: the C/12
   optimum is flat from lr8 to lr16). Neither rule is "right": the per-image LR optimum drifts down with compute at every batch,
   and sqrt vs linear only decides which side of it a cell lands on. For the C run this means the LR must be set by the
   C/12 -> C drift (lr8-equivalent or lower at the C/12 horizon, lower still at C), not by a batch rule.
10. **Momentum control: the slow teacher costs early and pays late, confirmed on the cooled probes (2026-11-17 15:00).** The
   0.994 cell at batch 96 (teacher horizon 2x longer in images than every other cell) is +0.25 / +0.04 on the cooled loss
   (reading 1, all H(q): flatter teacher, 2607 effective prototypes vs ~2000) and
   - cooled cd1 (499k): **0.5359 vs 0.5510** for its 0.988 twin (-0.015; proton -0.059, michel -0.024, gamma -0.014, pion -0.004),
   - cooled cd3 (1.50M): **0.5799 vs 0.5717** (+0.008; michel +0.018, gamma +0.016, pion +0.013, proton +0.007, delta +0.007),
     the best cooled probe of the whole DOS study (+0.006 over the best other cell, 0.5736; seed SD 0.003-0.007),
   - uncooled: -0.013 at 416k, +0.002 at 831k, +0.010 at 1.25M (0.5754 vs 0.5653).
   The crossover is at ~800k images on both the cooled and the uncooled axis. The early deficit sits in the local, fast classes
   (proton = dE/dx, michel) and the late gain in the classes that need context (pion track-end topology, gamma vertex gap,
   michel at the muon stop), while the fast-teacher cells REGRESS in pion during the stable phase (lr16 0.266 -> 0.258, b96lr32
   0.271 -> 0.258 from 416k to 1.25M) and plateau in gamma as their prototype count concentrates 2950 -> 2000. Reading: the
   sharpening rate of the teacher sets how long the non-local distinctions stay learnable; a 2x slower teacher delays the local
   features (cost at C/36) and keeps the non-local ones improving (gain at C/12). The ga4 pilots give the other side: a 4x
   horizon at C/4 never caught up (-0.034 at 3.07M, worst in proton), so the horizon is a time constant whose optimum grows with
   the run length -- ~2x the default at the C/12 scale, 4x too slow at C/4. This is the mirror image of the teacher-temperature
   result (sharper teacher: early gain, late loss). Consequences: (a) the EMA horizon is a probe lever in the direction OPPOSITE
   to the loss and is phase-3 knob #1; (b) it must be read at C/12 or later, never at C/36 (where it loses 0.015); (c) for the
   C run the horizon should be tested as a function of run length (x2 and x4 at C), not as a fixed factor.
11. **Feature rank does NOT carry this effect (array 7300968, feature_stats.py on the uncooled ladders).** Global effective rank
   of the probe features at 96k / 192k / 416k / 831k / 1.25M: lr16 37.9 / 48.2 / 66.4 / 80.4 / 88.3, b96lr32 38.5 / 48.1 / 65.9 /
   80.2 / 85.0, m994 - / - / 55.9 / 72.8 / 79.9. LDA mIoU: lr16 0.399 / 0.447 / 0.493 / 0.508 / 0.508, b96lr32 0.398 / 0.444 /
   0.492 / 0.506 / 0.504, m994 - / - / 0.478 / 0.509 / 0.515; LDA pion lr16 0.148 / 0.223 / 0.256 / 0.243 / 0.235, m994 0.256 /
   0.266 / 0.259. So in the constant-LR stable phase the rank rises monotonically in every cell (no mid-run peak: that peak was
   the anneal), while the LDA saturates at ~800k and LDA pion falls after 416k in the fast cells -- the rank added after 416k is
   not class-informative. The slow teacher has LOWER rank at every snapshot (-10 / -7 / -5..-8) and HIGHER LDA (+0.011 /
   +0.008 at 1.25M) and prototype-class MI (0.0785 vs 0.068). The prediction made before the array ran ("the slow teacher keeps
   the rank higher") was wrong: its gain is more class-aligned directions, not more directions. Read the horizon knob on the
   probe / LDA / prototype MI, not on the rank.

Probe-pipeline incident (2026-11-16 22:23 -> 2026-11-17 12:14): the two momentum-control branch probes failed in 25 s at wandb.init
("invalid tag ... must be between 1 and 64 characters": the run id P5E.Sc12.b96lr32m994dosw.cd1-mc_lm_416k_c12_b96lr32m994_dosw_cd1-s0
is 67 chars; every other cell is <= 61) and the pacer requeued them every pass, ~180 FAILED jobs. Because they were first in
PROBE_FIRST and the pacer fills only its deficit (2 slots) per pass, they also starved the b24 main-cell ladders overnight (b96
ladders and all other branches had already been submitted). Fix: pointcept/engines/train.py caps the wandb tag at 64 chars
(commit 50035e9, atomic replace, behaviour-identical for every existing run id); the first post-fix probe (7300708) trains.

Next: b24 uncooled ladders fill in over the day (secondary); phase 3 (EMA horizon x2 / x4 FIRST, read at C/12 cooled; then
zipf_alpha 1.0 / 1.6, at C/36-C/12 around the lr16 / batch-48..96 recipe) is drafted on request and waits for the PI's word.
Phase 2 is COMPLETE on both axes (2026-11-17 15:00).

### DOS study phase 3 RESULT (2026-11-18 07:30): EMA horizon x2 = x4 on the cooled C/12 probe (+0.010 / +0.008, best of the study), x4 still climbing; Zipf exponent 1.0 / 1.6 = null on the probe despite 3x in effective prototypes

Cells `P5E.Sc12.{lr16m997,lr16m9985,lr16a10,lr16a16}dosw` (7307213-16, launched 2026-11-17 16:17, 1 GPU B200 each, ~9 h; batch 48,
lr 1.6e-3, stable to 3 epochs), cd1 branches 7313791/7313863/7313939/7314022, cd3 branches 7323486/7323526/7323553/7323743; held-out
arrays 7323786 (cd1) and the cd3 array (cmds_dosw_phase3_cd{1,3}_2026-11-18.txt). Base = lr16dosw; m994@b96 = the phase-2 momentum
control (same horizon in images as m997 at batch 48).

| cell | knob | cd1 @499k | cd3 @1.50M | uncooled 416k | 831k | 1.25M | cd1 loss / effP / I | cd3 loss / effP / I / H(q) |
|---|---|---|---|---|---|---|---|---|
| lr16 (base) | 0.994, alpha 1.3 | 0.5506 | 0.5718 | 0.5450 | 0.5632 | 0.5654 | 3.403 / 2946 / 0.081 | 3.157 / 1973 / 0.064 / 5.454 |
| b96lr32m994 | horizon x2 at b96 | 0.5359 | 0.5799 | 0.5322 | 0.5658 | 0.5754 | 3.647 / 3132 / 0.107 | 3.210 / 2607 / 0.075 / 5.547 |
| lr16m997 | horizon x2 (0.997) | 0.5380 | **0.5817** | 0.5307 | 0.5653 | 0.5747 | 3.634 / 3129 / 0.107 | 3.211 / 2584 / 0.076 / 5.554 |
| lr16m9985 | horizon x4 (0.9985) | 0.5217 | **0.5798** | 0.5144 | 0.5566 | 0.5743 | 3.912 / 2862 / 0.132 | 3.376 / 3142 / 0.091 / 5.844 |
| lr16a10 | alpha 1.0 | 0.5496 | 0.5745 | 0.5446 | 0.5648 | 0.5673 | 3.493 / 3510 / 0.084 | 3.227 / 3003 / 0.065 / 5.422 |
| lr16a16 | alpha 1.6 | 0.5499 | 0.5745 | 0.5440 (56) | 0.5681 (44) | 0.5686 | 3.317 / 2096 / 0.088 | 3.108 / 1112 / 0.065 / 5.564 |

Per-class IoU of the cooled cd3 probes (pion / gamma / proton / michel / delta): base .264 / .481 / .747 / .374 / .578; m997 .280 /
.497 / .742 / .393 / .594; m9985 **.300** / .500 / .736 / .367 / .585; a10 .265 / .490 / .739 / .391 / .578; a16 .263 / .483 / .750 /
.381 / .585. cd1: m997 .272 / .460 / .633 / .286 / .548; m9985 .265 / .450 / **.566** / .267 / .536.

Readings:
1. **The horizon result reproduces at batch 48 and the horizon-in-images convention is exact.** m997 (0.997 at batch 48) matches the
   batch-96 momentum control on every axis: cooled cd3 loss 3.211 vs 3.210, effP 2584 vs 2607, MI 0.076 vs 0.075, cd1 probe 0.5380
   vs 0.5359, cd3 probe 0.5817 vs 0.5799, uncooled 1.25M 0.5747 vs 0.5754. Momentum 0.994^(B/48) (convention 5) is confirmed from
   the other side: what matters is the horizon in images, not the step count.
2. **x2 and x4 tie at C/12 (0.5817 / 0.5798, seed SD ~0.007), both +0.008..0.010 over the base**, the two best cooled probes of the
   study. The early cost scales with the horizon (cd1 -0.013 for x2, -0.029 for x4, all in proton / michel: x4 cd1 proton 0.566 vs
   0.690) and so does the time to cross the base: x2 leads from ~800k, x4 only at ~1.1M (uncooled 831k still -0.007), but the x4
   ladder is still climbing steeply at 1.25M (+0.018 per 831k -> 1.25M vs +0.009 for x2 and +0.002 for the base) and at 1.50M it has
   the best pion of any cell (0.300 vs 0.264) while still paying in proton (-0.011) and michel (-0.007). Reading: the horizon is a
   time constant whose optimum grows with the run length; at C/12 the optimum sits between x2 and x4, and the trend says x4 or more
   for the 12x longer C run. The ga4 pilots' x4 deficit at C/4 (-0.034) was therefore mostly the 4x fewer steps, not the horizon.
3. **Loss and prototype statistics run the other way, as in phase 2.** Cooled cd3 loss +0.054 (x2) and +0.219 (x4) over the base,
   all H(q); effective prototypes 2584 / 3142 vs 1973; prototype-class MI 0.076 / 0.091 vs 0.064. The slower teacher keeps more
   prototypes alive and they carry more class information; the probe gain is in pion / gamma / michel / delta (context classes).
4. **Zipf exponent: null on the probe, large on the partition.** alpha 1.0 / 1.6 give the same cooled probe (0.5745 / 0.5745, +0.003
   vs the base = noise) and the same cd1 (0.5496 / 0.5499), with per-class IoU within 0.01 of the base, while the effective
   prototype count spans 3003 (1.0) -> 1973 (1.3) -> 1112 (1.6) at cd3 and the cooled loss 3.227 -> 3.157 -> 3.108 (steeper prior =
   more concentration = lower loss, again not a feature gain). The prototype marginal's breadth is NOT a probe lever between 1.0 and
   1.6 at this scale; alpha stays 1.3. (Earlier: Zipf in assignment mode collapsed the target; in softmap mode it is benign.)
5. **For the C run (phase 4):** batch 48, lr 0.8e-3 (drift), alpha 1.3, momentum 0.9985 (x4) by the trend in reading 2, with x2
   (0.997) as the conservative alternative. The cheap way to settle it before committing 4.5 days: CONTINUE m997 and m9985 from
   model/epoch_3.pth to epoch 9 (C/4 = 3.74M images, ~18 h each at 1.3 s/it) with cd9 branches (15,588 steps) -- the phase-4
   continuation mechanic, and those two runs are already the first rungs of a DOS ladder at lr16.

**LDA / feature-rank addendum (array 7332237, `cmds_feature_stats_dosw3_2026-11-18.txt`, 2026-11-18 11:00).** `feature_stats.py`
on the 8 cooled phase-3 probe dirs and the m997 / m9985 uncooled ladders (base lr16 and the batch-96 m994 control uncooled for reference):

| cell | cd1 rank / LDA | cd3 rank / LDA | uncooled 416k rank / LDA | 831k | 1.25M |
|---|---|---|---|---|---|
| lr16 base | -- | -- | 66.4 / 0.4928 | 80.4 / 0.5082 | 88.3 / 0.5076 |
| b96lr32m994 (x2 control) | -- | -- | 55.9 / 0.4777 | 72.8 / 0.5092 | 79.9 / 0.5147 |
| lr16m997 (x2) | 60.5 / 0.4880 | 80.4 / 0.5208 | 58.3 / 0.4809 | 74.8 / 0.5106 | 81.6 / 0.5173 |
| lr16m9985 (x4) | 53.9 / 0.4688 | 77.7 / **0.5265** | 51.3 / 0.4608 | 69.0 / 0.5061 | 78.3 / **0.5224** |
| lr16a10 | 68.3 / 0.4972 | 86.2 / 0.5136 | -- | -- | -- |
| lr16a16 | 65.4 / 0.4978 | 83.5 / 0.5128 | -- | -- | -- |

LDA orders the cells like the probe (horizon cells above the alpha cells by 0.007-0.014 at cd3; alpha 1.0 = 1.6 within 0.001; the
early cost at cd1 scales with the horizon, -0.009 / -0.028 vs the alpha cells) and the ladders show the same crossover as the probe
(x4 last at 416k and 831k, first at 1.25M). The one difference from the probe is the order of the two horizons at C/12: LDA puts
x4 ahead of x2 (0.5265 vs 0.5208 cooled, 0.5224 vs 0.5173 uncooled) where the probe has them tied (0.5798 vs 0.5817), i.e. the LDA
axis leans the same way as the ladder trend (reading 2). Feature rank runs the other way again (x4 lowest, 77.7, alpha 1.0 highest,
86.2, at cd3; rank rises monotonically in the stable phase in every cell) -> as in reading 11, the horizon gain is not a rank gain.

Next: phase 4 (a) launched 2026-11-18 10:41 (continuations 7343607 / 7343608 + cd9 dependency branches 7343622 / 7343629); the C run
waits for the multi-GPU timing tests (7343299 / 7343300).

### DOS study phase 1 RESULT (2026-11-16 01:30): LR bracket lr16/32/64/128 at batch 48, WSD stable runs + cooled branches at C/36 (cd1) and C/12 (cd3)

Cells `P5E.Sc12.lr{16,32,64,128}dosw` (7240814-17, 1 GPU each, 9.0-9.2 h for 3 epochs = 1,247,040 images, 2026-11-15
08:29 -> 17:45). Branches: `.cd1` from epoch_1.pth cooled over 1,732 steps to 498,816 images (7242669/71/80/85, 38 min),
`.cd3` from epoch_3.pth over 5,196 steps to 1,496,448 images (7246050/84/97/99, 1.9 h), lr32 `.cd3L` over 12,990 steps to
1,870,560 images (7246085, 4.6 h). Held-out = `pretext_val_loss.py` (val list, 5,000 events, eval mode); decomposition and
prototype statistics = `pretext_loss_by_class.py` (softmap-aware). Analysis arrays 7245559/7246109/7251146
(cmds_dosw_cd1_2026-11-15.txt, cmds_dosw_cd1_retry_2026-11-15.txt, cmds_dosw_cd3_2026-11-16.txt). Note: resumed branch
runs get no config.py from the trainer (`default_config_parser` skips the dump on resume); the flat config.py was written
into the nine branch dirs by hand (scratch script dump_branch_configs.py) before the analyses could run.

Probe (final mIoU, 64 evals; uncooled stable snapshots unless marked; comparators cosine `P5E.Sc12.lr32dos`, uniform `P5E.Sc12.lr32`):

| images | lr16 | lr32 | lr64 | lr128 | cosine lr32dos | uniform lr32 |
|---|---|---|---|---|---|---|
| 24k | 0.3197 | 0.3475 | 0.3704 | 0.3824 | 0.3227 | 0.2986 |
| 48k | 0.4036 | 0.4195 | 0.4286 | 0.4327 | 0.4115 | 0.3308 |
| 96k | 0.4511 | 0.4626 | 0.4658 | 0.4620 | 0.4571 | 0.3625 |
| 192k | 0.4979 | 0.5035 | 0.5037 | 0.4923 | 0.4992 | 0.4012 |
| 384k | 0.5409 | 0.5441 | 0.5350 | 0.5097 | 0.5408 | 0.4398 |
| 416k (epoch 1) | 0.5450 | 0.5463 | 0.5362 | 0.5122 | - | 0.4239 (Sc36 final) |
| 499k cooled cd1 | 0.5506 | 0.5541 | 0.5483 | 0.5223 | - | - |
| 768k | 0.5619 | 0.5599 | 0.5406 | 0.5152 | 0.5561 | 0.4702 |
| 831k | 0.5632 | 0.5597 | 0.5402 | 0.5120 | - | - |
| 1.25M (epoch 3) | 0.5654 | 0.5579 | 0.5352 | 0.4975 | 0.5629 | 0.4823 (Sc12 final) |
| 1.50M cooled cd3 | 0.5718 | 0.5651 | 0.5429 | 0.5071 | - | - |
| 1.87M cooled cd3L | - | 0.5674 (44/64 evals) | - | - | - | - |

Held-out loss (val), prototype statistics of the mask term (effective prototypes of 4,096 from the class-prototype joint; H(q) = entropy of the softmap target per point):

| LR | ep1 uncooled 416k | cd1 cooled 499k | ep3 uncooled 1.25M | cd3 cooled 1.50M | eff. protos cd1 / cd3 | zipf slope cd1 / cd3 | H(q) cd1 / cd3 |
|---|---|---|---|---|---|---|---|
| lr16 | 3.4678 | 3.4034 | 3.1985 | 3.1571 | 2946 / 1973 | -0.72 / -1.26 | 5.883 / 5.454 |
| lr32 | 3.4206 | 3.3523 | 3.2207 | 3.1666 | 2796 / 1953 | -0.77 / -1.26 | 5.812 / 5.453 |
| lr64 | 3.3989 | 3.3236 | 3.2338 | 3.1766 | 2763 / 1865 | -0.77 / -1.30 | 5.775 / 5.443 |
| lr128 | 3.4091 | 3.3204 | 3.2353 | 3.1619 | 2646 / 1960 | -0.80 / -1.28 | 5.778 / 5.429 |

lr32 cooldown-length check: cd3 (20 %, 1.50M images) 3.1666 / probe 0.5651 vs cd3L (50 %, 1.87M images) 3.1619 / 0.5674
(44/64 evals): -0.005 nats and +0.002 probe for 2.5x the cooldown steps -> 20 % cooldown is enough; eff. protos 1953 -> 1819.
Train-log mean at the branch step equals the held-out val loss within 0.003 (lr16 epoch 1: 3.465 vs 3.468): the DOS
objective has NO train-log -> held-out offset (uniform: +0.35-0.5), consistent with the softmap target being per cloud
rather than per batch.

Readings:
1. Probe optimum: lr32 at C/36 cooled (0.554, lr16 0.551 within noise), lr16 at C/12 (0.572 vs 0.565), and lr16 is the
   lower EDGE of the bracket at C/12. lr64 and lr128 probes FALL with training past 384k images (lr128 0.515 -> 0.498),
   lr32 is flat from 768k, only lr16 still rises. The optimum moves down with compute (lr32 -> lr16 for 3x), steeper than
   the uniform family's drift; extrapolated, a C run sits near lr4.
2. Loss axis flips between tiers: at C/36 cooled the loss is monotone in LR (lr128 best by 0.08 over lr16, with fewer
   effective prototypes and a steeper rank distribution -> target concentration); at C/12 cooled the four LRs lie within
   0.02 = seed noise, lr16 nominally best. The C/36 high-LR loss advantage is a step-clock effect (same as temperature
   and gradient accumulation in the uniform family); at C/12 the loss has no LR preference while the probe spread is 0.065.
3. Effective prototypes fall with compute for every LR (~2,950 at C/36 -> ~1,950 at C/12; H(q) 5.88 -> 5.45): the softmap
   target concentrates with training independent of LR; LR only sets how fast.
4. WSD stable + 20 % branch reproduces the cosine DOS cell: lr32 cd3 0.565 at 1.50M vs cosine lr32dos 0.563 at 1.25M.
   lr16 cd3 0.572 is above uniform S at C/4 (0.556 at 3.74M images) with 2.5x fewer images, and 0.034 below uniform S at C
   (0.606 at 15M). Cooldown lifts the probe by +0.006 (lr16) to +0.010 (lr128), as in the uniform WSD test.
5. Consequence (PI 2026-11-16): bracket extended downward with `P5E.Sc12.lr8dosw` (7251371, launched 00:56, B200) + cd1/cd3;
   phase 2 (batch) waits for the lr8 cd1 probe (~07:00); base LR for phase 2 = lr16 unless lr8 wins at C/36. Recipe selection
   on probe/occupancy; the loss law within a fixed recipe along the compute axis (the probe-selected recipe costs 0.08 nats
   at C/36 and nothing at C/12 on the loss axis).


### WSD main run RESULT (2026-11-13 15:30): cooled S at 7.48M held-out 4.503 = the cosine S-at-C cell at HALF the images; WSD is a constant ~0.06 below cosine with the SAME late slope; probes converge with cosine by 4.6M images; the cooldown lowers the loss, not the probe

P5E.Sc2.lr8wsd (7095586 -> 7095587) COMPLETED 2026-11-13 15:15: 18 epochs = 7,482,240 images, 155,880 steps (warm-up 3,840,
constant lr 0.8e-3 to step 123,880 = 5.95M images, 32,000-step cooldown: LR 1-sqrt to lr/1e5, momentum cosine to 1, WD to 0.2).
Analyses: array 7193174 (cmds_wsd_main_2026-11-13.txt, 5 tasks, 8 min, no tracebacks).
**Held-out** (pretext_val_loss.py, 5k val events, eval mode): **4.5031** (train-list 4.4875, gap -0.016).
| point | images | held-out | 12-cell law (Chinchilla / saturating) |
|---|---|---|---|
| S9 cosine (C/4) | 3.74M | 4.615 | 4.646 / 4.625 |
| WSD branch cd7 (cooled) | 4.57M | 4.5455 | 4.610 / 4.585 |
| **WSD main (cooled)** | **7.48M** | **4.5031** | 4.533 / 4.512 |
| Sc1 cosine (C) lr4 / lr8 / lr8 B200 | 14.96M | 4.497 / 4.523 / 4.512 | 4.449 / 4.467 |
Branch -> end: -0.042 over 0.71 doublings = **-0.060 / doubling**; the law predicted -0.075 (the pre-registered rule "< 0.04 =
faster than both fits, ~0.075 = law holds" lands in between: roughly half the law's drop). The cosine S line S9 -> Sc1 is
-0.049 / doubling over the same decade, and the WSD points sit BELOW the cosine interpolation by -0.056 (4.57M) and -0.063
(7.48M): same late slope, constant offset. The WSD end at 7.48M equals the cosine C cell (14.96M) within the LR spread of
that cell. Reading: the flattening past ~4M images (the knee) is reproduced under a constant-LR schedule with a fixed-length
cooldown, so it is not a cosine-schedule artefact; WSD buys a constant ~0.06 nats on held-out (= the cooldown's KL gain, below).
**Train-log** (last-ninth mean of epoch 18, 962 iters): **4.1288** (law 4.121 / 4.102; Sc1.lr8 4.1057 at 14.96M; S9 4.1832;
branch 4.187) -> ON the Chinchilla law. Per-epoch last-ninth means: constant phase ep 7 4.347, 9 4.318, 11 4.294, 13 4.281,
14 4.279 (-0.083 then -0.036 / doubling); cooldown ep 15-18 4.233, 4.176, 4.150, 4.129 -> the cooldown is worth -0.150 on train-log.
**H(q) / KL / loss at 0.07** (pretext_loss_by_class.py, val, n-weighted over the three terms):
| images | WSD main H / KL / loss | cosine S at C (nearest snapshot) |
|---|---|---|
| 4.61M | 3.792 / 0.926 / 4.718 | 3.764 / 0.929 / 4.693 (4.61M) |
| 5.95M (end of stable) | 3.757 / 0.954 / 4.711 | |
| 6.14M (in cooldown) | 3.784 / 0.915 / 4.699 | 3.696 / 0.946 / 4.643 (6.14M) |
| 7.48M (cooled end) | **3.709 / 0.861 / 4.570** | 3.672 / 0.970 / 4.642 (7.68M); END 14.96M 3.674 / 0.896 / 4.570 |
H(q) at matched images is schedule-independent to +0.03 (WSD slightly HIGHER, i.e. less sharpened); the cooldown gain is all
KL (0.954 -> 0.861), and the cooled decomposition loss 4.570 equals the cosine cell's END value exactly. Same picture as the branch.
**Probes** (pacer, final_mIoU, 64 epochs; cosine Sc1.lr8 at the same snapshot in brackets):
| images | 24k | 48k | 96k | 192k | 384k | 768k | 1.54M | 3.07M | 4.61M | 5.95M | 6.14M | 7.48M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WSD main | 0.2807 | 0.3137 | 0.3294 | 0.3668 | 0.4178 | 0.4732 | 0.5224 | 0.5623 | 0.5803 | 0.5893 | 0.5923 | **0.5995** |
| cosine S at C | 0.2524 | 0.2765 | 0.2929 | 0.2995 | 0.3559 | 0.4294 | 0.4988 | 0.5536 | 0.5774 | | 0.5908 | 0.5991 (7.68M) |
| diff | +0.028 | +0.037 | +0.037 | +0.067 | +0.062 | +0.044 | +0.024 | +0.009 | +0.003 | | +0.002 | +0.000 (vs 7.68M) |
Branch cd7 (cooled from epoch 7): 3.07M 0.5644, 3.84M 0.5745, 4.57M 0.5750 vs the main run UNCOOLED at 4.61M 0.5803 -> the
cooldown lowered the loss by 0.107 and the probe by -0.005 (effective rank falls in the anneal, as in the cosine cells).
The 7.48M probe (7193135, done 2026-11-14 00:03) is 0.5995 vs the cosine cell's 0.5991 at 7.68M and 0.6061 at its 14.96M end: the cooled WSD end sits ON the cosine probe curve at matched images.
The WSD probe lead is large early (constant LR vs the cosine ramp) and converges to the cosine curve by 4.6M images (paired SE
~0.0013): on the probe axis the two schedules meet at the same image count.
**Verdict on the 2026-11-10 question** (is the images-seen saturation a schedule effect?): no. H(q) and the probe at matched
images are schedule-independent past ~4M images; the saturation is a property of data x objective (temperature / prototypes /
equipartition), not of the run-proportional schedules. WSD's benefits are a constant held-out offset (-0.06, KL only), an early
probe lead, and cheap dense grids by cooldown branches -> recommended schedule for the sweeps (2026-11-13 assessment).
Figure exp/probes/analysis/hq_kl_vs_images_2026-11-13.png / .csv regenerated with the cooled end. Fit points: the WSD cells
are NOT added to the 12-cell fit (different schedule family); they are the schedule control.

### Per-class Chinchilla vs saturating fits (PI request 2026-11-13; `plot_perclass_chinchilla_vs_saturation.py`)

Figure `exp/probes/analysis/perclass_chinchilla_vs_saturation_2026-11-13.png` (10 log-log panels: total + 9 classes). Axis =
per-class held-out pointwise loss at 0.07 from the decomposition JSONs at the END of all 12 fit cells (the four C/4 cells
were decomposed at model_last = 3.74M for this, array 7162700-ish (c4_byclass, 2026-11-13 05:00); S@C = Sc1.lr8, the only decomposed S@C cell, so the "all"
panel is not identical to the main held-out fit, which uses pretext_val_loss.py and Sc1.lr4). Chinchilla floor bounded at
E >= 0 (new `Emin` argument of `chin_fit`, default unchanged).

| class | Chinchilla E / alpha / beta / rms | saturating alpha / beta / R* (ep) / rms | S per-doubling drops C/36>C/12, C/12>C/4, C/4>C |
|---|---|---|---|
| all | 0.00 / 0.02 / 0.42 / 0.047 | 0.07 / 0.11 / 10.4 / 0.042 | 0.240, 0.211, 0.034 |
| ghost | 0.00 / 0.03 / 0.45 / 0.048 | 0.06 / 0.13 / 9.6 / 0.043 | 0.251, 0.205, 0.028 |
| muon | 0.00 / 0.03 / 0.42 / 0.055 | 0.07 / 0.14 / 11.5 / 0.053 | 0.310, 0.255, 0.042 |
| proton | 1.39 / 0.03 / 0.41 / 0.038 | 0.14 / 0.11 / 10.3 / 0.024 | 0.294, 0.263, 0.073 |
| pion | 0.00 / 0.02 / 0.64 / 0.035 | 0.04 / 0.17 / 6.0 / 0.031 | 0.278, 0.160, 0.008 |
| gamma | 3.68 / 0.15 / 1.29 / 0.039 | 0.15 / 1.29 / 31.6 / 0.039 | 0.260, -0.022, 0.026 |
| delta | 0.00 / 0.02 / 2.82 / 0.054 | 0.02 / 3.00 / 1.1 / 0.054 | 0.337, -0.065, 0.023 |
| led | 0.00 / 0.02 / 0.56 / 0.047 | 0.04 / 0.09 / 6.4 / 0.045 | 0.076, 0.038, 0.012 |
| michel | 2.72 / 0.06 / 3.00 / 0.043 | 0.05 / 1.16 / 0.7 / 0.043 | 0.333, -0.063, -0.008 |
| electron | 0.00 / 0.07 / 0.03 / 0.148 | 0.04 / 0.05 / 200 / 0.148 | -0.225, 0.323, 0.033 (S C/12 outlier 6.03) |

Reading:
- Ghost and muon ARE the total: same exponents, same R* (~10 epochs = the knee between C/4 and C), same per-doubling
  drops (0.25 / 0.21 / 0.03). Bulk-class saturation, not a floor peculiar to the ghosts.
- The rare structured classes saturate one tier earlier: R* ~1 epoch (delta 1.1, michel 0.7) or an effectively flat
  power law from C/12 on (gamma beta 1.3, led). Their fits are floor-dominated. Proton is the only class still moving
  between C/4 and C (0.07 per doubling).
- In every rare-class panel the L@C point sits BELOW the fitted L floor (delta 3.75 vs 3.88, michel 3.83 vs 3.89, gamma
  4.02 vs 4.09, led 3.87 vs 3.91): the wide model keeps improving past where S and M plateaued, so the rare-class plateau
  is a width/capacity limit, not a property of the data.
- Width exponent alpha is ~0 in most per-class Chinchilla fits (E and A/N^alpha degenerate with 3-4 widths); do not read
  the per-class alphas. Electron (showers) is the one class neither form fits (rms 0.15): the S@C/12 value 6.03 is above
  S@C/36, a genuine per-cell anomaly, not a fit problem.

### Per-class loss floors across the S tiers (2026-11-13; PI hypothesis: ghost "noise" sets the floor / equipartition squeezes the rare classes)

Val, n-weighted over the three terms, from the existing decomposition JSONs (S C/4 = S9's last decomposed snapshot 3.07M;
L at C = Lc1.lr8). Class fractions of points: ghost 0.454, muon 0.323, electron 0.071, gamma 0.051, proton 0.041, pion
0.025, delta 0.022, led 0.008, michel 0.004.

| class | S C/36 loss / H(q) | S C/12 | S C/4 (3.07M) | S C | L C | S C - S C/4 | L C - S C |
|---|---|---|---|---|---|---|---|
| ghost | 5.410 / 4.845 | 5.012 / 4.352 | 4.718 / 3.914 | 4.631 / 3.735 | 4.221 / 3.374 | -0.087 | -0.410 |
| muon | 5.429 / 5.006 | 4.938 / 4.434 | 4.574 / 3.801 | 4.449 / 3.538 | 4.004 / 3.165 | -0.125 | -0.445 |
| proton | 5.155 / 4.563 | 4.689 / 4.069 | 4.304 / 3.589 | 4.125 / 3.372 | 3.910 / 3.116 | -0.179 | -0.215 |
| pion | 5.214 / 4.619 | 4.773 / 4.126 | 4.541 / 3.700 | 4.503 / 3.504 | 4.191 / 3.254 | -0.038 | -0.312 |
| electron | 5.672 / 4.731 | 6.029 / 4.848 | 5.524 / 4.543 | 5.450 / 4.470 | 5.132 / 4.185 | -0.074 | -0.318 |
| gamma | 4.701 / 3.984 | 4.288 / 3.506 | 4.335 / 3.541 | 4.272 / 3.455 | 4.020 / 3.205 | -0.063 | -0.252 |
| michel | 4.516 / 3.760 | 3.989 / 3.197 | 4.121 / 3.222 | 4.103 / 3.177 | 3.831 / 2.942 | -0.018 | -0.272 |
| delta | 4.562 / 3.872 | 4.027 / 3.291 | 4.158 / 3.394 | 4.085 / 3.316 | 3.756 / 3.027 | -0.073 | -0.329 |
| led | 4.388 / 3.816 | 4.267 / 3.521 | 4.205 / 3.466 | 4.182 / 3.391 | 3.872 / 3.098 | -0.023 | -0.310 |

Prototype capacity per class (effective prototypes in the mask term; 4096 total): ghost 3068 -> 3042 -> 3693 -> 3613
(C/36 -> C/12 -> C/4 -> C), muon 2764 -> 2905 -> 3095 -> 2856, proton 1609 -> 1491 -> 956 -> 546, michel 668 -> 571 -> 713
-> 474, led 226 -> 185 -> 210 -> 255. DOS cell at C/12 vs uniform at C/12: ghost 2669 vs 3042, muon 2389 vs 2905, proton
2197 vs 1491, electron 2536 vs 1062, gamma 2578 vs 962, michel 1712 vs 571, led 656 vs 185.

Reading:
- The saturation is CLASS-DEPENDENT. The structured rare classes (gamma, michel, delta, led; ~8% of points) stop
  improving at C/12 (1.2M images) on both loss and H(q) and sit at the LOWEST floors (loss 4.1-4.3, H(q) 3.2-3.5). The two
  bulk classes (ghost 45%, muon 32%) keep falling to C and carry 82% of the C/4 -> C decrease (ghost 0.040 + muon 0.040 of
  0.097 total). Ghost has the highest H(q) of the bulk classes at every tier and the second-highest floor (4.63; electron
  5.45 is the highest: showers are the diffuse class).
- The ghost floor is NOT width-independent: L lowers ghost by 0.41 and muon by 0.45, the two largest width gains (rare
  classes 0.21-0.33). An irreducible-noise floor would not move most with width. Ghost points do have learnable structure
  (the pulse-tail shell is a deterministic function of the true core), so "noise-like" is the wrong word for them at these
  scales; they are the hardest-to-saturate bulk, not a floor.
- The equipartition squeeze is visible: as the teacher sharpens with compute the rare classes lose prototype capacity
  (proton 1609 -> 546, michel 668 -> 474) while ghost spreads over ~3600 of 4096 prototypes; their loss plateaus from C/12
  exactly when their capacity starts to fall. The DOS objective at C/12 reverses it (rare classes x1.5-3.5 more effective
  prototypes, ghost and muon fewer), consistent with the +0.08 probe gain there.
- Caveat for any "floor" reading: the absolute pretext loss is set by the objective's temperature (the 0.04/0.057 cell sits
  at 3.78 at 9.2M vs 4.57 at 0.07), so only per-class orderings and per-class saturation points are meaningful, not the
  level. The DOS/softmap decompositions use soft targets and are not comparable on loss/KL (only on H(q) and capacity).

### WSD cooldown branch RESULT (2026-11-13 03:55): cooled-down S at 4.57M sits 0.04-0.07 BELOW the cosine-tier law on held-out, ON it on train-log; H(q) at matched images is schedule-independent again

Branch `P5E.Sc2.lr8wsd.cd7` (7150255, 14.1 h, 1 H200): resumed the C/2 WSD run at step 60,620 (2.91M images, constant LR
0.8e-3) and cooled LR / momentum / WD over 34,640 steps to 95,260 (4.57M). Analyses: array 7162646 (held-out
`pretext_val_loss.py`, decompositions at 3.07M / 3.84M / 4.57M). Gotcha: a run launched with resume=True does not dump
config.py (defaults.py skips it), so the analysis scripts fail until one is written (Config.fromfile(generated config).dump).

| point | images | held-out | train-log tail | H(q) / KL (0.07) |
|---|---|---|---|---|
| main WSD run, constant LR, at the branch point | 2.91M | - | 4.347 | 3.889 / 0.883 (3.07M) |
| main WSD run, constant LR, at 95,260 steps | 4.57M | - | 4.294 | - |
| main WSD run, constant LR, at the cooldown start (123,880) | 5.95M | - | 4.280 | - |
| **branch, cooled to 95,260** | **4.57M** | **4.5455** | **4.187** (last 962 iters) | **3.767 / 0.857** |
| branch snapshots | 3.07M / 3.84M | - | - | 3.880 / 0.866, 3.791 / 0.870 |
| cosine S at C/4 (S9, annealed) | 3.74M | 4.615 | 4.183 | 3.866 / - (end) |
| cosine S at C (Sc1.lr8) at matched images, unannealed | 4.61M | - | - | 3.764 / 0.929 |
| cosine S at C (Sc1.lr8), annealed end | 14.96M | 4.523 (lr4 4.497) | 4.106 | 3.674 / 0.896 |
| law at 4.57M (S): Chinchilla / saturating | 4.57M | 4.610 / 4.585 | 4.185 / 4.156 | - |
| law at 7.48M (S): Chinchilla / saturating (= the main run's cooled end) | 7.48M | 4.533 / 4.512 | 4.121 / 4.102 | - |

Reading:
- Constant-rate slope inside the stable phase (train-log, no anneal involved): -0.083 per doubling from 2.91M to 4.57M,
  then -0.036 per doubling from 4.57M to 5.95M. The deceleration is there at constant LR / constant momentum / constant WD,
  i.e. it is not made by the run-proportional cosine schedules.
- The cooldown is worth -0.107 on train-log at 4.57M (4.294 -> 4.187).
- Held-out: the cooled branch (4.5455) is 0.04 (saturating) to 0.065 (Chinchilla) BELOW the cosine-tier law at 4.57M, and
  0.07 below the annealed C/4 cell with 1.22x its images; the law puts S at 4.5455 only at ~5.9M (saturating) / ~7M
  (Chinchilla). Train-log: the branch (4.187) is ON the law (4.185 / 4.156) and +0.004 vs S9 at 3.74M. So the WSD recipe
  buys ~1.3-1.5x effective images on held-out and nothing on train-log; its train -> held-out gap is 0.36 vs 0.42 for the
  cosine S at C cell and 0.43 for S9. (Seed SD held-out 0.016-0.027: the held-out gain is 2-3 SD, one run.)
- H(q) at matched images is schedule-independent: cooled branch 3.767 at 4.57M = the cosine S-at-C run's 3.764 at 4.61M
  (at ~45% LR, no anneal); the whole cooldown gain is in the student KL (0.857 vs 0.929), not in target sharpening. Same
  conclusion as the C/4-vs-C comparison of 2026-11-10: the H(q) trajectory is a function of images seen only.
- The decisive number is the main run's cooled end at 7.48M (~2026-11-13 15:00, link 7095587): both forms predict a drop of
  ~0.075 from the branch (held-out 4.53 / 4.51) because they only part ways beyond C; the constant-LR deceleration above
  (0.036 per doubling late) says the drop may come in smaller. Branch -> end drop < 0.04 = saturation faster than either
  fit; ~0.075 = the law holds on the WSD recipe too.
- Figure `exp/probes/analysis/hq_kl_vs_images_2026-11-13.png` (branch = hollow dotted pentagons).

### Seed repeats RESULT (2026-11-13 01:20): seed noise is 0.01-0.025 nats, the C/4->C knee stands

S at lr32, 1-GPU H200 (s1-s3) vs the 4x H200 fit cell (s0); held-out = `pretext_val_loss.py` (5000 events, eval), train-log
= last-ninth iteration mean. C/12 s3 (7150259) DONE 02:36, held-out 7162344.

| tier | axis | s0 (fit cell) | s1 | s2 | s3 | mean | SD | s0 vs mean |
|---|---|---|---|---|---|---|---|---|
| C/36 | held-out | 5.3121 | 5.3468 | 5.3144 | 5.3308 | 5.3260 | 0.016 | -0.9 SD |
| C/36 | train-log | 4.9858 | 5.0270 | 4.9887 | 5.0208 | 5.0056 | 0.021 | -0.9 SD |
| C/12 | held-out | 4.9548 | 4.9153 | 4.9091 | 4.8913 | 4.9176 | 0.027 | +1.4 SD |
| C/12 | train-log | 4.4873 | 4.4701 | 4.4769 | 4.4813 | 4.4789 | 0.007 | +1.2 SD |

Per-term held-out spread is larger than the total's (C/36 mask 4.82-4.97, unmask 5.51-5.63): the terms anti-correlate
across seeds, the sum is the stable quantity.

Refit with the S C/36 and C/12 points replaced by their seed means (`scratchpad seed_refit.py`, same 12-cell sets):

| axis | S points | Chinchilla E / alpha / beta / rms | saturating alpha / beta / R* / rms | S successive drops C/36->C/12->C/4->C | beta from drop ratios |
|---|---|---|---|---|---|
| held-out | s0 | 3.62 / 0.15 / 0.43 / 0.035 | 0.22 / 0.09 / 9.0 ep / 0.023 | 0.357 / 0.340 / 0.118 | 0.04 then 0.96 |
| held-out | seed means (n=4, 4) | 3.74 / 0.18 / 0.46 / 0.032 | 0.25 / 0.09 / 8.5 ep / 0.020 | 0.408 / 0.303 / 0.118 | 0.27 then 0.86 |
| train-log | s0 | 3.55 / 0.20 / 0.60 / 0.027 | 0.29 / 0.11 / 6.1 ep / 0.013 | 0.499 / 0.304 / 0.078 | 0.45 then 1.24 |
| train-log | seed means (n=4, 4) | 3.54 / 0.20 / 0.62 / 0.027 | 0.29 / 0.11 / 6.0 ep / 0.015 | 0.527 / 0.296 / 0.078 | 0.53 then 1.22 |

Reading:
- The measured seed SD (0.007-0.027 nats) is at the assumed NOISE of 0.01-0.02 and 7-20x smaller than the 0.18-nat
  shortfall of the C point below the power-law extrapolation. Seed noise cannot make the knee; the lack-of-error-bars
  reading of the Chinchilla comparison is closed on the loss axes (probe SD measured 2026-11-14: 0.003 at C/36, 0.007 at C/12, below).
- The s0 fit cells sit about 1 SD off their seed means in opposite directions (C/36 low, C/12 high), which made the s0
  C/36->C/12 drop look too small on held-out; with seed means the early slope is a clean power law (beta 0.27 / 0.53 held-out / train-log)
  and the C/4->C step still demands beta ~0.9-1.2, i.e. the knee is sharper, not softer, after reseeding.
- Neither fit's parameters move by more than its own uncertainty (Chinchilla beta 0.43->0.46, saturating R* 9.0->8.5 ep);
  rms improves by 0.003 on held-out. `fit_compute_surface.py` NOISE loss entries set to the measured 0.02 (was 0.01; it only
  scales the Monte Carlo error bars, the point estimates are unchanged). Whether the fit should use seed means for the S
  C/36 and C/12 points (it uses s0 now) is the PI's call; the deltas are -0.014 / +0.037 held-out and -0.020 / +0.008 train-log. The s0 C/12 held-out value is the highest of the four seeds by 0.037; the C/36 s0 is the lowest of its four: no sign of a 4-GPU-vs-1-GPU offset (consistent with BW1).

**Probe SD (2026-11-14; pacer final-snapshot probes, final_mIoU, 64 epochs):**

| tier | s0 | s1 | s2 | s3 | mean | SD |
|---|---|---|---|---|---|---|
| C/36 lr32 (416k images) | 0.4239 | 0.4199 | 0.4246 | 0.4258 | 0.4235 | 0.0026 |
| C/12 lr32 (1.25M images) | 0.4823 | 0.4819 | 0.4855 | 0.4691 | 0.4797 | 0.0072 |

The across-seed probe SD (0.003-0.007) is 2-6x the paired-bootstrap SE of one probe (0.0013) and 1-2x the marginal SE
(0.0045): same-seed comparisons (B200 vs H200, tt04s057 vs its baseline, WSD vs cosine at matched images) are tighter than
reseeded ones. It is still 8-20x smaller than the tier steps (C/36 -> C/12 +0.056, C/12 -> C/4 +0.074) and the fit-cell
s0 values sit within 0.4 SD of their seed means on the probe axis; `fit_compute_surface.py` NOISE probe stays at 0.005.

### Error bars + constant-rate slope: seed repeats and a WSD cooldown branch LAUNCHED (PI 2026-11-12)

PI reading of the Chinchilla-vs-saturating comparison below: the alternative to a saturation is a lack of points and
error bars. Launched on the PI's call (1-GPU H200 each):

- Seed repeats of the S fit points at the tier-tuned rate lr32: C/36 x3 (`P5E.Sc36.lr32-...-s1/s2/s3`, 7150260-62) and
  C/12 x3 (`P5E.Sc12.lr32-...-s1/s2/s3`, 7150257-59). New `SEED` template token in `gen_p05_configs.py` (default 0 renders
  every existing config byte-identically). Read-out: per-tier SD of train-log tail / held-out loss / probe -> replaces the
  assumed NOISE 0.01 / 0.004 in `fit_compute_surface.py`; the knee is 0.18 nats, so the question is whether seed noise is
  0.01 or 0.1.
- WSD cooldown branch `P5E.Sc2.lr8wsd.cd7` (7150255, spare 7150256): resumed from the C/2 WSD run's `model/epoch_7.pth`
  (step 60,620 = 2.91M images, full optimizer state, constant-LR phase) with a 34,640-step cooldown to 95,260 steps (4.57M
  images). The main run cools down from 123,880 (5.95M, 2.04x the branch point) over 32,000 steps. Read-out: the two
  cooled-down end points give the slope of loss vs images at constant rate with the schedule shape held fixed: a power law
  with beta 0.4-0.6 predicts -0.07..-0.10 per doubling, the saturating form < 0.02. The scheduler lambda reads its phases
  from the new config (CPU check: lr 7.96e-4 at step 60,621, 8e-9 at 95,260); momentum and WD cooldowns use the same
  34,640 steps.

### Chinchilla form with a loss floor vs the saturating D_eff(R*) form (PI question 2026-11-11)

Figures: `exp/probes/analysis/chinchilla_vs_saturation_2026-11-11.png` (linear loss axis) and `..._2026-11-12_loglog.png` (log-log, PI 2026-11-12; the script now writes the log-log version).

Question: instead of the saturating D_eff(R*) term, fit L = E + A/N^alpha + B/D^beta with the floor E carrying the
bend. Script `chinchilla_vs_saturation.py` (12 loss cells, both axes). Result: compatible only loosely, and the floor is
not what makes it work.

| axis | form | E | alpha | beta | R* (ep) | rms | max resid |
|---|---|---|---|---|---|---|---|
| held-out | Chinchilla + E | 3.62 | 0.15 | 0.43 | - | 0.035 | 0.058 |
| held-out | saturating | 0 (bound) | 0.22 | 0.09 | 9.0 | 0.023 | 0.034 |
| train-log | Chinchilla + E | 3.55 | 0.20 | 0.60 | - | 0.027 | 0.047 |
| train-log | saturating | 0 (bound) | 0.29 | 0.11 | 6.1 | 0.013 | 0.026 |

- The floor E is unidentified: fixing E anywhere in 0..3.5 changes the Chinchilla rms by < 0.001 (held-out 0.0361 ->
  0.0354; train-log 0.0287 -> 0.0273); the data pin only beta. E is degenerate with A/N^alpha at these widths.
- Floor-independent test: for a power law in D the ratio of successive tier drops fixes beta by itself. S held-out drops
  0.357 / 0.340 / 0.118 (C/36->C/12->C/4->C): ratio 0.95 -> beta 0.04, ratio 0.35 -> beta 1.07. L: beta 0.10 then 1.03.
  Train-log S: 0.45 then 1.33; L: 0.30 then 0.99. One power law cannot do a knee this sharp, and a floor cancels in the
  differences. Residual wave for Chinchilla: +0.03 (C/36), -0.04 (C/12), +0.03..+0.06 (C/4), -0.05 (S@C) = too curved
  early, too straight late. The saturating form shows the same wave at half the amplitude (the knee is sharper than both).
- Out-of-sample: L@C predicted from the other 11 cells: Chinchilla -0.016 (held-out) / -0.003 (train-log) vs saturating
  +0.021 / +0.039 -- Chinchilla as good or better here (it only needs the S@C bend plus the width gap). From the 10 lower
  cells both miss S@C and L@C by 0.25-0.30 identically (no bend is visible below C/4). Dropping S@C only: -0.10 vs -0.07.
- Where they disagree is beyond C: Chinchilla (beta 0.43) predicts S@4C held-out 4.34 (-0.16 from C), L@4C 4.17, asymptote
  S 4.21 / L 4.04 / XL 3.96 (train-log S@4C 3.99, -0.07 per doubling at 6-12M images); the saturating form predicts
  S@4C 4.461 (-0.006), floor reached at ~C. Discriminator: loss vs images at constant LR, i.e. two WSD cooldown branches
  (e.g. from the 64,000-step = 3.07M snapshot and the built-in 123,880 = 5.95M one): power law -> -0.07..-0.10 per
  doubling, saturation -> < 0.02. A 4C S cell would settle it directly (PI call).

### Target entropy and KL vs images seen (2026-11-10, partial figure) + WSD schedule test LAUNCHED

Figure `exp/probes/analysis/hq_kl_vs_images_2026-11-10.png` (+ .csv; held-out val, 5000 events, all terms n_points-weighted,
read at teacher temperature 0.07): H(q) of the teacher's prototype assignments and the student KL for every tier cell
(XS/S/M/L at C/36, C/12, C/4; S and L at C) and the 0.04/0.057 cells, against images seen.

- H(q) is close to a function of images seen alone: at a given image count the four widths sit within ~0.2 nats
  (L lowest, XS highest, a constant vertical offset), and tiers overlap where their image counts coincide
  (C/36 end 4.79 @416k vs the C/12 run @384k 4.75).
- Annealed vs not: S at C/4 (annealed end, 3.07M) 3.866 vs S at C at 3.07M (88% rate, momentum near base) 3.846;
  the C/4 anneal (1.5M -> 3.07M) drops H(q) by 0.20, the C run's unannealed phase over the same images by 0.21.
  The anneal buys only KL (0.80 vs 0.86) and 0.035 of loss.
- S at C, drop in H(q) per doubling of images: 1.5->3M -0.21 (rate 88% at the end of the window), 3->6M -0.15 (65%),
  4.6->9.2M -0.11 (35%), 9.2->15M +0.02 (0). The flattening starts while the rate is still high; the last 40% of the
  run gives nothing on H(q), -0.09 on KL, -0.057 on loss; the probe plateaued at the same 9.2M.
- KL rises through every run (width-insensitive after ~100k images), peaks ~0.98 at 10M in the C run and falls in the anneal.
- COMPLETE figure (array 7085709, 124/124, 19:28): L at C flattens the same way (3.578 @3.07M, 3.481 @4.6M, 3.420 @6.1M,
  3.383 @7.7M, 3.353 @9.2M, 3.330 end; per-doubling -0.23, -0.16, -0.13, -0.02), 0.34 below S at every image count -> width
  sets the level, images seen the shape. The 0.04/0.057 cells READ AT 0.07 sit ~1 nat ABOVE the uniform cells at matched
  images (C/12 end 5.03 vs 4.32; C/4 end 4.83 vs 3.87; C @3.07M 4.85 vs 3.85) and flatten too (C/4: 5.14 / 4.94 / 4.87 / 4.83
  at 768k / 1.5M / 2.3M / 3.07M): the sharper teacher trains features whose prototype margins are SMALLER at a common read
  temperature, yet probe better -- the entropy level is a property of the objective's temperature, not of feature quality.
  Their KL at 0.07 is higher (1.09 vs 0.80 at C/4).
- NATIVE read at 0.04 (PI 2026-11-10, array 7110282, 25 snapshots): the 0.04/0.057 cells' own H(q) is far BELOW the uniform
  cells at matched images -- C/12 end 3.35 vs 4.32; C/4: 3.60 / 3.05 / 2.82 / 2.72 at 768k / 1.5M / 2.3M / 3.07M vs
  4.37 / 4.06 / 3.94 / 3.87; C run 2.78 @3.07M, 2.58 @4.6M vs 3.85 / 3.76. Per-doubling drop at C/4: -0.55, -0.34 (native)
  vs -0.30, -0.20 (uniform) -> the sharper objective sits ~1.15 nats lower and is still falling at the same relative pace;
  whether it flattens at the same image count is the C cell's job (snapshots to 15M by ~2026-11-14). KL at 0.04 is higher
  (1.22 at the C/4 end, 1.36 at 4.6M in the C run vs 0.80 / 0.93 uniform). The entropy LEVEL is set by the temperature;
  across training temperatures only the shape vs images is comparable.

PI question 2026-11-10: data, objective, or training config (run-proportional schedules: LR cosine, EMA momentum
0.994 -> 1, WD 0.04 -> 0.2, 6% warm-ups = 900k images at C)? Launched on the PI's call: **P5E.Sc2.lr8wsd**, S at C/2
(18 epochs, 7.48M images, lr8) with a warm-up / stable / decay schedule (Hagele et al. 2024): 3,840-step warm-up,
constant LR / momentum / WD to step 123,880 (5.95M images), 32,000-step cooldown (LR 1-sqrt, momentum -> 1, WD -> 0.2).
One H200, links 7095586 -> 7095587, ~62 h. Verdict on H(q)/KL and probe/LDA/rank at matched images vs P5E.Sc1.lr8
(H(q) 3.764 @4.6M, 3.697 @6.1M, 3.672 @7.7M; probe 0.606): lower entropy / higher probe at the same image count = the
schedule is part of the saturation; the same curve = the floor is data x objective. A WSD trajectory also gives every
tier from one run with short cooldown branches (the cheap way to a denser grid).

### Fixed-ratio temperature steps + mask-ratio scan: LAUNCHED 2026-11-07 (PI) -- S at C/12 on ONE GPU, either partition
PI 2026-11-07, after the tt04s057 ladder (0.5065, best C/12 probe so far): (a) step the temperature scale down at the
fixed 0.7 ratio, (b) at the best pair (0.04/0.057) scan the FINAL mask ratio (mask_ratio_base 0.7 -> 0.8 / 0.9;
mask_ratio_start 0.2 and the 6% warm-up unchanged; generator placeholder @MASK_RATIO_BASE@, default 0.7, every existing
config regenerated byte-identical). To cut queue wait, these S cells run on ONE GPU with the same total batch (48) on
whichever of the gpu (H200) or blackwell (B200) partitions frees first: submit_pretrain_1gpu.sbatch (--partition=gpu,blackwell
--constraint="h200|b200", gres=gpu:1, 47.5 h, cu128 container on BOTH architectures so the four cells share one stack; the
cu128 container was validated on 2x H200 (6976234) and 2x B200 (6976233) at build time and the B200 repeat of S at C
matches the H200 cell's epoch-1 loss to 0.0002). Expected: ~10 h on a B200 (1.40 s/iter), ~20 h on an H200; one link
each, a 2nd link appended only on a shortfall. Job-name prefix p1g_ so the pacer counts them by real gres (1 each) as
other_gpus, not as 4-GPU MAX_CELLS cells; pace_gpu_queue.sh now queries -p gpu,blackwell (QOS_CAP back to 12).

| cell | job | teacher / student | mask_ratio_base | question |
|---|---|---|---|---|
| P5E.Sc12.lr32tt03s021 | 6985867 | 0.03 / 0.021 | 0.7 | next scale step at ratio 0.7 |
| P5E.Sc12.lr32tt02s014 | 6985868 | 0.02 / 0.014 | 0.7 | two steps down: where does hardness stop paying / Sinkhorn lose grip? |
| P5E.Sc12.lr32tt04s057m08 | 6985869 | 0.04 / 0.057 | 0.8 | harder masked prediction at the best pair |
| P5E.Sc12.lr32tt04s057m09 | 6985871 | 0.04 / 0.057 | 0.9 | |

Readout: full probe ladder + LDA / rank vs tt04s057 (0.5065) and the 0.07 cell (0.4823), final snapshot decisive (s057's
gain was late-only); H(q)/KL decomposition at a COMMON eval temperature; prototype occupancy. Not fit cells. Caveat: these
are the first grid-comparable cells trained on one GPU / in the cu128 container; the B200 repeat of S at C is the
cross-arch check in flight, and the 1-GPU H200 vs B200 placement of each cell is recorded in its sbatch log.

### Whole-run teacher-temperature ramp: LAUNCHED 2026-11-06 (PI) -- tt02 / tt03 cancelled
tt04 ladder final: probe 0.4785 vs 0.4823 (0.07 cell), LDA 0.430 vs 0.433, rank 76.7 vs 88.5 -- the early gain is lost by
the end (block above). PI decision: cancel tt02 and tt03 (jobs 6949512 / 6949513; constant lower teacher at student 0.1
would repeat the pattern), keep tt04s057 (student cap test), and add `P5E.Sc12.lr32ttramp` (job 6956320): teacher
temperature ramped LINEARLY 0.04 -> 0.07 over the WHOLE run (teacher_temp_warmup_ratio=1.0; CosineScheduler's warm-up is
np.linspace and the cosine segment has zero length, verified) instead of the first 6%. At 10% / 50% / 90% of the run the
teacher is at 0.043 / 0.055 / 0.067. Hypothesis: keeps the sharp teacher where it paid (first ~15% of the run,
+0.016 probe at 96k-192k images) and ends at the baseline sharpness so the anneal does not condense the features.
Readings: probe / LDA / rank ladder vs the 0.07 cell AND tt04 at matched images; H(q)/KL at a common eval temperature
(0.07 at the end, so the final decomposition is directly comparable to the baseline). Expectation if the time-constant
reading is right: ahead of the baseline early (like tt04), >= baseline at the end; if the end-state matches tt04 instead,
the loss of the gain is not the end-temperature but the student cap (then tt04s057 decides). Generator:
TEACHER_TEMP_WARMUP_RATIO placeholder (default "0.06", byte-identical regeneration verified); config
pretrain-sonata-p5e-sc12-lr32-ttramp-mc-lm-416k.py differs from the baseline only in header / save_path /
teacher_temp_warmup_ratio. ttramp and tt04s057 head pacer CHAINS (tt04 probes done, so no slot conflict); the watcher that
would have appended tt02 / tt03 was stopped before it fired. Not fit cells.

### Blackwell (B200) partition test: SUBMITTED 2026-11-06 (PI) -- container compatibility, not a fit cell
The gpu partition is saturated. PI: submit one temperature cell to the `blackwell` partition (pax184 / pax185, 8x B200 192 GB
each, 2-day limit, QoS normal; user is in the blackwell group) WITHOUT touching the held H200 jobs, to learn whether the
container runs there. Job 6966886 `bw_P5E.Sc12.lr32ttramp`: same config as ttramp with its own save_path
(`P5E.Sc12.lr32ttrampBW-...`, config pretrain-sonata-p5e-sc12-lr32-ttramp-bw-mc-lm-416k.py), 4 GPUs, --partition=blackwell
--constraint=b200 overriding the sbatch's h200 lines. Invisible to the pacer (its squeue is -p gpu). Container
(pointcept_cuml.sif): torch 2.5.0+cu124, spconv 2.3.8, flash_attn 2.8.0.post2, cumm 0.7.11, pointops / pointgroup_ops built
locally. CUDA 12.4 predates Blackwell (sm_100 needs CUDA 12.8+), so the expectation is a kernel-image failure in torch /
spconv / flash-attn at the first CUDA call unless the wheels ship forward-compatible PTX; the job answers this directly.
If it runs: a B200 run is not comparable to the H200 grid without a cross-arch study (PI rule), so the BW run dir is a
compatibility test only. At submission 2 of 16 B200s were free (pax184); the 4-GPU request waits for other users' jobs.

**Blackwell smoke RESULT 2026-11-06 21:15 (job 6966956, 2x B200 on pax184).** The container does NOT run on B200. Device
reports capability (10, 0); torch 2.5.0+cu124 ships kernels for sm_50..sm_90 only (no sm_100 SASS, no forward-compatible
PTX), and every CUDA extension fails identically with "no kernel image is available for execution on the device": torch
matmul, torch SDPA, flash_attn 2.8.0.post2, spconv 2.3.8 SubMConv3d, pointops knn_query. The 2-GPU training start died at
the first NCCL barrier with the same error. Using the blackwell partition needs a NEW container: torch built for CUDA
12.8+ (cu128 wheels carry sm_100), matching spconv (cu128 wheels exist and include sm_100), flash-attn built for sm_100
(FA2 cu128 wheel or FA3), and pointops / pointgroup_ops rebuilt inside it with TORCH_CUDA_ARCH_LIST including 10.0 -- see
the container-build notes (rootless sandbox route; never build under /tmp on a login node). Even then a B200 run is not
comparable to the H200 grid without a cross-arch study. The 4-GPU test job 6966886 would fail the same way at start;
cancelling it is the PI's call. Smoke script: probe_orchestration/smoke_blackwell.sbatch (per-extension kernel probes).

### Blackwell 1-GPU repeat of S at C: SUBMITTED 2026-11-07 (PI)
Motivation: reducing / understanding the saturation needs more full-C runs, and the gpu partition is saturated. The PI's
cu128 container is done: `pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif` (torch 2.7.1+cu128, spconv 2.3.8,
flash_attn 2.8.0.post2, torch_scatter / cluster / sparse, pointops, pointgroup_ops -- every CUDA extension carries sm_100
per its arch_table.txt; cuml missing, irrelevant for training). Question: can the WHOLE batch (48) go on ONE B200 (192 GB)
for S? Pointcept's batch_size is the total batch and Sonata's Sinkhorn all_gathers the assignment across ranks, so
1 x 48 is the same optimisation problem as 4 x 12 (data order and per-rank BN-free numerics aside); the LR is not
GPU-count dependent. Cell `P5E.Sc1.lr8BW1` = the P5E.Sc1.lr8 config with its own save_path (config
pretrain-sonata-p5e-sc1-lr8-bw1-mc-lm-416k.py; everything else identical), run by
probe_orchestration/submit_pretrain_blackwell.sbatch (1 GPU, 47.5 h links under the 2-day limit, cu128 container, GPU
memory sampler -> logs/p05bw.<job>.mem). Chain 6978897 -> 6978898 -> 6978899 (head held). Expected cost: the H200 cell ran
0.72 s/iter on 4 GPUs (1 h 44 min / epoch, 62.6 h for 36 epochs); one B200 at 4x the per-GPU batch is estimated ~1.3 s/iter
-> ~110 h -> 3 links. Smoke first (job 6978900: per-extension kernel probes + a 1-GPU start of the real config into
sonata/p5e/_smoke_blackwell_sc1bw1, memory sampled every minute); the chain head is released only if the smoke passes and
the memory fits. Readout when done: train-log / held-out loss and probe vs P5E.Sc1.lr8 (4.106 train-log; held-out and
probe 0.606 in the Sc1 block). Not a fit cell until it matches; a systematic offset = the cross-arch study the H200-only
rule asked for.

**Blackwell smoke RESULT 2026-11-07 (job 6978900, 1x B200, cu128 container): PASS.** Device capability (10, 0), torch
2.7.1+cu128 arch list includes sm_100; all five kernel probes OK (torch matmul, SDPA, flash_attn, spconv SubMConv3d,
pointops knn_query). The real P5E.Sc1.lr8BW1 config ran 2118 iterations in 49.5 min on ONE GPU with the whole batch of 48:
1.40 s/iter steady (H200 cell: 0.74 s/iter on 4 GPUs -> 1.9x slower per step, i.e. one B200 does ~2.1 H200s' worth of
work per second on this model), remaining-time estimate 120.5 h for 36 epochs -> the 3 x 47.5 h chain fits with ~20 h
margin (a 4th link can be appended with afterany if resume overhead eats it). Peak GPU memory 50 GB of 192 GB (sampled
every minute): S at batch 48 on one B200 uses a quarter of the card, so M / L at full batch on one GPU are plausible too.
Loss trajectory matches the H200 cell at the same iterations (iter 100 / 500 / 1000 / 1500: 8.32 / 7.75 / 7.22 / 6.73
vs 8.29 / 7.82 / 7.22 / 6.76). Chain head 6978897 RELEASED 2026-11-07 09:40; links 6978898 / 6978899 follow by afterany.
Readout: train-log final (last-ninth mean) / held-out / probe vs P5E.Sc1.lr8.

**Blackwell epoch-1 check 2026-11-07 13:22 (link 6978897, started ~10:00 on pax184).** Epoch-1 'Train result' on one
B200 at batch 48: loss 5.9222 (mask 5.4728 / roll 5.8325 / unmask 6.1917) vs the H200 4-GPU cell's 5.9220 (5.4649 /
5.8316 / 6.1958) -- identical to 0.0002 on the whole-epoch mean, per-term within 0.008. 1.42 s/iter, remaining-time
estimate 119.3 h after epoch 1 (total ~122.7 h): the 3 x 47.5 h chain still fits with ~17 h margin net of two resumes;
a 4th link is appended only if link 2 reports a shortfall. Peak memory 51 GB. Same Sinkhorn problem (all-reduce over
ranks = one rank at the full batch), same loss: no sign of a cross-arch offset so far; the readout stays the end-of-run
train-log / held-out / probe vs P5E.Sc1.lr8.

**Cap finding 2026-11-07.** The chain head pended with QOSMaxGRESPerUser: the 12-GPU limit is QOS `normal` MaxTRESPU
gres/gpu=12 per user and is shared across the gpu and blackwell partitions (ttramp 4 + tt04s057 4 + 4 probes = 12 at the
time). The blackwell partition therefore adds NO slots beyond the cap; what it adds is (a) uncontended B200s and (b) one
cap slot per S cell instead of four, because the whole batch fits on one 192 GB card. pacer.conf QOS_CAP=11 reserves one
slot (the pacer only counts -p gpu); the blackwell link starts when the next probe finishes. Restore 12 when no blackwell
cell is queued.
