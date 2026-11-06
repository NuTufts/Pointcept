# Findings for the scaling-law paper (drafted 2026-11-02; sources: P5E_GRID_RESULTS.md, exp/probes/analysis/*.md)

Numbers below are final-snapshot, head-last probe mIoU (8 ssnet classes, frozen linear probe on the
precomplete val split) unless stated; losses are the Sonata pretext loss on one of two axes (train-log
last-ninth mean, or held-out eval-mode loss on common inputs). Single pretraining seed per cell throughout.
Parameter counts N = encoder (backbone) params: XS 2.43M, S 9.68M, M 22.7M, L 90.8M (XL 347M configured).
Data D = crops seen: C/36 = 1 epoch = 415,680; C/12 = 3 ep = 1.25M; C/4 = 9 ep = 3.74M; C = 36 ep = 14.96M,
all over the same 415,680 MicroBooNE MC events. Hardware: 4xH200 per cell, batch 48 crops.

## A. Headline findings

1. Learning rate is the dominant confound in naive width scaling. At a fixed SP rate (2e-4) the S->L probe gap
   at C/4 is 0.128; after tuning S alone (1.6e-3, 8x the L rate) it is 0.047, and tuned S at C/4 (0.562) equals
   untuned S at full C (0.563). No width-scaling fit should be made from a fixed-lr column.
2. muP (relative parametrisation, S as the base width) transfers the rate across widths for PTv3/Sonata. The
   S-tuned 1.6e-3 is the interior optimum at M (paired bootstrap, both +-2x neighbours > 2 SE worse) and at L on
   the loss axis (L4/L3/L2/L5: 4.165/4.079/4.043/4.068). Transfer holds at every tier (C/36: L interior at the
   S-derived 3.2e-3; C/12 likewise). The geometry family must be fixed: head_dim 8 with heads growing with width
   (the fit family); the 1/d attention-scale rule costs 0.006 probe at zero loss cost, and a fixed-heads L
   geometry probes +0.009 better at worse loss (side study, not in the fit).
3. The optimal rate falls with schedule length roughly as D^-0.5: S optimum 3.2-4.0e-3 at C/36, 3.8e-3 at C/12,
   1.6e-3 at C/4, 0.6-0.8e-3 at C (36x range in D). The held-out-loss axis prefers one grid step lower than the
   train-log axis at C/12 and C; the probe axis brackets the train-log choice (lr8 at C, parabola 0.86e-3).
4. Over the three inner tiers (C/36, C/12, C/4; 10 cells XS/S/M/L) the train-log loss is SEPARABLE in width and
   data: width gaps 0.07 (S->M) / 0.07 (M->L) at every tier; Chinchilla form E + A/N^a + B/D^b fits with
   E 3.26, alpha 0.38 [0.33,0.44], beta 0.35 [0.32,0.39], rms 0.007; compute-optimal N* ~ C^0.48. The held-out
   loss is NOT separable: its width gaps grow with the data tier (S->M 0.056 -> 0.081 -> 0.088; M->L 0.065 ->
   0.091 -> 0.109), so the two loss axes disagree on structure, not just numbers.
5. The probe is linear in log N and log D with no curvature over the range: mIoU = -0.64 + 0.042 log10 N +
   0.136 log10 D (rms 0.003). A decade of data is worth 3.2 decades of width on the probe; probe width gaps are
   tier-independent (S->M 0.013, M->L 0.024).
6. The first out-of-sample test (S at full C) FAILS on the loss axes: measured 4.106 vs 3.913 predicted
   (+0.19 train-log; +0.30 held-out). S-column tier steps -0.50 / -0.30 / -0.08 per x3 / x3 / x4 images.
   The bend is in STEPS, not in unique events: at fixed 13.8M crops the held-out loss is flat from 416k down to
   26k unique events (36 to 576 epochs; S1/S2/S3 4.490/4.465/4.481) and only moves at 6.5k (4.602). A
   repeated-data (Muennighoff D_eff) law was fitted and then retracted the same day. The train-minus-val gap
   stays 0.02 nats even at 2304 passes: no memorisation anywhere in the grid.
   CONFIRMED at the tuned recipe 2026-11-06: S9-recipe cells on 104k / 26k events (36 / 144 epochs, the same 3.74M
   images) give held-out 4.627 / 4.622 vs S9 4.615 (train-log 4.230 / 4.186 vs 4.183), where the D_eff(R*) law read as
   a unique-event penalty predicts 4.98 / 5.54. H(q), KL, prototype occupancy and purity are identical. The D_eff term
   is a parametrisation of a saturation in images seen (R* x U = 2.5M / 3.7M / 8.8M images by axis), not of repetition.
7. The probe bends much less than the loss at C. The 10-cell probe law over-predicted S@C by 0.027 (0.633 vs
   0.606): the probe realised 65% of the predicted C/4 -> C gain, the losses 28%. S at C (0.606) beats L at
   C/4 (0.592) and M at C/4 (0.568). The probe plateaus from ~9.2M crops; the one-cycle anneal produces the
   train log's final loss drop but adds < 0.005 probe. L0 (L at C, untuned rate) sits ON the probe law (0.667
   vs 0.672 predicted): L bends less than S.
8. Loss and probe decouple within the L bracket (the "L puzzle"): the cells with the lowest loss probe worst
   (L2a/L2 loss 4.041/4.043, probe 0.596/0.590; L6 loss 4.080, probe 0.604; SP L1 loss 4.14, probe 0.601).
   The probe tracks feature geometry (r = -0.89 with effective rank across the 7 L cells at fixed images), not
   loss; held-out ordering equals train-log ordering, so it is not overfitting.
9. The pretext loss measures teacher-target sharpening, not representation learning. Decomposing loss =
   H(q) + KL(q||p): across the S tiers H(q) falls 4.85 -> 3.65 while the student's KL RISES 0.54 -> 0.85.
   Muon + ghost points (79% of pretraining points) carry 82% of the C/4 -> C loss decrease; the rare classes'
   loss is flat while their probe IoU gains the most (michel 0.33 -> 0.51, proton 0.70 -> 0.78, pion 0.29 ->
   0.34 from C/4 to C). The bend is component-specific: S's masked-prediction terms regress from C/4 to C while
   the unmasked view-consistency term keeps falling; M's mask term is flat; L's keeps improving -> a capacity
   signature on the hard term (L at C final probe 0.639 vs S 0.606, gap +0.033 = the C/4 gap; L misses the no-penalty loss law by 0.137 vs S 0.192: L bends less).
10. Feature geometry along training: a transient rank collapse to 14-28 effective dims in the first 100-200k
    crops of every schedule; rank peaks mid-run at a width-set value (S 98-110 on every schedule, M 114, L 163
    at C/4, 219 at C) and FALLS through the anneal while class separability rises and the probe plateaus. S fills
    its usable dimensions by ~5M crops; L at C is still expanding rank at 7.7M.
11. The uniform Sinkhorn prior spends the prototype vocabulary on class-agnostic subdivision of the dominant
    classes: all 4096 prototypes are used uniformly (occupancy entropy 0.99 of ln 4096) but the assignment
    carries only 22-27% of the class entropy; ghost (46% of points) and muon points are spread over ~3700 /
    ~3100 effective prototypes; the rare classes are concentrated and concentrate further with compute and width.
12. Changing the objective moves the probe more than width or compute at fixed budget (C/12, S width, direct
    probes): uniform Sonata 0.482; DOS-style target (visible-only student, softmap targets, Zipf alpha 1.3 prior)
    0.563 (+0.081); softmap alone 0.526 (+0.044); Zipf prior in assignment mode 0.445 (-0.038: prototype/target
    collapse, the prior is satisfiable by a head bias); ghost-free inputs 0.486 and visible-only 0.487 (nulls).
    For comparison S->L width at C/12 is +0.042 and 3x compute (C/12 -> C/4) is +0.074. The DOS cell matches the
    uniform cell's final probe at 192k crops (6.5x fewer) and every class improves (proton 0.50 -> 0.72, michel
    0.21 -> 0.35). The intercept of the Sonata law, and possibly its exponents, is objective-limited.
13. Per-class scaling (linear in logs, final snapshots): proton and michel scale fastest with data (0.39 / 0.22
    IoU per decade) and are closing on the supervised ceiling; electron, gamma, pion are slow (< 0.15 per decade,
    0.25-0.45 below supervised); width buys 3-5x less per decade than data in every class. Extrapolated without
    saturation, the supervised 0.858 would need ~800 epochs at L: a frozen linear probe is not the right
    comparison for that target.
14. Unique-event count and label/data version are subleading: 416k vs 104k vs 26k events at fixed crops give
    the same probe (0.563/0.572/0.566) and the same held-out loss; only 6.5k events degrades. The label
    completion of the inputs moves the probe by -0.004 (paired CI [-0.006, -0.002]) but shifts the loss by
    ~0.06, so losses are not comparable across input versions.

## B. Methodological findings (methods / appendix)

- Quote the saved head's final mIoU, not the best mid-epoch eval: head_best == head_last, and the best-value
  column carries a +0.007..0.010 selection bias.
- Paired event-level bootstrap on identical val crops gives SE 0.0013 on probe differences (marginal SE 0.0045);
  every cell-pair verdict above is paired.
- The train log's one-epoch "Train result" is a whole-run mean; the comparable tail axis is the last-ninth mean.
- Held-out eval-mode loss sits 0.35-0.5 nats above the train-log tail, lr-dependent (grows with lr), so the two
  loss axes can pick different rates; the held-out axis is schedule-independent and comparable across tiers.
- Sinkhorn targets depend on the batch: evaluate pretext loss at the training global batch (48) in assignment
  mode; softmap mode is per-cloud and tolerates batch 12.
- Closed-form shrinkage-LDA mIoU on frozen teacher features tracks the trained probe: probe = 1.073 LDA + 0.016,
  r 0.9988, rms 0.006 over 103 snapshots, and predicted all five objective-ablation cells within 0.007. A 2.5-min
  A100 job replaces a 2-h probe for ladders and sweeps; trained probes kept for fit points.
- Feature statistics (effective rank, participation ratio, tr(Sb)/tr(Sw)) and the per-class loss decomposition
  (H(q) + KL by the matched teacher point's class) and prototype occupancy (class x prototype counts of the
  teacher argmax) are the diagnostics that explained the loss/probe decoupling.

## C. Caveats to state

- One pretraining seed per cell (seed noise on the probe ~0.005 from neighbouring-cell scatter; untested
  directly). One dataset (MicroBooNE MC, 415,680 events, 20k-point sphere crops). Fixed one-cycle schedule
  per tier (the schedule is confounded with D). Pretraining inputs are the "asis" label version; probes use
  "precomplete". Fit range: 37x in N, 36x in D. L at C done 2026-11-04 (train-log 3.914, held-out 4.286, probe 0.639); XL at C not launched.
- THE LAW (PI 2026-11-05): the saturating D_eff(R*) term is part of it (a bend in images seen, NOT a penalty on repeated
  unique events -- item 6; wording "repeated-data penalty" retired 2026-11-06). All 12 cells (incl. S and L at C) are fit points with
  D_eff = U + U R* (1 - exp(-(epochs-1)/R*)), U = 415,680. Train-log alpha 0.29 beta 0.11 R* 6.1 ep (rms 0.013); held-out
  alpha 0.22 beta 0.09 R* 9.0 ep (rms 0.023); probe linear in log N and log D_eff, +0.040/dec N +0.146/dec D_eff, R* 21.1 ep
  (rms 0.0038). Predictions at C: train-log S/M/L/XL 4.080/4.013/3.935/3.882; probe 0.604/0.619/0.643/0.667. R* grows from
  loss (6 ep) to probe (21 ep): repeats stop lowering the loss ~3x sooner than they stop improving the features. E is at its
  zero bound on both loss axes. Figures: exp/probes/analysis/compute_surface_2026-11-05.{png,json} (solid = penalised law).
  Held-out test: refit without L@C (S@C sets R*) predicts L@C 3.956 / 4.307 / 0.648 vs measured 3.917 / 4.286 / 0.639
  (train-log / held-out / probe): the penalty form transfers across width (compute_surface_2026-11-05_testLatC.png).

## D. Candidate figures

1. Compute surface: loss vs D per width with the repeat-penalised law fitted on all 12 cells (full-C points filled, solid; dotted = separable law without the penalty); probe panel linear
   in logs (`exp/probes/analysis/compute_surface_2026-10-31.png`, `_vsN`).
2. LR sweeps per tier (S) with the D^-0.5 optimum shift; muP transfer at M/L per tier.
3. Loss vs probe scatter (all cells) showing the decoupling; L-bracket inset.
4. H(q) / KL decomposition by tier and by class; component (mask/roll/unmask) bend.
5. Effective rank and separability vs crops seen, per width; probe overlay.
6. Per-class probe scaling with the supervised ceiling.
7. Objective ablation at C/12: probe ladders of the six cells; per-class bars.
8. Prototype occupancy: class entropy over prototypes, uniform vs DOS.
