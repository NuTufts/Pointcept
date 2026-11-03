# External checkpoint V6LR measured with the P5E protocol (2026-11-03)

V6LR = `pointcept/sonata/lartpc_v6_h200_noghosts_pretrain_logspace_resume/model/epoch_42.pth`, the backbone every kpv2 LoRA-deghost / larformer config loads. L-family architecture (90.8M params). 92 epochs x 390k events = 35.9M images (50 at lr 2e-3 with the linear-space charge jitter, then 42 at lr 2e-4 with the log-space fix), 2x H200, global batch 64. Trained on ghost-free prod4 MC with cosmics kept, nu-anchored crops and 3-axis rotations (see sonata/ext/V6LR-mc_prod4_390k_noghost-s0/PROVENANCE.md). Probe protocol: frozen budget (1 epoch, lr 1e-3, batch 64, A100, precomplete labels), same lists as every cell.

## A. Headline metrics

| cell | images | probe final | probe best | LDA mIoU | eff. rank | law (lin-logs) | probe - law |
|---|---|---|---|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) | 35.88M | 0.6791 | 0.6885 | 0.6247 | 256.0 | 0.725 | -0.046 |
| L0 (L at C, untuned lr) | 13.82M | 0.6672 | 0.6775 | 0.6119 | 173.6 | 0.669 | -0.002 |
| S at C (Sc1.lr8) | 14.96M | 0.6061 | 0.6129 | 0.5461 | 82.3 | 0.633 | -0.027 |
| L at C/4 (L7) | 3.07M | 0.5915 | 0.6002 | 0.5406 | 155.0 | 0.580 | 0.012 |

Law = the 10-cell linear-in-logs probe law mIoU = c + a log10 N + b log10 D evaluated at the cell's N and images seen; V6LR's 35.9M images are repeated epochs of 390k events, outside the law's data range.

## B. Per-class probe IoU (final eval) and LDA IoU

| cell | electron | muon | pion | proton | gamma | michel | delta | led |
|---|---|---|---|---|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) probe | 0.721 | 0.937 | 0.396 | 0.842 | 0.550 | 0.685 | 0.721 | 0.581 |
| V6LR (deployed v6, 92 ep of 390k) LDA | 0.659 | 0.928 | 0.344 | 0.776 | 0.497 | 0.592 | 0.680 | 0.520 |
| L0 (L at C, untuned lr) probe | 0.726 | 0.931 | 0.395 | 0.859 | 0.547 | 0.659 | 0.645 | 0.575 |
| L0 (L at C, untuned lr) LDA | 0.669 | 0.919 | 0.336 | 0.793 | 0.505 | 0.551 | 0.590 | 0.532 |
| S at C (Sc1.lr8) probe | 0.701 | 0.913 | 0.336 | 0.784 | 0.499 | 0.510 | 0.576 | 0.530 |
| S at C (Sc1.lr8) LDA | 0.647 | 0.902 | 0.289 | 0.728 | 0.462 | 0.408 | 0.516 | 0.416 |
| L at C/4 (L7) probe | 0.698 | 0.911 | 0.319 | 0.745 | 0.495 | 0.411 | 0.590 | 0.564 |
| L at C/4 (L7) LDA | 0.653 | 0.905 | 0.297 | 0.678 | 0.457 | 0.308 | 0.534 | 0.492 |

## C. Held-out eval-mode pretext loss (5k val events) by input pipeline

Sonata's pretext loss is only meaningful on a pipeline the model was trained for: the Sinkhorn target and the student softmax disagree by 2-4 nats per point on out-of-distribution inputs (section D of the note). 'common' = fit-cell pipeline with ghosts removed, no larmatch filter, no cosmic drop, no flips, nu-anchored crops; both models are in-distribution on it (identical to the v6 pipeline without rotations to 0.001). All numbers in C and D read the files with label_version=asis (today's partly expanded labels); section E shows the comparison with pre-expansion labels, where the V6LR-vs-L0 common-pipeline ranking flips.

| model | pipeline | batch | loss | mask | roll | unmask |
|---|---|---|---|---|---|---|
| V6LR | own (v6 training pipeline) | 64 | 3.943 | 4.588 | 4.807 | 3.189 |
| V6LR | fit-cell pipeline | 64 | 7.460 | 6.992 | 7.936 | 7.456 |
| V6LR | common | 64 | 3.872 | 4.527 | 4.720 | 3.121 |
| V6LR | common | 48 | 3.957 | 4.593 | 4.814 | 3.211 |
| L0 | own (fit-cell pipeline) | 48 | 4.272 | 4.179 | 4.530 | 4.189 |
| L0 | v6 training pipeline | 48 | 7.742 | 6.107 | 8.824 | 8.018 |
| L0 | common | 48 | 3.837 | 4.072 | 4.230 | 3.523 |
| L0 | common | 64 | 3.821 | 4.063 | 4.220 | 3.501 |
| S at C (Sc1.lr8) | own (fit-cell pipeline) | 48 | 4.523 | 4.458 | 4.831 | 4.402 |
| L at C/4 (L7) | own (fit-cell pipeline) | 48 | 4.418 | 4.230 | 4.612 | 4.415 |

Pipeline ablation (V6LR, fit-cell pipeline with ghosts removed, val, batch 64):

| variant | loss |
|---|---|
| fit-cell, ghosts removed | 7.310 |
| + nu-anchored crops | 7.355 |
| + no larmatch filter, no cosmic drop | 6.571 |
| + no flip / u-v swap | 6.108 |
| + all three (= common) | 3.872 |
| L0 on v6 pipeline | 7.742 |
| L0 on v6 pipeline without rotations | 3.837 |
| L0 on fit-cell pipeline, ghosts removed | 4.373 |

## D. Loss decomposition H(q) + KL on the common pipeline (val), per term and per class

| model | term | loss | H(q) | KL | raw_hard I/H(class) | purity | eff. prototypes |
|---|---|---|---|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) | mask_loss | 4.424 | 2.013 | 2.411 | 0.343 | 0.723 | 3699 |
| V6LR (deployed v6, 92 ep of 390k) | roll_mask_loss | 4.602 | 2.110 | 2.492 | 0.348 | 0.718 | 3691 |
| V6LR (deployed v6, 92 ep of 390k) | unmask_loss | 2.937 | 2.113 | 0.823 | 0.349 | 0.716 | 3866 |
| L0 (L at C, untuned lr) | mask_loss | 4.081 | 3.021 | 1.060 | 0.308 | 0.708 | 3488 |
| L0 (L at C, untuned lr) | roll_mask_loss | 4.223 | 3.045 | 1.177 | 0.311 | 0.701 | 3516 |
| L0 (L at C, untuned lr) | unmask_loss | 3.469 | 2.958 | 0.512 | 0.312 | 0.697 | 3686 |

Per class, mask term (loss / H(q) / KL):

| class | V6LR | L0 |
|---|---|---|
| electron | 5.52 / 3.16 / 2.36 | 3.72 / 3.06 / 0.66 |
| muon | 4.27 / 1.86 / 2.41 | 4.22 / 3.08 / 1.15 |
| pion | 4.88 / 2.21 / 2.68 | 3.75 / 2.79 / 0.96 |
| proton | 4.38 / 1.99 / 2.39 | 3.44 / 2.64 / 0.80 |
| gamma | 4.46 / 2.31 / 2.15 | 3.59 / 2.83 / 0.75 |
| michel | 3.51 / 1.93 / 1.59 | 3.20 / 2.54 / 0.66 |
| delta | 3.89 / 2.07 / 1.81 | 3.71 / 2.90 / 0.80 |
| led | 3.45 / 2.04 / 1.41 | 3.55 / 2.63 / 0.92 |
| ghost | 5.02 / 2.28 / 2.73 | 4.00 / 2.98 / 1.01 |

Same quantities on the fit-cell pipeline (V6LR out of distribution there; L0 in distribution), mask term:

| model | loss | H(q) | KL | raw_hard I/H | purity | eff. P |
|---|---|---|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) | 6.800 | 3.545 | 3.255 | 0.268 | 0.516 | 2982 |
| L0 (L at C, untuned lr) | 4.146 | 3.239 | 0.907 | 0.258 | 0.529 | 3727 |
| S at C (Sc1.lr8) | 4.589 | 3.686 | 0.903 | 0.308 | 0.548 | 3683 |
| L at C/4 (L7) | 4.323 | 3.577 | 0.745 | 0.270 | 0.539 | 3813 |

## E. Train-log loss vs held-out loss: protocol and label-version tests

The train log averages a moving student (drop_path on, autocast for v6) over the training inputs; the held-out number re-runs the frozen checkpoint in eval mode, fp32, end-of-schedule mask/temperature, on 5k val events. Tested here: model mode (train = drop_path on; droppath = eval + DropPath modules only), autocast, and the label version the files are read with (asis = labels as stored today, ~half the files were label-expanded in place since 2026-08-19, which also rewrites `hasmatch`, the flag the v6 pipeline's ghost removal uses; precomplete = the pre-expansion labels). The v6 model trained on the v2_expandedclasses production (390k files), which no longer exists on Tufts storage; every held-out number is on the v3_larmatch files of the fit cells.

| model | train log (last epoch) | held-out own pipeline, asis | mode train | mode droppath | eval + autocast | train + autocast | own pipeline, precomplete |
|---|---|---|---|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) | 2.308 | 3.943 | 3.928 | 3.928 | 3.944 | 3.928 | 3.304 |
| L0 (L at C, untuned lr) | 3.847 | 4.272 | 4.289 | 4.289 | - | - | 4.174 |
| S at C (Sc1.lr8) | 4.098 | 4.523 | - | - | - | - | - |

Terms, own pipeline (mask / roll / unmask): train log vs held-out asis vs held-out precomplete:

| model | train log | asis | precomplete |
|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) | 2.19 / 2.42 / 2.31 | 4.59 / 4.81 / 3.19 | 3.95 / 4.11 / 2.58 |
| L0 (L at C, untuned lr) | 3.75 / 4.07 / 3.79 | 4.18 / 4.53 / 4.19 | 4.06 / 4.41 / 4.11 |

Common pipeline with pre-expansion labels (val, batch 64), loss and decomposition:

| model | loss | mask | roll | unmask | term | H(q) | KL |
|---|---|---|---|---|---|---|---|
| V6LR (deployed v6, 92 ep of 390k) | 3.288 | 3.944 | 4.094 | 2.557 | mask_loss | 1.808 | 2.107 |
| | | | | | roll_mask_loss | 1.875 | 2.177 |
| | | | | | unmask_loss | 1.865 | 0.590 |
| L0 (L at C, untuned lr) | 3.777 | 4.050 | 4.169 | 3.446 | mask_loss | 3.023 | 1.055 |
| | | | | | roll_mask_loss | 3.039 | 1.158 |
| | | | | | unmask_loss | 2.926 | 0.497 |
