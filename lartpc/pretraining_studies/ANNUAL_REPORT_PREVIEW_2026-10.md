# Self-supervised foundation models for LArTPC data: preliminary results

*Section drafted 2026-10-13 for the departmental annual research report.
Numbers are single-seed and preliminary; the frozen linear-probe protocol
is described in `probe_orchestration/ORCHESTRATION.md`.*

## Context

Over the past year we have run the first systematic study of self-supervised
pretraining for 3D Liquid Argon Time Projection Chamber (LArTPC) data using
real detector data. The work used an Isambard-AI gateway allocation (2,400
GH200 node-hours, July 2026) for the pretraining campaign, followed by
completion runs and all evaluation on the Tufts HPC cluster (H200 nodes for
pretraining, A100 nodes for ~460 evaluation probes, August–October 2026).

The models are point-cloud transformers (PointTransformerV3) trained with
the Sonata self-distillation objective, a DINO-style method with no labels.
Inputs are 3D space points reconstructed from MicroBooNE wire-plane images,
carrying only position and charge. Training data are 415,680 MicroBooNE
simulated neutrino events (BNB neutrino plus cosmic overlay) and an equal
number of real MicroBooNE off-beam (cosmic-only) events. A representation
is scored by freezing the network and fitting a linear classifier (under
10,000 parameters) for eight-class particle semantic segmentation on a
held-out set of 5,000 simulated events; the metric is mean
intersection-over-union (mIoU). All backbones are scored under one fixed
probe recipe, so numbers are comparable within the study.

## Preliminary findings

**1. Frozen self-supervised features recover most of the supervised
performance.** A fully supervised network trained end-to-end on the same
labelled set reaches 0.858 mIoU. The best self-supervised backbone, trained
with no labels, reaches 0.678 mIoU through a linear head alone, i.e. about
79% of the supervised ceiling, with fewer than 10,000 trainable parameters
at evaluation time. The supervised study also quantified the value of the
charge measurement itself: removing charge costs 0.11 IoU on pions and
0.09 on protons.

**2. Pretraining on real detector data works as well as pretraining on
simulation.** The central question for deployment is whether a model can
learn from real data, which carries no truth labels and is dominated by
cosmic rays. In a controlled 2x2 comparison at matched compute (13.8M
training crops), backbones pretrained on real off-beam data score within
0.01 mIoU of backbones pretrained on simulation when both are evaluated on
simulated neutrino events:

| pretraining data | preprocessing | probe mIoU |
|---|---|---|
| simulation, ghost points removed | truth | 0.583 |
| simulation, ghost points kept | none | 0.596 |
| real off-beam data | none | 0.585 |
| simulation | reconstruction-quality filter | 0.575 |
| real off-beam data | reconstruction-quality filter | 0.589 (at 55% of budget, still running) |
| 1:1 simulation + real mixture | none / filter | 0.588 / 0.594 |

The spread across all six is 0.02 mIoU, and seed-to-seed variance has not
yet been measured, so the ordering is not yet significant. The robust
conclusion is that the self-supervised objective does not depend on
simulation fidelity or on truth-based cleaning: real data, including its
reconstruction artefacts ("ghost" points), is an adequate pretraining
corpus. This is the first such result on real LArTPC data; published
foundation-model work in this area has used idealised simulation only.

**3. Input representation matters more than expected.** Replacing the
logarithmic charge scaling with an asinh scaling improved the
self-supervised probe from 0.562 to 0.624 mIoU at fixed budget, although
the same change was null for supervised training (0.855 vs 0.858). The
composition of the pretraining crops (neutrino-focused versus cosmic-
dominated) gave the largest single gain in the exploratory wave (+0.08
mIoU). These choices were frozen into the scaling study below.

**4. A scaling study across model size, data and compute.** A 12-cell grid
spans three transformer widths (backbones of 9.7M, 22.7M and 90.8M
parameters; 14M, 28M and 98M including the self-distillation head), unique-data sizes from 6,500 to
415,680 events, and two compute budgets.

| | 6.5k events | 26k | 104k | 416k |
|---|---|---|---|---|
| small width, full compute | 0.539 | 0.566 | 0.572 | 0.563 |
| medium width, full compute | | | 0.607 | 0.609 |
| large width, full compute | | | | 0.678 |

Two results are already clear. Width is the dominant lever: at fixed
compute the probe rises 0.56 → 0.61 → 0.68 from small to large. Unique
data is not: repeating 26,000 events 16 times is indistinguishable from a
single pass over 416,000, and only the 6,500-event cell degrades. Compute
matters at every width (a quarter of the budget costs about 0.07 mIoU).

**5. Learning-rate confound resolved and hyperparameter transfer
demonstrated.** Before fitting a scaling law we tested whether the shared
learning rate was fair to each width. A sweep at the small width found its
optimum eight times higher than the rate used for the grid, so the width
trend above understates the small model. To avoid re-tuning every width we
implemented maximal-update parameterisation (muP) relative to the tuned
small model, which prescribes per-layer rates and initialisations for
larger widths by rule. The first transfer test passed: the medium model
trained with the transferred recipe, with nothing re-tuned, improved from
0.543 to 0.578 mIoU at quarter budget (training loss 4.26 → 4.11),
overtaking the tuned small model. The large-width transfer test is running
and is ahead of its baseline at every checkpoint so far. With this in
place the grid can be re-run at fair rates, which is the prerequisite for
a defensible width-scaling law and for choosing the size of a community
model.

## Infrastructure and process outcomes

- Reproducible evaluation: the probe protocol is frozen (budget, learning
  rate, split), with a re-measurement of the reference backbone agreeing
  to 0.0002 mIoU after a dataset-labelling change was discovered and the
  protocol restored.
- Automated orchestration on Tufts: chained 24 h pretraining jobs with
  self-healing resume, a queue pacer that keeps pretraining and ~8
  concurrent probes within the 12-GPU user cap, and automatic harvesting
  of ~460 probe runs into one results table.
- A complete preservation archive (273 GB: every checkpoint ladder, log,
  and config from the allocation) transferred to Tufts.

## Status and next steps

Remaining work on current hardware: the large-width muP test (days), the
grid re-run at transferred rates (~2 weeks of H200 time), second seeds
with bootstrap confidence intervals on the probe, and the write-ups of the
input-representation and real-data results. A larger allocation would
allow a fourth, larger width, a cross-detector transfer study (MicroBooNE
real data, SBND simulation, idealised PILArNet), and fine-tuning and
label-efficiency curves, leading to an optimised model released for the
neutrino community.
