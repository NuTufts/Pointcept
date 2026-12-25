# Supervised ceiling vs PiLArNet/Panda: where the gap is (2026-11-09)

PI question: the supervised semseg ceiling on MicroBooNE spacepoints (P05A.1, 0.8576 mIoU over 8 classes) sits well
below the ~95% the Panda paper reports on PILArNet-M. Is it the pipeline, the taxonomy, or the data?

Tool: `probe_orchestration/semseg_confusion_eval.py` (one pass of the P05A.1 checkpoint over the 5,000-event val set,
label_version=precomplete = the frozen July protocol the checkpoint was validated under; A100 job 7044523, 72 s).
Output: `exp/analysis/supervised_ceiling/P05A.1_val_precomplete_confusion.{json,npy,log}`.

## 1. Sanity: the checkpoint reproduces its log
Native 8 classes: mIoU 0.8552 (log 0.8576; stochastic val crops), point accuracy 0.9701.

## 2. Metric: Panda reports F1, not IoU
Panda (arXiv:2512.01324, Table 2) reports MACRO F1 and per-class F1 on PILArNet-M (classes Shower / Track / Michel /
Delta / LED): UResNet 95.6, supervised PTv3 98.2, Panda full 98.4. F1 = 2 IoU / (1 + IoU), so 95.6 F1 = 0.916 IoU and
98.2 F1 = 0.965 IoU. Our native 8-class macro F1 is 0.919: "85 vs 95" is ~3-4 points of metric before anything else.

## 3. Taxonomy: merging to the PiLArNet classes does NOT close the gap
| taxonomy | mIoU | macro F1 | per class |
|---|---|---|---|
| native 8 | 0.855 | 0.919 | e 0.950 mu 0.974 pi 0.769 p 0.933 gamma 0.911 michel 0.821 delta 0.820 led 0.662 (IoU) |
| PiLArNet 5 (shower=e+gamma, track=mu+pi+p, michel, delta, led) | 0.852 | 0.915 | shower 0.970 track 0.985 michel 0.821 delta 0.820 led 0.662 (IoU) |
| PiLArNet 4 (led dropped) | 0.906 | - | shower 0.980 track 0.986 michel 0.829 delta 0.830 |
| 2D-SSNet 5 (shower, MIP=mu+pi, HIP=p, michel, delta) | 0.911 | - | shower 0.980 mip 0.981 hip 0.935 michel 0.829 delta 0.830 |
| track / shower | 0.976 | - | shower 0.966 track 0.986 |

Per class against Panda's supervised PTv3 (F1): shower 98.5 vs 99.4, track 99.3 vs 99.8, michel 90.2 vs 97.6,
delta 90.1 vs 97.0, led 79.7 vs 97.0. The big classes are within a point; the WHOLE gap is the three small classes
(michel 0.84%, delta 5.1%, led 0.92% of val points), which count 3/5 of a 5-class mean and 3/8 of ours.
The pion/muon/proton split (pion 0.77) costs mIoU in the 8-class number but vanishes under merging: it is not the gap.

## 4. What the small classes confuse with (row-normalised confusion, % of the true class)
delta -> muon 7.8% (the delta/parent-muon boundary); pion -> muon 8.9%; michel -> gamma 5.4%, -> delta 2.7%, -> electron
1.8%; led -> gamma 11.2%, -> delta 6.1%, -> electron 4.2%, -> muon 2.1%. These are label-boundary confusions between an
attached small object and its parent or a nearby shower, not track/shower mistakes.

## 5. Reading
* Pipeline: not indicated. Track/shower separation is at the PILArNet level (F1 98.5 / 99.3 vs 99.4 / 99.8) on
  detector-realistic inputs; the backbone is not the limiting factor where the labels are unambiguous.
* The gap lives in michel / delta / led, whose DEFINITIONS differ between the datasets and are label-protocol-dependent
  here: led moved 0.69 -> 0.42 IoU between the July and the expanded label protocols with the same model (A.1 vs A.1x);
  PILArNet labels true energy deposits on a voxel grid (and drops points < 0.13 MeV), ours label reconstructed spacepoints
  matched to truth (hasmatch, triplet matching), where the delta/muon and michel/shower boundaries are set by the labeller.
* Data mix: 60% of our val points are muons (cosmics + BNB), michel+led are < 2%; PILArNet-M is particle-bomb /
  single-particle, no cosmics. Rare-class F1 on 0.9% of the points is also statistically softer.

## 6. What this means for the paper / a reproduction
* Reviewer-facing: quote macro F1 alongside mIoU, give the 5-class merged table, and say the residual is the three
  small label-defined classes. A PILArNet+PTv3 reproduction would show the pipeline reaches 98 F1 on ideal truth labels
  but would not say more than section 3 already does about MicroBooNE; it is a sanity anchor, not a diagnosis.
* The diagnostic experiment, if wanted, is a per-class LABEL-NOISE bound on michel / delta / led: disagreement between
  the label protocols (asis / precomplete / expanded) on the same files, or between truth-matching variants, gives the
  IoU a perfect model could reach. If that bound is ~0.85 for delta and michel, the ceiling is the labels.
* The pretraining paper's ceiling is only a fraction-of-ceiling anchor; none of this changes the scaling results.
