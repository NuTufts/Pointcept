# Label expansion (A2 completion) and the semseg probe — plan and state

Written 2026-10-03 (Tufts). Companion to `STATUS_AND_HANDOFF.md` §3c-bis and
`docs/label_expansion_handoff_for_semseg_probe.md` (the data/algorithm
handoff from the kpv2 repository). Update the STATE section as items land.

## 1. The problem in one paragraph

The downstream-reconstruction work found the simch truth labels thin (about
55% of the local charge cloud) and expanded them: unlabeled points within
0.5 cm and |Δrow|≤2, |Δwire|≤2 (all planes) of a labeled point adopt that
point's `trackid/pid/origin` and get `hasmatch=1`. This was done IN PLACE
on 219,791 files of the shared `v3_larmatch` MC tree — which overlaps the
frozen probe split: 52.1% of the probe train list, 53.1% of the probe val
list, 49.0% of diag1k. Originals survive as `*_precomplete`; `label_completed`
marks provenance; `ssnet_label` was not rewritten. Every probe and ceiling
config is `label_mode="ssnet"` + `true_points_only` (hasmatch) +
`drop_cosmics` (origin), so since 2026-08-19 adopted periphery points enter
the probe INPUT (ignore-labelled) on about half the files, train and val.
The July probes and the P05A.1 ceiling (0.8576) are pre-change measurements.

## 2. Decision: two protocols, never mixed

| protocol | `LArTPCDataset.label_version` | purpose | ceiling |
|---|---|---|---|
| **frozen** (July) | `precomplete` | the whole probe backlog; every SSL-vs-SSL comparison in the paper; comparable to the 33 July probes | P05A.1 = 0.8576 (pion 0.773, proton 0.933) |
| **expanded** | `expanded` | bounded study: is the variant ranking robust to the label definition the downstream reconstruction is trained on? | P05A.1x (new run, same recipe) |

`precomplete` reads the `*_precomplete` keys when present and the plain
keys otherwise, so it restores the pre-expansion bytes exactly on every file
with no data processing (verified: identical arrays on unexpanded files,
original hasmatch counts on expanded ones).

`expanded` uses the on-disk expansion where it exists and otherwise expands
ON THE FLY in the loader (in-memory port of `complete_labels.py`, verified
bit-exact against the stored arrays on three files, 0.1–0.3 s per event
before any crop/voxelization). Adopted points get the majority ssnet class
of the original points sharing their adopted `trackid` (ssnet 8-class
protocol preserved; no pid-mode switch, which would change the class set
and hit the pid-0→class-8 mapping bug). `label_completed` is exported per
point so metrics can be split original vs adopted.

Why on-the-fly instead of the handoff's suggested out-of-place copies: the
loader port is exact, the shared volumes are at 98%, and copies would need
new file lists for the 2,344 unexpanded val files and ~199k train files
(~2.6 TB). Nothing is written to the shared tree. Cost: roughly +30 min per
expanded-protocol probe from the dataloader; irrelevant for the frozen
protocol.

The kpv2 expanded val copies (1,500 files, 17 in common with our val list)
and the enriched train list (no generic BNB-ν) are NOT used: different split,
different composition.

## 3. Mechanics

- Frozen-protocol sweep (default): `launch_probe_sweep.py --budget-opts
  "epoch=1 eval_epoch=1 optimizer.lr=0.001 scheduler.max_lr=[0.001]"`
  now walks all families (p05/p1a/p5b/p5e/p5a) and appends
  `data.{train,val}.label_version=precomplete` to every probe; outputs
  under `exp/probes/<run>/img*/` as before.
- Expanded-protocol sweep: add `--label-version expanded` (outputs go to
  `exp/probes_expanded/` so the curves never collide) and restrict with
  `--runs` to the reference set below.
- Regression check: `exp/probes/regression/P05B.1_img1536000_precomplete`
  re-runs the July B.1 img1536000 probe (0.5072) under `precomplete`.
- Pretraining resumes: only P5B.2 depends on hasmatch; its launcher entry
  passes `label_version=precomplete` so epochs 10–18 match 1–9.
- Ceiling: `configs/lartpc/p05/supervised-ceiling-p05a1x-mc-noghost-expanded-tufts.py`
  → `sonata/p05/P05A.1x-mc_noghost_expanded-s0`, 4×H200 via
  `submit_pretrain_tufts.sbatch` with `RESUME=0` (then a resume link).

## 4. Expanded-protocol reference set (~42 probes)

Final snapshot + img1536000 + img768000 (or the nearest ladder points) of:
B.1, B.5, C.5 (Wave A anchors); P1A.1, P1A.2, P1A.3, P1A.4, P1A.4b (the
2×2 table); P5B.1, P5B.3 (mixtures); P5E.L0, P5E.M1, P5E.S1 (width column).
Report: mIoU, pion, proton under both protocols side by side; the rank
correlation between protocols; metrics split on original vs adopted points.

## 5. STATE (update here)

- 2026-10-03: loader option, launcher, ceiling config committed. Frozen
  sweep started with B.5/B.6 (22 probes) + regression probe on A100s.
  P1A.4b / P1A.3 / P1A.4 / P5B.2 resumes and the P05A.1x ceiling queued on
  H200s (`exp/registry_tufts.csv` has the job ids). Remaining frozen
  backlog (~365 probes) to be released after the regression probe
  reproduces the July number. Expanded-protocol probes wait for P05A.1x.
- 2026-10-03 22:00: gpu partition caps a user at 12 GPUs (QOS normal), so
  the sweep is paced by `probe_orchestration/pace_gpu_queue.sbatch`
  (1 pretraining cell + 8 probes). B.5 probes run clean under
  `precomplete` (img24000: 0.31 mIoU at 50/65 evals, ~2.5 h each).
- 2026-10-04 00:15: REGRESSION PASSED. B.1 img1536000 re-probed under
  `precomplete` (job 4842879, pax049): best mIoU/mAcc/allAcc
  0.5070/0.6720/0.8269 vs the July 0.5072/0.6739/0.8266 — the frozen
  protocol is restored; the full backlog is released to the pacer.
  pax007 has a bad GPU (5 probes died in <25 s); excluded from probes.
- 2026-10-06: disk-full incident (probe checkpoints, see handoff gotcha 11);
  6 P5E.L0 probes + 1 pax050 timeout requeued by the pacer; probe jobs now
  keep only the linear head. P1A.4b at ep 29/36, link 4 waiting on H200
  availability (all 32 H200 GPUs in use by other groups since 23:36 on 10-05).
- 2026-10-09: S-width LR sweep at C/4 is strongly LR-sensitive (S6 1e-4
  0.445, S5 2e-4 0.481, S7 4e-4 0.529; peak not bracketed). PI priority:
  extend the sweep BEFORE fitting any scaling law -- P5E.S8 (8e-4) and
  P5E.S9 (1.6e-3) launched as fresh C/4 cells ahead of the paused resumes
  (`launch_s_lr_extension.sh`; pacer MAX_CELLS=2, CHAINS order S8 S9
  P1A.3 P1A.4 P5B.2 P05A.1x). Post-diction target: SP+Adam predicts the S
  optimum near 4x the L optimum (~8e-4). muP demonstration (base width =
  L, S/M sweeps at C/4) is the step after; see session notes 2026-10-09.
- 2026-10-11: S8/S9 done and probed: best mIoU 0.546 (8e-4) / 0.562
  (1.6e-3) at 3.07M images, epoch-9 loss 4.25 / 4.18 -- probe AND loss
  still improving at 8x the L LR; optimum not bracketed. S10 (3.2e-3) and
  S11 (6.4e-3) queued held ahead of the resumes (pacer CHAINS S10 S11
  P1A.3 P1A.4 P5B.2 P05A.1x; P1A.3 link 4 held so S10 gets its cell).
  Consequence for the fit: L's 2e-4 may itself be below the L optimum, so
  the muP demonstration should treat the L anchor's LR as untested, not
  as the base-width optimum. Probe backlog is empty (444 done).
- 2026-10-12: S10 (3.2e-3) done and probed: best 0.554, loss 4.21 -- below
  S9 (0.562, 4.18). S-width C/4 LR optimum bracketed at ~1.6e-3 (8x L's
  2e-4). S11 (6.4e-3) kept held, moved last in CHAINS; P1A.3 link 4 next.
  Caveat: the peak-to-neighbour gaps (0.008-0.016) are single-seed; the
  P0.2 bootstrap CI on the probe heads is now the natural next analysis.
- 2026-10-12 (later): relative muP (base = SP S width) implemented and
  coord-checked; P5E.M4 and P5E.L2 (C/4, base_lr 1.6e-3 transferred)
  queued first in the pacer CHAINS. Their probes need
  `model.backbone.backbone.mup_base_head_dim=8` (in PROBE_MAP). Decision
  rule: if M4 > M3 (0.543) and L2 > L1 (0.609) with loss agreeing, the
  transfer works and the tuned full-C grid proceeds at transferred rates.
- 2026-10-13: M4 done and probed: 0.578 @3.07M (M3 0.543, S9 0.562), loss
  4.11 (M3 4.26). Gate at M passed with loss agreeing. L2 running (link 1
  on pax008, ep 4/9), ahead of L1 at every snapshot through 768k
  (0.518 vs 0.504). P1A.3 complete (final probe 0.5845). Nothing new
  queued; pacer order unchanged (L2, P1A.4, P5B.2, P05A.1x, S11).
- 2026-10-14: L2 done: loss 4.04 (L1 4.14) but probe 0.598 (L1 0.609).
  Gate mixed at L; no new cells launched pending PI decision (bootstrap
  CI / lower base rate / attention-scale isolation). P5B.2 and P1A.4
  running.
- 2026-10-14 (later): paired event bootstrap on L1/L2/M3/M4 heads: L2-L1
  -0.011 [-0.014,-0.008], M4-M3 +0.034 [+0.031,+0.036]; no sign flips.
  best_mIoU column has +0.007..0.010 selection bias; use final_mIoU.
- 2026-10-15: muP brackets queued first (M5 0.8e-3, M6 3.2e-3, L3 0.8e-3,
  L4 0.4e-3; C/4). P1A.4 link 4 and P5B.2 link 3 held. L2a config only.
- 2026-10-15 (later): PI decision -- XS width (8..80 ch, head_dim 8, 2.4M
  backbone) is a CHECK of the fitted law, not a fit point; per-iteration
  floor (~0.6 s/iter width-independent) means XS cells cost ~S cells, so
  no XS/denser-S sweeps until the M5/M6/L3/L4 brackets are in. Next
  decision waits on those results.
