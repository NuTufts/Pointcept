# Model & output-file versions for analysis work

Maintained reference for which checkpoints / calibrations / files define an
analysis version, so a new session can run additional final-state analyses
(CC nue, CC numu inclusive, ...) against a consistent chain. Update this file
when a version is promoted.

**CURRENT VERSION: v2_s1ep2p8cew6** (second section below).

---

## VERSION v2_s1ep2p8  (PREVIOUS — superseded by v2_s1ep2p8cew6 below;
## files retained as comparators, do not delete)

Frozen 2026-08-27; classifier/calibration additions through 2026-09-05.
All paths relative to the kpv2 checkout
`/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/kpv2_pointcept` (= $K)
unless absolute. Everything runs inside the container
`/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif`
(`run_in_tufts_pointcept_container.sh`).

### 1. Chain checkpoints (reco inference)

| stage | checkpoint | how it is selected |
|---|---|---|
| deghoster | v6-lantern LoRA ep25 | baked into the cascade config |
| slicer | `exp/larformer_slicer_s1_mixenriched_v1/model/epoch_2.pth` | env `LARFORMER_BATTERY_SLICER_CKPT` |
| segmenter (stage-3 particle) | `exp/larformer_particle_s1cache_m2frecipe/model/epoch_8.pth` | env `LARFORMER_KP_PARTICLE_CKPT` |
| keypoint | attempt-2 (old) | baked into the cascade config |
| cascade config | `configs/lartpc/larformer/stage4_keypoint/larformer-keypoint2-fullcascade-v6lantern-envslicer.py` | `--config` |
| LArPID | alternate network weights when the sample TAG contains `run3` (MC); default weights for data/EXT | automatic in `larpid/apply_larpid.py` |

Inference: `tools/larformer/run_larformer_keypoint2_cascade_inference.py`
with `--output-tree` and WITHOUT `--no-flash` for anything needing flash-chi2
(satfix knobs default "auto"). Since 2026-09-03 the kp2 particle groups also
persist dedup provenance attrs (`runnerup_class/prob`, `n_absorbed`).

CANDIDATE segmenter upgrades (NOT promoted; mu-PID rebalance campaign):
- `exp/larformer_particle_s1cache_m2frecipe_rebal_v2_warm/model/epoch_4.pth`
  (validated: mu->mu .723->.815, mu->e .164->.107 on the 2000-event subset,
  gamma held; pi->mu up .095->.19)
- `exp/larformer_particle_s1cache_m2frecipe_rebal_v2_warm2_cew/` — 6-epoch
  CE-weighted continuation TRAINING NOW (job 3297938). Gate = confusion A/B
  on `lartpc/larformer_reco/inputlists/merged_sp_confusion_test2000.txt`.

### 2. Reco-internal calibrations / tables

- nu_reco attachment: `--attach-llr-tables
  lartpc/larformer_reco/trajfit/data/attachment_llr_tables_s1ep2p8.npz
  --attach-llr-thr 4.0`
- `lartpc/larformer_reco/trajfit/data/calo_calib.npz` (deployed):
  e_a 0.019743, gamma_a 0.01553, gamma_b -12.80 ("recal3").
  CAUTION: the v2_s1ep2p8 NTUPLES below were exported while the OLD gamma
  constants were deployed (NTUP_G_A 0.020101, NTUP_G_B -15.49), so photon
  energies in ntuple `showerRecoE` need the analysis-side recal:
  `--recal-gamma-a 0.01553 --recal-gamma-b -12.80` (invert-and-reapply;
  supported by pi0_mass_analysis / sbnd_cc1pi0 / datamc_diagnostics).
  A future re-export will bake recal3 in; then drop the flags.
- SCE fwd/bkwd: `lartpc/flashmatch/sce_microboone.py` (self-contained npz).
- Flash model: gamma_beam 5.25; dead PMT {15}; saturation-hole mask.

### 3. Classifiers (analysis level)

- Per-shower cosmic BDT (OFFICIAL): `lartpc/larformer_reco/export/data/
  shower_cosmic_bdt.joblib` — exporter fills ntuple branch
  `showerCosmicScore` when env `LARFORMER_SHOWER_BDT` points at it
  (electrons autopass 1.0; photons get score; -9 for RecoE<=0).
  Trained on the segmenter-training pi0 corpus + EXT rows<100k.
- Event-level EXT BDT (flash-blind): `lartpc/larformer_analysis/physics/
  pi0mass_peak/ext_bdt_model_flashblind.joblib` (thr 0.280 standalone).
  Trained on even-event signal-MC + even-event EXT.
- STAGED 97% working point (adopted for pi0 plots): shower score >= 0.192
  then event BDT >= 0.21; flash-chi2 CC<1e4 / NC<1778 per stream, or
  combined-stream chi2 < 3162 (log10 3.5).
- Muon finder for CC tagging: `--muon-finder union` (segmenter-mu OR
  larpid-mu-argmax on primary tracks) measured best (CC eff .648 vs .607).

### 4. Analysis samples — FINAL ntuples (current exporter: expanded labels,
###    charge/TID purities, showerCosmicScore)

Base `D=/cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts`:

| sample | ntuple | events | notes |
|---|---|---|---|
| MC BNB-nu overlay (run3b) | `$D/larformer_mcoverlay67k_s1ep2p8/dlgen2_larformer_ntuple_mc_overlay_s1ep2p8_run3.root` | 67,211 | POT 8.394e19 -> scale 0.5242 to 4.4e19; labels EXPANDED; archives `*_prescore/_pointpurity/_qpurity_origlabels.root` |
| bnb5e19 beam data (run1) | `$D/larformer_bnb5e19_s1ep2p8/dlgen2_larformer_ntuple_bnb5e19_s1ep2p8.root` | 176,302 | POT 4.4e19 |
| EXT-BNB beam-off (run3) | `$D/larformer_extbnb200k_s1ep2p8_flash/dlgen2_larformer_ntuple_extbnb200k_s1ep2p8f.root` | 200,000 | full-sample spill scale 0.17682554549; this 200k subset 0.5909 |
| pi0-BDT training corpus | `/cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts/larformer_overlaytrain_pi0_bdt/dlgen2_larformer_ntuple_overlaytrain_pi0_bdt_run3.root` | 40,589 | DATA-MODE export (no truth sidecar); training only, never plot |

EXT HYGIENE (must respect in ALL analyses):
- rows < 100,000: per-shower-BDT training half — exclude from plots.
- even `event`%2: event-BDT training half — exclude when that BDT is used.
- analysis convention: rows>=100k (+odd if event BDT), scale 1.1818
  (x2 more if odd-only).
MC hygiene: even-event true-signal (pi0 table cat<2) trained the event BDT.
The per-shower BDT never saw the analysis MC.

Per-sample intermediates (same directories): `keypoint2_streams/` (cascade
h5, flash-matched; per-PMT obs/pred arrays), `nu_reco_larpid_{nu,fm}/`,
per-event RSE caches `pi0mass_peak/rse_*_keypoint2_streams.npz`.
MC truth sidecar: `lartpc/larformer_reco/output/
mcc9_bnbnu_overlay_1500_full_satfix/truth_sidecar` (chain-independent).
Input lists: `lartpc/larformer_reco/inputlists/merged_sp_<TAG>.txt`;
kp2 stream lists: `outputlists/keypoint2_out_<TAG>_{nu,fm}.txt`.
Selection tables (row-aligned npz; w + flash_chi2 + sel masks):
`lartpc/larformer_analysis/physics/pi0mass_peak/
{mc,data,ext}_s1ep2p8_recal3[_staged|_stagedun|_stagedlp]{,_bdt,_nochi2bdt,
_analysishalf...}_table.npz`.

### 4b. "novtx" re-export (2026-09-06; exporter change, same reco chain)

Exporter (`lartpc/larformer_reco/export/export_gen2ntuple.py`) now also writes
VERTEX-LESS prongs: every segmenter particle of the nu-/fm-slice kp2 file that
is not part of a nu_reco interaction (incl. all particles of events with no
interaction) appears with `{track,shower}VtxIdx = -1` (start = kp2 start_cm,
PCA direction, comb Charge, calo showerRecoE, LArPID defaults, truth match by
kp2 gt_trackid with a dominant-labelled-TID fallback; `--orphan-min-points 10`).
New branches: `{track,shower}Objectness` (1-P(no_object)), `{track,shower}Stream`,
`nuSliceFlashChi2`/`fmSliceFlashChi2` (+`*NParticles`), `showerNoVtxScore`
(vertex-free per-shower BDT via env `LARFORMER_SHOWER_BDT_NOVTX`; -9 without).
showerRecoE is now RECOMPUTED at export from the comb Charge with the deployed
`calo_calib.npz` (recal3 baked in) so attached and vertex-less showers share one
calibration -> analyses must NOT apply `--recal-gamma-*` to these files.
`showerCosmicScore` is unchanged w.r.t. the canonical ntuples except showers
whose recalibrated energy clips to 0 (-9 sentinel). Canonical files untouched.

| sample | novtx ntuple |
|---|---|
| MC BNB-nu overlay | `$D/larformer_mcoverlay67k_s1ep2p8/dlgen2_larformer_ntuple_mc_overlay_s1ep2p8_run3_novtx.root` |
| EXT-BNB 200k | `$D/larformer_extbnb200k_s1ep2p8_flash/dlgen2_larformer_ntuple_extbnb200k_s1ep2p8f_novtx.root` |
| bnb5e19 data | `$D/larformer_bnb5e19_s1ep2p8/dlgen2_larformer_ntuple_bnb5e19_s1ep2p8_novtx.root` |

Start finder v2 (2026-09-07, `shower_start_dir()`): DBSCAN clusters with
>= 5 MeV of charge, PCA extrema, keypoint origin picks the start end; the
`*_novtx.root` files above carry it (v1 kept as `*_novtx_v1kpstart.root`).
Vertex-free shower BDT: `lartpc/larformer_analysis/physics/single_photon/
shower_novtx_bdt.py` (signal = MC EVEN-event nu photons, bkg = EXT rows<100k;
analyses using it take ODD MC x2 + EXT rows>=100k) -> model
`lartpc/larformer_reco/export/data/shower_novtx_bdt.joblib` (held-out AUC
0.957; top features objectness, piS, sdwall, muS). The three novtx ntuples
above were re-exported with `LARFORMER_SHOWER_BDT_NOVTX` set, so
`showerNoVtxScore` is FILLED (validated equal to analysis-side scoring to
3e-8; every other branch identical). Single-photon result with the
vertex-less candidate path (NoVtx BDT >= 0.5, flash chi2 < 316): combined
efficiency 0.099 -> 0.196 at purity 0.323 -> 0.357 (see single_photon/README).

### 5. Samples NOT yet at v2_s1ep2p8 (need reprocessing before use)

- intrinsic-nue overlay (run3b): **DONE 2026-09-10 at cew6** -- see the cew6
  section 3b below. The July old-chain files remain in
  `lartpc/larformer_reco/output/mcc9_v29e_nue_overlay/` as comparators.
  (Historical note: merged_sp + truth_sidecar existed, 79,356 events, but the
  ntuple + kp2/nu_reco were JULY OLD-CHAIN -- no
  showerCosmicScore/TrueUnlabeledPurity; labels NOT expanded.)
  To use for CC-nue at v2_s1ep2p8: complete labels
  (`lartpc/data_prep/uboone_official/complete_labels.py`, idempotent),
  then rerun kp2 (env ckpts above, no --no-flash) -> nu_reco (LLR s1ep2p8)
  -> larpid -> export with TRUTH_DIR + LARFORMER_SHOWER_BDT. Follow the
  submit pattern in `lartpc/larformer_reco/slurm/` (see README "Reproducing
  with the v2 chain" in pi0mass_peak).
- Any other July-era ntuple under `larformer_reco/output/*` (check for the
  `showerCosmicScore` branch as the version fingerprint).

### 6. Training / eval assets (for retrains & performance evals)

- Training-data ledger (hygiene splits, TRAINPOOL vs RESERVED, EVAL_LOCKED):
  `lartpc/data_prep/uboone_official/training_data_ledger/` (see LEDGER.md).
  RESERVED halves are the analysis-side pools for new-sample processing.
- Overlay training corpus: `/cluster/tufts/wongjiradlab/larbys/data/
  larformer/overlay_train/<sample>/merged_sp/` — label-completed; repacked
  2026-09-05 (68% smaller, contents bitwise-verified). Includes the NEW
  generic-numu tranche (run3b 20,773 + run1 12,812 events, nu-deposit>=20pt
  dirt filter; dud filenos in `generic_mu_tranche1_dud_filenos.txt`).
- Stage-1/2 training cache (segmenter): `/cluster/tufts/wongjiradlab/
  larbys/data/ub_on_tufts/hdf5/larformer_cache_stage12__s1ep2_v6lantern_tau020/`
  (train+val; particle_class_id-augmented). Rebalanced train list:
  `training_data_ledger/cachelist_rebalanced_train_v2.txt` (281,452 events;
  census: e 214.6k / g 248.1k / mu 114.7k / pi 153.6k / p 360.7k).
  Older caches (m2fv2ep4, highermaxsp) DELETED 2026-09-05 (regenerable).
- Reco performance eval (this chain): records
  `lartpc/larformer_reco/results_eval_reco_mc_overlay_s1ep2p8.npz`, plots
  `lartpc/larformer_reco/plots/{eval_reco_mc_overlay_s1ep2p8_streams_nu_intpc,
  ntuple_compare_mc_overlay_s1ep2p8}/`.
- Confusion test subset (checkpoint A/B):
  `lartpc/larformer_reco/inputlists/merged_sp_confusion_test2000.txt`.

### 7. Known conventions / caveats carried by this version

- A_GAMMA visible-energy convention is ~2.2x actual photon energy
  (signal-definition threshold 20 MeV E_vis ~ 9 MeV actual). RESOLVED
  2026-09-27: measured truth deposited-energy constants (photon 0.0110,
  electron 0.0101 MeV/ADC) in `lartpc/larformer_analysis/truth_calib.py`;
  the single-photon study uses them; pi0/nue/sigma0 scripts still carry the
  legacy 0.0253 and should switch to the shared module.
- Flash model: data chi2 peak shifted+broadened vs MC (global scale+
  resolution); set aside — do not retune per-analysis.
- Segmenter mu->e confusion ~10% (KE-flat) in THIS version's checkpoint;
  mitigations available (union muon finder; larpid relabel needs track
  refit for momentum). Rebalance retrain in progress (see §1 candidates).
- LArTPCDataset larmatch key mismatch: MC h5 `lm_score`, EXT `larmatch_score`.
- Rolling log of all decisions/jobs:
  `lartpc/larformer_analysis/physics/pilot_matrix/SLICER_RETRAIN_PLAN.md`.


---

## VERSION v2_s1ep2p8cew6  (CURRENT / OFFICIAL — promoted 2026-09-11)

### 0. Flash light-yield gamma — CALIBRATED TABLE (2026-09-12)

Productions launched from 2026-09-12 on use the calibrated (kind, period)
table `lartpc/flashmatch/flash_calib.GAMMA_SCALE_TABLE` (chain default
`GAMMA_SPEC=table`, kind auto-detected, in-window flash choice):
data run 1 0.5449, data run 3 0.4281, mc run 1 0.8576, mc run 3 0.8325
(multipliers on gamma_beam 5.25; procedure + provenance in
`lartpc/larformer_analysis/flashmodel_calib/{PROTOCOL,CALIBRATION_LOG}.md`).
The cew6 productions listed below were made with the LEGACY run-period table
(run 1: 0.80 -> gamma_eff 4.20; run 3: 1.0 -> 5.25) and are therefore NOT
flash-chi2-comparable to table-gamma productions until re-inferred.
First table-gamma production: run-1 EXT tranche A
(`/cluster/tufts/wongjiradlab/larbys/data/larformer/run1_C1_extbnb/
dlgen2_larformer_ntuple_extbnb_run1_A.root`, 15,381 events, gamma_eff 2.861,
window 3.2-5.4 us; closure 0.542 +- 0.015 vs 0.545). Every cascade file records
`flash` attrs `gamma_spec/gamma_scale/gamma_eff/sample_kind/flash_window`, and
the ntuple carries `flashGammaEff/flashGammaScale/flashObsPE/flashTimeUs/nuSlicePredPE`.
`submit_extbnb_chain.sh` now pins the chain version (config, slicer, segmenter,
shower BDTs, LLR tables) itself; do not rely on shell-exported env vars.

Reprocessing COMPLETE 2026-09-09; benchmark suite + talk tables done
2026-09-10. Same conventions as v2_s1ep2p8 except as noted. Base
`$D=/cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts`.

### 1. Chain deltas vs v2_s1ep2p8
- Segmenter (stage-3): `exp/larformer_particle_s1cache_m2frecipe_rebal_v2_warm2_cew/model/epoch_6.pth`
  (rebalanced list + inverse-sqrt CE weights, warm from epoch_8-era
  rebal_v2_warm/epoch_4). Chain-level confusion (full 67k, primaries
  KE>50, purity>0.5): mu->mu .783->.868, mu->e .105->.054, gamma->gamma
  .912->.919, pi->mu .082->.128. EXT cosmic photon candidates -35%.
- Everything else identical (deghoster/slicer/keypoint, LLR s1ep2p8
  thr 4.0, LArPID weights rule, shower-BDT env model).
- kp2 particle groups now also carry dedup provenance attrs
  (runnerup_class/prob, n_absorbed).

### 2. Calibration — IMPORTANT DIFFERENCE
The cew6 chain re-ran nu_reco fresh with the deployed calo_calib, so
recal3 (gamma a=0.01553, b=-12.80) is BAKED INTO showerRecoE.
- Do NOT pass --recal-gamma-* to analysis scripts.
- For scripts whose recal args have non-None defaults, pass the
  IDENTITY constants: `--recal-gamma-a 0.020101 --recal-gamma-b -15.49`.
- Verified: matched-photon RecoE/TrueE median 0.945 (old ntuples 1.218).

### 3. Final ntuples (current exporter: expanded-label truth, charge/TID
###    purities, showerCosmicScore; entries verified)
| sample | ntuple | events |
|---|---|---|
| MC BNB-nu overlay | `$D/larformer_mcoverlay67k_s1ep2p8cew6/dlgen2_larformer_ntuple_mc_overlay_s1ep2p8cew6_run3.root` | 67,211 |
| bnb5e19 beam data | `$D/larformer_bnb5e19_s1ep2p8cew6/dlgen2_larformer_ntuple_bnb5e19_s1ep2p8cew6.root` | 176,302 |
| EXT-BNB beam-off | `$D/larformer_extbnb200k_s1ep2p8cew6/dlgen2_larformer_ntuple_extbnb200k_s1ep2p8cew6.root` | 200,000 |
Normalizations, EXT/MC hygiene halves: identical to v2_s1ep2p8 (same
underlying events, same row conventions).

### 3c. RUN-1 TABLE-GAMMA productions (2026-09-13/23) — the "table-gamma" campaign: data, EXT (2 halves), BNB nu overlay (2 halves), intrinsic-nue overlay (analysis + training halves) ALL DONE
The complete run-1 data/MC/EXT set for the pi0 and single-photon data-vs-MC
plots, all processed AT TUFTS (A100 pool, driver 575.57.08, one conformance
family; Polaris was measured and ruled out, `docs/reference/Polaris_Conformance_2026-09-16.md`).
Same cew6 chain as section 1 (slicer mixenriched epoch_2, segmenter cew
epoch_6, keypoint epoch_30, cew6 shower BDTs, s1ep2p8 attachment LLR thr 4.0),
calibrated gamma table (section 0), in-window flash choice, LArPID DEFAULT
weights for all three (run-period rule: only run-3 tags use the alternate
weights), current exporter (flash provenance branches, showerCosmicScore,
showerNoVtxScore, vertex-less prongs). `$L=/cluster/tufts/wongjiradlab/larbys/data/larformer`.
| sample | ntuple | events | normalization |
|---|---|---|---|
| run-1 EXT half (C1 extbnb stride-2 filenos 1-6900 = 25% of full C1) | `$L/run1_C1_extbnb_half/dlgen2_larformer_ntuple_extbnb_run1_half.root` | 104,516 | 5,772,737 spills (one corrupt merged_sp skipped); gamma_eff 2.861, window 3.2-5.4 |
| run-1 BNB nu overlay half (mcc9_v28 TRAINPOOL = unbiased 50% by md5 parity) | `$L/run1_bnboverlay_half/dlgen2_larformer_ntuple_bnbovl_run1_half.root` | 182,069 | potTree 4,673 rows, totPOT 2.2903e20; gamma_eff 4.502 (mc,1 = 0.8576 from the pilot), window 3.6-5.2; run-1 xsec pickle (916 events carry xsecWeight 0, all trueNuMode 1; 2 events -1) |
| bnb5e19 beam-on data (run 1, mcc9_v28 wctagger, full sample) | `$L/bnb5e19_run1_table/dlgen2_larformer_ntuple_bnb5e19_run1_table.root` | 176,302 | POT 4.4e19, 94,414,115 spills; gamma_eff 2.861 (data,1 = 0.5449), window 2.8-5.0; xsecWeight -1 (data) |
| run-1 BNB nu overlay SECOND half (mcc9_v28 bnboverlay RESERVED list = the other unbiased 50%; disjoint from the first half) | `$L/run1_bnboverlay_half2/dlgen2_larformer_ntuple_bnbovl_run1_half2.root` | 188,560 | potTree 4,733 rows, totPOT 2.3630e20 (-> data 0.18620 x xsecWeight; both halves 4.6533e20 -> 0.094557); gamma_eff 4.502, window 3.6-5.2; run-1 BNB xsec pickle (925 events weight 0, all trueNuMode 1; 6 events -1) |
| run-1 INTRINSIC-NUE overlay half (mcc9_v28 nueintrinsics RESERVED half = unbiased 50% by md5 parity; NOT the training half) | `$L/run1_nueintrinsics_half/dlgen2_larformer_ntuple_nue_run1_half.root` | 82,624 | potTree 2,006 rows, totPOT 4.9065e22; gamma_eff 4.502 (mc,1), window 3.6-5.2; run-1 intrinsic-nue xsec pickle (767 events weight 0, 3 events -1) |
| run-1 EXT SECOND half (C1 extbnb stride-2 filenos 6901-13801 = another 25% of full C1; disjoint from the first half) | `$L/run1_C1_extbnb_half2/dlgen2_larformer_ntuple_extbnb_run1_half2.root` | 114,638 | 5,772,737 spills (6,900 files; one deterministic crasher dropped); gamma_eff 2.861, window 3.2-5.4. Both EXT halves together = 13,800/27,602 of C1 = 11,545,474 spills |
| run-1 INTRINSIC-NUE overlay TRAINING half (mcc9_v28 nueintrinsics TRAINPOOL; for training the nue-CC BDTs ONLY -- never as the analysis sample) | `$L/run1_nueintrinsics_trainhalf/dlgen2_larformer_ntuple_nue_run1_trainhalf.root` | 81,470 | potTree 1,975 rows, totPOT 4.8425e22 (-> data 9.086e-4 x xsecWeight); gamma_eff 4.502, window 3.6-5.2; nue run-1 xsec pickle (826 events weight 0, 2 events -1) |
**Normalization for data-vs-MC (data as the reference):**
EXT-half -> data: scale by spills 94,414,115 / 5,772,737 = 16.355 (beam-off
cosmic normalization; hygiene halves per section 7 still apply to EXT rows);
overlay-half -> data: scale by POT 4.4e19 / 2.2903e20 = 0.19211 (times
xsecWeight per event; 916 events carry weight 0). All three files carry
`flashGammaEff`, so the flash chi2 columns are mutually comparable (unlike the
legacy-gamma cew6 files in section 3, gamma_eff 4.20/5.25).

**NOTE 2026-09-17 (pi0 remake, `pi0mass_peak/README.md` "Run-1 table-gamma
remake"):** the 94,414,115 bnb5e19 spill count is inconsistent with the July
normalisation (10,375,708 spills for the same sample = 4.4e19 POT at ~4.2e12
POT/spill) and gives a cosmic-only prediction 10x the beam trigger count; the
pi0 suite uses 10,375,708 / 5,772,737 = 1.7974 for the EXT half until the
official gate counts are confirmed. Even at 1.7974 the pure-cosmic flash-chi2
sideband prefers ~1.2-1.5, so the EXT-half spill count itself may be ~25-30% low.

**Intrinsic-nue half (2026-09-17/18), for the nue CC study:** -> data: scale by
POT 4.4e19 / 4.9065e22 = 8.968e-4 (times xsecWeight). Content: 82,624 events,
100% CC, 97.4% nue / 2.6% anti-nue, true vertex in the WC fiducial volume for
92.5%; vertex found in 98.3%, within 5 cm of truth for 86.8% of those.
Composition: 2,014 RESERVED files of `training_data_ledger/
mcc9_v28_run1_nueintrinsics_RESERVED.txt` minus 8 deterministic converter
crashers (`uboone_official/tranche_nue_run1_half.spec.dropped`), converted in
MC mode with truth sidecars + label completion into a fresh root (the older
`overlay_train/mcc9_v28_run1_nueintrinsics` TRAINPOOL conversion is TRAINING
data and has no sidecars: never use it for analysis). Launcher
`larformer_reco/slurm/launch_run1nue_half_chain.sh` (TAG nue_run1_half, LArPID
default weights). Verified: 16/16 inference shards DONE on driver 575.57.08,
82,623 nu-stream + 4 flash-match cascade files, nu_reco 81,196 reco / 0 errors,
export 0 tracebacks / 0 missing truth, hadd == shard sum. It overlaps the
BNB nu overlay's own intrinsic-nue content (that sample has 0.7% nue): when
stacking, remove true nue CC from the BNB overlay or do not add this sample
on top of it without that veto. Intermediates in `$L/run1_nueintrinsics_half/`;
kp2 lists `outputlists/keypoint2_out_nue_run1_half_{nu,fm}.txt` (do NOT regenerate).

**EXT second half (2026-09-18/19):** tranche C of the stride-2 list
(`uboone_official/tranche_ext_run1_C.spec`, filenos 6901-13801, data mode into the
same `run1_C1_extbnb/merged_sp` root as A+B; 13,796 markers total), launcher
`larformer_reco/slurm/launch_run1ext_half2_chain.sh`, own DATADIR
`run1_C1_extbnb_half2`. Verified: 24/24 inference shards, 0 tracebacks,
hadd 114,638 == shard sum, foundVertex 57.5% (first half 57.8%), gamma_eff 2.861.
Use: tune/train on one EXT half, predict with the other, or hadd both.

**Intrinsic-nue TRAINING half (2026-09-18/19):** the existing TRAINPOOL
conversion `overlay_train/mcc9_v28_run1_nueintrinsics/merged_sp` (same content
as the new conversions, labels completed) reused; the missing truth sidecars
were extracted by a sidecar-only pass (`uboone_official/run_sidecar_only_tranche.sh`
+ `submit_sidecar_only.sh`, 1,986/1,986, run/subrun/event verified to match the
merged_sp events) into `run1_nueintrinsics_trainhalf/truth_sidecar`; the
ledger's 10 CRASH_PARTIAL filenos (252 events) excluded. Launcher
`larformer_reco/slurm/launch_run1nue_trainhalf_chain.sh` (TAG nue_run1_trainhalf,
LArPID default). Verified: 16/16 shards, 0 tracebacks, hadd 81,470 == shard sum,
100% CC, 97.1% nue, foundVertex 98.3%, within 5 cm 86.7%. These events were in
the LArFormer training pool, so reco performance here is optimistic; that is
acceptable for BDT training as long as the RESERVED half is the evaluation sample.

**BNB overlay second half (2026-09-21/23):** the RESERVED list (4,798 files) via
`uboone_official/tranche_ovl_run1_half2.spec` into `run1_bnboverlay_half2/`
(fresh root, MC mode + sidecars + label completion); 4,733 files complete, 62
deterministic converter crashers dropped whole (`tranche_ovl_run1_half2.spec.dropped`)
and 3 zero-event files; launcher `larformer_reco/slurm/launch_run1ovl_half2_chain.sh`
(TAG bnbovl_run1_half2, LArPID default). Verified: 32/32 inference shards on
driver 575.57.08, 0 tracebacks, 188,560 nu-stream + 17 flash-match cascade files,
nu_reco 146,467 reco / 0 errors, export 0 missing truth, hadd == shard sum,
potTree == files. Content matches the first half to the per-mille: numu 99.35 vs
99.33%, CC 72.2 vs 72.0%, foundVertex 77.7 vs 77.7%, 1.88 tracks / 1.89 showers
per event in both -- so the two halves can be used as tune/predict partners or
hadd'ed (365k events, 4.6533e20 POT). Intermediates in `$L/run1_bnboverlay_half2/`;
kp2 lists `outputlists/keypoint2_out_bnbovl_run1_half2_{nu,fm}.txt` (do NOT regenerate).

**NOTE 2026-09-23 (nue_cc):** the two BNB-overlay halves are NOT perfectly
disjoint: one dlmerged file, run 7023 subrun 193 (49 events; fileid 2596 in the
first half, 977 in the second), appears in both (identical truth). Analyses
that hadd/stack the halves should drop it once; `nue_cc_common.load_one_table`
dedupes by (run,subrun,event). The EXT halves were checked and are disjoint.

**bnb5e19_run1_table provenance (2026-09-15/16):** launcher
`larformer_reco/slurm/launch_bnb5e19_table_chain.sh`; event membership + order =
`lartpc/polaris/bnb5e19_production_basenames.txt.gz` (176,302 of the 176,336
merged_sp files, identical to the cew6 production, list at
`$L/bnb5e19_run1_table/merged_sp_bnb5e19_production.txt`). Inference shard 4
failed 3x on node pax051 at event 22318 (fileno01397_entry000006, 2.24 M
spacepoints; "CUDA error: unrecognized error code"); the same event ran cleanly
on pax052 (9 particles, = cew6) and that output was placed in the tree, the
shard was rerun with `--skip-events 22318`, and the tail was resumed
(RESUME_AFTER_INF). Verified: 32/32 shards DONE, 176,302 nu-stream cascade
files (+10 flash-match), nu_reco 111,654 reco / 64,648 no-slice / 0 errors,
LArPID default weights on 60/60 shards, export 0 tracebacks, hadd 176,302 ==
shard sum, foundVertex 63.3%. Intermediates:
`$L/bnb5e19_run1_table/{keypoint2_streams,nu_reco_streams_*,nu_reco_larpid_*}`;
kp2 lists `larformer_reco/outputlists/keypoint2_out_bnb5e19_run1_table_{nu,fm}.txt`
(do NOT regenerate). The legacy-gamma cew6 file
(`$D/larformer_bnb5e19_s1ep2p8cew6/...`) stays as the comparator for the
gamma-only difference (same events, same chain, gamma 4.20 vs 2.861).

Overlay sample composition: 4,740 TRAINPOOL files minus 26 ledger duds minus 41
deterministic converter crashers (list: `lartpc/data_prep/uboone_official/
tranche_ovl_run1_half.spec.dropped`; 0.9% file loss, whole files dropped so
POT stays consistent). `..._v0_partialduds.root` next to it is the first export
that still contained the two partial "dud" files (63 events): comparator only.
Intermediates: `$L/run1_bnboverlay_half/{keypoint2_streams,nu_reco_streams_*,
nu_reco_larpid_*,truth_sidecar,merged_sp}`; kp2 lists in
`lartpc/larformer_reco/outputlists/keypoint2_out_bnbovl_run1_half_{nu,fm}.txt`
(do NOT regenerate: nu_reco/larpid shards are keyed by their line numbers).

### 3d. ISOTROPIC SINGLE-PHOTON GUN sample (mcc9.10, run period 4) — added 2026-10-09; photon reco-performance sample, NOT a beam sample

**What it is.** Official MicroBooNE mcc9.10 `isotropic_one_gamma` production: one
photon per event, shot from a point uniform in the TPC with an isotropic direction,
energy 0-10 GeV (median 0.39 GeV), start time 3.13-4.72 us (inside the beam
window), on top of SIMULATED CORSIKA cosmics (pure MC, not a data overlay). Run
numbers 18961-19752 = run period 4 for every file (the "run45" in the name is the
production's, not what is in the files). 248 dlmerged files / 54,670 events,
`$K/lartpc/data_prep/uboone_official/inputlists/mcc9.10_isotropic_one_gamma_run45.txt`
(tier1, `.../larbys/data/globus/isotropic_one_gamma_run45_reco2_prod_reco2_dlreco_4a/`).

**Use it for:** photon reconstruction efficiency and resolution vs energy and
position, the signal shape of single-photon selections, and flash-matching
behaviour of a lone shower. **Do not** stack it with beam samples, normalize it
to POT or spills, or use it to calibrate the flash gamma (no in-time muons).

| item | value |
|---|---|
| ntuple | `$L/mcc9.10_isotropic_one_gamma_run45/dlgen2_larformer_ntuple_isogamma_run45.root` |
| events | **53,938** (247 of 248 files; fileno 79 dropped: deterministic converter segfault). 53,936 nu-stream + 3 flash-match cascade files; `primaryVtxStream` 0 for all but 2 found vertices |
| normalization | **none**. potTree has 247 rows but the POT of a particle gun is meaningless; `xsecWeight` = -1 for every event (`WEIGHTS_PKL=none`) |
| chain | v2_s1ep2p8cew6 (section 1): slicer mixenriched epoch_2, segmenter cew epoch_6, keypoint epoch_30, cew6 shower BDTs, attachment LLR thr 4.0, LArPID DEFAULT weights (tag has no `run3`) |
| flash gamma | `flashGammaEff` 4.371 = 5.25 x 0.8325 = the **(mc,3) cell used as a PROXY**: no (mc,4) cell is measured and a gun sample has no muons to measure one with; (mc,1)/(mc,3) agree to 3%. User-approved 2026-10-08. Flash window 3.6-5.2 us (verified on this sample's flash-time histogram), `SAMPLE_KIND=mc` |
| intermediates | `$L/mcc9.10_isotropic_one_gamma_run45/{merged_sp,truth_sidecar,markers,keypoint2_streams,nu_reco_streams_{nu,fm},nu_reco_larpid_{nu,fm}}`; lists `larformer_reco/inputlists/merged_sp_isogamma_run45.txt`, `outputlists/keypoint2_out_isogamma_run45_{nu,fm}.txt` (do NOT regenerate) |
| provenance | spec `uboone_official/tranche_isogamma_run45.spec` (MC mode, truth sidecars, label completion, **TICK=forward**), launcher `larformer_reco/slurm/launch_tranche_chain.sh` (TAG isogamma_run45, NINF=12, EXCLUDE_NODES=pax007). Procedure: `docs/reference/Sample_Processing_Procedure.md` |

**Processing history (why this took three attempts).** (1) 2026-10-07: converted
with the default `-tb`; mcc9.10 larcv images are TICK-FORWARD, so every spacepoint
was mirrored in x (x_reco ~ -x_true - 80 cm). The chain ran "cleanly" (foundVertex
20%, flat in photon energy and in whether the photon converted; vtxDistToTrue
median 4 m) — discarded. (2) 2026-10-08 reconversion TICK=forward: 21 conversion
tasks preempted + the retry refused by the stager's disk guard, 3 inference shards
failed on pax007 (`CUDA-capable device(s) is/are busy or unavailable`) — tail
cancelled. (3) 2026-10-09: preempted files retried (retry tool fixed, 17018fb),
full chain relaunched excluding pax007. Verified: 12/12 inference shards, 60/60 in
every CPU stage, 0 tracebacks, hadd 53,938 == merged_sp list, geometry check
(photon-point centroid vs true conversion point) median 2.4 cm.

**Truth conventions (gun-specific, read before cutting on truth):**
- `trueNuPDG` = 22, `trueNuE` = photon energy [GeV], `trueNuCCNC` = 1,
  `trueNuMode` = 0, `trueLepPDG` = 0 / `trueLepE` = -9 (the sidecar wraps the gun
  particle as the "neutrino").
- **`trueVtx*` = the photon ORIGIN (gun point), NOT the conversion point.** Hence
  `vtxDistToTrue` is distance to the origin (median 43.6 cm; the photon flies a
  median 23 cm before converting). The conversion point is the photon's
  `trueSimPart` EDep{X,Y,Z} in the truth sidecar (`$L/.../truth_sidecar/truth_fileno*.h5`);
  it is `inf` when the photon never converts inside the TPC (26% of events:
  13,998 of 53,938; many of these still make light in the LAr outside the TPC).
- `truePrimPart` has one row (the photon); `trueSimPart` holds the photon + its
  shower daughters from mcreco.
- The merged_sp `triplet_data/pid` labels only the photon shower (22); the CORSIKA
  cosmic points carry pid 0 (checked on one file, not exhaustively).

**Reco vs truth (`physics/single_photon/verify_isogamma_ntuple.py`):**

| selection | N | foundVertex | >=1 reco shower |
|---|---|---|---|
| all events | 53,938 | 0.70 | 0.93 |
| photon never converts in TPC (cosmic-only events) | 13,998 | 0.57 | 0.87 |
| photon converts in TPC | 39,940 | 0.75 | 0.95 |
| converts >10 cm from the walls | 26,467 | 0.79 | 0.97 |
| ... E < 50 MeV / 0.1-0.2 / 0.4-0.8 / 0.8-2 GeV | 185 / 4,998 / 6,425 / 7,119 | 0.61 / 0.75 / 0.82 / 0.83 | 0.95 / 0.97 / 0.98 / 0.97 |

Reco vertex vs the true conversion point (found vertex, photon converted):
within 5 cm for 50% (26% at E<100 MeV, 45% at 0.1-0.3 GeV, 53% at 0.3-1 GeV, 55%
above 1 GeV); the remainder sit on a cosmic track, i.e. the "found vertex" rate
in cosmic-only events (57%) is the false-positive rate of the vertex finder on
this cosmic load. Closest reco shower start to the conversion point: within 5 cm
for 48% of converting events with >=1 shower.

**Flash chi2 vs vertex placement (`physics/single_photon/isogamma_flashchi2_study.py`,
plots `isogamma_flashchi2_plots.py` -> `plots_isogamma/`, gitignored).** Of the
37,853 found vertices: 39% on the photon (<5 cm from the conversion point), 4%
ambiguous (5-20 cm), 36% cosmic pick in a converting event, 21% cosmic pick in a
non-converting event. `nuSliceFlashChi2` (== `recoVtxFlashChi2` for nu-stream
vertices): photon vertices log10 median 1.95 (10-90%: 1.6-2.5), cosmic picks 3.2
(converting) / 4.2 (non-converting); 26% / 64% of the cosmic picks have no
in-window flash at all (chi2 = -1), vs 5% of photon vertices.

| cut log10(chi2) < c | eff: found vertex, any position | eff: vertex on photon | purity: photon converted | purity: vertex on photon |
|---|---|---|---|---|
| none (no-flash events kept) | 0.75 | 0.37 | 0.79 | 0.39 |
| 2.5 | 0.44 | 0.31 | 0.98 | 0.70 |
| 3.0 | 0.49 | 0.34 | 0.97 | 0.67 |

(efficiency denominator and purity signal = the 39,940 events whose photon converts
in the TPC.) The knee of both curves is at c ~ 2.3-2.5. The cosmic picks that
survive the cut are cosmic slices that match the photon's flash, not the photon's
slice with a misplaced vertex (only 12% of them have a reco shower within 10 cm of
the conversion point, same as the failing ones). `vtxScore` does not discriminate
(median 0.8 in every category); `vtxFracHitsOnCosmic` is -1 (unfilled) here.

**Open / caveats:** 30% of events have no in-window flash in the ntuple vs ~18%
expected from the dlmerged flash-time survey (not understood). The cosmics are
simulated, so cosmic flash-chi2 tails and the vertex false-positive rate need not
match data overlay. Proxy gamma (above).

**Single-photon cutflow passthrough (2026-10-10;
`physics/single_photon/single_photon_isogamma_cutflow.py` + `_losses.py`,
`slurm/submit_isogamma_cutflow.sh` -> `plots_isogamma/cutflow/`, gitignored).**
Unit weights; the run-1 lar-truth selection (S1-S6, geometric 2nd-photon veto
E > 10 MeV & dcmax < 100 cm, lar-trained chain BDTs, BDT_numu > 0.25,
BDT_enter >= 0.30 Np / 0.15 0p). Truth denominators: 53,938 events; photon
converts in the TPC 41,867 (78%); lar-visible (>= 20 MeV deposited) 29,380 (54%);
visible with ORIGIN in the WC FV 20,479; visible with origin outside the FV 8,901.

| step / cell | visible, origin in FV | visible, origin outside FV | candidate = gun photon |
|---|---|---|---|
| S1 nu-stream photon shower | 0.758 | 0.782 | |
| S2 exactly one candidate | 0.626 | 0.517 | 0.935 |
| S3 no visible X | 0.599 | 0.483 | |
| S4 flash chi2 < 316 | 0.516 | 0.359 | 0.997 |
| S6 final (vertex cosmic BDT) | **0.483** | 0.338 | 0.997 |
| vertex path, veto PASS | 0.401 | 0.119 | 0.998 |
| vertex path, veto FAIL | 0.010 | 0.004 | |
| CC-numu-like (BDT_numu <= 0.25) | 0.024 | 0.008 | |
| non-CC-numu, ENTERING | 0.053 | 0.072 | |
| **in-FV MB target** (1g0p / 1gNp) | **0.323** (0.319 / 0.004) | 0.040 | 0.998 |
| no-vertex, veto PASS | 0.067 | 0.192 | |
| no-vertex, veto FAIL | 0.005 | 0.023 | |

Efficiency vs true E for in-FV visible photons (base / MB cell): 100-200 MeV
0.49 / 0.27, 200-400 MeV 0.61 / 0.40, 400-800 MeV 0.5 / 0.35, > 1.5 GeV
0.2 / 0.15; it falls to ~0.1 below 50 MeV. Vs conversion-point dwall the MB-cell
fraction is flat (0.35) above 20 cm and drops to 0.03 in the last 5 cm. Of the
MB-cell events 81% have the reco vertex within 5 cm of the conversion point.

Where the in-FV visible photons are lost (fractions of the 20,479):
photon shower in the nu slice but **PID = electron 0.209** (0.08 below 100 MeV,
0.37 above 800 MeV; the dominant loss, same as in the beam MC), flash chi2 0.083,
split shower (>= 2 candidates that are both the photon) 0.050 (0.07 above 400 MeV),
photon fails the cosmic / no-vertex BDT 0.047 (0.28 below 100 MeV), vertex cosmic
BDT 0.032, visible-X veto 0.027, photon matched only to a track prong 0.009,
no matched prong 0.012, no nu-stream slice 0.006, cosmic-stream photon 0.000.
Caveats: simulated cosmics; photon origins are uniform in the TPC, not a beam
spectrum (E 5/50/95% = 110/416/1473 MeV); "origin in FV" is the gun vertex, not
the conversion point.

**Per-cell diagnostics (`slurm/run_isogamma_diag_suite.sh plots_isogamma`
-> `plots_isogamma/diagnostics_*/final/`).** The run-1 BDT-path suite's 10 cells
plus an all-selected cell, gun only, unit weights (`submit_isogamma_diagnostics.sh`
wraps `single_photon_diagnostics.py --unit-weight`). Notable: the gun's
BDT_numu is broad (6% of vertex/veto-pass events fall in the CC-numu-like cell
without any mu/pi track); the ENTERING cell is 63% in-FV-origin photons (gun
origins near a wall heading inward have small distFromWall); the no-vertex
veto-pass cell holds 1,380 in-FV photons whose vertex was not found (flat start
dwall) on top of 1,715 entering ones. Gallery: `make_gallery.py <out> isogamma`.

**Electron-PID loss study (2026-10-10; `physics/single_photon/single_photon_isogamma_epid.py`
-> `plots_isogamma/epid/`).** One row per lar-visible true photon converting
>= 10 cm inside the TPC, matched to its nu-stream shower by showerTrueTID
(purity > 0.5); the held-out run-1 overlay half2 (photons of any origin, mostly
pi0) is the comparison. Gun: 22,120 photons, 96.9% matched, LArFormer PID
electron **22.4%** (LArPID 30.2%). Overlay: 26,497 photons, 89.7% matched,
electron 6.0% (LArPID 4.5%). Findings:

- *Energy drives it in both samples*: electron fraction (gun / overlay)
  20-50 MeV 0.08 / 0.08, 200-300 0.12 / 0.05, 400-600 0.20 / 0.10, 800-1000
  0.31 / 0.16, 1-1.5 GeV 0.39 / 0.19, 1.5-2 GeV 0.54 / 0.24, 3-5 GeV 0.69 / 0.67.
  The gun spectrum is much harder than the beam photon spectrum, which is why
  the integrated loss is 3.7x larger.
- *The gap is gone by construction*: with no other activity the reco vertex sits
  on the conversion point (median showerDistToVtx 0.6-0.9 cm vs 17 cm in the
  overlay). In the overlay the electron fraction at gap < 2 cm is 0.12-0.18 vs
  0.04-0.06 at gap > 5 cm, i.e. the overlay converges to the gun value once the
  gap information is removed. At fixed gap and E the gun is still somewhat
  higher (0-1 cm gap, 200-300 MeV: 0.13 gun vs ~0.12 overlay at < 0.5 cm).
- The mis-tags are confident (median ph/(ph+el) 0.03; only 13% have > 0.3), so
  no score threshold recovers them. LArPID disagrees with LArFormer in both
  directions (1,445 of 4,795 LArFormer-electron photons are LArPID-photon, but
  2,655 of 16,642 LArFormer-photon are LArPID-electron), so an override would
  not help the beam analysis.
- Weak secondary dependences: low completeness (comp < 0.2: 0.39), a shower
  start >= 5 cm from the conversion point (0.37), purity 0.9-0.95 (0.34).
  No |cos theta_beam| dependence.
- The electron-tagged showers have recoE/trueE 1.23 (photon-tagged 1.00): the
  PID-dependent energy calibration inflates them.

Interpretation: the e/gamma network uses (i) the vertex gap and (ii) an energy
prior learned from beam MC, where multi-hundred-MeV isolated showers are mostly
nu_e CC electrons. An isolated single photon with the vertex placed at its own
conversion point loses (i) and, above ~400 MeV, is penalised by (ii). Fixes are
upstream (retrain the LArFormer particle PID with photon-gun events mixed in /
energy-balanced e-gamma classes) or a dedicated e/gamma dE/dx discriminant at
the shower start; a selection-level fix is not available without admitting
nu_e CC.

**LArFormer vs LANTERN vs Wire-Cell comparison (2026-10-22;
`physics/iso_1gamma/iso1g_compare.py`, plan + results in
`physics/iso_1gamma/ANALYSIS_PLAN.md`, tables `plots_iso1g/iso1g_summary.md`,
gitignored).** Joined on (run, subrun, event) with the official hist file
`checkout_isotropic_one_gamma_run45_reco2_prod_reco2_hist_4a.root`
(`lantern/EventTree`, `wcpselection/T_PFeval`, `wcpselection/T_eval`;
53,890 of 53,938 events match, 732 hist-only = LArFormer-chain losses). Headline
(tier "reconstructable photon": E > 20 MeV, conversion point >= 3 cm inside the
TPC, 35,183 events; success = selected event, reco vertex in the WC FV, exactly
one shower candidate with PID 11|22 and E > 20 MeV, truth-matched purity > 0.5
and completeness > 0.5): efficiency / purity WC 0.27 / 0.85, LANTERN 0.26 / 0.84,
LArFormer vertex path 0.43 / 0.80, vertex + vertex-less 0.51 / 0.71, + cosmic
BDT 0.50 / 0.78, + flash chi2 0.42 / 0.97. Leading-candidate version (split
showers not penalised): WC 0.38, LANTERN 0.30, LArFormer+flash 0.45. Gotchas:
WC per-particle completeness is unusable on this pure-MC sample (simulated
cosmics in the denominator; event-level `match_completeness_energy /
truth_energyInside` used instead), WC showers are split into particle-flow
segments (top-level showers counted), LANTERN tree's `trueSimPartEDep` is not
the sidecar conversion point, `vtxIsFiducial` != WC FV (the exporter's WC
boundary library is applied to all three reco vertices).

### 3e. mcc9.10 Run4a BNB nu OVERLAY (run period 4) — added 2026-10-23; the Tufts -> Polaris -> Tufts split-workflow demonstration sample

`MCC9.10_Run4acd5_v10_04_07_20_BNB_nu_overlay_retuple_retuple_dlreco_4a`, the
"mergeonly" list of 119 merged dlreco files (103,384 events, runs 18961-19752 =
run period 4, numu 98.4% / nue 0.7%, CC 72.5%; 37.6% of true vertices inside the
TPC with a 10 cm fiducial margin, like the run-1 overlay). Processed with the
split workflow of `docs/reference/Polaris_Split_Workflow.md`: step A (conversion
+ truth sidecars + squashfs packing) at Tufts, step B (keypoint2 GPU cascade) on
Polaris, step C (unpack, nu_reco, LArPID, export, hadd) at Tufts. `$N =
/cluster/tufts/wongjiradlabnu/nutufts/data/larformer`.

**Use it for:** run-4 performance studies, and as the reference sample of the
Polaris throughput measurement (ALCF allocation proposal). **Do not** POT-normalize
it yet (below), and compare it only with samples whose GPU pass also ran on Polaris
or quote the ~4% event-level conformance difference (`Polaris_Conformance_2026-09-16.md`).

| item | value |
|---|---|
| ntuple | `$N/mcc9.10_run4_bnbnu_overlay_4a/dlgen2_larformer_ntuple_run4ovl_4a.root` |
| events | **87,383** (102 of 119 files; 17 partially converted files dropped whole, `uboone_official/tranche_run4ovl_4a.spec.dropped`). 87,381 nu-stream + 15 flash-match kp2 files; nu_reco 68,126 reco / 19,255 no slice / 0 errors; hadd == 60-shard sum == merged_sp list |
| normalization | **NOT AVAILABLE from the files.** The dlreco `potsummary_generator_tree` is unfilled in this production (run/subrun = larlite invalid sentinel 0xFFFFFFFF, totpot/totgoodpot uninitialized doubles; ROOT and uproot read the same garbage), so the sidecar totPOT and the ntuple potTree (102 rows, 44 of them inf after the float32 cast) are meaningless. Get the POT from SAM metadata before stacking; rough proxy 1.258e15 POT/event (run-1 overlay) -> ~1.10e20. `xsecWeight` = -1 for every event (`WEIGHTS_PKL=none`: no run-4 bnb_nu pickle) |
| chain | v2_s1ep2p8cew6 (section 1) with the GPU pass on Polaris A100-SXM4 / driver 580 (job 7776037, 10 nodes, PPG=2 + MPS, 57% GPU util, 3,323 ev/GPU-h; `docs/reference/figures/polaris_run4ovl_4a/`); CPU tail at Tufts 2026-10-23 15:14-17:36. LArPID DEFAULT weights (tag has no `run3`) |
| flash gamma | `flashGammaEff` 4.370625 = 5.25 x 0.8325 = the **(mc,3) cell used as a PROXY** (no (mc,4) cell measured; same choice as isogamma_run45). Flash window 3.6-5.2 us, `SAMPLE_KIND=mc` |
| reco vs truth | foundVertex 78.0% (run-1 overlay half: 77.6%); rises with trueNuE (66.6% below 0.3 GeV -> 82.6% above 2.5 GeV), CC 80.8% / NC 70.6%. True vertex inside the TPC: found 94.5% (CC 98.4%, NC 84.4%), `vtxDistToTrue` median 0.65 cm, 82.2% within 5 cm (sibling 94.1%, 0.67 cm, 80.5%); outside the TPC: 68.0% "found" at a median 246 cm (sibling 67.8% / 248 cm) -- same behaviour as the Tufts-processed run 1. 2.33 tracks / 1.96 showers per found-vertex event. trueNuE > 0 for all events |
| intermediates | `$N/mcc9.10_run4_bnbnu_overlay_4a/{merged_sp (445 GB),truth_sidecar,markers,kp2_images (80 tar images from Polaris, 12 GB, reproducible from Eagle),keypoint2_streams,nu_reco_streams_{nu,fm},nu_reco_larpid_{nu,fm},polaris_logs}`; lists `$N/.../merged_sp_run4ovl_4a.txt`, `outputlists/keypoint2_out_run4ovl_4a_{nu,fm}.txt` (do NOT regenerate). Polaris: `/eagle/neutrinoGPU/twongj01/data/uboone/run4ovl_4a{,_stageB}` |
| provenance | spec `uboone_official/tranche_run4ovl_4a.spec` (MC mode, truth sidecars, **TICK=forward**, tier1 symlink staging, DATADIR on wongjiradlabnu); step A sequencer `logs/data_prep/run4ovl4a_seq.sbatch`; step B `lartpc/polaris/qsub_stageB.sh` MODE=debugscale; step C `larformer_reco/slurm/launch_stageC_from_polaris.sh` (6243733 -> chain 6243738-6243746). Procedure: `docs/reference/Sample_Processing_Procedure.md` |

### 3b. Intrinsic-nue signal sample (added 2026-09-10)

| sample | ntuple | events |
|---|---|---|
| intrinsic-nue overlay (run3b) | `$D/larformer_nueoverlay79k_s1ep2p8cew6/dlgen2_larformer_ntuple_nue_overlay_s1ep2p8cew6_run3.root` | 79,356 |

POT **4.709e22** over 2,231 potTree entries (the 2,231 good filenos; the ~1,100
reco-only production files remain unrecoverable and are correctly excluded).
TAG `nue_overlay_s1ep2p8cew6_run3`; 100% nu_e, 100% CC, so it is a pure signal
source. Both cew6 BDTs baked in (export logs confirm `shower_cosmic_bdt_cew6`
and `shower_novtx_bdt_cew6`). Verified: 177 branches, photon RecoE/TrueE median
0.924 (recal3 baked, not the 1.218 stale-calib value).

**Label completion was required first** and had never been run on this sample
(`lartpc/data_prep/uboone_official/submit_complete_labels_array.sh`, defaults
r=0.5/drow=2/dwire=2; +1.55% on disk). It must precede inference because
`part_gt_trackid` is frozen there, and without it `showerTrueUnlabeledPurity` is
inflated by the unlabeled neutrino periphery. Post-completion photon median
unlabeled purity is 0.009.

Chain gotchas worth knowing for the next sample: `submit_extbnb_chain.sh` sent
nu_reco + export to `batch` only (patched to `batch,preempt,wongjiradlab` at
lines 121/127/152); `WEIGHTS_PKL` defaults to the **bnb_nu** pickle; `CONFIG`
defaults to the NON-envslicer cascade config; a bad `LARFORMER_SHOWER_BDT` path
silently DISABLES the BDT (score -9) rather than erroring.

### 4. Intermediates (per sample dir)
**merged_sp columnar repack (2026-10-26):** the merged_sp trees of
isogamma_run45 (285 -> 109 GB), run1_C1_extbnb (2,189 -> 410 GB; shared by the
EXT halves A/B/C) and the full run-3 G1 extbnb on wongjiradlabnu (6,524 -> 1,228 GB;
source of the 200k EXT subsets) and bnb5e19 (`$L/mcc9_v28_wctagger_bnb5e19/merged_sp`,
1,720 -> 330 GB; input of both bnb5e19 tables), and on 2026-10-26 (evening) every
remaining merged_sp tree: run1_bnboverlay_half/half2 (928/962 -> 353/365 GB),
run1_nueintrinsics_half (494 -> 195), run3b_bnb_nu_overlay (354 -> 135),
overlay_train/*/merged_sp (1,355 -> 526), run3b intrinsic nue on $N (493 -> 194)
and run4ovl_4a (466 -> 178), were rewritten in place with
`uboone_official/repack_h5.py --columnar` (bitwise-verified, same file names,
root attr `repack_columnar=1`, read time unchanged). Contents and event order are
identical, so every list, cascade file and ntuple derived from them stays valid.
Procedure: `docs/reference/Sample_Processing_Procedure.md` STEP 7.

`keypoint2_streams/` (flash-matched cascade h5, --output-tree layout),
`nu_reco_streams_{nu,fm}/`, `nu_reco_larpid_{nu,fm}/`, plus
`$K/lartpc/larformer_reco/inputlists/merged_sp_<TAG>.txt` and
`outputlists/keypoint2_out_<TAG>_{nu,fm}.txt` with TAGs
`mc_overlay_s1ep2p8cew6_run3`, `bnb5e19_s1ep2p8cew6`,
`extbnb200k_s1ep2p8cew6`. MC truth sidecar: reused
(`larformer_reco/output/mcc9_bnbnu_overlay_1500_full_satfix/truth_sidecar`).

### 5. Talk working point + classifier status
- FINAL WP: shower cosmicScore >= 0.164 (eff-0.97 of the cew6 shower
  BDT), event BDT >= 0.21, UNION muon finder, chi2 1e4/1778
  (combined-stream 3162). (The 0.075 WP in earlier logs belongs to the
  interim stale-classifier pass; superseded.)
- ALL THREE classifiers are cew6-native and PROMOTED into the ntuple
  branches. Env vars at export time:
    LARFORMER_SHOWER_BDT       = export/data/shower_cosmic_bdt_cew6.joblib
    LARFORMER_SHOWER_BDT_NOVTX = export/data/shower_novtx_bdt_cew6.joblib
                                 (== the default shower_novtx_bdt.joblib
                                  since 2026-09-11; ep8 kept as
                                  shower_novtx_bdt_ep8.joblib)
  event BDT is analysis-side: pi0mass_peak/ext_bdt_model_flashblind_cew6.joblib
- Shower BDT RETRAINED on cew6 (2026-09-10): AUC 0.968; eff 0.97 ->
  EXT-photon rej 0.773 @ thr 0.164; corpus reprocessed at
  $D/larformer_overlaytrain_pi0bdt_cew6/.
- Event BDT RETRAINED on cew6 (2026-09-10): model
  `pi0mass_peak/ext_bdt_model_flashblind_cew6.joblib` (AUC 0.957;
  staged te 0.21 -> sig 0.985 / EXT rej 0.487 vs stale 0.333).
- FRESH PAIR PROMOTED (2026-09-11): ntuples re-exported with
  shower_cosmic_bdt_cew6 -> showerCosmicScore branch is now the cew6
  model (ep8-score versions archived as *_ep8score.root). FINAL talk
  WP: shower >= 0.164, event >= 0.21, union. Suite + tables rebuilt
  (CEW6_TALK_TABLES.md = fresh-pair numbers). Net: intermediate-stage
  purity way up (pre-chi2 EXT -38%), post-chi2 selections unchanged;
  data/pred 0.85-0.90 dip persists (NOT a classifier-staleness effect
  — chain-level, still open).
- NOVTX BRANCH FIXED + PROMOTED (2026-09-11): the fresh-pair re-export
  had left `showerNoVtxScore` filled by the ep8 vertex-free model
  (LARFORMER_SHOWER_BDT_NOVTX was unset). Re-exported all three with
  both env models explicit (exports 3498647/49/51, hadds
  3498648/50/52, 20 shards each); verified row-aligned, cosmicScore
  preserved, and 45-51% of novtx scores changed; promoted (previous
  files archived as `*_novtxep8.root`). Vertex-free per-shower photon
  selection (single-photon search, out-of-TPC nu photons) should use
  THESE ntuples. pi0 products unaffected (they do not read this
  branch).

### 6. Selection tables + results docs (pi0mass_peak/)
- Base tables (WP, no BDT cuts): `{mc,data,ext}_s1ep2p8cew6_table.npz`
- Talk-WP tables: `{mc,data,ext}_cew6_ts0075_table.npz`
  (+`_bdt` = event-BDT+hygiene applied; `_nochi2bdt` = chi2-open BDT
  scoring for chi2 spectra/step tables; `ext_*_analysishalf_chi2inf` =
  SBND ext gate). A/B alternate: `*_cew6_ts0192_*`.
- TABLES + numbers: `CEW6_TALK_TABLES.md` (pi0 step tables, SBND
  ordered cutflow, ep8 comparators, conventions).
- Plot dirs: `plots_cew6_overlay_ts0075/` (and _ts0192),
  `plots_cew6_flashchi2_ts0075/`, `plots_cew6_sbnd/`,
  `plots_cew6_sbnd_sbndflow/`, `plots_{mc,data,ext}_cew6_base/`.

### 7. Benchmark summary (vs v2_s1ep2p8)
- pi0 combined ge2 final: 0.690 eff @ 0.675 purity (ep8 0.690 @ 0.700)
- CC eq2: 0.553 @ 0.754 (ep8-seg 0.514 @ 0.798); NC eq2: 0.547 @ 0.572
  (ep8 0.547 @ 0.557)
- SBND ordered cutflow final: 0.500 @ 0.874 (ep8-union 0.515 @ 0.875);
  standing format 0.534 @ 0.778 (0.561 @ 0.788)
- Passing SIGNAL core verified identical across chains (1,087 shared
  events) — differences are in admitted background.
- Confusion A/B subset: `larformer_reco/inputlists/merged_sp_confusion_test2000.txt`;
  kp2 outputs `larformer_reco/output/kp2_conf_test2000_{old,new,cew6}/`.

### 7d. Single-photon study on the RUN-1 table-gamma samples (2026-09-23)
The single-photon scripts now DEFAULT to run-1 MC (both BNB-overlay halves,
370,580 events after dropping the 49 shared rows, POT 4.6533e20) + run-1 EXT
(both halves, 219,154) + bnb5e19 run-1 data. Both cew6 BDT scores verified
present and correct in these ntuples; no hygiene halves needed (the BDTs were
trained on RUN-3). EXT normalization: the spill ratio 0.8987 over-predicts;
the pure-cosmic flash-chi2 sideband measures **0.601** (0.609/0.612/0.602/0.573
for log10 chi2 > 3.0/3.5/4.0/4.5) and gives data/pred 1.00-1.03 at every chi2
cut -- the same ~30% EXT spill deficit noted for the pi0 suite. Result:
eff 0.254 / purity 0.320 at chi2 < 316 (data/pred 1.03), eff 0.220 / purity
0.390 at chi2 < 178 (1.00). Tables:
`physics/single_photon/RUN1_SINGLE_PHOTON_TABLES.md`; normalization utility
`physics/single_photon/ext_norm_sideband.py`.

### 7c. Single-photon study, FRESH-PAIR ntuples (2026-09-10)
Verified on the promoted ntuples: `showerCosmicScore` = cew6 model (WP 0.164),
but `showerNoVtxScore` was still the EP8 vertex-free model — the exporter
default `export/data/shower_novtx_bdt.joblib` held ep8 while the cew6 retrain
sat as `shower_novtx_bdt_cew6.joblib`. FIXED: the default is now the cew6
model (ep8 archived `shower_novtx_bdt_ep8.joblib`); the next re-export bakes
it, until then pass `--novtx-model`. Single-photon result with both cew6
BDTs: eff 0.218 / purity 0.342, EXT 85, data/pred 1.08 (ep8 chain 0.198 /
0.350; cew6 + stale BDTs 0.219 / 0.307). Tables:
`physics/single_photon/CEW6_SINGLE_PHOTON_TABLES.md`.

### 7b. Single-photon study on cew6 (2026-09-09)
cew6 ntuples verified to carry the vertex-less prongs, objectness, slice chi2
and baked showerNoVtxScore (v2 start finder). Same cuts as ep8: combined eff
0.198 -> 0.219, purity 0.350 -> 0.307 (EXT 97 -> 142 with the ep8-trained
cosmic BDT); with the vertex-free BDT retrained on cew6
(`export/data/shower_novtx_bdt_cew6.joblib`, NOT yet deployed as default)
purity 0.334 at EXT 93. Details: `physics/single_photon/README.md`.

### 6b. Run-1 table-gamma pi0 remake (2026-09-17)
Procedure + numbers: `pi0mass_peak/README.md` ("Run-1 table-gamma remake") and
`pi0mass_peak/RUN1_TABLEGAMMA_TABLES.md`. Tables
`pi0mass_peak/{mc,data,ext}_run1tg_ts0164{,_bdt,_nochi2bdt}_table.npz`
(flash chi2 from the ntuple branch, overlay-half filenos 1-350 excluded via
`run1ovl_trainpool_exclusion.npz` (segmenter-training pilot; kept POT
2.1292e20), no classifier hygiene). Plots `plots_{mc,data,ext}_run1tg_ts0164/`,
`plots_run1tg_overlay_ts0164/`, `plots_run1tg_flashchi2_ts0164/` (incl.
before/after vs cew6), `plots_run1tg_sbnd{,_sbndflow}_ts0164/`; the first pass
at 94.4M spills is archived as `*_spills94M/`. Drivers `run_run1tg_tables.sh`
-> `run_run1tg_suite.sh` (BEAM_SPILLS env).

### 8. Status
2026-10-09: isotropic single-photon gun sample (section 3d) processed and
verified; first photon-reco numbers and the flash-chi2 working point (~2.5) in 3d.
2026-09-17: run-1 pi0 remake DONE on the section-3c set (see 6b); OPEN: the
bnb5e19 spill count (94.4M in data_prep README vs 10.4M July value; suite uses
10.4M) and the EXT-half spill count (cosmic sideband prefers ~25-30% lower EXT).
2026-09-16: the run-1 table-gamma set (section 3c: bnb5e19, EXT half, overlay
half) is complete and is the input for the run-1 pi0 / single-photon data-vs-MC
remake. v2_s1ep2p8cew6 is the TALK version. v2_s1ep2p8 files (section above)
remain in place as comparators — do not delete before the talk.
Post-talk queue: retrain shower+event BDTs on cew6, data/pred dip
investigation, segmenter options in docs/reference/Segmenter_Improvement_Options.md.
