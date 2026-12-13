# DUNE 2x2 compact point files (`*.points.h5`)

Written 2026-12-13. Produced by `tools/dune2x2/convert_flow_to_points.py` from ndlar_flow `FLOW.hdf5` files
(format: `DUNE2x2_Flow_Format.md`). Read by `NDLArPointsDataset` (`pointcept/datasets/ndlar_points.py`).
Label definitions: `pointcept/datasets/ndlar_truth.py` (docstring). Plan context:
`dune2x2/docs/2X2_SSL_AND_LARFORMER_TRAINING_PLAN.md` §2.

## Why

FLOW files are ~500 MB, mostly light waveforms; reading a spill with truth costs ~20 ms. The point files keep the
charge hits plus precomputed truth: ~4.7 MB per MiniRun6.5 file (~1 %), ~3.5 ms per spill through
`NDLArPointsDataset` including GridSample. Conversion takes ~2.5 s per file on one CPU.

## Layout

One output file per input file, one row of `spill` per `charge/events` row (all spills kept, including empty ones).
Every other table is the concatenation over spills; `spill[i].<table>_start/_count` give the slice (CSR).

| Dataset | One row per | Fields |
|---|---|---|
| `spill` | charge event | `event_row, mc_event_id, unix_ts, hit_start/count, traj_start/count, inter_start/count, part_start/count, kp_start/count, n_in_lar_nu, n_truth_hits` |
| `hits` | hit (`calib_final_hits` or `calib_prompt_hits`, see attr `hit_dset`) | `x, y, z` (cm), `Q` (ke⁻), `E` (MeV), `t_drift` (ticks), `io_group, is_disabled, hit_row` (row in the FLOW hit table); truth: `traj` (spill-local trajectory index of the dominant segment), `frac` (its charge fraction), `n_contrib`, `sem8`, `particle` (spill-local particle index), `interaction` (spill-local), `origin` (0 none, 1 in-LAr ν vertex, 2 outside) |
| `traj` | Geant4 trajectory of the spill | ids (`file_traj_id, vertex_id, traj_id`), `parent` (spill-local, -1), `pdg, KE` (MeV), `xyz_start/end, t_start/end`, `vis_start/vis_end` (first/last segment in LAr, NaN if none), `edep, n_seg, n_hits, interaction, em_root, sem8, particle`, G4 process codes |
| `inter` | generated interaction of the spill | `vertex_id, xyz, t, in_lar, isCC, nu_pdg, Enu, reaction, target, lep_pdg, Elep, n_hits` |
| `part` | particle instance with ≥ 1 hit | `root_traj, pdg` (n→p relabelled), `pdg_raw, cls` (0 e, 1 γ, 2 μ, 3 π, 4 p, 5 other track), `KE, start_pos, vis_start, vis_end, interaction, origin, n_hits, sumQ` |
| `kp` | keypoint | `pos, type` (0 ν vertex, 1 track start, 2 track end, 3 shower, 4 michel, 5 delta), `particle, traj, interaction, n_hits` |

Attributes: `source, hit_dset, is_mc, converter_version, git_commit, created, label_params` (JSON),
`sem8_names, part_class_names, kp_names, lar_bounds, n_spills, n_hits_source`.
Data files (no `mc_truth`) get the same layout with truth fields set to -1 and empty truth tables.

## Label definitions (summary; the code is authoritative)

* **sem8** (MicroBooNE ssnet-like): electron, muon, pion, proton (incl. neutron), gamma, michel, delta, led, other.
  e±/γ take the class of their EM root (walk up while the parent is also e±/γ): michel = e± from μ decay (G4 process
  6, or start within 0.5 cm of the μ end if the process code is invalid); delta = e± from ionisation (process 2/2) by a
  non-EM parent; led = EM root KE < 5 MeV; otherwise gamma/electron by the root's pdg.
* **Particle instances**: visible = not π0/K0/ν, KE above the MicroBooNE Stage-3 thresholds (e/γ 10, μ/π 30,
  p/n/K 60, other 60 MeV), and not an EM daughter of an EM parent. Others join their nearest visible ancestor. Built for
  every interaction (rock muons too); filter on `origin == 1` for the ν particle stage.
* **Keypoints**: ν vertex for in-LAr interactions with hits; track start/end from the root trajectory's own first/last
  segment; shower start from the earliest segment of the instance; michel/delta from the earliest segment of the EM
  group (`n_hits` stored so loaders can cut, e.g. deltas with few hits).

## Validation (MiniRun6.5 file 0000000, 2026-12-13)

* All 166 spills with hits: hit rows and Q identical to `NDLArFlowDataset`; per-hit `file_traj_id` (via `traj`) and
  `origin` identical (0 mismatches over 79,593 hits); `mc_event_id` identical.
* sem8 counts: muon 39.6k, gamma 14.5k, proton 7.8k, pion 7.3k, delta 6.9k, led 1.8k, michel 0.7k, electron 0.5k,
  other 0.3k, no truth 71. In-LAr ν hits are gamma-heavy (6.0k of 12.4k).
* 920 particle instances (126 from in-LAr ν); 20 in-LAr ν vertices with hits in 16 spills.

## Commands

```bash
# one file
PYTHONPATH=$PWD apptainer exec --bind /cluster:/cluster $CU124 \
  python tools/dune2x2/convert_flow_to_points.py --input <FLOW.hdf5> --outdir <dir>
# a production, as a Slurm array (10 files per task)
sbatch --array=0-99 slurm_scripts/dune2x2/convert_points_array.sbatch <flow filelist> <outdir> [hit_dset] [10]
# splits by file index (same indices for every production)
python3 tools/dune2x2/make_filelists.py --dir <outdir> --pattern '*.points.h5' --tag <tag> \
  --outdir /cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists [--paired-test 0-94]
```

Detector-systematics files have only `calib_prompt_hits`: convert them with
`--hit-dset charge/calib_prompt_hits` (and convert the CV with prompt hits too for the domain study).
