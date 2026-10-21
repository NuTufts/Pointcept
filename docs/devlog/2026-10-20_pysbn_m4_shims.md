# 2026-10-20: M4, `lartpc/detinfo` and `lartpc/flashmatch/model` become shims over pysbn-detinfo / pysbn-flashmodel

> **Status: DONE at Tufts (branch `nutufts_lartpc_pysbn`), Polaris not verified, merge-back pending.**
> Plan: `docs/Standalone_Packages_Plan.md` §5–6. Session prompt: `docs/Pysbn_M4_Handoff.md`.

## What changed

| area | change |
|---|---|
| `lartpc/detinfo/` | re-exports `pysbn_detinfo` (`load`, `DetInfo`; one-line shims for `io`, `geometry`, `properties`, `spacecharge`, `photonlib`, `conventions`, `ids`, `dump_tables`). `io.py` keeps `DEFAULT_DETINFO_ROOT` and sets `$PYSBN_DETINFO_PATH` to it when unset, so `load("uboone")` works with no environment. `extract/`, `viz/`, `tests/`, `SCHEMA.md` deleted (the package maintains them); `README.md` is a pointer. `DeprecationWarning` on import. |
| `lartpc/flashmatch/model/` | `base.py`, `detectors/sbnd.py`, `visibility/` re-export the package. `__init__` re-exports `FlashModel`, `ScoreConfig`, `normalized_chi2`; `make_flash_model("uboone")` still returns `detectors/uboone.py` (legacy MicroBooNE behaviour), other detectors pass through to `pysbn_flashmodel.make_flash_model` (so `"icarus"` now works). `detectors/uboone.py` unchanged apart from its docstring; it subclasses the package `FlashModel` through the `base.py` shim. The two SBND markdown docs are pointers to the package docs. |
| environment | `scripts/pysbn_env.sh` prepends `$PYSBN_SRC_ROOT/{pysbn-detinfo,pysbn-flashmodel}/src` to `PYTHONPATH` (default: the sibling clones in `pointcept_env/`) and sets `PYSBN_DETINFO_PATH`. Sourced by `setenv_pointcept_only.sh` (covers the 75 launchers that source it in the container), `run_in_tufts_pointcept_container.sh`, the five launchers that set `PYTHONPATH` themselves, and Polaris `pol_exec`. `stage_inference_assets.sh` ships the two `src/` trees under `<out>/pysbn` with `VERSIONS.txt`; `polaris_env.sh` defaults `PYSBN_SRC_ROOT=$POL_ASSETS/pysbn` and `pol_check_env` checks the trees. |
| tests | `regress_call_site.py --dump/--compare <pkl>` records and compares golden call-site outputs across processes and checkouts; `uboone_package_equivalence.py` is the M3 check (plan Appendix A) as a repo test. |

Design decisions (agreed with the user before implementing):
1. The legacy MicroBooNE class subclasses the package `base.FlashModel` directly, not the package `UBooNEFlashModel`. The latter calls `pysbn_detinfo.load("uboone")` in its constructor, which would make every production MicroBooNE job depend on the detinfo h5 file and `PYSBN_DETINFO_PATH` for no numerical gain (M3 showed the package arithmetic is bit-identical with the Enhanced LUT plugged in). The production chain therefore reads no detinfo data files.
2. Packages are used from source checkouts on `PYTHONPATH`, not a `pip --target` copy: no install step, no stale-copy failure mode, package commits recorded in `VERSIONS.txt` / here.
3. `stage_inference_assets.sh` ships sources only; the uboone path needs no detinfo data.
4. `lartpc/detinfo/extract`, `viz`, `tests` deleted; the package copies already differed.

Package versions used: pysbn-detinfo `5e051c6` (pushed), pysbn-flashmodel `51a5a9e` (M3, local; the user pushes). No package change was needed.

## Gate (handoff §4): before at `7b7b8a7` (worktree) and after, identical

Container `pointcept_cuml.sif`, `PYTHONPATH=<tree>:pysbn-flashmodel/src:pysbn-detinfo/src`, run from a clean dir. Runner and outputs: `/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/m4_scratch/` (`run_gate.sh`, `baseline/`, `after/`, `smoke/`; the pre-M4 worktree is `pre_m4/`).

| check | before | after |
|---|---|---|
| `test_uboone_regression.py --files 8` | 34/34 | 34/34 |
| `test_sbnd_model.py` | 8/8 | 8/8 |
| `test_semianalytic.py --detector sbnd` | ALL PASS | ALL PASS |
| `uboone_package_equivalence.py` | ALL IDENTICAL | ALL IDENTICAL |
| `regress_call_site.py cascade` (30 tables: 10 events x 3 option sets) | dumped | 30/30 identical |
| `regress_call_site.py stage3` (60 keep masks) | dumped | 60/60 identical |
| `regress_call_site.py analyze` (112 output sets) | dumped | 112/112 identical |
| `regress_call_site.py gammacal` (117 vectors) | dumped | 117/117 identical |
| pysbn-flashmodel / pysbn-detinfo pytest | 25 / 12 pass | 25 / 12 pass |
| `pysbn_detinfo validate sbnd / uboone / icarus` | 8/8, 8/8, 9/9 | same |

Also after: `lartpc.detinfo.load("uboone")` with `PYSBN_DETINFO_PATH` and `DETINFO_ROOT` unset finds the Tufts cache; the SBND converter (`run_convert.sh`, 5 entries of the test larcv2 file) and `validate_converted.py --flash` pass through the shims (ALL PASS, nu slice ranked first in 3/3).

## Inference smokes (handoff §4.3), sbatch `gpu,preempt`, 24 h limit, same inputs from both trees

Each job logged `lartpc.flashmatch.model.__file__` (the respective tree) and `pysbn_flashmodel.__file__`; the photonlib default resolved to each tree's own copy of `photonlib_v6_70kV.npz` (byte-identical copies). `LARFORMER_KPV2_ROOT` pointed at `kpv2_pointcept` for checkpoints only. Outputs compared with `m4_scratch/compare_h5.py` (every dataset and attribute, NaN == NaN).

| smoke | inputs | result |
|---|---|---|
| keypoint2 cascade (`larformer-keypoint2-fullcascade-v6lantern-envslicer.py`, `--deterministic`) | 20 run-1 overlay + 10 run-3 EXT merged_sp events | 30/30 output files identical (incl. `flash/`, `slices/{pred_pe,chi2,chi2_rank,oob_frac}`) |
| `analyze_event.py` | 3 `bnb_nu_corsika_set2_prod2` events (merged + flashinfo), slicerpred from one slicer run | 3/3 perevent files identical |
| stage-3 full cascade (`run_larformer_stage3_inference.py --input-mode full-cascade --flash-recover-k 3`) | run-1 overlay events | see below |

**Stage-3 script.** A multi-event run dies on the second event in both trees with a CUDA
device-side assert inside the slicer's eval-with-GT matcher (`model.py` eval_loss →
`matcher._pairwise_bce_cost`), with or without `--no-gt`; this is pre-existing and unrelated
to M4. So the stage-3 smoke was run one process per event (6 run-1 overlay events; 3 complete,
3 hit the assert in both trees), three ways: pre-M4 twice (A, B) and the shimmed tree, with
`--flash-recover-k 3` and `0`. The script is **not reproducible against itself**: A vs B
differ on one of the three completed events (deghoster `pre/p_real` at the 1e-6 level, slicer
`pred_mask_prob` at 1e-2, 5232 vs 5230 points into stage 3), and which event differs changes
from run to run. Pre-M4 vs shimmed differ the same way (one event each, also with
`--flash-recover-k 0`, i.e. with no flash code in the path), and the differences start in the
deghoster output, upstream of any flash call. The end-to-end stage-3 comparison is therefore
inconclusive by construction and says nothing about M4; the stage-3 flash path
(`flash_recovery_keep`) is covered bit-exactly by the 60/60 golden keep masks above. The
non-reproducibility of `run_larformer_stage3_inference.py --input-mode full-cascade` under
`--deterministic` and its matcher assert on overlay events are pre-existing and worth a
separate look (the keypoint2 cascade, which runs the same deghoster and slicer, was 30/30
reproducible).

## Not done / for the user

- **Polaris.** `polaris_env.sh` and its README are updated but not run there. On Polaris:
  `git pull` this branch (after merge-back), stage `pysbn/` with `stage_inference_assets.sh`
  (or clone the two repos and `export PYSBN_SRC_ROOT=<their parent>`), then
  `source lartpc/polaris/polaris_env.sh && pol_check_env`.
- **Merge-back** into `kpv2_pointcept` / `nutufts_lartpc_keypointdev_v2` is the user's call.
  The branch has five commits on top of `7b7b8a7`; the only files touched outside
  `lartpc/detinfo`, `lartpc/flashmatch` and `scripts/` are `setenv_pointcept_only.sh`,
  `run_in_tufts_pointcept_container.sh`, `stage_inference_assets.sh`, `polaris_env.sh` +
  README, and one-line `source scripts/pysbn_env.sh` additions in five launchers.
- The 136 scripts that hard-code `kpv2_pointcept` were not touched.
- `lartpc/larformer_reco/slurm/*` launchers still point at kpv2 and will fail at
  `source scripts/pysbn_env.sh` until the branch is merged there (the file does not exist in
  kpv2 yet).
