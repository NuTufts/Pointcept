# Handoff: M4, switching the LArFormer chains to pysbn-detinfo / pysbn-flashmodel

Prompt for a new Claude Code session started in
`/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/larformer_pointcept`
(written 2026-10-20 at the end of the session that built the two packages).

---

## 0. Your task in one paragraph

Two standalone packages now hold code that used to live in this repo:
- `lartpc/detinfo/` → **pysbn-detinfo** (import `pysbn_detinfo`);
- `lartpc/flashmatch/model/` → **pysbn-flashmodel** (import `pysbn_flashmodel`).

Milestone **M4** makes this repo a *consumer* of them:
1. Turn `lartpc/detinfo/` and `lartpc/flashmatch/model/` into thin shims that re-export from the
   packages. Existing imports keep working. Emit a `DeprecationWarning`.
2. Make the packages importable everywhere the chains run: the pointcept container on Tufts,
   slurm jobs, Polaris, and `stage_inference_assets.sh`.
3. Prove that **no production number moves**. The MicroBooNE flash predictions, chi2 values,
   masks and ranks must be bit-identical before and after.

The full plan is `docs/Standalone_Packages_Plan.md`, §5 and §6. That file was copied here from
the other checkout, where it was never committed. **Read it first.**

## 1. Repos, branches and rules of engagement

| what | where | state |
|---|---|---|
| **this work** | `/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/larformer_pointcept`, branch `nutufts_lartpc_pysbn` | branched from `7b7b8a7`; clean apart from this handoff and the plan doc (both untracked) |
| active analysis checkout (**do not touch**) | `.../pointcept_env/kpv2_pointcept`, branch `nutufts_lartpc_keypointdev_v2` | same commit `7b7b8a7`, plus many uncommitted analysis changes that belong to the user |
| pysbn-detinfo | `.../pointcept_env/pysbn-detinfo` | main `5e051c6`, **pushed** to `NuTufts/pysbn-detinfo` (private) |
| pysbn-flashmodel | `.../pointcept_env/pysbn-flashmodel` | main `51a5a9e` (M3) committed locally; GitHub `main` is at `18b2809` (M2). **The user pushes this repo. Never push it.** |

- **Merge-back policy (user's words, paraphrased):** all M4 work happens on this branch in
  this checkout. It is merged into `kpv2_pointcept` / `nutufts_lartpc_keypointdev_v2` only after
  the refactor is complete and verified here. Do not edit files in `kpv2_pointcept`. Do not
  merge or push without being asked.
- **Keep the diff small and mergeable.** The other branch keeps moving: analysis scripts,
  slurm launchers, docs. Touch only what M4 needs, so the later merge is easy.
- **Commits** end with the session's attribution trailer. Push only when asked. On this
  cluster `git push origin` fails (stale https token), so push with the SSH URL explicitly,
  for example `git push git@github.com:nutufts/pointcept.git <branch>`. The pysbn repos'
  `origin` is https too; detinfo was pushed with `git push git@github.com:NuTufts/pysbn-detinfo.git main`.
- **Edit package code in the package repos, not in the shims.** A change found necessary in a
  package goes into `pysbn-detinfo` / `pysbn-flashmodel`, committed there. Tell the user,
  because they push flashmodel. Then pick it up here.
- **Cluster rules** (from the user's standing instructions):
  - GPU jobs: `--partition=gpu,preempt` only, never `wongjiradlab`.
  - CPU jobs: `batch,wongjiradlab`, wide shard counts.
  - Every sbatch gets `--time=24:00:00` or more.
  - Heavy work goes to batch; interactive runs only for small smoke tests (tens of events).
  - tier2 storage is mounted on login nodes only.
- **Pronouns:** use they/them for the user.

## 2. What the packages provide (enough to write the shims)

### pysbn_detinfo
Modules:
- `io`, `geometry`, `properties`, `spacecharge`, `photonlib`, `conventions`, `ids` and
  `dump_tables`: same names and APIs as `lartpc/detinfo`;
- plus `registry`, `cli`, `validation`, `manifest.json` and `viz/`.

`load(detector, version=None)` returns the same DetInfo object as before.

**The one API difference is the search path.**
- `lartpc/detinfo/io.py` has `DEFAULT_DETINFO_ROOT = "/cluster/tufts/wongjiradlab/larbys/detinfo"`
  and `_REPO_DATA`.
- The package has no hard-coded site path. It searches `$PYSBN_DETINFO_PATH` (a colon list),
  then the legacy `$DETINFO_ROOT`, then `~/.cache/pysbn_detinfo`.
- So the shim (or the env scripts) must supply the Tufts root. One option is
  `os.environ.setdefault("PYSBN_DETINFO_PATH", DEFAULT_DETINFO_ROOT)` before importing the
  package. Keep `DEFAULT_DETINFO_ROOT` exported for old callers.

Cached files: `/cluster/tufts/wongjiradlab/larbys/detinfo/`
- `sbnd/sbndcode_v10_14_02`
- `uboone/uboonecode_v10_04_07_13`
- `icarus/icaruscode_v10_25_00`

Each holds the main h5 plus the converted photon library.

Other differences:
- `optical_model` returns `{}` for uboone. The repo copy raised; that was a bug.
- CLI: `python -m pysbn_detinfo list|summary|validate|where|...`.

Users of `lartpc.detinfo` in this repo:
- `lartpc/data_prep/sbnd_official/convert_larcv2_to_larformer_h5.py`
- `lartpc/data_prep/sbnd_official/validate_converted.py`
- `lartpc/flashmatch/model/detectors/sbnd.py`
- `lartpc/flashmatch/model/visibility/semianalytic.py` and the model tests
- `lartpc/detinfo/{tests,viz,extract}` themselves

**`lartpc/detinfo/extract/`:** the package's `extract/` is the maintained copy. Either delete the
repo copy or leave a README pointer. Don't keep two.

### pysbn_flashmodel
Entry points:
- `make_flash_model("sbnd"|"uboone"|"microboone"|"icarus", **kw)`;
- `FlashModel`, `ScoreConfig`;
- `neyman_chi2`, `normalized_chi2`, `neyman_loss`, `normalized_loss`, `poisson_deviance`;
- the modules `saturation` (needs channel positions), `visibility.{semianalytic,library}` and
  `detectors.{sbnd,library_model,uboone,icarus}`.

**`base.FlashModel`:**
- keeps the numpy API of this repo's `lartpc/flashmatch/model/base.py`: `predict`,
  `predict_slice`, `chi2`, `chi2_with_oob`, `oob_mask`, `drift_correct`, `tpc_of`,
  `channel_mask`;
- adds a differentiable torch `forward`/`__call__` and `loss(kind=neyman|normalized|poisson)`;
- is not an `nn.Module`; the device is fixed at construction.

**SBND:** `SBNDFlashModel` is this repo's `lartpc/flashmatch/model/detectors/sbnd.py` plus new
keyword arguments: `outside_interpolation`, `chunk_size`, `checkpoint`. It was verified
**bit-identical** to the repo version: inside and outside the active volume, PMT-only and all
sensors, at three t0 values. A plain re-export is enough.

**MicroBooNE is the only real design work.** The package's `UBooNEFlashModel` is a
`LibraryFlashModel`:
- **Constructor:** `detinfo=None, frame="larsoft"|"dl", interpolation="nearest"|"trilinear",
  efficiency="prescale"|number|array, visibility=None, v_drift_cm_per_us=None,
  light_yield=1.0, vis_dtype=torch.float64, score=None, device=None`.
- **Default:** the official library × ScintPreScale in the LArSoft world frame.
- **Frames:** `DL_FRAME_OFFSET = (-1.55, 0.97, 0.10)`, with world = dl + offset.

The repo's `lartpc/flashmatch/model/detectors/uboone.py` instead wraps the legacy modules. It
provides these legacy-only methods, and the call sites use them:
- `photonlib` (the `flash_predict.get_photonlib` singleton, i.e. `PhotonLibLookup` on the
  Enhanced npz LUT);
- `device` / `vis_dtype`, which follow that LUT;
- `readout_factors()`, `gamma_scale(spec, run, kind)`;
- `light_yield(gamma_by_producer, producer_id, readout_factor_by_producer)`;
- `predict_legacy(...)`;
- `dead_channels(spec, run)`;
- `channel_mask(pe_obs, run=None, dead_spec="auto", mask_saturated=True, max_saturated=4)`,
  which uses the legacy `saturation.find_saturated` signature;
- `charge_from_pixval(pixval)`;
- constructor `UBooNEFlashModel(photonlib_cache=None, device=None, score=None)`.

**Proven equivalence (M3).** This construction gave **bit-identical** results to the legacy
model:

```python
new = pysbn_flashmodel.make_flash_model(
    "uboone", frame="dl", visibility=legacy.photonlib.visibility, efficiency=1.0,
    v_drift_cm_per_us=flash_chi2.DRIFT_VELOCITY_CM_PER_US,   # 0.1098
    vis_dtype=legacy.photonlib.vis_table.dtype,              # float32
    device="cpu")
```

It was checked on:
- `predict` at t0 ∈ {0, 3.2, −1.7, 400} µs and G ∈ {1, 5.25·0.83}, on 4,000 in-volume and 500
  out-of-volume points with 7 clusters;
- Neyman `chi2` with a mask;
- `chi2_with_oob`.

The DL-frame active box derived from detinfo also equals the legacy `TPC_*` constants exactly.
The script is reproduced in Appendix A; the original lived in a scratch dir that no longer
exists.

**Suggested shape for the legacy MicroBooNE class (it stays in this repo):**
- Subclass the package `UBooNEFlashModel` with the arguments above.
- Keep the legacy-only methods listed above unchanged, delegating to `flash_predict`,
  `flash_calib`, `dead_channels` and the legacy `saturation`.
- Keep the **lazy** LUT load and the process-wide singleton. Mixing old and new call sites must
  share one 55 MB LUT. For example, pass `visibility=` a small callable that resolves
  `flash_predict.get_photonlib(...)` on first use, and give it an `n_channels = 32` attribute.
  The package reads that attribute; otherwise it falls back to `NOpDets()`, which is also 32.
- Name clashes to watch:
  - the package uses a `light_yield=` constructor kwarg and stores `self.default_light_yield`;
  - the legacy class has a *method* `light_yield(...)`;
  - `channel_mask` signatures differ.
- `make_flash_model("uboone", ...)` from `lartpc.flashmatch.model` must keep returning the
  *legacy-behaviour* class. The call sites pass `photonlib_cache=` and `device=`:
  - `tools/larformer/run_larformer_keypoint2_cascade_inference.py:562`
  - `tools/larformer/run_larformer_stage3_inference.py:125`
  - `lartpc/larformer_analysis/slicer_eval/analyze_event.py:94`
  - `lartpc/larformer_analysis/flashmodel_calib/gammacal/predict.py:25`
- `make_flash_model("icarus")` can simply pass through to the package.
- Also re-export `ScoreConfig`, `FlashModel` and `normalized_chi2`, which `lartpc.flashmatch.model`
  exports today.

### What stays in this repo (the MicroBooNE DL analysis layer, plan §5)
- `lartpc/flashmatch/{flash_predict, flash_chi2, dead_channels, saturation, flash_calib,
  prepare_flashinfo_h5, sce_microboone, build_photonlib_cache}.py`;
- the Enhanced LUT `lartpc/flashmatch/data/photonlib_v6_70kV.npz`;
- `pointcept.models.event_slicer.photonlib.PhotonLibLookup`.

About 60 analysis/inference files import these directly. They are **out of scope** for M4;
leave them alone.

**Delete or redirect the doc duplicates.** The package now owns these copies:
- `lartpc/flashmatch/SBND_SEMIANALYTIC_PLAN.md`
- `lartpc/flashmatch/SEMIANALYTIC_PORT_NOTES.md`
- the `lartpc/detinfo/*.md` files

Replace each with a pointer.

## 3. Things that are NOT in this checkout (gotchas)

1. **The Enhanced LUT is missing.** `lartpc/flashmatch/data/photonlib_v6_70kV.npz` (57 MB) is
   gitignored. It exists only in `kpv2_pointcept/lartpc/flashmatch/data/`. Copy it (or symlink
   it) before running any MicroBooNE flash code here. Without it the legacy path fails.
2. **No `exp/` or `sonata/` checkpoints.** For inference smoke tests, set
   `LARFORMER_KPV2_ROOT=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/kpv2_pointcept`.
   The configs read `exp/`, `sonata/` and `lartpc/flashmatch/data/` from it. Also set the
   `LARFORMER_*_CKPT` variables listed in `lartpc/data_prep/squashfs/stage_inference_assets.sh`.
   **Careful:** with `LARFORMER_KPV2_ROOT` pointing at kpv2, check which LUT is actually
   loaded.
3. **136 scripts hard-code `.../kpv2_pointcept`.** This includes every `lartpc/larformer_reco/slurm/*`
   launcher (`WORKDIR=` / `K=`), `tools/larformer/run_deghost_eval.py` and the flashmodel_calib
   slurm scripts. A slurm job launched from this checkout therefore **runs the kpv2 code, not
   yours.** For M4 verification:
   - call the python entry points directly from this checkout; or
   - override `K`/`WORKDIR` where the script allows it (`${K:-...}`).

   Do not mass-rewrite these paths. That is a merge-back concern for the user to decide.
4. **No pip installs into the container.** The pointcept container
   (`/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif`: py3.11, numpy 2.0.2,
   torch, h5py; no pytest) is read-only. Make the packages importable in one of two ways:
   - put the sibling clones' `src/` dirs on `PYTHONPATH`; or
   - `pip install --no-deps --target <dir>` and add that dir.

   Bind the parent dir (`-B /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env`, or
   `-B /cluster`), otherwise the sibling repos are invisible.

   Places that need updating:
   - `run_in_tufts_pointcept_container.sh`: it currently only sets `PYTHONPATH=$REPO/src`, a
     leftover template;
   - `lartpc/polaris/polaris_env.sh`: line ~203 sets `PYTHONPATH='$POL_REPO'`;
   - the slurm launchers' container calls;
   - `stage_inference_assets.sh`: ship the two package source trees and the detinfo files
     needed, or document that the uboone path does not need detinfo files.

   Pick one mechanism and document it. A small `scripts/pysbn_env.sh` that exports `PYTHONPATH`
   and `PYSBN_DETINFO_PATH` is a reasonable choice. Note that `PYSBN_DETINFO_PATH` is needed
   only by code that calls `load()`. The legacy MicroBooNE path never does, unless your shim
   makes it.
5. **pytest:** the container has none. Install it once with
   `pip install --target <scratch>/py311_pytest pytest` and add that dir to `PYTHONPATH`. Run
   `python -m pytest -q -p no:cacheprovider` from a clean dir. Running from the repo root or a
   dir that contains a `profile.py` can shadow imports.
6. **larcv import order:** import larcv (larcv2) **after** h5py and the flash model. Otherwise
   larcv's OpenCV loads system HDF5 1.10 and breaks h5py. This affects the SBND converter.
7. **Opch map trap:** `lartpc/larformer_reco/viz/pmtpos.py`'s channel table is wrong (it looks
   z-reversed). larlite's `OpDetFromOpChannel` is correct. Don't use pmtpos for PE indexing.

Container test recipe that worked for the packages:

```bash
E=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env
C=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
cd <clean dir> && apptainer exec -B /cluster/tufts/wongjiradlab -B /cluster/tufts/wongjiradlabnu -B /tmp $C \
  env PYTHONPATH=$E/pysbn-flashmodel/src:$E/pysbn-detinfo/src:<pytest dir> \
      PYSBN_DETINFO_PATH=/cluster/tufts/wongjiradlab/larbys/detinfo \
  python -m pytest -q -p no:cacheprovider $E/pysbn-flashmodel/tests     # 25 pass
```

pysbn-detinfo has 12 tests. Validation: `python -m pysbn_detinfo validate sbnd|uboone|icarus`
should report 8/8, 8/8 and 9/9.

## 4. The gate: what "verified" means for M4

Do these in order. **Capture the "before" results first, before any shim edit.**

0. **Baseline (pre-shim, at `7b7b8a7`).** Run and keep the outputs of:
   - `python lartpc/flashmatch/model/tests/test_uboone_regression.py --files 8`. It compares
     `UBooNEFlashModel` with the legacy modules bit-for-bit on synthetic and real merged_sp
     events (run-1 overlay and run-3 EXT globs inside the script). It must PASS before and
     after.
   - `python lartpc/flashmatch/model/tests/test_sbnd_model.py` (8 checks) and
     `test_semianalytic.py` (the LArSoft reference).
   - **Golden call-site outputs.** `regress_call_site.py {cascade,stage3,analyze,gammacal}
     --legacy <copy>` compares a *legacy copy of a call-site file* with the current one. Both
     import the same `lartpc.flashmatch.model`, so on its own it does **not** test the shim.
     Make it a real gate in one of two ways:
     - (a) `git worktree add <scratch>/pre_m4 7b7b8a7` and copy the needed npz into it. Then
       run each call-site's functions on the same inputs under both trees (separate processes)
       and compare saved outputs exactly. Or:
     - (b) add a `--dump/--compare <npz>` mode to `regress_call_site.py`. Dump before the shim,
       compare after.

     Either way, compare with exact equality (NaN == NaN). Cover the four sites and the option
     sets the script already exercises.
1. Write the shims (§2) and the env plumbing (§3.4).
2. **After:** all of step 0 again, identical. Also:
   - the SBND converter `validate_converted.py` on one converted file;
   - `import lartpc.detinfo; lartpc.detinfo.load("uboone")` with **no env vars set**: the shim
     default must find the Tufts cache;
   - the package test suites in the same environment.
3. **Inference scripts run** (plan §6 "done when"):
   - a small cascade inference smoke (tens of events) from *this checkout*, on a GPU node via
     sbatch (`gpu,preempt`, 24 h limit);
   - a stage-3 inference smoke;
   - one `analyze_event` run.

   Compare their h5/npz outputs with the same commands run against the pre-M4 worktree; they
   must be identical. **Make sure the job really imports this checkout's code** (§3.3). Log
   `lartpc.flashmatch.model.__file__` and `pysbn_flashmodel.__file__`.
4. **Polaris:** the user runs Polaris jobs by hand; Claude sessions run only at Tufts. Update
   `lartpc/polaris/polaris_env.sh` and its README for the packages, and tell the user what to
   pull there. Don't claim Polaris verification.

Only then report M4 done. Update `docs/Standalone_Packages_Plan.md` (status line, M4 row) and
write a dated devlog entry under `docs/devlog/`. Then ask the user how they want to merge back.

## 5. Context you may need

- **MicroBooNE frame:** larlite/larcv/merged_sp/flashmatch coordinates = LArSoft world −
  (−1.55, 0.97, 0.10) cm. In the DL frame the active volume is x [0, 256.35], y ±116.5,
  z [0, 1036.8].
- **The production flash LUT is not the official library.** `photonlib_v6_70kV.npz` comes from
  ublarcvapp's `EnhancedExtraTPCVis`, not from the official `uboone_photon_library_v6_70kV`:
  outside the active volume it is +49%, inside +6%.
  - The calibrated gamma (5.25 × table scale × readout factor) belongs to the Enhanced LUT and
    the DL charge proxy.
  - The `flash_calib` table holds 4 cells.
  - **Never** switch production to the official library as part of M4.
- **Saturation mask:** the neighbour-hole mask, cap 4, relative threshold. It stays, through the
  legacy `saturation.py`. The package has an equivalent `find_saturated(pe, positions, ...)`.
- **SBND status:** light yield G is not calibrated (obs/pred ≈ 1.4 on MC). The larcv2 →
  merged_sp converter is in `lartpc/data_prep/sbnd_official/`. Open items: hit_key charge dedup
  and LArFormer normalisation constants. None of that is M4.
- **Licensing:**
  - both packages are Apache-2.0;
  - each NOTICE lists derived code: larsim and ubevt are Apache-2.0; sbndcode, icaruscode and
    sbncode publish no licence;
  - photon libraries and detinfo files are **not** to be hosted publicly without collaboration
    approval. The detinfo manifest has no download source on purpose.
- **Shims and warnings:** a module-level `warnings.warn(..., DeprecationWarning, stacklevel=2)`
  is enough. Python hides DeprecationWarning outside `__main__` by default, so the warning
  won't spam the production logs.

## 6. First steps for the new session

1. Read `docs/Standalone_Packages_Plan.md`, this file, and the packages' READMEs:
   `../pysbn-detinfo/README.md` and `../pysbn-flashmodel/README.md`.
2. Bring over the LUT:
   `cp ../kpv2_pointcept/lartpc/flashmatch/data/photonlib_v6_70kV.npz lartpc/flashmatch/data/`.
3. Set up the test environment (§3.4–3.5) and run the §4 step-0 baseline. Save outputs under
   the session scratchpad or `/cluster/tufts/wongjiradlab/larbys/detinfo/logs`.
4. Propose the shim and env design to the user briefly. The main choices:
   - `PYTHONPATH` vs `--target` install;
   - how `stage_inference_assets.sh` ships the packages;
   - delete or keep `lartpc/detinfo/extract`.

   Then implement and run the gate.

---

## Appendix A: MicroBooNE equivalence script (M3, reproduced)

Run in the container with
`PYTHONPATH=<this checkout>:$E/pysbn-flashmodel/src:$E/pysbn-detinfo/src` and
`PYSBN_DETINFO_PATH=/cluster/tufts/wongjiradlab/larbys/detinfo`, from a clean dir. It needs
the Enhanced npz LUT in this checkout. Expected last line: `ALL IDENTICAL`.

```python
import sys, numpy as np, torch
sys.path.insert(0, "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/larformer_pointcept")
from lartpc.flashmatch.model import make_flash_model as old_make
from lartpc.flashmatch import flash_chi2
from pysbn_flashmodel import make_flash_model as new_make
old = old_make("uboone", device="cpu")
lookup = old.photonlib                                   # legacy PhotonLibLookup (EnhancedExtraTPCVis, DL frame)
new = new_make("uboone", frame="dl", visibility=lookup.visibility, efficiency=1.0,
               v_drift_cm_per_us=flash_chi2.DRIFT_VELOCITY_CM_PER_US, vis_dtype=lookup.vis_table.dtype, device="cpu")
print("legacy box", old.active_boxes[0]); print("new box   ", [np.round(b, 6).tolist() for b in new.active_boxes[0]])
rng = np.random.default_rng(1)
pts = np.r_[rng.uniform([0, -116, 0], [256, 116, 1036], (4000, 3)), rng.uniform([-20, -130, -20], [280, 130, 1060], (500, 3))].astype(np.float32)
q = rng.lognormal(5, 1, len(pts)).astype(np.float32); cid = rng.integers(0, 7, len(pts))
ok = True
for t0 in (0.0, 3.2, -1.7, 400.0):
    for G in (1.0, 5.25 * 0.83):
        a = old.predict(pts, q, cid, 7, flash_t0_us=t0, light_yield=G)
        b = new.predict(pts, q, cid, 7, flash_t0_us=t0, light_yield=G)
        same = np.array_equal(a, b); ok &= same
        print(f"t0 {t0:6.1f} G {G:.4f}: identical {same}  max|d| {np.abs(a - b).max():.3g}  sum {a.sum():.6g}")
obs = a[0] * 1.1 + 2
print("neyman identical", old.chi2(a[0], obs, mask=(3, 9)) == new.chi2(a[0], obs, mask=(3, 9)))
o1 = old.chi2_with_oob(pts, a[0], obs, 3.2, [0.1, 0.5, 1.0]); o2 = new.chi2_with_oob(pts, a[0], obs, 3.2, [0.1, 0.5, 1.0])
print("chi2_with_oob", o1["n_oob"], o2["n_oob"], np.array_equal(o1["chi2"], o2["chi2"], equal_nan=True))
print("ALL IDENTICAL" if ok else "DIFFERENCES")
```

After the shim, `old` *is* the shimmed class. Keep a copy of this script pointed at the pre-M4
worktree to compare against.
