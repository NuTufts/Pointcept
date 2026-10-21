# Plan: standalone `detinfo` and `flashmodel` packages

Status (2026-10-15): D1/D2/D3 decided — repos `NuTufts/pysbn-detinfo` and `NuTufts/pysbn-flashmodel`
(private), import names `pysbn_detinfo` / `pysbn_flashmodel`, Apache-2.0, data (photon libraries)
not published. **M1 done and pushed** (pysbn-detinfo 5e051c6). **M2 done** (pysbn-flashmodel 18b2809,
committed locally; user pushes): SBND torch-native + losses + gradient guards + t0 fit, 16 tests.
**M3 done** (pysbn-flashmodel, committed locally): MicroBooNE + ICARUS library models; MicroBooNE bit-identical to the legacy model with the Enhanced lookup plugged in. **M4 done at Tufts (2026-10-20, branch `nutufts_lartpc_pysbn`)**: shims + env plumbing, gate and inference smokes identical before/after (`docs/devlog/2026-10-20_pysbn_m4_shims.md`); Polaris update not verified; merge-back pending. Next: M5.

Goal: split two pieces of `lartpc/` into products that SBN colleagues can install without
pointcept, LArSoft or cvmfs:

1. **detinfo** — detector constants extracted from the official experiment code (geometry,
   clocks, detector/LAr properties, SCE, photon libraries, optical-model inputs), read with
   numpy + h5py, for SBND, MicroBooNE and ICARUS.
2. **flashmodel** — a torch flash-prediction and flash-scoring library that runs on GPU, takes
   gradients, and covers all three detectors. It uses detinfo as its only detector-data
   dependency.

The pointcept repo then becomes a *consumer* of both packages.

---

## 1. What exists today (starting point)

| piece | location | size | runtime deps | ties to this repo |
|---|---|---|---|---|
| detinfo reader | `lartpc/detinfo/*.py` | ~1.2k lines | numpy, h5py (plotly optional for viz) | `io.DEFAULT_DETINFO_ROOT` = Tufts path; `photonlib.export_flashmatch_npz` writes the npz layout of pointcept's `PhotonLibLookup` |
| detinfo extractor | `lartpc/detinfo/extract/` | ~1.5k lines | LArSoft via cvmfs, SL7 container | none (self-contained shell + python) |
| detinfo tests / viz | `lartpc/detinfo/tests`, `viz/` | ~700 lines | numpy, h5py, plotly | `sys.path` hacks to the repo root |
| flash model core | `lartpc/flashmatch/model/{base,visibility/semianalytic,detectors/sbnd}.py` | ~860 lines | numpy, torch, detinfo | `base.chi2` imports `flashmatch.flash_chi2` |
| MicroBooNE model | `lartpc/flashmatch/model/detectors/uboone.py` | ~100 lines | legacy modules | wraps `flash_predict`, `flash_chi2`, `dead_channels`, `saturation`, `flash_calib`, and `pointcept.models.event_slicer.photonlib.PhotonLibLookup`; LUT is the 55 MB `photonlib_v6_70kV.npz` (EnhancedExtraTPCVis) in the repo |
| legacy uboone flash code | `lartpc/flashmatch/*.py` | ~1.9k lines | torch, larlite, larcv | used by ~25 analysis / inference scripts and `tools/larformer/*` |

Cache files (`/cluster/tufts/wongjiradlab/larbys/detinfo/`):

| detector / version | main h5 | photon library h5 |
|---|---|---|
| SBND sbndcode v10_14_02 | 11.4 MB | 157 MB |
| MicroBooNE uboonecode v10_04_07_13 | 2.8 MB | 99 MB |
| ICARUS icaruscode v10_25_00 | 4.8 MB | 616 MB |

**Differentiability check (done 2026-10-15).** The SBND semi-analytic visibility is
differentiable in principle. Without its `@torch.no_grad()` decorators, autograd w.r.t. point
position on 200 random in-AV points gave finite, non-zero gradients everywhere and matched
central finite differences to ~1e-8 relative (float64). What currently blocks backprop:

- `SemiAnalyticVisibility.direct/reflected` are decorated `@torch.no_grad()`.
- `FlashModel.predict` takes numpy, computes the drift shift (`tpc_of`, t0) in numpy, and returns
  `.detach().cpu().numpy()`.
- `chi2` / `normalized_chi2` / `neyman_chi2` are numpy.
- Not yet probed: gradient behaviour at the non-smooth points. These are `fast_acos` at
  |cos| = 1 (`sqrt(1-|x|)` has an infinite slope), angle-bin and `searchsorted` edges (GH
  parameters switch piecewise), the photon-library trilinear clamp at grid edges, and the
  `torch.where` branches that can produce NaN gradients even when the branch is not selected.

---

## 2. Decisions needed before starting

| # | decision | recommendation |
|---|---|---|
| D1 | names | **decided:** dist `pysbn-detinfo` / import `pysbn_detinfo`; dist `pysbn-flashmodel` / import `pysbn_flashmodel`. Avoid plain `flashmatch`: it collides with OpT0Finder / sbncode `flashmatch` and the larflow `flashmatch` that collaborators already know. |
| D2 | hosting | Two GitHub repos, private at first: your account or `nutufts` first, then propose a move to the SBNSoftware org once SBND / ICARUS people have used them. |
| D3 | license | Apache-2.0, the same as LArSoft and sbncode, from which the ports (SemiAnalyticalModel, SpaceCharge*, QLLMatch) are derived. Keep the file-level attribution comments. |
| D4 | data redistribution | The code is fine to share. The cache files carry collaboration products: SCE maps, photon libraries, and MicroBooNE's data-driven SCE map. **Ask each collaboration** before any public release. Until then, ship the data to collaborators only. They can also regenerate it from cvmfs with the extractor, which is the reason the extractor ships with the package. |
| D5 | data hosting | Data does not go into git. Main h5 files go as release assets; photon libraries go on a shared area or a Zenodo / FNAL dCache / EOS location behind a manifest with sha256. This settles the earlier "check the h5 into the repo?" question: no, but the manifest is checked in. |
| D6 | MicroBooNE default library | Use the official `uboone_photon_library_v6_70kV` from detinfo for the standalone package. Keep the EnhancedExtraTPCVis library (our calibrated gamma) as an opt-in `library_path=`. The DL-chain calibration stays in this repo (see §5). |
| D7 | Python / torch floor | Python >= 3.9, torch >= 1.13 (and torch optional for detinfo). |

---

## 3. Package A: `pysbn-detinfo`

### Layout
```
pysbn-detinfo/
  pyproject.toml            # deps: numpy, h5py; extras: [viz]=plotly, [root]=uproot (optional)
  src/pysbn_detinfo/
    __init__.py  io.py  geometry.py  properties.py  spacecharge.py  photonlib.py
    conventions.py  ids.py  dump_tables.py
    registry.py             # NEW: data resolution + fetch
    manifest.json           # NEW: {detector: {version: {main: {url, sha256, bytes}, photonlib: {...}}}}
    cli.py                  # NEW: `pysbn-detinfo {fetch,list,summary,dump,html,validate}`
    viz/  (geometry3d.py, make_detinfo_html.py)
  extract/                  # NOT installed: run_extract.sh, extract_larsoft_detinfo.py, larsoft_ref/
    README.md               # container + cvmfs recipe (from current README "extraction" sections)
  tests/                    # validation checks read reference values stored in the h5 /validation groups
  SCHEMA.md  README.md  CHANGELOG.md
```

### Work items
1. **Split with history.** Run `git filter-repo --path lartpc/detinfo/ --path-rename lartpc/detinfo/:` on a
   fresh clone (17 commits). Then move the files into `src/` and `extract/`.
2. **Remove the Tufts and pointcept ties.**
   - Data resolution order: explicit `path=`, then `$LARTPC_DETINFO_PATH` (colon-separated
     roots), then the user cache `~/.cache/pysbn_detinfo`, then a clear error that says
     "run `pysbn-detinfo fetch sbnd v10_14_02`". Keep the Tufts root only as an entry in your
     own environment variable.
   - Drop the `sys.path` inserts in tests and viz; they use the installed package.
   - Move `export_flashmatch_npz` to flashmodel, or make it a generic `to_dense_grid()` with
     no pointcept naming.
3. **`fetch`** downloads the files, checks their sha256, and puts them in the cache layout
   `<root>/<det>/<code>_<ver>/…` that `find_detinfo_file` already understands. The main h5 is
   eager; the photon library is lazy and separate (`fetch --photonlib`).
4. **Tests run anywhere.** `tests/` takes the cache via the environment variable and is skipped
   per detector when a file is missing. CI (GitHub Actions, CPU) fetches the three main h5
   files (19 MB total) and runs the 8/8/9 validation checks, which are pure numpy against
   LArSoft values stored in the file. The photon-library checks run only when that file is present.
5. **Extractor stays the update path.** Keep `run_extract.sh <det> <ver>` and the recorded
   provenance (code versions, fhicl dumps, failed queries). Add a short "adding a new release /
   new detector" guide built from what was learned this month: the per-detector service loader,
   the uboone cling fallback, the `fhiclpy` fallback, and the memory sizing (ICARUS ~18 GB).
   CI cannot run it; say so.
6. **Versioning.** The package version (semver) is independent of `schema_version` (now 1.5).
   The reader keeps accepting older schemas or fails with a clear message. The manifest lists
   which schema each file has.
7. **Docs.** Use the README quick-start (load, project, SCE, photon library), the "notes"
   sections per detector (frame offsets, ICARUS SCE string-default quirk, the cryostat-0
   photon library with mapping, uboone data-driven SCE map), and the published geometry pages
   as the visual tour.

Effort: about 2–3 working sessions. Most of it is packaging and the registry; the code is done.

---

## 4. Package B: `pysbn-flashmodel` (depends on `pysbn-detinfo`)

### What makes it worth sharing
- One formula and one API for SBND, MicroBooNE and ICARUS, with every constant taken from detinfo
  (and therefore traceable to a code version).
- Batched GPU prediction for many (cluster, flash) hypotheses at once.
- **Differentiable** in positions, charge or photons, light yield, flash t0, and (optionally)
  drift velocity. This enables t0 fits by gradient, light-yield calibration by gradient, and use
  as a loss term in ML reconstruction, e.g. a flash-consistency loss for slicing or clustering
  networks.
- A faithful port of larsim `SemiAnalyticalModel` and the sbncode `QLLMatch` score, validated
  against LArSoft reference values stored in the detinfo file.

### Layout
```
pysbn-flashmodel/
  pyproject.toml            # deps: numpy, torch, pysbn-detinfo
  src/pysbn_flashmodel/
    __init__.py             # make_flash_model(detector, **kw)
    base.py                 # FlashModel(nn.Module): torch-native forward + numpy convenience wrappers
    losses.py               # NEW: torch neyman_chi2, qll_normalized_chi2, poisson_nll (all differentiable)
    visibility/
      semianalytic.py       # from model/visibility (no_grad removed, grad-safe where's)
      library.py            # NEW: trilinear photon-library lookup (replaces pointcept PhotonLibLookup),
                            #      reads detinfo photonlib h5, supports ICARUS translation mapping
    charge.py               # NEW: charge -> photons models (SBND CalArea+lifetime, identity,
                            #      optional dE/dx -> photons with recombination for truth deposits)
    detectors/
      sbnd.py  uboone.py  icarus.py
  tests/  examples/
```

### API shape (torch-first, numpy kept as a wrapper)
```python
fm = make_flash_model("sbnd", detectors="pmt", device="cuda")      # nn.Module
pe = fm(pos, photons, cluster_id=cid, n_clusters=C, t0_us=t0)       # (C, D) tensor, keeps the graph
loss = fm.loss(pe, obs_pe, mask=fm.channel_mask(obs_pe))            # torch scalar, kind from ScoreConfig
loss.backward()                                                     # grads in pos / photons / t0 / log_G
pe_np = fm.predict(pos_np, charge_np, ...)                          # unchanged numpy API (no grad)
```
- `t0_us` and `light_yield` may be tensors (with `requires_grad`). The drift shift is computed
  in torch: TPC assignment by x is a non-differentiable index; the shift `sign · v · t0` is
  differentiable in `t0` and `v`.
- For pairs, `forward_pairs(pos, photons, cluster_id, pair_cluster, pair_t0)` gives (B, D),
  as `PhotonLibLookup.predict_flash_pairs` does today.
- `torch.no_grad()` stays the caller's choice. The model never forces it; `predict()` wraps
  itself in it.

### Detectors
| detector | visibility | charge model | score defaults | status |
|---|---|---|---|---|
| SBND | semi-analytic in AV (float64), "OUT" library outside AV; PMT default, X-ARAPUCA opt-in | CalAreaConstants · lifetime · k_γ (SBNDOpT0Finder) | Neyman; QLL normalized option | done in repo; port and make differentiable |
| MicroBooNE | official v6 70 kV library from detinfo (trilinear), or Enhanced via `library_path=` | identity (caller supplies photons) by default | Neyman | rewrite on detinfo instead of the legacy modules; keep a bit-exact equivalence test against the legacy path when using the Enhanced library |
| ICARUS | detinfo photon library, cryostat 0 plus the translation mapping (x − 420.43, channel + 180) → 360 PMTs | identity; extract ICARUS opt0finder config later | Neyman | **new**; also extract the ICARUS flash-matcher FHiCL (efficiencies, QLL settings) into detinfo |

### Making it differentiable (the new technical work)
1. Remove `@torch.no_grad()` from the semi-analytic model. Keep the exact forward values: the
   LArSoft-reference tests must stay bit-for-bit.
2. **Grad-safe branches.** Wherever `torch.where` selects between a safe and an unsafe
   expression (division by distance or cosine, `sqrt(1-|x|)`, `pow` in Gaisser-Hillas, the
   rectangle solid-angle branches), use the double-`where` pattern: sanitize the input before
   the unsafe op. That way the unselected branch cannot inject NaN or Inf into the backward
   pass. Clamp `1-|x|` to ≥ ε only inside the gradient path, so forward values are unchanged.
3. **Piecewise pieces.** The GH angle bins, `searchsorted` brackets and the library voxel floor
   give gradients that are correct within a cell and discontinuous across cells. Document
   this. For the library, optionally add a smooth mode (tricubic or a `grid_sample` path).
4. **Tests.**
   - `torch.autograd.gradcheck` in float64 on small inputs per detector.
   - A finite-difference sweep over ~10⁴ random points, including near-cathode,
     near-opdet-plane and AV-edge points, asserting finite gradients.
   - A t0-recovery demo: shift a muon by a known t0 and recover it by gradient descent on the
     Neyman loss.
5. **Memory / speed.**
   - Backward through N×D float64 terms costs memory.
   - Add `torch.utils.checkpoint` per chunk (option `checkpoint=True`).
   - Benchmark forward and forward+backward for 1e5 points on A100/L40S. The forward
     numbers already exist in `SEMIANALYTIC_PORT_NOTES.md`.
   - Run benchmarks on `gpu,preempt`.

### Steps
1. **Split with history** from `lartpc/flashmatch/model/` (plus `flash_chi2.neyman_chi2`,
   which moves into `losses.py`). Keep the legacy `lartpc/flashmatch/*.py` here (§5).
2. Torch-native `base.FlashModel(nn.Module)` + `losses.py`. The numpy `predict`/`chi2` become
   wrappers. The current `test_sbnd_model.py` (8 checks) and `test_semianalytic.py` must pass
   unchanged.
3. `visibility/library.py` reading the detinfo photonlib h5, with the ICARUS mapping. Test that
   it reproduces `detinfo.PhotonLibrary.GetVisibility` at voxel centres.
4. `detectors/uboone.py` on detinfo, and `detectors/icarus.py`.
5. Differentiability work and tests (above).
6. Examples: `examples/t0_fit.py`, `examples/light_yield_fit.py`, `examples/batch_hypotheses.py`.
   Use the SBND larcv2 closure (`sbnd_larcv2_flash_closure.py`) as a real-data-style demo if
   SBND agrees the MC files can be referenced.
7. CI on CPU: unit tests plus gradcheck on SBND (main h5 only, no photon library). GPU tests
   are marked and run by hand on the cluster.

Effort: about 4–6 working sessions. The ICARUS model and the differentiability hardening are
the bulk.

**Physics caveats to state in the README (honesty for collaborators):**
- SBND light yield G is not calibrated yet (plan phase P5). Absolute PE are uncalibrated;
  normalized QLL scores are unaffected.
- The MicroBooNE gamma calibration in this repo belongs to the Enhanced library and the DL
  charge proxy. It is not a property of the package.
- ICARUS is new and not yet validated against data or against icaruscode flash matching.

---

## 5. This repo after the split

- Install both packages into the pointcept container: `pip install --no-deps -e` from sibling
  clones, or pin release wheels and use the existing build-wheel script pattern. Add them to
  `run_in_tufts_pointcept_container.sh`, `stage_inference_assets.sh` and the Polaris env, which
  stage the flashmatch assets today.
- `lartpc/detinfo/` and `lartpc/flashmatch/model/` become thin shims that re-export from the
  packages with a `DeprecationWarning`. Existing imports keep working; callers migrate later.
- Stay here as the MicroBooNE DL analysis layer:
  - `flash_predict.py`, `flash_chi2.py`, `dead_channels.py`, `saturation.py`, `flash_calib.py`,
    `prepare_flashinfo_h5.py` (depends on `data_prep.labels`), `sce_microboone.py`;
  - the Enhanced npz LUT;
  - `pointcept.models.event_slicer.photonlib.PhotonLibLookup`: either keep it or make it a
    subclass of the package's library lookup.
- **Gate:** `test_uboone_regression.py` and `regress_call_site.py` stay bit-identical before and
  after the shim switch. No production numbers may move.

---

## 6. Order and milestones

| milestone | contents | done when |
|---|---|---|
| M0 | decisions D1–D7; ask the collaborations about data (D4) | answers recorded here |
| M1 | `pysbn-detinfo` 0.1.0: split, registry/fetch, CLI, CI, docs | a colleague on a laptop runs `pip install`, `fetch sbnd`, `summary`, and the validation passes |
| M2 | `pysbn-flashmodel` 0.1.0: SBND torch-native + losses + numpy wrappers | existing SBND tests pass; gradcheck passes; t0-fit demo works on GPU |
| M3 | MicroBooNE on detinfo + ICARUS model | uboone equivalence test (Enhanced library) bit-exact; ICARUS sanity (own-cryostat brightest PMT) |
| M4 | shims in this repo | uboone regression + call-site regression unchanged; inference scripts run. **Done 2026-10-20** (devlog `2026-10-20_pysbn_m4_shims.md`) |
| M5 | share | private repos shared with named SBND/ICARUS colleagues; short talk or slides; collect feedback before any public release |

M1 can be shared on its own; flashmodel does not have to be finished first.

## 7. Risks
- **Data permission** (D4) is the only item that can block a public release. The code can
  always be shared with the extractor as the way to make the data.
- **Upstream drift:** a new sbndcode or icaruscode release may change FHiCL keys. The
  extractor already records failed queries; `validate` makes regressions visible.
- **Two copies during the transition:** avoid edits in both places. Once the shims land, the
  in-repo copies are deleted, not maintained.
- **float64 requirement** for X-ARAPUCA and reflected light (float32 errors up to ~17%) doubles
  GPU memory for backward. PMT-only direct light is fine in float32. Expose `dtype=` per term.
