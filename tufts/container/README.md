# Tufts cu128 Pointcept container (H200 + B200)

Build recipe for `pointcept_cu128_torch2.7.1.sif`, the replacement for
`pointcept_cuml.sif` (torch 2.5.0+cu124, which has no sm_100 kernels and
fails on the `blackwell` partition). Plan and rationale:
`docs/B200_CONTAINER_BUILD_PLAN_2026-11-07.md`. Cross-hardware validation
before any scaling-study use: `lartpc/pretraining_studies/B200_MIXING_TEST_PLAN.md`.

Rules: nothing here edits `lartpc/`, `sonata/` or `pointcept/`; `libs/` is
copied into the sandbox and compiled there; `pointcept_cuml.sif` is never
touched; the new image is opt-in through the launchers' `CONTAINER=` override.

## Stack

| component | version | source | archs |
|---|---|---|---|
| base | `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` (torch 2.7.1+cu128, nvcc 12.8, Python 3.11) | Docker Hub | sm_75..sm_120 (torch) |
| spconv / cumm | 2.3.8 / 0.8.2, `*_cu128` wheels | github.com/Pointcept/{spconv,cumm} releases | sm_75..sm_120 (verified by cuobjdump in the build) |
| flash-attn | 2.8.0.post2 | prebuilt wheel if it has sm_100, else source build `FLASH_ATTN_CUDA_ARCHS="90;100"` | sm_90 + sm_100 |
| torch_scatter / cluster / sparse | 2.1.2 / 1.6.3 / 0.6.18 | data.pyg.org pt27cu128 wheels, source rebuild if a wheel lacks an arch | sm_90 + sm_100 |
| pointops, pointgroup_ops (+ pointops2, pointseg optional) | this repo's `libs/`, unmodified | compiled with `TORCH_CUDA_ARCH_LIST="9.0;10.0"` | sm_90 + sm_100 |
| everything else | pinned to `pins_from_pointcept_cuml.txt` | PyPI | - |
| cuml / cupy / CLIP | optional, visualisation tools only | pypi.nvidia.com / GitHub | - |

Runtime environment baked in: `TORCH_CUDA_ARCH_LIST="9.0;10.0"`,
`PYTHONUNBUFFERED=1`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (torch >= 2.6
defaults `torch.load(weights_only=True)`; Pointcept's checkpoint hooks call it
without the flag -- the variable restores the 2.5 behaviour with no code edit).

No A100 (sm_80): probes keep running in the old image on A100.

## Files

| file | runs where | what |
|---|---|---|
| `env.sh` | host | paths (`container_build/` on wongjiradlabnu, never `/tmp`), base image, versions, arch lists |
| `build_sandbox.sbatch` | host, CPU job (16 cores, 128 GB, 8 h) | pull sandbox -> copy `libs/` -> run steps 10..90 inside -> write env/labels -> pack .sif |
| `common.sh` | sandbox | helpers: `arch_check` (cuobjdump must show sm_90 and sm_100), pip constraints |
| `torch_constraints.txt` | sandbox | pip may never replace torch/torchvision/torchaudio/numpy |
| `10_base_check.sh` | sandbox | abort unless torch 2.7.1+cu128, nvcc, cuobjdump, writable site-packages |
| `20_python_deps.sh` | sandbox | pinned architecture-independent packages |
| `30_spconv.sh` | sandbox | cumm/spconv cu128 wheels + arch check |
| `40_flash_attn.sh` | sandbox | prebuilt wheel -> arch check -> source build fallback |
| `50_pyg.sh` | sandbox | PyG wheels + arch check -> source rebuild fallback |
| `60_pointcept_libs.sh` | sandbox | `libs/*` `setup.py install` (sparsehash via apt or header-only download) |
| `70_optional.sh` | sandbox | cuml, cupy, CLIP (allowed to fail) |
| `90_cpu_smoke.sh` | sandbox | import table, pip freeze, cuobjdump table of every CUDA .so |
| `smoke_gpu.sbatch` | host, GPU job | kernel probes (fwd+bwd), `torch.load` of a checkpoint, 2-GPU training start into a throw-away dir |
| `pins_from_pointcept_cuml.txt` | reference | `pip list --format=freeze` of the old image (2026-11-07) |

## Build

```bash
sbatch tufts/container/build_sandbox.sbatch
# logs: /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/logs/build.<job>.log
#       and one log per step next to it
# resume after fixing a step (sandbox is kept):
START_STEP=40 sbatch tufts/container/build_sandbox.sbatch
# iterate by hand inside the sandbox (CPU job):
source tufts/container/env.sh
/usr/bin/apptainer shell --writable --no-home --bind $SCRIPTS_DIR:/build_scripts --bind $BUILD_ROOT/tmp:/tmp $SANDBOX
```
Outputs in `container_build/`: `pointcept_cu128_torch2.7.1.sif`,
`.VERSIONS.txt`, `.arch_table.txt`, `.pip_freeze.txt`. The sandbox stays until
GPU validation passes (re-entering it is how fixes happen).

## Validate (GPU)

```bash
sbatch -p blackwell --gres=gpu:b200:2 tufts/container/smoke_gpu.sbatch   # B200
sbatch -p gpu       --gres=gpu:h200:2 tufts/container/smoke_gpu.sbatch   # H200
```
Pass = every probe `OK`, the checkpoint loads, the training start gets through a
few hundred iterations. Then T1.3 / T1.4 of the mixing plan
(`probe_per_event_eval.py`, old vs new container on H200; B200 vs H200 new) --
only after those pass does the PI decide on production use, and the image is
copied to `/cluster/tufts/wongjiradlabnu/larbys/containers/` under its own name.

## Known items that would need live-code changes (PI decision; not done here)

- `pace_gpu_queue.sh` counts `squeue -p gpu` only: B200 jobs escape the 12-GPU cap until it queries `-p gpu,blackwell`.
- `submit_pretrain_tufts.sbatch` needs a blackwell variant (partition, gres, CONTAINER default) -- a copy, not an edit.
- If a checkpoint still fails under `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, the fix is `weights_only=False` in `pointcept/engines/hooks/misc.py`.

## Record

| date | event |
|---|---|
| 2026-11-06 | smoke_blackwell job 6966956: old image fails every kernel on B200 (driver 575.57.08) |
| 2026-11-07 | plan approved; scripts written; build job 6972296 died at once (script located env.sh via $BASH_SOURCE, which Slurm relocates to /var/spool) -> explicit SCRIPTS_DIR default; resubmitted as 6972712 |
| 2026-11-07 | H200 driver check job 6972287 (pax011): driver 575.57.08, same as B200 -> cu128 runs on both |
| 2026-11-07 | 6972712 (pax014): sandbox pull 14 min; base = Ubuntu 22.04, Python 3.11.13, torch 2.7.1+cu128, nvcc 12.8.61, cxx11abi True; steps 10, 20 OK; step 30 stopped on cumm (sm_52 only) -- spconv wheel itself has sm_75..sm_120 incl. sm_90+sm_100; the old working image's cumm has no CUDA code, so the check now enforces spconv only. Resumed as 6972945 (START_STEP=30) |
| 2026-11-07 | 6972945 (pax019): step 30 OK; step 40: the prebuilt flash_attn 2.8.0.post2 cu12torch2.7cxx11abiTRUE wheel already has sm_80/90/100/120 -> no source build; step 50: PyG pt27cu128 wheels stop at sm_90 (no PTX) -> torch_scatter, torch_cluster, torch_sparse rebuilt from source for 9.0;10.0 (10/16/11 min); step 60 failed: apt refused (rootless) and the sparsehash tarball lacks the configure-generated sparseconfig.h |
| 2026-11-07 | step 60 fixed and run by hand in the sandbox: libsparsehash-dev .deb unpacked with dpkg -x (no root) -> pointops, pointgroup_ops, pointops2 compiled sm_90+sm_100 from unmodified libs/; pointseg is a CppExtension (CPU only, no CUDA .so by design) and the "optional pointseg failed" line is a false alarm. Resumed as 6973922 (START_STEP=70) |
| 2026-11-07 | 6973922 (pax029): step 70 ran (cuml/cupy installed; CLIP needs git -> now from the GitHub zip; open3d lacked libX11/libGL -> X11/GL .debs unpacked with dpkg -x); step 90 tripped on my torch.cuda.get_arch_list() assert (empty on a CPU node) -> made informational. 70 + 90 rerun by hand: all required CUDA .so carry sm_90 + sm_100 (arch table in container_build/), open3d 0.19.0 imports, torch 2.7.1 / numpy 2.0.2 unchanged. Pack-only run submitted (START_STEP=99) |
| 2026-11-07 | 6974173 (pax035): .sif packed (11.9 GB, 18 min) and opens under apptainer 1.5.3, but NOT under apptainer/1.2.4-suid (PermissionError on site-packages files): the job umask 0007 left every pip-written file mode 660. Fix: umask 022 in build_sandbox.sbatch + chmod -R a+rX on the sandbox before packing; re-packed |
| 2026-11-07 | 6975387 (pax027): chmod 3 min, pack 26 min -> `container_build/pointcept_cu128_torch2.7.1.sif` 11.9 GB, opens under apptainer/1.2.4-suid (torch, spconv, flash_attn, pointops, torch_scatter import). BUILD COMPLETE. GPU smoke tests submitted on B200 and H200 (smoke_gpu.sbatch, CKPT = P5E.Sc4u104k.lr16 model_last.pth) |
| 2026-11-07 | B200 smoke 6975810 (pax184): torch arch_list has sm_100; matmul, SDPA, flash_attn fwd+bwd, spconv fwd+bwd, torch_scatter, pointgroup_ops all OK on B200; torch.load of the Sc4u104k checkpoint OK (weights_only env var works). FAIL pointops knn_query "no kernel image" + training start AttributeError in xformers: both came from `~/.local/lib/python3.11/site-packages` (user-site pointops sm_60/80/90 egg, pointgroup_ops egg, xformers 0.0.29.post1) shadowing the image via the bind-mounted $HOME -- NOTE the running jobs in the old image import that user-site pointops too (fine on H200). Fix: PYTHONNOUSERSITE=1 in the image %environment (verified on the .sif with --env: pointops -> image copy, pointcept imports, flash_attn bound). ~/.local left untouched (live jobs). H200 smoke 6975811 cancelled before it ran; re-pack submitted |
| 2026-11-07 | 6975844: re-packed (30 min), .sif 05:32, opens under 1.2.4-suid; baked env verified (PYTHONNOUSERSITE=1, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1, pointops -> image copy). Smoke tests resubmitted on B200 and H200 |
| 2026-11-07 | SMOKE PASS. B200 6976233 (pax184) and H200 6976234 (pax009): all 7 kernel probes OK (matmul, SDPA, flash_attn varlen fwd+bwd, spconv SubMConv3d fwd+bwd, pointops knn_query, torch_scatter, pointgroup_ops); torch.load of the Sc4u104k model_last.pth OK; 2-GPU training start of the ttramp Sc12 config runs on both (14.27M params; ~0.92 s/iter H200, ~0.96 s/iter B200 in the first 100 iterations; losses at matched iterations agree to ~0.05). Both ended in TIMEOUT as designed, no errors: B200 2282 iterations (0.938 s/iter mean, loss 4.32), H200 2767 iterations (0.923 s/iter, loss 4.05; it started training ~3 min earlier). Losses at matched iterations: 100: 8.2205 vs 8.2211; 200: 8.0409 vs 8.0358; 300: 7.709 vs 7.677 (same seed and data order; divergence at the few-percent level from non-deterministic kernels, as the mixing plan expects). Throw-away run dirs: container_build/smoke_runs/. Not yet done: T1.3 / T1.4 numerics (old vs new container, H200 vs B200) from B200_MIXING_TEST_PLAN.md; the image stays in container_build/ until then |
