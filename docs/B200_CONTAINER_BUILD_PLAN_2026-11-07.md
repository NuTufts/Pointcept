# Plan: a cu128 Pointcept container for the Tufts B200 (blackwell) and H200 (gpu) nodes

Written 2026-11-07. Status 2026-11-07 (same day): BUILT and SMOKE-TESTED on B200 + H200
(steps 0-7b done; 7c/7d pending). Image: `container_build/pointcept_cu128_torch2.7.1.sif`.
Build log / deviations from this plan: `tufts/container/README.md` (Record table). Companion to
`lartpc/pretraining_studies/B200_MIXING_TEST_PLAN.md` (the cross-hardware study
that must pass before any B200 result joins the H200 grid).

## Constraints this plan is written under

1. **No root on the cluster.** Everything runs as the user inside a Slurm job.
   Rootless Apptainer sandbox builds work here (established 2026-10-16); a
   `--fakeroot` `.def` build fails in `%post`, so the recipe is a sandbox plus
   shell scripts, then `apptainer build x.sif sandbox/`.
2. **The repo is live.** Scaling-study jobs import `lartpc/`, `sonata/`,
   `pointcept/` from this checkout. **No code under `lartpc/`, `sonata/` or
   `pointcept/` is edited by this work.** The CUDA extensions in `libs/` are
   compiled from the repo *as is* into the container (`python setup.py install`
   writes into the container's site-packages, not into the repo). Anything that
   turns out to need a code change is written down in section 8 and goes to the
   PI as a study, not a patch.
3. **The current container stays.** `pointcept_cuml.sif` (torch 2.5.0+cu124) is
   what every running and queued cell uses; it is never overwritten or moved.
   The new image gets a new name and is opt-in via the existing `CONTAINER=`
   override in the sbatch launchers.
4. **One image for both GPUs.** The image carries sm_90 and sm_100 SASS so the
   same software runs on H200 and B200; that is what lets the mixing plan
   separate "container" from "silicon" (T1.3 / T1.4).

## Facts the choices rest on (checked 2026-11-06/07)

| item | value | consequence |
|---|---|---|
| B200 driver (pax184/185) | 575.57.08 (smoke job 6966956) | supports CUDA <= 12.9; CUDA 13.0 (driver >= 580) is out |
| H200 driver (pax008-011) | 575.57.08 (pax011, job 6972287, 2026-11-07) -- same as B200 | cu128 runs on both; one image serves H200 and B200 |
| current image | Ubuntu 22.04, Python 3.11.10, torch 2.5.0+cu124, cuDNN 9.1, spconv-cu124 2.3.8, cumm-cu124 0.7.11, flash_attn 2.8.0.post2, torch_scatter 2.1.2, torch_cluster 1.6.3, torch_sparse 0.6.18, torch-geometric 2.6.1, numpy 2.0.2, h5py 3.14.0, timm 1.0.15, scipy 1.15.2, open3d-cpu 0.19.0, cuml-cu12 25.2.0, cupy 13.6.0, pointops 1.0, pointgroup_ops | version pins to carry over where the package is architecture-independent |
| current image arch list | sm_50..sm_90, **no PTX** | why every kernel fails on sm_100 |
| extensions the running code imports | `pointops`, `spconv`, `flash_attn`, `torch_scatter`, `torch_geometric`, `pointgroup_ops`, `open3d`, `SharedArray`; `cuml`/`cupy` only in `tools/visualize_sonata_*` | cuML is a nice-to-have, installed last, allowed to fail |
| `libs/pointops`, `libs/pointgroup_ops` setup.py | plain `CUDAExtension`, no arch list of their own | they honour `TORCH_CUDA_ARCH_LIST`; no edit needed |
| Pointcept/spconv v2.3.8 + Pointcept/cumm v0.8.2 releases (2026-04-03) | prebuilt x86_64 wheels `spconv_cu128-2.3.8-cp311-...manylinux_2_28` and `cumm_cu128-0.8.2-cp311-...`; the build repo documents sm_75..sm_120 for cu128 (cu124/cu126 wheels stop at sm_90) | same spconv version as today, so sparse-conv algorithms are unchanged; only the CUDA build differs. sm_100 presence was cuobjdump-verified 2026-10-16 (memory) and is re-verified in step 3 |
| flash-attn | `setup.py` compiles sm_80/90/100/120 when nvcc >= 12.8; the *prebuilt* wheels' arch list is unverified (naming suggests nvcc 12.3) | build FA from source inside the sandbox with `FLASH_ATTN_CUDA_ARCHS="90;100"`, pin the version we use today (2.8.0.post2) |
| PyG wheels | `torch_scatter-2.1.2+pt27cu128-cp311`, `torch_cluster-1.6.3+pt27cu128-cp311`, `torch_sparse-0.6.18+pt27cu128-cp311` exist at data.pyg.org (also pt28cu128) | same versions as today |
| Base image candidates | `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` (release torch, nvcc 12.8, Python 3.11 expected -- verify) and `2.8.0-cuda12.8-cudnn9-devel`; NGC 25.03 is CUDA 12.8 but torch `2.7.0a0` nightly + Python 3.12; NGC 25.04+ is CUDA 12.9/13.0 | use the official PyTorch devel image: release torch so the FA / PyG / spconv wheels match, Python 3.11 as today |
| torch >= 2.6 behaviour change | `torch.load` defaults to `weights_only=True`; `pointcept/engines/hooks/misc.py:609/798/889`, `models/default.py:147`, `sonata_v1m3_distill.py:202` call it without the flag | resume/probe loading may refuse pickled objects; mitigation **without a code change** is `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in the container `%environment` (tested in step 5). `torch.cuda.amp` in `engines/train.py` is deprecated, still works (warning only) |
| GitHub Pointcept/PointTransformerV3#159 | consumer sm_120 cards; no B200 report; maintainer's pointer is the Pointcept/spconv + Pointcept/cumm release wheels; one unresolved spconv GEMM-tuner abort (`can't find suitable algorithm`) from the C++ libspconv path on sm_120 | nothing beyond the wheel pointer; watch for the tuner message in the smoke test |
| Apptainer | system `/usr/bin/apptainer` 1.5.3 on compute nodes; modules 1.2.4-suid (used by all launchers), 1.4.0 | build with the system 1.5.3 (rootless sandbox route), run with 1.2.4-suid as the launchers already do; check the .sif opens under both |
| disk | 5.8 TB free on wongjiradlabnu; sandbox ~25 GB + sif ~13 GB | fine, but never under `/tmp` on a login node (RAM tmpfs) |

## Target stack

```
pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel   (fallback 2.8.0-cuda12.8-cudnn9-devel)
  torch 2.7.1+cu128, nvcc 12.8, cuDNN 9, Python 3.11
  TORCH_CUDA_ARCH_LIST="9.0;10.0"             (H200 + B200, no PTX; A100/sm_80 deliberately excluded,
                                               probes keep using the old image on A100)
  cumm_cu128 0.8.2, spconv_cu128 2.3.8        (Pointcept release wheels)
  flash_attn 2.8.0.post2                      (source build, FLASH_ATTN_CUDA_ARCHS="90;100")
  torch_scatter 2.1.2 / torch_cluster 1.6.3 / torch_sparse 0.6.18 (pt27cu128 wheels), torch-geometric 2.6.1
  libs/pointops, pointgroup_ops, pointops2, pointseg  (from this repo, unmodified, arch 9.0;10.0)
  numpy 2.0.2, h5py 3.14.0, scipy 1.15.2, timm 1.0.15, einops, addict, yapf, plyfile, SharedArray,
  tensorboard(X), wandb 0.20.1, open3d-cpu 0.19.0, pyyaml, termcolor, ftfy, regex, tqdm, scikit-learn 1.8.0
  cuml-cu12 25.x + cupy-cuda12x 13.x          (last; optional)
  %environment: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1, PYTHONUNBUFFERED=1
```

Image name: `/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cu128_torch2.7.1.sif`
(plus a `.md` next to it listing versions, the build date and the git commit of
the `libs/` that went in).

## Where the build files live

New directory `tufts/container/` (sibling of `isambard/container/`, outside
`lartpc/`, `sonata/`, `pointcept/`):

```
tufts/container/
  README.md                 what this is, how to rebuild, version table
  build_sandbox.sbatch      Slurm CPU job: pull sandbox, run the install scripts, build the sif
  env.sh                    APPTAINER_TMPDIR/CACHEDIR under wongjiradlabnu, arch lists, MAX_JOBS
  10_base_check.sh          uname/python/torch/nvcc versions, abort if not 2.7.1+cu128 / py3.11
  20_python_deps.sh         pinned pip installs (from the old image's pip list, CUDA packages removed)
  30_spconv.sh              cumm_cu128 + spconv_cu128 wheels; cuobjdump sm_90 + sm_100 check
  40_flash_attn.sh          source build, FLASH_ATTN_CUDA_ARCHS="90;100"
  50_pyg.sh                 torch_scatter/cluster/sparse pt27cu128 wheels, torch-geometric
  60_pointcept_libs.sh      cd libs/{pointops,pointgroup_ops,pointops2,pointseg}; setup.py install
  70_optional.sh            cuml/cupy, CLIP (allowed to fail; logs the outcome)
  90_cpu_smoke.sh           import everything; cuobjdump every .so for sm_90 and sm_100
  smoke_gpu.sbatch          partition-agnostic copy of smoke_blackwell step 1 (+ a resume test), CONTAINER/PARTITION/GRES as env
```

Each script is idempotent (re-running inside the same sandbox is cheap), logs to
`tufts/container/logs/`, and `set -e`s so a broken step stops the build.

## Steps

### 0. Preflight (minutes, no build)
- `sbatch`/`srun` a one-liner on an H200 node: `nvidia-smi --query-gpu=name,driver_version --format=csv`.
  Record it in this file. Need >= 570 for cu128. (B200 is 575.57.08.)
- `pip list` from the old image -> `tufts/container/pins_from_pointcept_cuml.txt` (done once, committed).
- `git rev-parse HEAD` and `git status --short libs/` so the build records exactly which `libs/` it compiled.
- Confirm `df -h` on wongjiradlabnu and create `/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/{tmp,cache,sandbox}`.

### 1. Pull the base as a sandbox (CPU job, ~20 min)
`build_sandbox.sbatch` on `--partition=batch -c 16 --mem=128G -t 8:00:00`
(128 GB because the flash-attn compile is memory hungry; `MAX_JOBS=8`).
```
apptainer build --sandbox $SANDBOX docker://pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
apptainer exec --writable $SANDBOX bash /path/10_base_check.sh
```
Abort criteria: Python not 3.11, torch not 2.7.1+cu128, no nvcc. If Python is
3.12 in this image, fall back to `2.8.0-cuda12.8-cudnn9-devel` or accept 3.12
and switch every cp311 wheel to cp312 (all exist) -- decision recorded here.

### 2. Python deps (CPU, ~10 min) -- `20_python_deps.sh`
Pins from the old image for everything architecture-independent. numpy stays
2.0.2 (the data loaders were validated on it). `--no-deps` where a package
would try to drag torch.

### 3. spconv (CPU, ~5 min) -- `30_spconv.sh`
```
pip install https://github.com/Pointcept/cumm/releases/download/v0.8.2/cumm_cu128-0.8.2-cp311-cp311-manylinux_2_28_x86_64.whl
pip install https://github.com/Pointcept/spconv/releases/download/v2.3.8/spconv_cu128-2.3.8-cp311-cp311-manylinux_2_28_x86_64.whl
cuobjdump --list-elf $(python -c 'import spconv,os,glob;print(glob.glob(os.path.dirname(spconv.__file__)+"/core_cc*.so")[0])') | grep -E 'sm_(90|100)'
```
Both archs must appear or the step fails (then: build cumm/spconv from the
Pointcept/spconv_package recipe with `CUMM_CUDA_ARCH_LIST="9.0;10.0"`).

### 4. flash-attn (CPU, 1-3 h) -- `40_flash_attn.sh`
First try the cheap route and *verify* it: download
`flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl`
(or 2.8.3.post2), install, `cuobjdump --list-elf flash_attn_2_cuda*.so | grep sm_100`.
If sm_100 is absent (expected), uninstall and build from source:
```
FLASH_ATTN_CUDA_ARCHS="90;100" MAX_JOBS=8 pip install --no-build-isolation flash-attn==2.8.0.post2
```
Pinning 2.8.0.post2 keeps the kernel version identical to the current image on
H200; only the arch list grows.

### 5. PyG + Pointcept libs (CPU, ~15 min) -- `50_pyg.sh`, `60_pointcept_libs.sh`
```
pip install torch_scatter==2.1.2 torch_sparse==0.6.18 torch_cluster==1.6.3 -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
pip install torch-geometric==2.6.1
export TORCH_CUDA_ARCH_LIST="9.0;10.0"
for d in pointops pointgroup_ops pointops2 pointseg; do (cd $REPO/libs/$d && python setup.py install); done
```
`libs/` is read, never written (setup.py's `build/` output: run with
`--build-base` pointed into the sandbox's `/opt/build` so the repo stays clean,
or copy `libs/` into the sandbox first and build the copy -- the copy is the
safer choice given the live-repo rule).

### 6. Optional + CPU smoke (CPU, ~10 min) -- `70_optional.sh`, `90_cpu_smoke.sh`
cuml/cupy (for the visualisation tools only), CLIP. Then import every module
and run `cuobjdump --list-elf` over every CUDA `.so` in site-packages; print a
table module -> {sm_90, sm_100}. Write `%environment` and the labels, then
```
apptainer build $OUT/pointcept_cu128_torch2.7.1.sif $SANDBOX
```
Keep the sandbox until section 7 passes (re-entering it is how fixes happen).

### 7. GPU validation (the smoke script, then the mixing plan)
7a. **B200 kernel probes** (45 min, 2 GPUs): existing
`smoke_blackwell.sbatch` with `CONTAINER=...pointcept_cu128_torch2.7.1.sif`.
Step 1 must print `OK` for matmul, sdpa, flash_attn, spconv, pointops, and
step 2 must get through a few hundred iterations of the ttramp config. Watch
for the spconv tuner abort from issue #159.

7b. **H200 kernel probes + resume test** (`smoke_gpu.sbatch`, partition gpu,
`--gres=gpu:h200:2`): same probes, plus `torch.load` of an existing checkpoint
and a short resume (`-r true` into a throw-away copy of a finished small cell's
dir) to exercise the `weights_only` change. Also run `tools/test.py`-style
probe inference of one saved head to check the probe path.

7c. **Numerics, old vs new container on the same silicon** = T1.3 of
`B200_MIXING_TEST_PLAN.md`: `probe_per_event_eval.py` on L1/M4/S9 snapshots,
H200 old vs H200 new, paired per-event bootstrap. Acceptance from that plan:
delta mIoU CI inside +-0.005. Then T1.4 (B200 new vs H200 new).

7d. Only after 7c passes does the PI decide on T2/T3 and on any production use
of B200. Until then no fit cell, probe or pretraining job uses the new image.

### 8. Things that may need a *code* change (PI decision, study first)
- `torch.load` without `weights_only=False`: covered by the env var; if a
  checkpoint still fails to load, the fix is one keyword in
  `pointcept/engines/hooks/misc.py` -- but that is a change to live code and
  goes through the PI.
- `pace_gpu_queue.sh` queries `squeue -p gpu` only; B200 jobs would be
  invisible to the 12-GPU cap (already noted in the mixing plan). Change to
  `-p gpu,blackwell` before the first B200 job -- `lartpc/` file, PI call.
- `submit_pretrain_tufts.sbatch` needs a blackwell variant (partition, gres,
  CONTAINER default). Copy, don't edit the original.
- Deprecation warnings from torch 2.7 (`torch.cuda.amp`) are expected and harmless.

## Order and time
0 (30 min) -> 1-6 in one 8 h CPU job (dominant: flash-attn source build) ->
7a/7b the same day (GPU queue permitting) -> 7c next day (< 1 GPU-h) -> PI.

## Does this session need to move to a B200 node?
No for the build (CPU only; any compute node). For 7a/7b `sbatch` from here is
enough. An interactive `srun -p blackwell --gres=gpu:1` session is useful only
if the smoke test fails and the fix needs iteration inside the sandbox on the
GPU; the build directory is on wongjiradlabnu, so the sandbox is reachable
from the B200 node too.

## Fallbacks, in order
1. Python 3.12 in the base image -> cp312 wheels (all exist) or torch 2.8.0 image.
2. flash-attn source build OOMs -> `MAX_JOBS=4`, `--mem=200G`, or build only `FLASH_ATTN_CUDA_ARCHS="100"` plus a second sm_90 wheel (worse: two images).
3. spconv cu128 wheel lacks sm_100 -> build cumm/spconv via Pointcept/spconv_package recipe (`CUMM_CUDA_ARCH_LIST="9.0;10.0"`, `scrin/manylinux2014-cuda:cu128-devel` base) -- adds ~1 h.
4. H200 driver < 570 -> the image is B200-only; the mixing plan loses T1.3 on H200 and must use A100 (driver check) or the PI accepts a container+silicon confound.
5. Resume breaks on `weights_only` even with the env var -> section 8, PI.
