# Containers and GPU types on Tufts: session README

Written 2026-12-11 for a new session that will apply the Sonata / PTv3 SSL model
from this repo to a new dataset. It covers which Apptainer image runs on which
GPU, how to launch, and the traps we already hit. Everything below was checked
against the images and scripts on that date.

Repo: `/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept`
(branch `nutufts_isambard`).

## 1. The short version

There are two images. Neither covers every GPU, so the GPU type picks the image.

| GPU (partition, constraint) | Memory | Image | Attention backend |
|---|---|---|---|
| B200 (`blackwell`, `b200`) | 192 GB | cu128 | `flash_attn` |
| H200 (`gpu`, `h200`) | 141 GB | cu128 (cu124 also works) | `flash_attn` |
| A100 (`gpu`, `a100`) | 40 or 80 GB | cu124 only | `xformers` (what all our probes use) |

```
CU128=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
CU124=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
```

- **cu124 fails on B200.** Its torch has kernels for sm_50 to sm_90 only; every
  CUDA extension dies with "no kernel image is available".
- **cu128 fails on A100.** torch, spconv and flash_attn in it do carry sm_80, but
  pointops, pointgroup_ops and torch_scatter / cluster / sparse were compiled for
  sm_90 + sm_100 only, so the first kNN or scatter call fails. It also has no
  xformers.
- The same checkpoint loads in both images, so you can pretrain on B200/H200
  and evaluate on A100.

## 2. What is in each image

| | cu128 (`pointcept_cu128_torch2.7.1.sif`) | cu124 (`pointcept_cuml.sif`) |
|---|---|---|
| Python / torch | 3.11.13 / 2.7.1+cu128 | 3.11.10 / 2.5.0+cu124 |
| spconv / cumm | 2.3.8 / 0.8.2 | 2.3.8 |
| flash_attn | 2.8.0.post2 | 2.8.0.post2 |
| xformers | not installed | 0.0.29.post1 |
| pointops, pointgroup_ops | built from this repo's `libs/`, sm_90 + sm_100 | in image, plus a copy in `~/.local` (see 5) |
| sklearn, matplotlib | yes | yes (sklearn 1.8.0, matplotlib 3.10.3) |
| cuml | installed, needs a GPU node to import | same |
| Baked environment | `PYTHONNOUSERSITE=1`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `PYTHONUNBUFFERED=1` | none |

Full records for cu128 sit next to the image: `.VERSIONS.txt`,
`.arch_table.txt` (kernel architectures per `.so`), `.pip_freeze.txt`.
Build recipe and history: `tufts/container/README.md`. Rationale:
`docs/B200_CONTAINER_BUILD_PLAN_2026-11-07.md`.

## 3. Running

Always inside a SLURM allocation (never on a login node), and always:

```bash
module load modtree/deprecated; module load apptainer/1.2.4-suid
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c \
  "cd $REPO && export PYTHONPATH=$REPO:\${PYTHONPATH:-} && python3 tools/train.py ..."
```

`--nv` exposes the GPU; drop it for CPU-only work (plots, config dumps). The host
python has no matplotlib, so CPU analysis also goes through an image.

### The attention backend must match the image

The PTv3 backbone takes `flash_backend` = `"flash_attn"`, `"xformers"` or `None`
(`pointcept/models/point_transformer_v3/point_transformer_v3m2_sonata.py`).
Pretraining configs set `flash_attn`; the Tufts linear-probe configs set
`xformers`. Override on the command line instead of editing configs:

```
--options model.backbone.backbone.flash_backend=flash_attn    # probe config on B200/H200
```

(The key path depends on how the config nests the backbone; that one is for
the linear-probe configs.) The two backends gave identical probe mIoU on the
same checkpoint (cross-check 2026-12-03), so mixing them across hardware is fine.

### Ready-made launchers

All in `lartpc/pretraining_studies/probe_orchestration/`; run `mkdir -p logs`
there first, since SLURM kills a job whose log directory is missing. Each takes
`CONTAINER=<image>` through `--export`.

| Script | Default target | Use |
|---|---|---|
| `submit_pretrain_1gpu.sbatch <config> <run_dir> [options]` | `gpu,blackwell`, `h200\|b200`, cu128 | Pretraining on whichever of H200/B200 frees first. `NGPU=4 --gres=gpu:4` for 4-GPU DDP; `RESUME=0` for a fresh run, default resumes from `model/model_last.pth` |
| `submit_probe_tufts.sbatch <config> <weight> <save_path> [options]` | `gpu`, `a100`, cu124 | One linear probe on an A100 |
| `sub_probe_b200.sh <run_id> <probe_cfg> <images>` | `blackwell`, cu128 | Same probe on a B200 (sets `flash_backend=flash_attn`) |
| `analysis_gpu.sbatch <script + args>` or `--cmdfile <file>` as an array | `gpu`, `a100`, cu124 | Any single-GPU python job. For H200/B200: `--partition=gpu,blackwell --constraint="h200\|b200" --export=ALL,CONTAINER=$CU128` |
| `tufts/container/smoke_gpu.sbatch` | either | Per-extension kernel test plus a short training start; run it first on any new GPU type |

Example, 4-GPU pretraining on H200 or B200:

```bash
cd lartpc/pretraining_studies/probe_orchestration
sbatch --export=ALL,NGPU=4,RESUME=0 --partition=gpu,blackwell --constraint="h200|b200" \
  --gres=gpu:4 --cpus-per-task=26 --mem=256G --time=24:00:00 \
  --job-name=p1g_mycell_1 submit_pretrain_1gpu.sbatch <config.py> <run_dir> num_worker=24
```

The launchers override `data.train.data_list_file` / `data.val.data_list_file`
with this study's MicroBooNE filelists (`TRAIN_LIST`, `VAL_LIST` env variables).
For a new dataset, set those variables or copy the script.

## 4. Cluster limits

- QOS `normal`, per user: 12 GPUs **shared across `gpu` and `blackwell`**,
  250 CPUs, 5000 GB memory. A job over the cap pends with `QOSMaxGRESPerUser`.
- `blackwell` is pax184 and pax185, 8 B200 each; it needs membership of the
  blackwell group and has a 2-day time limit.
- The `gpu` partition also has H100, L40S and RTX Pro 6000 nodes. Neither image
  has been tested on them; always pass a `--constraint`.
- A100 nodes pax007 and pax050 are excluded in the probe scripts (a bad GPU and
  starved I/O respectively).

## 5. Traps

1. **`~/.local` shadows the cu124 image.** `$HOME` is bind-mounted, and
   `~/.local/lib/python3.11/site-packages` holds a pointops egg (sm_60/80/90),
   a pointgroup_ops egg and xformers 0.0.29.post1. Under cu124 these are
   imported in place of the image's own copies. So every cu124 result so far used
   the home-directory pointops, and another user would get the image's copy,
   which we have not tested on A100. cu128 is immune (`PYTHONNOUSERSITE=1`). Do
   not delete those eggs while cu124 jobs are running.
2. **`torch.load` in torch 2.7** defaults to `weights_only=True`, which rejects
   Pointcept checkpoints. cu128 sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; code
   run outside the image's environment needs `weights_only=False`.
3. **Jobs import the live repo.** Editing model, loader, trainer or hook code
   while a job is starting changes that job. Edit by atomic file replacement and
   not during a launch.
4. **Building images:** never pull or build under `/tmp` on a login node (it is
   RAM; a 13 GB pull killed a session). Use the rootless sandbox route in a CPU
   job, per `tufts/container/README.md`.

## 6. Hardware equivalence and sizing

- B200 and H200 give the same result under cu128: a repeat of an S-width run
  matched to noise (held-out loss −0.011, probe +0.0008).
- A100 has only been used for evaluation (probes, analysis). Pretraining on A100
  is untested and, by the PI's rule for this study, not done.
- Speed: B200 is not faster than H200 at S width (about 0.92 vs 0.96 s/iter on
  2 GPUs). One B200 at batch 48 runs 1.40 s/iter; 4 GPUs give about 2.1× the
  throughput of one (measured at S width).
- Peak GPU memory at total batch 48 on one GPU: S (9.7M parameters) 51–56 GB,
  M (22.7M) 73 GB, L (90.8M) 107–116 GB (fits an H200 narrowly; B200 or 2 GPUs is
  safer), XL (347.5M) needs 2 or more GPUs. The config `batch_size` is the total
  across GPUs.
- Linear probes at batch 64 fit a 40 GB A100.

## 7. Pretrained checkpoints to start from

Run directories are `sonata/p5e/<run>/` at the repo root: `model/model_last.pth`,
`model/epoch_N.pth`, and `snapshot/snapshot_iter<N>_img<N>.pth`; `config.py` in
each run directory is the resolved config. The converged-recipe width series:

| Width | Run directory prefix |
|---|---|
| S | `P5E.Sc12.lr32wei5r70m4u2son-…` |
| M | `P5E.Mc1.lr32wei5r70m4u2son-…` |
| L | `P5E.Lc1.lr32wei5r70m4u2son-…` |
| XL | `P5E.XLc1.lr32wei5r70m4u2son-…` |

M, L and XL use relative muP with S as the base width; when loading them into a
downstream config, keep `mup_base_head_dim=8` on the backbone as the probe
launcher does. A worked downstream example is the linear-probe config
`configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py`.
