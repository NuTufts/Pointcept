#!/bin/bash
# P2 ablation (short 2x2 Sonata run from scratch, StopAtIter in the config): 2 x H200/B200, batch 256 total.
#   sbatch slurm_scripts/dune2x2/submit_pretrain_ablation.sbatch <config> <save_path>     (resubmit to resume)
#SBATCH --job-name=2x2_abl
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --output=logs/2x2_abl.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
CFG=${1:?config}; OUT=${2:?save_path}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
cd $REPO
echo "=== $(date) $(hostname) commit $(git rev-parse --short HEAD) cfg=$CFG out=$OUT"; nvidia-smi --query-gpu=name --format=csv,noheader
# A100s: the cu128 image has no CUDA kernels for them (torch_scatter: "no kernel image is available") -> cu124 image,
# which also has flash_attn. Do NOT train with flash_backend=xformers: its attention runs in float16 without gradient
# scaling and corrupts the qkv gradients (2026-12-16: runs continued on xformers stopped improving on the probe).
ARCH_OPT=""
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100; then
  IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
fi
R=""; [ -f $OUT/model/model_last.pth ] && R="resume=True weight=$OUT/model/model_last.pth"
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO && \
  python3 tools/train.py --config-file $CFG --num-gpus 2 --options save_path=$OUT num_worker=${NW:-18} batch_size=256 $ARCH_OPT $R"
echo "=== rc=$? $(date)"
