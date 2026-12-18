#!/bin/bash
# 2x2 supervised training (sem8 ceiling etc.) on one H200/B200 (cu128 + flash_attn). Resubmit to resume.
#   sbatch slurm_scripts/dune2x2/submit_supervised.sbatch <config> <save_path> ["extra --options tokens"]
#SBATCH --job-name=2x2_sup
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --output=logs/2x2_sup.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=${IMG:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif}
CFG=${1:?config}; OUT=${2:?save_path}; EXTRA=${3:-}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
cd $REPO
echo "=== $(date) $(hostname) commit $(git rev-parse --short HEAD) cfg=$CFG out=$OUT"; nvidia-smi --query-gpu=name --format=csv,noheader
R="$EXTRA"; [ -f $OUT/model/model_last.pth ] && R="resume=True weight=$OUT/model/model_last.pth"
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO && \
  python3 tools/train.py --config-file $CFG --num-gpus 1 --options save_path=$OUT $R"
echo "=== rc=$? $(date)"
