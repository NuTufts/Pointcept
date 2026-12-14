#!/bin/bash
# P0 smoke test for 2x2 Sonata pretraining: one H200/B200, two short runs (batch 256 and 512 spills).
#   mkdir -p logs; sbatch slurm_scripts/dune2x2/submit_pretrain_smoke.sbatch
#SBATCH --job-name=2x2_p0smoke
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --output=logs/2x2_p0smoke.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
OUT=$REPO/exp/dune2x2/p0_smoke_${SLURM_JOB_ID}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) ${SLURM_JOB_PARTITION:-?}"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 20; done ) > logs/2x2_p0smoke.${SLURM_JOB_ID}.mem 2>&1 &
run () {  # $1 batch
  apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
    python3 tools/train.py --config-file configs/dune2x2/sonata_pretrain/smoke-pretrain-sonata-2x2-s-b$1.py --num-gpus 1 --options save_path=$OUT/b$1 num_worker=24"
  echo "=== run batch=$1 rc=$? $(date)"
}
run 256
run 512
kill %1 2>/dev/null
