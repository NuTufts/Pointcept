#!/bin/bash
# Functional smoke test of 2x2 Sonata pretraining on a lab P100 (cu124 image, xformers, fp32).
# Used while the H200/B200 QoS cap is full; timing numbers from here do NOT transfer to H200/B200.
#SBATCH --job-name=2x2_p0p100
#SBATCH --partition=wongjiradlab
#SBATCH --gres=gpu:p100:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --output=logs/2x2_p0p100.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
BATCH=${BATCH:-64}
OUT=$REPO/exp/dune2x2/p0_smoke_p100_${SLURM_JOB_ID}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"; sleep 15; done ) > logs/2x2_p0p100.${SLURM_JOB_ID}.mem 2>&1 &
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
  python3 tools/train.py --config-file configs/dune2x2/sonata_pretrain/smoke-pretrain-sonata-2x2-s-b256.py --num-gpus 1 \
  --options save_path=$OUT batch_size=$BATCH num_worker=8 model.backbone.flash_backend=xformers"
echo "=== rc=$? $(date)"; kill %1 2>/dev/null
