#!/bin/bash
# P1: main 2x2 Sonata S pretraining (plan §3.3), constant-LR trunk, 4 x H200/B200 on one node, batch 256 spills total.
# Resubmit the same script to resume: it picks up model/model_last.pth (mid-epoch saves every 500 iters).
#   mkdir -p logs; sbatch slurm_scripts/dune2x2/submit_pretrain_p1.sbatch
#SBATCH --job-name=2x2_p1_sonata_s
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=72
#SBATCH --mem=384G
#SBATCH --output=logs/2x2_p1_sonata_s.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
CFG=configs/dune2x2/sonata_pretrain/pretrain-sonata-2x2-s-wei5r70m4u2son.py
OUT=$REPO/exp/dune2x2/p1_sonata_s_wei5r70m4u2son_b256
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
cd $REPO
echo "=== $(date) $(hostname) ${SLURM_JOB_PARTITION:-?} commit $(git rev-parse --short HEAD)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
RESUME=""
if [ -f $OUT/model/model_last.pth ]; then RESUME="resume=True weight=$OUT/model/model_last.pth"; echo "resuming from $OUT/model/model_last.pth"; fi
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ')"; sleep 60; done ) > logs/2x2_p1_sonata_s.${SLURM_JOB_ID}.mem 2>&1 &
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
  python3 tools/train.py --config-file $CFG --num-gpus 4 --options save_path=$OUT num_worker=64 batch_size=256 $RESUME"
echo "=== rc=$? $(date)"
kill %1 2>/dev/null
