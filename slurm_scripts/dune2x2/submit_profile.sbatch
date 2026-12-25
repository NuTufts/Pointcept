#!/bin/bash
# Profile the 2x2 Sonata training step on one H200/B200 (tools/dune2x2/profile_sonata_step.py).
#   sbatch [--export=ALL,CFG=<config>,EXTRA="k=v ..."] slurm_scripts/dune2x2/submit_profile.sbatch
#SBATCH --job-name=2x2_prof
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --output=logs/2x2_prof.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
CFG=${CFG:-configs/dune2x2/sonata_pretrain/smoke-pretrain-sonata-2x2-s-b256.py}
EXTRA=${EXTRA:-}
OUT=$REPO/exp/dune2x2/profile_${SLURM_JOB_ID}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) ${SLURM_JOB_PARTITION:-?} cfg=$CFG extra=$EXTRA"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
  python3 tools/dune2x2/profile_sonata_step.py --config-file $CFG --num-gpus 1 --options save_path=$OUT num_worker=24 $EXTRA"
echo "=== rc=$? $(date)"
