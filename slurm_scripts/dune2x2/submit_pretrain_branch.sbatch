#!/bin/bash
# 2x2 Sonata pretraining branch (LR-cut etc.): 4 x H200/B200 on one node, batch from the config.
#   sbatch [--dependency=afterok:<parent job>] slurm_scripts/dune2x2/submit_pretrain_branch.sbatch <config> <save_path> <init_checkpoint>
# First start resumes the full training state from <init_checkpoint> (its step/epoch/optimizer) into <save_path>;
# resubmitting the same command resumes from <save_path>/model/model_last.pth instead.
#SBATCH --job-name=2x2_branch
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=72
#SBATCH --mem=384G
#SBATCH --output=logs/2x2_branch.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
CFG=${1:?config}; OUT=${2:?save_path}; INIT=${3:?init checkpoint}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
cd $REPO
echo "=== $(date) $(hostname) ${SLURM_JOB_PARTITION:-?} commit $(git rev-parse --short HEAD) cfg=$CFG out=$OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
W=$INIT; [ -f $OUT/model/model_last.pth ] && W=$OUT/model/model_last.pth
[ -f "$W" ] || { echo "missing checkpoint $W"; exit 1; }
echo "resuming from $W"
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO && \
  python3 tools/train.py --config-file $CFG --num-gpus 4 --options save_path=$OUT num_worker=64 resume=True weight=$W"
echo "=== rc=$? $(date)"
