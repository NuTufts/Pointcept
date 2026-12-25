#!/bin/bash
# LArFormer slicer inference on the paired 6.5 / 6.2 spills (tools/dune2x2/eval_slicer_shift.py), final hits.
#   sbatch slurm_scripts/dune2x2/submit_eval_slicer_shift.sbatch <run_dir> <out_dir>
#SBATCH --job-name=2x2_slshift
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=logs/2x2_slshift.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
F=/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists
RUN=$1; OUT=$2; H=${HITS:-final}
L="${LISTS:-cv65=$F/MiniRun6.5_1E19_RHC.$H.pairedtest.txt cv62=$F/MiniRun6.2_1E19_RHC.$H.pairedtest.txt}"
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) run=$RUN"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
  python3 tools/dune2x2/eval_slicer_shift.py --run-dir $RUN --out $OUT --workers 9 --lists $L"
echo "=== rc=$? $(date)"
