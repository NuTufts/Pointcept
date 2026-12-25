#!/bin/bash
# Contained no-muon nu selection inputs (tools/dune2x2/eval_contained_selection.py): slicer + Stage 3 inference.
#   sbatch slurm_scripts/dune2x2/submit_eval_contained_selection.sbatch <slicer_run> <particle_run> <list> <out.npz> [extra args]
#SBATCH --job-name=2x2_contsel
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=logs/2x2_contsel.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
  python3 tools/dune2x2/eval_contained_selection.py --slicer-run $1 --particle-run $2 --list $3 --out $4 --workers 9 ${*:5}"
echo "=== rc=$? $(date)"
