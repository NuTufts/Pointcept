#!/bin/bash
# Short single-GPU python job in the cu124 container:  sbatch submit_py_gpu.sbatch "<python args>"
#SBATCH --job-name=2x2_py
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=logs/2x2_py.%j.log
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) $1"
apptainer exec --nv --bind /cluster:/cluster /cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && python3 $1 2>&1 | grep -v 'Warning\|warn'"
echo "=== rc=$? $(date)"
