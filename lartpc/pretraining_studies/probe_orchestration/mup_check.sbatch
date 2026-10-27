#!/bin/bash
#SBATCH --job-name=mup_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --exclude=pax007,pax050
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/mup_check.%j.log
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
module load modtree/deprecated; module load apptainer/1.2.4-suid
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "cd $REPO && PYTHONPATH=$REPO python3 tools/mup_relative_check.py --steps ${STEPS:-8} --widths ${WIDTHS:-S+M+L}"   # -separated: commas split sbatch --export
