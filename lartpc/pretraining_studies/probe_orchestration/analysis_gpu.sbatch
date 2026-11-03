#!/bin/bash
# Generic single-GPU (A100) analysis job inside the pointcept container.
#   sbatch [--job-name=anal_x] analysis_gpu.sbatch <python script + args>      # one command
#   sbatch --array=0-N%3 analysis_gpu.sbatch --cmdfile <file>                  # line i of <file> per task
# Each command runs as `python3 <args>` from the repo root with PYTHONPATH set.
# Runs under the gpu QOS cap like everything else (the pacer counts it as other_gpus).
#SBATCH --job-name=anal_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --exclude=pax007,pax050
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --output=logs/anal_gpu.%A_%a.log
set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
if [ "${1:-}" = "--cmdfile" ]; then
    CMD=$(sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p" "$2")
    [ -n "$CMD" ] || { echo "no command on line $((SLURM_ARRAY_TASK_ID+1)) of $2"; exit 1; }
else
    CMD="$*"
fi
echo "=== $(date)  host $(hostname)  cmd: python3 $CMD"
apptainer exec --nv --bind /cluster:/cluster --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$CONTAINER" bash -c \
    "cd ${REPO} && export PYTHONPATH=${REPO}:\$PYTHONPATH && python3 $CMD"
RC=$?
echo "=== done rc=$RC $(date)"; exit $RC
