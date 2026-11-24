#!/bin/bash
# Target cache for the physics-probes benchmark (CPU array).  Usage:
#   sbatch --array=0-49 targets_cpu.sbatch <probe config.py> <event list> <cache root> [aux root]
#SBATCH --job-name=phys_targets
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/phys_targets.%A_%a.log
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
N=${SLURM_ARRAY_TASK_COUNT:-1}; I=${SLURM_ARRAY_TASK_ID:-0}
apptainer exec --bind /cluster:/cluster "$CONTAINER" bash -c "cd $REPO && export PYTHONPATH=$REPO:\$PYTHONPATH && \
  python3 lartpc/pretraining_studies/physics_probes/build_target_cache.py --probe-config $1 --event-list $2 --cache-root $3 ${4:+--aux-root $4} --shard $I --nshards $N"
