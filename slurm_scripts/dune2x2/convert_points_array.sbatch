#!/bin/bash
# Convert 2x2 FLOW files to compact point files (CPU only), as a Slurm array.
#   mkdir -p logs
#   sbatch --array=0-99 slurm_scripts/dune2x2/convert_points_array.sbatch <filelist> <outdir> [hit_dset] [files_per_task]
# With 1000 files and files_per_task=10 use --array=0-99. ~3 s per file (final hits, MiniRun6.5).
#SBATCH --job-name=2x2conv
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/2x2conv_%A_%a.log
set -euo pipefail
FILELIST=$1; OUTDIR=$2; HITDSET=${3:-charge/calib_final_hits}; FPT=${4:-10}
REPO=${REPO:-/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept}
IMG=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
module load modtree/deprecated; module load apptainer/1.2.4-suid
apptainer exec --bind /cluster:/cluster "$IMG" bash -c \
  "cd $REPO && PYTHONPATH=$REPO python tools/dune2x2/convert_flow_to_points.py \
   --filelist $FILELIST --task-id $SLURM_ARRAY_TASK_ID --files-per-task $FPT \
   --outdir $OUTDIR --hit-dset $HITDSET"
