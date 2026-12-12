#!/bin/bash
# Integrity check of the MC h5 files after the 2026-08-19 in-place label
# completion. Usage (from lartpc/filelists, mkdir -p logs first):
#   sbatch check_h5_integrity.sbatch [list] [out-prefix]
# Defaults: the full 421,680-file MC source list (train+val+diag1k tails
# all live in it), outputs h5_integrity_{broken,report}.txt here.
#
#SBATCH --job-name=h5check
#SBATCH --partition=batch
#SBATCH --time=47:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=logs/h5check.%j.log
#SBATCH --error=logs/h5check.%j.err

set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
LIST=${1:-lartpc/filelists/h5list_mcall_lantern_validated.txt}
OUT=${2:-lartpc/filelists/h5_integrity}

module load modtree/deprecated
module load apptainer/1.2.4-suid

apptainer exec --bind /cluster:/cluster "$CONTAINER" bash -c "
cd ${REPO} && exec python3 lartpc/filelists/check_h5_integrity.py \
    --list ${LIST} --out-prefix ${OUT} --workers 16
"
