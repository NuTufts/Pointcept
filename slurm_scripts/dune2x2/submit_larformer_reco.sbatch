#!/bin/bash
# 2x2 LArFormer reco (CPU): tracks, showers and interactions from a chain npz (tools/dune2x2/larformer_chain.py).
#   sbatch slurm_scripts/dune2x2/submit_larformer_reco.sbatch <chain.npz> <reco.h5> [extra run_reco args]
#SBATCH --job-name=2x2_reco
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/2x2_reco.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
apptainer exec --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO OMP_NUM_THREADS=1 && \
  python3 -m lartpc.larformer_reco.ndlar.run_reco --chain $1 --out $2 --workers 8 ${*:3}"
echo "=== rc=$? $(date)"
