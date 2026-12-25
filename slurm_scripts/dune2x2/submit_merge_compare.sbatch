#!/bin/bash
# CC selection and reco (CPU) on one chain npz, to compare slice merging settings.
#   sbatch submit_merge_compare.sbatch <chain.npz> <selection truth_*_em.npz> <reco --truth-list .eval.npz>
# Writes <chain>.ana.txt, <chain>.reco.h5 and <chain>.reco.txt
#SBATCH --job-name=2x2_mcmp
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/2x2_mcmp.%j.log
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
O=${1%.npz}
apptainer exec --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO OMP_NUM_THREADS=1 && \
  (python3 tools/dune2x2/ana_cc_stage4_selection.py $1 $2 > $O.ana.txt 2>&1 & \
   python3 -m lartpc.larformer_reco.ndlar.run_reco --chain $1 --out $O.reco.h5 --workers 7 --truth-eval $3 > $O.reco.txt 2>&1; wait)"
echo "=== rc=$? $(date)"
