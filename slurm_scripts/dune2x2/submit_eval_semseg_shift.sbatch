#!/bin/bash
# Frozen-backbone semseg inference on the paired-test samples (tools/dune2x2/eval_semseg_shift.py), prompt hits.
#   sbatch slurm_scripts/dune2x2/submit_eval_semseg_shift.sbatch <probe_dir> <out_dir>
#   env: HITS=prompt|final (default prompt), CKPT=<full-model checkpoint> for a fully trained model
#SBATCH --job-name=2x2_shift
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=logs/2x2_shift.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
F=/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists
PROBE=$1; OUT=$2; H=${HITS:-prompt}; CK=${CKPT:+--ckpt $CKPT}
L="cv65=$F/MiniRun6.5_1E19_RHC.$H.pairedtest.txt cv62=$F/MiniRun6.2_1E19_RHC.$H.pairedtest.txt"
# BadThresholds: only file 0 is on this cluster. The ten detsys variations are left out (not produced correctly).
[ "$H" = prompt ] && L="$L badth=$F/MiniRun6.5_1E19_RHC_BadThresholds.prompt.pairedtest.txt"
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) probe=$PROBE"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
  python3 tools/dune2x2/eval_semseg_shift.py --probe-dir $PROBE $CK --out $OUT --workers 9 --lists $L"
echo "=== rc=$? $(date)"
