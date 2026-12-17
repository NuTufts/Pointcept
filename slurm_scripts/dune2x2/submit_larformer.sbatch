#!/bin/bash
# LArFormer training for the 2x2 (auto-resume). Usage:
#   sbatch [--gres=gpu:N] slurm_scripts/dune2x2/submit_larformer.sbatch <config> <save_path> ["k=v ..." extra options]
#SBATCH --job-name=2x2_lf
#SBATCH --partition=gpu
#SBATCH --constraint="h200|a100-80G"
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --output=logs/2x2_lf.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
CFG=$1; OUT=$2; EXTRA=${3:-}
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
# the cu124 image runs on A100 and H200 and has flash_attn (the cu128 image has no A100 kernels for torch_scatter)
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) gpus=$NG cfg=$CFG out=$OUT extra=$EXTRA"; nvidia-smi --query-gpu=name --format=csv,noheader
RES=""; [ -f $REPO/$OUT/model/model_last.pth ] && RES="--options resume=True weight=$OUT/model/model_last.pth"
[ -z "$RES" ] && RES="--options"
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO && \
  python3 tools/train.py --config-file $CFG --num-gpus $NG $RES save_path=$OUT num_worker=$((SLURM_CPUS_PER_TASK-2)) $EXTRA"
echo "=== rc=$? $(date)"
