#!/bin/bash
# LArFormer training for the 2x2 on B200s (auto-resume). Usage:
#   sbatch [--gres=gpu:b200:N] slurm_scripts/dune2x2/submit_larformer_b200.sbatch <config> <save_path> ["k=v ..." extra options]
#SBATCH --job-name=2x2_lf_b200
#SBATCH --partition=blackwell
#SBATCH --gres=gpu:b200:2
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --output=logs/2x2_lf_b200.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
CFG=$1; OUT=$2; EXTRA=${3:-}
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
# B200 needs the cu128 image
IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname) gpus=$NG cfg=$CFG out=$OUT extra=$EXTRA"; nvidia-smi --query-gpu=name --format=csv,noheader
RES=""; [ -f $REPO/$OUT/model/model_last.pth ] && RES="--options resume=True weight=$OUT/model/model_last.pth"
[ -z "$RES" ] && RES="--options"
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO && \
  python3 tools/train.py --config-file $CFG --num-gpus $NG $RES save_path=$OUT num_worker=$((SLURM_CPUS_PER_TASK-2)) $EXTRA"
echo "=== rc=$? $(date)"
