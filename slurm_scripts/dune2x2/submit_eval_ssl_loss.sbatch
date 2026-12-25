#!/bin/bash
# Sonata SSL loss on held-out vs training spills (tools/dune2x2/eval_ssl_loss.py), one GPU.
#   sbatch [--export=ALL,NB=30,TAG=x] slurm_scripts/dune2x2/submit_eval_ssl_loss.sbatch <name>=<checkpoint> [...]
# Results: exp/dune2x2/ssl_val_loss/<TAG>/<name>.json
#SBATCH --job-name=2x2_sslval
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=logs/2x2_sslval.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
CFG=${CFG:-configs/dune2x2/sonata_pretrain/pretrain-sonata-2x2-s-wei5r70m4u2son.py}
NB=${NB:-30}; TAG=${TAG:-default}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
for item in "$@"; do
  name=${item%%=*}; ck=${item#*=}
  echo "=== $name $ck"
  apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
    python3 tools/dune2x2/eval_ssl_loss.py --config-file $CFG --checkpoint $ck --n-batches $NB --workers 9 \
      --out exp/dune2x2/ssl_val_loss/$TAG/$name.json"
done
echo "=== rc=$? $(date)"
