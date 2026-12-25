#!/bin/bash
# 40-minute XL (full-C config) smoke test on 4xH200: measures s/iter and GPU
# memory for the XLc1 cell before the real launch (2026-10-27). Writes to a
# throwaway run dir sonata/p5e/_smoke_XLc1 (delete afterwards).
#SBATCH --job-name=smoke_XLc1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --constraint=h200
#SBATCH --exclude=pax009
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=256G
#SBATCH --output=logs/smoke_XLc1.%j.log
#SBATCH --error=logs/smoke_XLc1.%j.err
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
CONTAINER=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
FL=lartpc/filelists
module load modtree/deprecated; module load apptainer/1.2.4-suid
( while :; do nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader >> logs/smoke_XLc1.$SLURM_JOB_ID.nvsmi; sleep 60; done ) &
MON=$!
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd $REPO && export PYTHONPATH=$REPO && export WANDB_MODE=offline
exec python3 tools/train.py --config-file configs/lartpc/p05/pretrain-sonata-p5e-xlc1-lr8-mc-lm-416k-mup.py --num-gpus 4 --options \
    save_path=sonata/p5e/_smoke_XLc1 \
    data.train.data_list_file=$REPO/$FL/h5list_v3_mc_only_train_tufts.txt \
    data.val.data_list_file=$REPO/$FL/h5list_v3_mc_only_val_tufts.txt
"
kill $MON 2>/dev/null; exit 0
