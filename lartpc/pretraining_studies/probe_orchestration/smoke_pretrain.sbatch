#!/bin/bash
# Short 4xH200 pretraining smoke of a config (2026-10-31): sbatch --time=.. smoke_pretrain.sbatch <config> <save_path>
#SBATCH --job-name=smoke_pretrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --constraint=h200
#SBATCH --exclude=pax009
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=256G
#SBATCH --output=logs/smoke_pretrain.%j.log
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
CONTAINER=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
FL=lartpc/filelists
module load modtree/deprecated; module load apptainer/1.2.4-suid
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd $REPO && export PYTHONPATH=$REPO && export WANDB_MODE=offline
exec python3 tools/train.py --config-file $1 --num-gpus 4 --options save_path=$2 \
    data.train.data_list_file=$REPO/$FL/h5list_v3_mc_only_train_tufts.txt \
    data.val.data_list_file=$REPO/$FL/h5list_v3_mc_only_val_tufts.txt
"
exit 0
