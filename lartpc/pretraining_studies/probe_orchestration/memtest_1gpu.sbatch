#!/bin/bash
# Short ONE-GPU memory probe of a pretraining config at its full batch (48) in the cu128 container
# (PI 2026-11-09: do M / L fit on one H200 / B200 for 1-2 GPU small cells?).  Runs the real config
# for the job's wall time into a throwaway run dir and samples nvidia-smi every 10 s.
#   sbatch --partition=blackwell --constraint=b200 --job-name=memtest_L_b200 memtest_1gpu.sbatch <config> <run dir>
#SBATCH --job-name=memtest
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=256G
#SBATCH --output=logs/memtest.%j.log
#SBATCH --error=logs/memtest.%j.err
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif}
CONFIG=${1:?config}; RUN_DIR=${2:?run dir}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) host $(hostname) partition ${SLURM_JOB_PARTITION:-?} config $CONFIG"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do echo "$(date +%FT%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 10; done ) > logs/memtest.${SLURM_JOB_ID}.mem 2>&1 &
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-} && export WANDB_MODE=offline
exec python3 tools/train.py --config-file ${CONFIG} --num-gpus 1 --options save_path=${RUN_DIR} \
    data.train.data_list_file=${REPO}/lartpc/filelists/h5list_v3_mc_only_train_tufts.txt \
    data.val.data_list_file=${REPO}/lartpc/filelists/h5list_v3_mc_only_val_tufts.txt
"
RC=$?; kill %1 2>/dev/null; echo "exited rc=$RC $(date)"; echo "peak MiB: $(awk -F'[ ,]+' '{gsub(/MiB/,\"\",\$2); if(\$2+0>m)m=\$2+0} END{print m}' logs/memtest.${SLURM_JOB_ID}.mem)"; exit 0
