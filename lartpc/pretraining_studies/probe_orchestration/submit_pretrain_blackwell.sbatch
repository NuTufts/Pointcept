#!/bin/bash
# Pretraining link on the Tufts `blackwell` partition (pax184/185, 8x B200 192 GB,
# 2-day limit) in the cu128 container (PI 2026-11-07).  ONE GPU by default: the
# configs' batch_size (48) is the TOTAL batch, so one B200 takes the whole batch and
# the Sinkhorn assignment (all_gather'd across ranks) is numerically the same problem
# as 4 x 12 on H200.  Chain links: RESUME=0 on the first, resume from model_last.pth
# on the rest (same semantics as submit_pretrain_tufts.sbatch).
#   sbatch --hold --export=ALL,TRAIN_LIST=...,VAL_LIST=...,RESUME=0 --job-name=bw05_<cell>_1 submit_pretrain_blackwell.sbatch <config> <run dir>
#SBATCH --job-name=p05bw
#SBATCH --partition=blackwell
#SBATCH --constraint=b200
#SBATCH --gres=gpu:1
#SBATCH --time=47:30:00
#SBATCH --cpus-per-task=26         # num_worker=24 in the P05 configs
#SBATCH --mem=256G
#SBATCH --output=logs/p05bw.%j.log
#SBATCH --error=logs/p05bw.%j.err
set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif}
NGPU=${NGPU:-1}
TRAIN_LIST=${TRAIN_LIST:-lartpc/filelists/h5list_v3_mc_only_train_tufts.txt}
VAL_LIST=${VAL_LIST:-lartpc/filelists/h5list_v3_mc_only_val_tufts.txt}
CONFIG=${1:?config}; RUN_DIR=${2:?run dir (save_path)}; shift 2
if [ "${RESUME:-1}" = "1" ]; then RESUME_OPTS="resume=True weight=${RUN_DIR}/model/model_last.pth"; else RESUME_OPTS=""; fi
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) host $(hostname) container $CONTAINER ngpu $NGPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# GPU memory sampler (every 5 min) -> logs/p05bw.<jobid>.mem
( while true; do echo "$(date +%FT%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 300; done ) > logs/p05bw.${SLURM_JOB_ID}.mem 2>&1 &
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-online}
exec python3 tools/train.py --config-file ${CONFIG} --num-gpus ${NGPU} --options \
    save_path=${RUN_DIR} \
    ${RESUME_OPTS} \
    data.train.data_list_file=${REPO}/${TRAIN_LIST} \
    data.val.data_list_file=${REPO}/${VAL_LIST} \
    $*
"
RC=$?; kill %1 2>/dev/null; echo "pretrain exited rc=$RC $(date)"; exit $RC
