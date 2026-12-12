#!/bin/bash
# ONE-GPU pretraining link on EITHER the Tufts `gpu` (H200) or `blackwell` (B200) partition,
# whichever frees first, in the cu128 container (PI 2026-11-07: reduce queue wait for S-width
# scans).  The configs' batch_size (48) is the TOTAL batch, so one GPU takes the whole batch
# and the Sinkhorn assignment is numerically the same problem as 4 x 12 (B200 repeat of S at
# C: epoch-1 loss 5.9222 vs 5.9220).  S at batch 48 peaks ~51 GB (fits H200 141 GB / B200 192 GB).
# Measured: 1.40 s/iter on one B200 (C/12 S = 25,980 steps ~ 10 h); one H200 is slower (~2x).
# Chain links: RESUME=0 on the first, resume from model_last.pth on the rest (same semantics as
# submit_pretrain_tufts.sbatch).  Job-name prefix p1g_ (NOT p05_): the pacer counts p05_ links
# as 4-GPU cells; p1g_ jobs are counted by their real gres (1) as other_gpus.
#   sbatch --export=ALL,RESUME=0 --job-name=p1g_<cell>_1 submit_pretrain_1gpu.sbatch <config> <run dir>
#SBATCH --job-name=p1g
#SBATCH --partition=gpu,blackwell
#SBATCH --constraint="h200|b200"
#SBATCH --gres=gpu:1
#SBATCH --time=47:30:00
#SBATCH --cpus-per-task=26         # num_worker=24 in the P05 configs
#SBATCH --mem=256G
#SBATCH --output=logs/p1g.%j.log
#SBATCH --error=logs/p1g.%j.err
set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif}
NGPU=${NGPU:-1}
TRAIN_LIST=${TRAIN_LIST:-lartpc/filelists/h5list_v3_mc_only_train_tufts.txt}
VAL_LIST=${VAL_LIST:-lartpc/filelists/h5list_v3_mc_only_val_tufts.txt}
CONFIG=${1:?config}; RUN_DIR=${2:?run dir (save_path)}; shift 2
if [ "${RESUME:-1}" = "1" ]; then RESUME_OPTS="resume=True weight=${RUN_DIR}/model/model_last.pth"; else RESUME_OPTS=""; fi
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) host $(hostname) partition ${SLURM_JOB_PARTITION:-?} container $CONTAINER ngpu $NGPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# GPU memory sampler (every 5 min) -> logs/p1g.<jobid>.mem
( while true; do echo "$(date +%FT%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 300; done ) > logs/p1g.${SLURM_JOB_ID}.mem 2>&1 &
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
