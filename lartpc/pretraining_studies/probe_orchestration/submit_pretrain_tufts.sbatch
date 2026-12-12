#!/bin/bash
# Resume one P05 pretraining run on Tufts GPUs (handoff P3). Usage:
#   cd lartpc/pretraining_studies/probe_orchestration && mkdir -p logs
#   sbatch submit_pretrain_tufts.sbatch <config.py> <run_dir> [extra --options tokens...]
# e.g.
#   sbatch submit_pretrain_tufts.sbatch \
#       configs/lartpc/p05/pretrain-sonata-p5b3-mix-larmatch-detsym.py \
#       sonata/p5b/P5B.3-mix_larmatch-s0
#
# Targets 4 GPUs of an H200 node: batch 48 total = 12/GPU, the SAME global
# batch/LR schedule as the Isambard GH200 runs (96 GB there, 141 GB here).
# Filelist paths are overridden to the verified *_tufts.txt remaps.
# model_last.pth is written every 50 iters, so chained resubmission
# (sbatch --dependency=afterany:<prev>) resumes cleanly after TIMEOUT.
# Expect the known ~50-iteration replay seam in the logs at each resume.
#
#SBATCH --job-name=p05resume
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --constraint=h200
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=26         # num_worker=24 in the P05 configs
#SBATCH --mem=256G
#SBATCH --output=logs/p05resume.%j.log
#SBATCH --error=logs/p05resume.%j.err

set -u

REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
# Tufts-remapped filelists replacing the configs' Isambard paths. Defaults
# fit the P5B mixture family; override for other families at submit time:
#   sbatch --export=ALL,TRAIN_LIST=lartpc/filelists/h5list_v3_mc_only_train_tufts.txt,VAL_LIST=lartpc/filelists/h5list_v3_mc_only_val_tufts.txt ...
TRAIN_LIST=${TRAIN_LIST:-lartpc/filelists/h5list_v3_mix1to1_train_tufts.txt}
VAL_LIST=${VAL_LIST:-lartpc/filelists/h5list_v3_combined_val_tufts.txt}

CONFIG=${1:?config}; RUN_DIR=${2:?run dir (save_path)}; shift 2
# RESUME=0 starts a FRESH run in RUN_DIR (e.g. the expanded-protocol
# supervised ceiling); default resumes from RUN_DIR/model/model_last.pth.
if [ "${RESUME:-1}" = "1" ]; then
    RESUME_OPTS="resume=True weight=${RUN_DIR}/model/model_last.pth"
else
    RESUME_OPTS=""
fi

module load modtree/deprecated
module load apptainer/1.2.4-suid

# wandb: GPU compute nodes have outbound internet (verified 2026-08-02 from
# pax010) and ~/.netrc carries the api.wandb.ai login, so default ONLINE.
# Override with WANDB_MODE=offline in the environment if the network is out;
# offline runs land in <run_dir>/wandb/offline-run-* and can be pushed with
# `wandb sync --append <dir>` from any node.
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-online}
exec python3 tools/train.py --config-file ${CONFIG} --num-gpus 4 --options \
    save_path=${RUN_DIR} \
    ${RESUME_OPTS} \
    data.train.data_list_file=${REPO}/${TRAIN_LIST} \
    data.val.data_list_file=${REPO}/${VAL_LIST} \
    $*
"
RC=$?
echo \"pretrain exited rc=$RC\"
exit $RC
