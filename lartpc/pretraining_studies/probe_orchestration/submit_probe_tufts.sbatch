#!/bin/bash
# One linear-probe job on the Tufts GPU partition. Submitted by
# launch_probe_sweep.py as:
#   sbatch submit_probe_tufts.sbatch <config.py> <weight.pth> <save_path> [extra --options tokens...]
#
# mkdir -p logs BEFORE the first sbatch (SLURM opens --output before the
# script runs; missing logs/ kills the job instantly with exit code 53).
#
#SBATCH --job-name=p05probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100          # PIN one arch for the whole sweep (PI decision
                                   # 2026-07-16): batch 64 fits 40G and 80G variants;
                                   # do NOT mix archs (L40S/H100) within a comparison.
#SBATCH --time=08:00:00
#SBATCH --exclude=pax007,pax050    # pax007 (2026-10-03/04): 5 probes died in <25 s with
                                   # "CUDA-capable device(s) is/are busy or unavailable"
                                   # (one bad GPU). pax050 (2026-10-05/06): probes take
                                   # 3-5 h instead of 2.3 and one hit the 8 h limit at
                                   # 500/6495 iters with Data 2.5 s/batch (starved CPU/IO).
#SBATCH --cpus-per-task=16         # probe configs use num_worker=14
#SBATCH --mem=48G
#SBATCH --output=logs/p05probe.%j.log
#SBATCH --error=logs/p05probe.%j.err

set -u

REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
# Probe checkpoints embed a full 787 MB copy of the frozen backbone (x3 per
# probe: epoch_1 / model_best / model_last) -- 456 GB filled wongjiradlabnu on
# 2026-10-06. After a successful probe we keep only the trained linear head
# (seg_head.*, ~42 KB) under HEAD_ROOT (other volume) + one line per head in
# HEAD_ROOT/extracted_heads.txt, then delete the big checkpoints.
HEAD_ROOT=${HEAD_ROOT:-/cluster/tufts/wongjiradlab/twongj01/probe_heads}
EXTRACT=${EXTRACT:-${REPO}/lartpc/pretraining_studies/probe_orchestration/extract_probe_head.py}

CONFIG=${1:?config}; WEIGHT=${2:?weight}; SAVE_PATH=${3:?save_path}; shift 3
# Expanded-label protocol probes (exp/probes_expanded/<run>/img<N>) keep their heads
# in a separate root: extract_probe_head.py keys heads by <run>/<img> only and would
# otherwise overwrite the precomplete-protocol head of the same snapshot (2026-10-23).
case "$SAVE_PATH" in exp/probes_expanded/*) HEAD_ROOT="${HEAD_ROOT}_expanded";; esac

module load modtree/deprecated
module load apptainer/1.2.4-suid

apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "cd ${REPO} && export PYTHONPATH=${REPO}:\$PYTHONPATH && exec python3 tools/train.py --config-file ${CONFIG} --num-gpus 1 --options weight=${WEIGHT} save_path=${SAVE_PATH} $*"
RC=$?
echo "probe exited rc=$RC"
if [ $RC -eq 0 ]; then
    apptainer exec --bind /cluster:/cluster "$CONTAINER" python3 "$EXTRACT" \
        --probe-dir "${REPO}/${SAVE_PATH}" --out-root "$HEAD_ROOT" --which best last
    XRC=$?
    echo "head extraction rc=$XRC"
    if [ $XRC -eq 0 ]; then
        rm -f "${REPO}/${SAVE_PATH}"/model/*.pth
        echo "probe checkpoints removed (heads kept in ${HEAD_ROOT}/$(basename $(dirname ${SAVE_PATH}))/$(basename ${SAVE_PATH}))"
    else
        echo "WARNING: head extraction failed; checkpoints LEFT IN PLACE for manual extraction"
    fi
    touch "${REPO}/${SAVE_PATH}/.done"
fi
exit $RC
