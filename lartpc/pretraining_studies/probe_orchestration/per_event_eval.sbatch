#!/bin/bash
# Per-event val counts for one or more finished probes (bootstrap-CI input).
#   sbatch per_event_eval.sbatch exp/probes/<run>/img<N> [more probe dirs...]
# Env: SEED (default 0), HEADS (default "best last"), NUM_WORKERS (default 12),
#      HEAD_ROOT (default probe_heads; expanded-protocol probes: .../probe_heads_expanded)
#SBATCH --job-name=probe_pev
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --exclude=pax007,pax050
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=14
#SBATCH --mem=48G
#SBATCH --output=logs/probe_pev.%j.log
set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
TOOL=${REPO}/lartpc/pretraining_studies/probe_orchestration/probe_per_event_eval.py
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
RC=0
for PD in "$@"; do
    echo "=== $PD  $(date)"
    apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c \
      "cd ${REPO} && export PYTHONPATH=${REPO}:\$PYTHONPATH && python3 ${TOOL} --probe-dir ${PD} --seed ${SEED:-0} --heads ${HEADS:-best last} --num-workers ${NUM_WORKERS:-12} ${HEAD_ROOT:+--head-root $HEAD_ROOT}" || RC=1
done
echo "all done rc=$RC $(date)"; exit $RC
