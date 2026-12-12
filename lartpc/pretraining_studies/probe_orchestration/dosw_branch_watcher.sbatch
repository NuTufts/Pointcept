#!/bin/bash
# Generic cooldown-BRANCH watcher for a DOS WSD stable cell (generalises part 3 of dosw_b192_decider.sbatch; 2026-11-21).
# Submits each <tag> branch (4-GPU DDP, RESUME=0, resume=True weight=<run>/model/epoch_<E>.pth) as soon as that epoch
# checkpoint appears, then writes <run dir>/config.py for the analysis scripts. Required --export variables:
#   CELL=P5E.Sc12.b192lr32m994i5r70dosw   CFGBASE=pretrain-sonata-p5e-sc12-b192lr32m994i5r70dosw   (configs/lartpc/p05/<CFGBASE>[-<tag>]-mc-lm-416k.py)
#   BRANCHES="cd1:1:01:00:00 cd3:3:02:00:00"   (tag:epoch:walltime)   LINKS="<jobid> [<jobid>]" (the cell's chain links; a failed link is only warned about)
#   sbatch --export=ALL,CELL=...,CFGBASE=...,BRANCHES="...",LINKS="..." dosw_branch_watcher.sbatch
#SBATCH --job-name=dosw_branch_watcher
#SBATCH --partition=batch
#SBATCH --time=47:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/dosw_branch_watcher.%j.log
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
PO=$REPO/lartpc/pretraining_studies/probe_orchestration
LOGF=$PO/gram_branches_launched.txt
CRUN=$REPO/$(grep "^save_path" $REPO/configs/lartpc/p05/${CFGBASE}-mc-lm-416k.py | cut -d'"' -f2)
GPUOPTS="--partition=gpu,blackwell --constraint=h200|b200 --gres=gpu:4 --cpus-per-task=56 --mem=400G"
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
CONT=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
log() { echo "$(date +%FT%T) $*"; }
state() { sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | awk '{print $1}'; }
bad() { case "$1" in FAILED|CANCELLED*|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED) return 0;; esac; return 1; }
log "watching $CELL ($CRUN) links $LINKS branches $BRANCHES"
cd $PO
declare -A DONE; NSUB=0; NB=$(echo $BRANCHES | wc -w); T0=$(date +%s)
submit_branch() {  # tag epoch hours [extra sbatch opts]
  local tag=$1 ep=$2 hours=$3 extra=${4:-}; local cfg=configs/lartpc/p05/${CFGBASE}-${tag}-mc-lm-416k.py
  local run=$REPO/$(grep "^save_path" $REPO/$cfg | cut -d'"' -f2); local w=$CRUN/model/epoch_${ep}.pth
  local J=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=0 $GPUOPTS $extra --time=$hours --job-name=p1g_${CELL}.${tag}_1 submit_pretrain_1gpu.sbatch $cfg $run resume=True weight=$w num_worker=52)
  apptainer exec --bind /cluster:/cluster $CONT python3 $PO/dump_run_config.py $REPO/$cfg $run resume=True weight=$w num_worker=52 >/dev/null 2>&1
  echo "$(date +%FT%T) $CELL.$tag $J ${extra:-(checkpoint present)}" | tee -a $LOGF; DONE[$tag]=1; NSUB=$((NSUB+1))
}
while [ $NSUB -lt $NB ]; do
  for b in $BRANCHES; do
    IFS=: read tag ep h m s <<<"$b"; hours="$h:$m:$s"
    [ -n "${DONE[$tag]:-}" ] && continue
    if [ -f $CRUN/model/epoch_${ep}.pth ]; then sleep 90; submit_branch $tag $ep $hours; fi
  done
  for j in $LINKS; do st=$(state $j); if bad "$st" && [ "$st" != TIMEOUT ] && [ -z "${DONE[fail_$j]:-}" ]; then log "WARNING: link $j is $st"; DONE[fail_$j]=1; fi; done
  if [ $(( $(date +%s) - T0 )) -gt $((45*3600)) ]; then   # nearly out of time: hand the rest to SLURM dependencies
    deps=$(echo $LINKS | tr ' ' ':'); for b in $BRANCHES; do IFS=: read tag ep h m s <<<"$b"; [ -z "${DONE[$tag]:-}" ] && submit_branch $tag $ep "$h:$m:$s" "--dependency=afterany:$deps"; done
  fi
  sleep 300
done
log "all $NB branches submitted"
