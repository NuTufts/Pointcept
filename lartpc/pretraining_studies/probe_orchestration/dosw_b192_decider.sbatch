#!/bin/bash
# DOS phase 4 batch-192 DECIDER (PI 2026-11-18: "run the horizon-at-192 test; if it passes, run the full C job on the 4 B200s").
# Waits for the cooled cd3 probe of P5E.Sc12.b192lr32m994dosw (batch 192, momentum 0.994 = x4 horizon in images, 4-GPU DDP),
# applies the pass criterion and, on PASS, launches the C run P5E.Sc1.b192lr16m994dosw on 4 B200 (two chain links, the second
# with --dependency=afternotok so it only runs if the first does not finish), then submits the cd9 / cd18 / cd36 cooldown
# branches as their epoch checkpoints appear. On FAIL / ABORT it launches nothing and writes the verdict.
# Criterion: final cooled cd3 probe mIoU >= 0.5770 = keeps at least half of the x4-horizon gain measured at batch 48
# (lr16m9985dosw.cd3 0.5798 vs the same batch-192 recipe at the step-clock momentum 0.976, b192lr32dosw.cd3 0.5736).
# Cancel this job (scancel) to withdraw the conditional launch.
#SBATCH --job-name=dosw_b192_decider
#SBATCH --partition=batch
#SBATCH --time=47:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/dosw_b192_decider.%j.log
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
PO=$REPO/lartpc/pretraining_studies/probe_orchestration
VERDICT=$PO/dosw_b192_decision.txt
MAIN=${MAIN_JOB:-7344029}; CD3=${CD3_JOB:-7344030}
THRESH=${THRESH:-0.5770}
PROBE_LOG=$REPO/exp/probes/P5E.Sc12.b192lr32m994dosw.cd3-mc_lm_416k_c12_b192lr32m994_dosw_cd3-s0/img001496448/train.log
CCELL=P5E.Sc1.b192lr16m994dosw
CCFG=configs/lartpc/p05/pretrain-sonata-p5e-sc1-b192lr16m994dosw-mc-lm-416k.py
CRUN=$REPO/sonata/p5e/${CCELL}-mc_lm_416k_c1_b192lr16m994_dosw-s0
GPUOPTS="--partition=blackwell --constraint=b200 --gres=gpu:4 --cpus-per-task=56 --mem=400G"   # 2026-11-18 18:30 fix: RESUME was appended to --mem (sbatch: Invalid --mem specification)
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
CONT=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
log() { echo "$(date +%FT%T) $*"; }
state() { sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | awk '{print $1}'; }
bad() { case "$1" in FAILED|CANCELLED*|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED) return 0;; esac; return 1; }

if [ -n "${L1:-}" ]; then   # BRANCHES_ONLY: --export=ALL,L1=<link1>,L2=<link2> -> only part 3
  log "branches-only mode for C links $L1 / $L2"
else
# ---- 1. wait for the cooled cd3 probe -------------------------------------------------------------------------------
log "waiting for the cd3 probe ($PROBE_LOG); main $MAIN cd3 $CD3; threshold $THRESH"
while :; do
  for j in $MAIN $CD3; do s=$(state $j); if bad "$s"; then log "ABORT: job $j is $s"; echo "$(date +%FT%T) ABORT job $j $s -> no C launch" | tee -a $VERDICT; exit 1; fi; done
  if [ -f "$PROBE_LOG" ] && [ "$(grep -c 'Val result' $PROBE_LOG)" -ge 64 ]; then break; fi
  sleep 300
done
MIOU=$(grep 'Val result' $PROBE_LOG | tail -1 | sed 's/.*allAcc \([0-9.]*\)\/.*/\1/')
log "cd3 probe final mIoU = $MIOU"
if ! awk -v m=$MIOU -v t=$THRESH 'BEGIN{exit !(m>=t)}'; then
  echo "$(date +%FT%T) FAIL/HOLD: P5E.Sc12.b192lr32m994dosw.cd3 probe $MIOU < $THRESH -> C run NOT launched (PI decides)" | tee -a $VERDICT; exit 0
fi
echo "$(date +%FT%T) PASS: P5E.Sc12.b192lr32m994dosw.cd3 probe $MIOU >= $THRESH -> launching $CCELL on 4 B200" | tee -a $VERDICT

# ---- 2. launch the C run (2 chain links) ---------------------------------------------------------------------------
cd $PO
L1=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=0 $GPUOPTS --job-name=p1g_${CCELL}_1 submit_pretrain_1gpu.sbatch $CCFG $CRUN num_worker=52)
L2=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=1 $GPUOPTS --dependency=afternotok:$L1 --job-name=p1g_${CCELL}_2 submit_pretrain_1gpu.sbatch $CCFG $CRUN num_worker=52)
echo "$(date +%FT%T) $CCELL link1 $L1 link2 $L2 (afternotok)" | tee -a $VERDICT
fi

# ---- 3. cooldown branches as the epoch checkpoints appear -----------------------------------------------------------
declare -A DONE; NSUB=0; declare -A HOURS=([cd9]=03:00:00 [cd18]=05:00:00 [cd36]=09:00:00); declare -A EP=([cd9]=9 [cd18]=18 [cd36]=36)
submit_branch() {  # tag, extra sbatch opts
  local tag=$1 extra=${2:-}; local cfg=configs/lartpc/p05/pretrain-sonata-p5e-sc1-b192lr16m994dosw-${tag}-mc-lm-416k.py
  local run=$REPO/$(grep "^save_path" $REPO/$cfg | cut -d'"' -f2); local w=$CRUN/model/epoch_${EP[$tag]}.pth
  local J=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=0 $GPUOPTS $extra --time=${HOURS[$tag]} --job-name=p1g_${CCELL}.${tag}_1 submit_pretrain_1gpu.sbatch $cfg $run resume=True weight=$w num_worker=52)
  apptainer exec --bind /cluster:/cluster $CONT python3 $PO/dump_run_config.py $REPO/$cfg $run resume=True weight=$w num_worker=52 >/dev/null 2>&1
  echo "$(date +%FT%T) $CCELL.$tag $J ${extra:-(checkpoint present)}" | tee -a $VERDICT; DONE[$tag]=1; NSUB=$((NSUB+1))
}
T0=$(date +%s)
while [ $NSUB -lt 3 ]; do
  for tag in cd9 cd18 cd36; do
    [ -n "${DONE[$tag]:-}" ] && continue
    if [ -f $CRUN/model/epoch_${EP[$tag]}.pth ]; then sleep 90; submit_branch $tag; fi
  done
  for j in $L1 $L2; do s=$(state $j); if bad "$s" && [ "$s" != TIMEOUT ] && [ -z "${DONE[fail_$j]:-}" ]; then log "WARNING: C link $j is $s"; DONE[fail_$j]=1; fi; done
  if [ $(( $(date +%s) - T0 )) -gt $((45*3600)) ]; then   # decider nearly out of time: hand the rest to SLURM dependencies
    for tag in cd9 cd18 cd36; do [ -z "${DONE[$tag]:-}" ] && submit_branch $tag "--dependency=afterany:$L1:$L2"; done
  fi
  sleep 300
done
log "all branches submitted"; cat $VERDICT
