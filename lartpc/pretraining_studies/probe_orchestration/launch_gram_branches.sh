#!/bin/bash
# Gram-anchoring branches of the DOS C run (PI 2026-11-20). DRY RUN by default (prints the sbatch lines);
#   GO=1 bash launch_gram_branches.sh [tags...]        submits (default tags: g5f g5r g10f g10r g5f30; restoration: r36t5 r36t10 r18t5 r36t5w30)
# Each branch: 4 GPUs (H200 or B200, DDP, total batch 192 = the parent's recipe), 2 epochs ~2.2 h (1.48 s/step
# x 4,330 steps + ~17 % for the Gram teacher), resume=True weight=<C run>/model/epoch_<5|10>.pth, RESUME=0 so the
# launcher adds no model_last resume; dump_run_config.py writes <run dir>/config.py for the analysis scripts.
# QOS: 4 GPUs per branch under the 12-GPU cap (shared with the C run / cd18 / cd36 / probes): SLURM queues the rest;
# pacer.conf MAX_PROBE already 3. Read-outs: probes on snapshot/*.pth (ladder), pretext_loss_by_class.py (effP, I/H).
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
PO=$REPO/lartpc/pretraining_studies/probe_orchestration
CCELL=P5E.Sc1.b192lr16m994dosw
CRUN=$REPO/sonata/p5e/${CCELL}-mc_lm_416k_c1_b192lr16m994_dosw-s0
GPUOPTS="--partition=gpu,blackwell --constraint=h200|b200 --gres=gpu:4 --cpus-per-task=56 --mem=400G --time=03:30:00"
CONT=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
declare -A EP=([g5f]=5 [g5r]=5 [g5f30]=5 [g10f]=10 [g10r]=10 [r36t5]=36 [r36t10]=36 [r36t5w30]=36 [r18t5]=18 [k5w01]=5 [k5w03]=5 [k5w01x10]=5 [m5a05]=5 [m5a1]=5 [m13a1]=13 [z5a1]=5 [z13a1]=13 [pk5w01]=5 [pk13w01]=13 [pk13w1]=13 [pd13h9w02]=13 [pd13h9w1]=13 [pd13h9w02f]=13)   # k* = KoLeo, m* = mixed-target branches (PI 2026-11-20)   # r* = restoration branches (late model, early Gram teacher)
TAGS=${*:-g5f g5r g10f g10r g5f30}
cd $PO
for tag in $TAGS; do
  cfg=configs/lartpc/p05/pretrain-sonata-p5e-sc1-b192lr16m994dosw-${tag}-mc-lm-416k.py
  run=$REPO/$(grep "^save_path" $REPO/$cfg | cut -d'"' -f2); w=$CRUN/model/epoch_${EP[$tag]}.pth
  [ -f "$w" ] || { echo "missing $w"; exit 1; }
  CMD="sbatch --parsable --export=ALL,NGPU=4,RESUME=0 $GPUOPTS --job-name=p1g_${CCELL}.${tag}_1 submit_pretrain_1gpu.sbatch $cfg $run resume=True weight=$w num_worker=52"
  if [ "${GO:-0}" = "1" ]; then
    J=$($CMD); echo "$(date +%FT%T) $CCELL.$tag $J" | tee -a $PO/gram_branches_launched.txt
    module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid 2>/dev/null
    apptainer exec --bind /cluster:/cluster $CONT python3 $PO/dump_run_config.py $REPO/$cfg $run resume=True weight=$w num_worker=52 >/dev/null 2>&1
  else
    echo "DRY: $CMD"
  fi
done
