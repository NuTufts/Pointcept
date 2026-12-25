#!/bin/bash
# FULL-C CONTINUATION of P5E.Sc12.lr32wei5r70son (PI 2026-11-26). DRAFTED; run by hand when the PI calls the launch.
#   link 1: resume from model/epoch_3.pth under the e36 config (RESUME=0 + weight=...), 4 x H200|B200, 47.5 h
#   link 2: afterany link 1, resumes from model_last.pth (RESUME=1); --kill-on-invalid-dep so it never lingers
#   branch watcher: submits cd9 / cd18 / cd36 as each epoch_N.pth appears (20 % cooldowns: 15,588 / 31,176 / 62,352 steps)
set -eu
cd /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept/lartpc/pretraining_studies/probe_orchestration
CELL=P5E.Sc12.lr32wei5r70son
CFG=configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32wei5r70son-e36-mc-lm-416k.py
RUN=sonata/p5e/P5E.Sc12.lr32wei5r70son-mc_lm_416k_c12_lr32_wei5r70_son-s0
GPUOPTS="--partition=gpu,blackwell --constraint=h200|b200 --gres=gpu:4 --cpus-per-task=26 --mem=256G"
test -f ../../../$RUN/model/epoch_3.pth
L1=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=0 $GPUOPTS --time=47:30:00 --job-name=p1g_${CELL}_e36_1 \
     submit_pretrain_1gpu.sbatch $CFG $RUN resume=True weight=$RUN/model/epoch_3.pth num_worker=24)
L2=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=1 $GPUOPTS --time=47:30:00 --dependency=afterany:$L1 --kill-on-invalid-dep=yes \
     --job-name=p1g_${CELL}_e36_2 submit_pretrain_1gpu.sbatch $CFG $RUN num_worker=24)
W=$(sbatch --parsable --export=ALL,CELL=$CELL,CFGBASE=pretrain-sonata-p5e-sc12-lr32wei5r70son,BRANCHES="cd9:9:08:00:00 cd18:18:12:00:00 cd36:36:20:00:00",LINKS="$L1 $L2" \
     dosw_branch_watcher.sbatch)
echo "$(date +%FT%T) $CELL e36 link1 $L1 link2 $L2 watcher $W" | tee -a son_cells_launched_2026-11-25.txt
