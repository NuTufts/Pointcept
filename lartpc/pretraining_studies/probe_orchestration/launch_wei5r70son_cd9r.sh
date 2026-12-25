#!/bin/bash
# COOL-THEN-RESTART test (PI 2026-11-27): restart P5E.Sc12.lr32wei5r70son from its COOLED cd9 checkpoint (step 93,528).
# DRAFTED; run by hand when the PI calls the launch. One link: 62,352 steps at ~0.58 s/step on 4 GPUs = ~10 h.
#   RESUME=0 + weight=<cd9 branch>/model/model_last.pth (mid-epoch save at the cooled step: epoch 10, iter 6928)
set -eu
cd /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept/lartpc/pretraining_studies/probe_orchestration
CELL=P5E.Sc12.lr32wei5r70son.cd9r
CFG=configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32wei5r70son-cd9r-mc-lm-416k.py
RUN=sonata/p5e/P5E.Sc12.lr32wei5r70son.cd9r-mc_lm_416k_c12_lr32_wei5r70_son_cd9r-s0
SRC=sonata/p5e/P5E.Sc12.lr32wei5r70son.cd9-mc_lm_416k_c12_lr32_wei5r70_son_cd9-s0/model/model_last.pth
GPUOPTS="--partition=gpu,blackwell --constraint=h200|b200 --gres=gpu:4 --cpus-per-task=26 --mem=256G"
test -f ../../../$SRC
L1=$(sbatch --parsable --export=ALL,NGPU=4,RESUME=0 $GPUOPTS --time=14:00:00 --job-name=p1g_${CELL}_1 \
     submit_pretrain_1gpu.sbatch $CFG $RUN resume=True weight=$SRC num_worker=24)
echo "$(date +%FT%T) $CELL link1 $L1" | tee -a son_cells_launched_2026-11-25.txt
