#!/bin/bash
# Hand submission of one probe to a B200 (PI 2026-12-03): cu128 container, flash_attn backend (cross-checked against
# A100 + xformers on 2026-12-03: identical mIoU). usage: sub_probe_b200.sh <run_id> <probe_cfg> <images> [extra sbatch args]
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
CU=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
TOK="epoch=1 eval_epoch=1 optimizer.lr=0.001 scheduler.max_lr=[0.001] data.train.label_version=precomplete data.val.label_version=precomplete model.backbone.backbone.mup_base_head_dim=8 model.backbone.backbone.flash_backend=flash_attn"
[ -n "${EXTRA_OPTS:-}" ] && TOK="$TOK $EXTRA_OPTS"   # e.g. EXTRA_OPTS="model.backbone.head_num_prototypes=32768"
cd $REPO/lartpc/pretraining_studies/probe_orchestration || exit 1
R=$1; CFG=$2; img=$3; shift 3
snap=$(ls $REPO/sonata/p5e/$R/snapshot/snapshot_iter*_img${img}.pth 2>/dev/null) || { echo "no snapshot $img"; exit 1; }
[ -f $REPO/$CFG ] || { echo "no config"; exit 1; }
save=exp/probes/$R/img$(printf %09d $img); [ -e $REPO/$save/.submitted ] && { echo "already submitted $img"; exit 0; }
mkdir -p $REPO/$save
j=$(sbatch --parsable --partition=blackwell --constraint=b200 --export=ALL,CONTAINER=$CU "$@" --job-name=probe_${R%%-*}_$((img/1000))k submit_probe_tufts.sbatch $CFG $snap $save $TOK) || exit 1
printf "%s\n%s\n%s\n%s\n" "$j" "$snap" "$CFG" "$TOK (B200, cu128, flash_attn; PI 2026-12-03)" > $REPO/$save/.submitted; echo "$img $j"
