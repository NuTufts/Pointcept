#!/bin/bash
# Queue the standard read-outs of a finished DOS C-run branch (PI 2026-11-20): held-out loss + by-class prototype tables for
# every snapshot, and a 12-event similarity-map extraction (parent at the matched epoch + the branch snapshots) for the
# zero-shot clustering / silhouette. Usage: bash branch_readouts.sh <tag> <parent_matched_epoch> [<parent_teacher_epoch>]
set -u
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept; cd $REPO/lartpc/pretraining_studies/probe_orchestration
TAG=$1; PEP=$2; TEP=${3:-}
CCELL=P5E.Sc1.b192lr16m994dosw; P=sonata/p5e/${CCELL}-mc_lm_416k_c1_b192lr16m994_dosw-s0
R=$(ls -d $REPO/sonata/p5e/${CCELL}.${TAG}-* | head -1); R=${R#$REPO/}
VAL=$REPO/lartpc/filelists/h5list_v3_mc_only_val_tufts.txt
F=cmds_readout_${TAG}_$(date +%F).txt; : > $F
M="--model 'DOS ep${PEP} (parent, matched)=$P:model/epoch_${PEP}.pth'"
[ -n "$TEP" ] && M="--model 'DOS ep${TEP} (parent)=$P:model/epoch_${TEP}.pth' $M"
for s in $(ls $REPO/$R/snapshot/snapshot_iter*_img*.pth | sort); do
  b=$(basename $s); img=$(echo $b | sed 's/.*_img\([0-9]*\).pth/\1/')
  echo "lartpc/pretraining_studies/probe_orchestration/pretext_val_loss.py --run-dir $R --weight snapshot/$b --lists val=$VAL --out $R/pretext_loss_asis_seed0_img${img}.json" >> $F
  echo "lartpc/pretraining_studies/probe_orchestration/pretext_loss_by_class.py --run-dir $R --weight snapshot/$b" >> $F
  M="$M --model '${TAG} $(python3 -c "print(f'{$img/1e6:.2f}M')")=$R:snapshot/$b'"
done
for e in 0 1 2 3 4 5 6 7 8 9 10 11; do
  echo "tools/viz/visualize_sonata_similarity.py extract --entry $e --out exp/probes/analysis/simvis/ev${e}_${TAG}.npz $M" >> $F
done
N=$(($(wc -l < $F) - 1))
J=$(sbatch --parsable --array=0-$N --job-name=ro_${TAG} --time=0:40:00 analysis_gpu.sbatch --cmdfile $F)
echo "$(date +%FT%T) readouts $TAG $J ($F, $((N + 1)) jobs)" | tee -a gram_branches_launched.txt
