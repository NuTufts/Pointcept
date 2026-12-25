#!/bin/bash
# CPU watcher for the P2 ablations: resumes a run that stopped before step 35,400 (runs launched while the stop was
# 17,700) and submits sem8 probes for new snapshots (matching probe config; epoch checkpoints skipped).
#   sbatch slurm_scripts/dune2x2/watch_p2_ablations.sbatch
#SBATCH --job-name=2x2_p2_watch
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=1-12:00:00
#SBATCH --output=logs/2x2_p2_watch.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept; cd $REPO
P=configs/dune2x2/sonata_pretrain/probes
ABL=${ABL:-"seed1 grid044 mask3 mask8 prompt contained4"}
while true; do
  all_done=1
  for a in $ABL; do
    R=exp/dune2x2/p2_ablation_$a
    case $a in grid044) PC=$P/linearprobe-sonata-2x2-s-sem8-grid044.py;; prompt) PC=$P/linearprobe-sonata-2x2-s-sem8-prompt.py;; *) PC=$P/linearprobe-sonata-2x2-s-sem8.py;; esac
    running=$(squeue -u $USER -h -n 2x2_abl_$a | wc -l)
    if [ ! -f $R/snapshot/snapshot_iter0035400_img9062400.pth ]; then
      all_done=0
      if [ $running -eq 0 ] && [ -f $R/model/model_last.pth ]; then
        echo "$(date +%T) resume $a"; sbatch --job-name=2x2_abl_$a --partition=gpu --constraint="h200|a100-80G" \
          slurm_scripts/dune2x2/submit_pretrain_ablation.sbatch configs/dune2x2/sonata_pretrain/ablation-sonata-2x2-s-$a.py $R
      fi
    fi
    [ -d $R/snapshot ] && NO_EPOCH=1 PROBE_SB="--constraint=a100|h200" bash slurm_scripts/dune2x2/launch_probe_sweep.sh $R $PC | grep -v skip
  done
  [ $all_done -eq 1 ] && { echo "$(date +%T) all ablations reached step 35400"; break; }
  sleep 300
done
