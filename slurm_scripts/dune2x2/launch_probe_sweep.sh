#!/bin/bash
# Submit sem8 linear probes for every snapshot of a 2x2 pretraining run that has no probe yet, plus a random-init control.
#   bash slurm_scripts/dune2x2/launch_probe_sweep.sh <run_dir> [config] [--dry-run]
# PROBE_ARCH=b200 (env) runs the probes on single B200s (blackwell partition) instead of A100s.
# PROBE_SB="<extra sbatch args>" (env), e.g. PROBE_SB="--constraint=a100|h200". NO_EPOCH=1 skips model/epoch_*.pth.
# Safe to rerun as snapshots appear: skips save paths that already exist.
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
RUN=${1:?run_dir e.g. exp/dune2x2/p1_sonata_s_wei5r70m4u2son_b256}
CFG=${2:-configs/dune2x2/sonata_pretrain/probes/linearprobe-sonata-2x2-s-sem8.py}
DRY=${3:-}
cd $REPO; mkdir -p logs
SB="${PROBE_SB:-}"; [ "${PROBE_ARCH:-a100}" = "b200" ] && SB="--partition=blackwell --constraint=b200 --export=ALL,PROBE_ARCH=b200"
NAME=$(basename $RUN); PROBE=$(basename $CFG .py | sed 's/^linearprobe-sonata-2x2-//')
OUT=exp/dune2x2/probes/${NAME}.${PROBE}  # wandb run name = <run>.<probe>/<snapshot>
sub () {  # weight save
  [ -e "$2" ] && { echo "skip $2"; return; }
  echo "submit $2"; [ "$DRY" = "--dry-run" ] && return
  mkdir -p "$2"; sbatch --job-name="2x2pr_$(basename $2)" $SB slurm_scripts/dune2x2/submit_probe.sbatch $CFG "$1" "$2"
}
sub None $OUT/random_init
# weights-only snapshots (log-spaced) + the final epoch only: epoch_N.pth duplicates snapshots at the same steps
LAST=$(ls $RUN/model/epoch_*.pth 2>/dev/null | sort -V | tail -1); [ "${NO_EPOCH:-0}" = "1" ] && LAST=""
for s in $RUN/snapshot/snapshot_iter*_img*.pth $LAST; do
  [ -f "$s" ] || continue
  b=$(basename $s .pth); b=${b#snapshot_}
  sub $REPO/$s $OUT/$b
done
