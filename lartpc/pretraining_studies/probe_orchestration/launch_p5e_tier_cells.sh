#!/bin/bash
# Launch P5E compute-tier cells (C/36 = 1 epoch, C/12 = 3 epochs of the
# 416k MC+LArMatch list; label_version asis like the C/4 cells; see gen_p05_configs.py
# "Compute tiers below C/4", 2026-10-20) as FRESH 4xH200 runs submitted ON
# HOLD, so the GPU pacer releases them in pacer.conf CHAINS order.
#
#   ./launch_p5e_tier_cells.sh P5E.Sc36.lr8 P5E.Sc36.lr16 ...   # explicit cells
#   ./launch_p5e_tier_cells.sh Sc36            # every cell whose id starts with P5E.Sc36
#   ./launch_p5e_tier_cells.sh --list          # cells known to the generator
#   DRY_RUN=1 ./launch_p5e_tier_cells.sh ...   # print only
#
# Cell -> config / run dir comes from `gen_p05_configs.py --tier-cells`, so
# nothing here needs editing when the generator gains cells. One 24 h link
# per cell by default (C/36: S/M ~2 h, L ~5 h; C/12: S ~5 h, M ~6 h, L ~8 h
# on 4xH200); N_LINKS=n adds afterany resume links (a no-op link still
# occupies a chain slot for a few minutes while the pacer cycles).
# Full-C tier (c1, 36 epochs; 2026-10-27): links default by width unless
# N_LINKS is set -- S 3 (~60 h), M 4 (~70 h), L 5 (~98 h), XL 9 (~191 h at
# the smoke-tested 2.21 s/iter, peak 55 GB/GPU); a finished cell's leftover PD links must be
# scancel'd together (they count as an active chain for the pacer).
# NOTE prefix matching: "Lc1" also matches Lc12 cells -- use "Lc1." for the
# full-C tier, e.g. ./launch_p5e_tier_cells.sh Sc1. XLc1.lr8
set -eu
cd "$(dirname "$0")"
FL=lartpc/filelists
EXCLUDE=${EXCLUDE:-pax009}
N_LINKS_SET=${N_LINKS:-}; N_LINKS=${N_LINKS:-1}
DRY_RUN=${DRY_RUN:-0}
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
GEN=$REPO/lartpc/pretraining_studies/gen_p05_configs.py

declare -A CFG RUN; ORDER=()
while IFS=, read -r cell run_id fname; do
    CFG[$cell]=$fname; RUN[$cell]=sonata/p5e/$run_id; ORDER+=("$cell")
done < <(python3 "$GEN" --tier-cells)

[ $# -eq 0 ] && { echo "usage: $0 [--list] <cell|prefix> ..."; exit 1; }
if [ "$1" = "--list" ]; then printf '%s\n' "${ORDER[@]}"; exit 0; fi

CELLS=()
for arg in "$@"; do
    if [ -n "${CFG[$arg]:-}" ]; then CELLS+=("$arg"); continue; fi
    found=0
    for c in "${ORDER[@]}"; do
        case "$c" in "P5E.${arg}"*|"${arg}"*) CELLS+=("$c"); found=1;; esac
    done
    [ "$found" = 1 ] || { echo "unknown cell/prefix: $arg (see --list)"; exit 1; }
done

mkdir -p logs
for CELL in "${CELLS[@]}"; do
    CONFIG=configs/lartpc/p05/${CFG[$CELL]}; RUNDIR=${RUN[$CELL]}
    [ -e "$REPO/$CONFIG" ] || { echo "MISSING $CONFIG (run gen_p05_configs.py)"; exit 1; }
    # Train list = the config's list mapped to its Tufts remap (2026-11-05: the
    # unique-event scan cells use the 103,920 / 25,980 truncated lists).
    TL=$(grep -oE "h5list_v3_mc_only_train[^'\"]*\.txt" "$REPO/$CONFIG" | head -1)
    [ -n "$TL" ] || { echo "$CELL: no mc_only_train list in $CONFIG"; exit 1; }
    TL="${FL}/${TL%.txt}_tufts.txt"
    [ -e "$REPO/$TL" ] || { echo "$CELL: missing remapped list $TL"; exit 1; }
    EXP="ALL,TRAIN_LIST=${TL},VAL_LIST=${FL}/h5list_v3_mc_only_val_tufts.txt"
    [ -e "$REPO/$RUNDIR/model/model_last.pth" ] && { echo "$CELL: $RUNDIR already has a checkpoint -- resume it instead"; exit 1; }
    if squeue -u "$USER" -h -o "%j" | grep -q "^p05_${CELL}_"; then echo "$CELL: already queued"; continue; fi
    LINKS=$N_LINKS
    if [ -z "${N_LINKS_SET:-}" ] && [[ "$CELL" == *c1.* ]]; then
        case "$CELL" in P5E.S*) LINKS=3;; P5E.M*) LINKS=4;; P5E.L*) LINKS=5;; P5E.XL*) LINKS=9;; esac
    fi
    DEP=""; CHAIN=""
    for i in $(seq 1 "$LINKS"); do
        if [ "$i" = 1 ]; then E="$EXP,RESUME=0"; HOLD="--hold"; else E="$EXP"; HOLD=""; fi
        if [ "$DRY_RUN" = "1" ]; then
            echo "[dry-run] sbatch $HOLD --export=$E --exclude=$EXCLUDE --job-name=p05_${CELL}_${i} $DEP submit_pretrain_tufts.sbatch $CONFIG $RUNDIR"; continue
        fi
        JID=$(sbatch --parsable $HOLD --export="$E" --exclude="$EXCLUDE" \
            --job-name="p05_${CELL}_${i}" $DEP submit_pretrain_tufts.sbatch "$CONFIG" "$RUNDIR")
        CHAIN="${CHAIN:+$CHAIN -> }$JID"; DEP="--dependency=afterany:$JID"
    done
    [ "$DRY_RUN" = "1" ] || { echo "$CELL: $CHAIN (head on hold; pacer releases it)"; \
        echo "$(basename "$RUNDIR"),$CONFIG,,${CHAIN%% *},held,$(date -Is),$RUNDIR,fresh compute-tier cell (links $CHAIN)" >> "$REPO/exp/registry_tufts.csv"; }
done
