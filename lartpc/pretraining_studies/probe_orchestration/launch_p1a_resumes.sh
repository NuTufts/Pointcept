#!/bin/bash
# Resume the remaining P1A cells + the last P5B mixture on Tufts H200s.
# Companion to launch_p5e_resumes.sh (which finished the P5E grid); same
# mechanics, but each cell here needs a DIFFERENT filelist pair, so the
# train/val overrides are per-cell.
#
#   ./launch_p1a_resumes.sh                 # all four cells
#   ./launch_p1a_resumes.sh P1A.3 P1A.4     # or a subset (GPU-availability driven)
#   ./launch_p1a_resumes.sh --avail         # show free H200 GPUs, launch nothing
#
# Env knobs: N_LINKS (default 2), EXCLUDE (default pax009 -- flaky GPU,
# see STATUS_AND_HANDOFF.md 3b node note), DRY_RUN=1 to print only.
#
# Each cell: N_LINKS chained 48h jobs (afterany) through
# submit_pretrain_tufts.sbatch -> 4 GPUs of one H200 node, batch 48 =
# 12/GPU (locked P05 budget). Remaining budget per cell at 2026-08-26 is
# 7.5-8.3M images ~= 80-87 h at the measured 26.5 img/s, so two 48 h links
# cover it; a spare link exits in ~1 min if the run is already done.
#
# Cells (remaining epochs -> node-days):
#   P1A.3  extbnb_full       17/36  ~3.4   core P1A table, data-only anchor
#   P1A.4  extbnb_larmatch   16/36  ~3.6   core P1A table, pairs with P5B.3
#   P1A.4b mc_larmatch       18/36  ~3.3   pure-domain isolation vs P1A.4
#   P5B.2  mix_clean          9/18  ~3.3   third mixture recipe
set -eu

cd "$(dirname "$0")"
FL=lartpc/filelists
EXCLUDE=${EXCLUDE:-pax009}
N_LINKS=${N_LINKS:-2}
DRY_RUN=${DRY_RUN:-0}

if [ "${1:-}" = "--avail" ]; then
    echo "H200 GPU availability (4 free = one cell can start now):"
    for nd in $(sinfo -h -p gpu -o "%n %f" | awk '/h200/{print $1}' | sort -u); do
        state=$(sinfo -h -n "$nd" -o "%t" | head -1)
        used=$(squeue -h -t RUNNING -w "$nd" -o "%b" | grep -oE '[0-9]+$' | paste -sd+ | bc)
        used=${used:-0}
        printf "  %-8s state=%-6s used=%s/8  free=%s\n" "$nd" "$state" "$used" "$((8-used))"
    done
    exit 0
fi

# cell -> config, run dir, train list, val list, extra --options tokens
declare -A CFG RUN TRAIN VAL EXTRA
CFG[P1A.3]=pretrain-sonata-p1a3-extbnb-full-detsym
RUN[P1A.3]=sonata/p1a/P1A.3-extbnb_full-s0
TRAIN[P1A.3]=h5list_v3_extbnb_only_train_415680_tufts.txt
VAL[P1A.3]=h5list_v3_extbnb_only_val_tufts.txt

CFG[P1A.4]=pretrain-sonata-p1a4-extbnb-larmatch-detsym
RUN[P1A.4]=sonata/p1a/P1A.4-extbnb_larmatch-s0
TRAIN[P1A.4]=h5list_v3_extbnb_only_train_415680_tufts.txt
VAL[P1A.4]=h5list_v3_extbnb_only_val_tufts.txt

CFG[P1A.4b]=pretrain-sonata-p1a4b-mc-larmatch-detsym
RUN[P1A.4b]=sonata/p1a/P1A.4b-mc_larmatch-s0
TRAIN[P1A.4b]=h5list_v3_mc_only_train_tufts.txt
VAL[P1A.4b]=h5list_v3_mc_only_val_tufts.txt

CFG[P5B.2]=pretrain-sonata-p5b2-mix-clean-detsym
RUN[P5B.2]=sonata/p5b/P5B.2-mix_clean-s0
TRAIN[P5B.2]=h5list_v3_mix1to1_train_tufts.txt
VAL[P5B.2]=h5list_v3_combined_val_tufts.txt
# P5B.2's MC half is true_points_only (hasmatch): since 2026-08-19 the shared
# MC tree is a MIXTURE of pre/post A2-expansion files (STATUS_AND_HANDOFF.md
# 3c-bis), so pin the pre-expansion definition the first 9 epochs trained on.
# (EXTBNB files have no truth keys -> the option is a no-op there.)
EXTRA[P5B.2]="data.train.label_version=precomplete data.val.label_version=precomplete"

CELLS=("$@")
[ ${#CELLS[@]} -eq 0 ] && CELLS=(P1A.3 P1A.4 P1A.4b P5B.2)

REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
mkdir -p logs
for CELL in "${CELLS[@]}"; do
    [ -n "${CFG[$CELL]:-}" ] || { echo "unknown cell: $CELL (P1A.3 P1A.4 P1A.4b P5B.2)"; exit 1; }
    CONFIG=configs/lartpc/p05/${CFG[$CELL]}.py
    RUNDIR=${RUN[$CELL]}
    # fail loudly rather than resuming from nothing / training on a bad list
    for f in "$CONFIG" "$FL/${TRAIN[$CELL]}" "$FL/${VAL[$CELL]}" "$RUNDIR/model/model_last.pth"; do
        [ -e "$REPO/$f" ] || { echo "MISSING for $CELL: $f"; exit 1; }
    done
    EXP="ALL,TRAIN_LIST=${FL}/${TRAIN[$CELL]},VAL_LIST=${FL}/${VAL[$CELL]}"
    DEP=""; CHAIN=""
    for i in $(seq 1 "$N_LINKS"); do
        if [ "$DRY_RUN" = "1" ]; then
            echo "[dry-run] sbatch --export=$EXP --exclude=$EXCLUDE --job-name=p05_${CELL}_${i} $DEP submit_pretrain_tufts.sbatch $CONFIG $RUNDIR ${EXTRA[$CELL]:-}"
            continue
        fi
        JID=$(sbatch --parsable --export="$EXP" --exclude="$EXCLUDE" \
            --job-name="p05_${CELL}_${i}" $DEP \
            submit_pretrain_tufts.sbatch "$CONFIG" "$RUNDIR" ${EXTRA[$CELL]:-})
        CHAIN="${CHAIN:+$CHAIN -> }$JID"
        DEP="--dependency=afterany:$JID"
    done
    [ "$DRY_RUN" = "1" ] || echo "$CELL: $CHAIN"
done
