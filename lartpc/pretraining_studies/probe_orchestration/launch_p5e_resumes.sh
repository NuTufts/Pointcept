#!/bin/bash
# Resume the seven paused P5E full-C scaling-grid cells on Tufts H200s
# (completes the P5E grid: the C/4 tier L1/M3/S5/S6/S7 finished on
# Isambard; this covers L0, M1, M2, S1, S2, S3, S4).
#
# PREPARED 2026-08-11, NOT YET LAUNCHED (GPU allocation loaned out).
# When the allocation is free:
#     cd lartpc/pretraining_studies/probe_orchestration
#     ./launch_p5e_resumes.sh              # all seven cells
#     ./launch_p5e_resumes.sh L0 M1        # or a subset
#
# Each cell: 2 chained 48h jobs (afterany) via submit_pretrain_tufts.sbatch,
# 4 GPUs of an H200 node, batch 48 = 12/GPU (locked P05 budget), correct
# Tufts filelist per cell, pax009 excluded (flaky GPU, see
# STATUS_AND_HANDOFF.md 3b node note -- drop the exclude once fixed).
# Remaining budgets (images, at 2026-08-11 checkpoints): L0 7.9M, M1 5.8M,
# M2 5.9M, S1 5.0M, S2 5.1M, S3 4.8M, S4 4.7M; base width does ~2.3M/day
# per node and S/M widths are faster, so link 2 is margin and exits in
# minutes if link 1 finishes the run.
set -eu

cd "$(dirname "$0")"
FL=lartpc/filelists
EXCLUDE=${EXCLUDE:-pax009}
N_LINKS=${N_LINKS:-2}

# cell -> config stem, run dir, train list
declare -A CFG RUN LIST
CFG[L0]=pretrain-sonata-p5e-l0-mc-lm-416k;  RUN[L0]=P5E.L0-mc_lm_416k-s0;    LIST[L0]=h5list_v3_mc_only_train_tufts.txt
CFG[M1]=pretrain-sonata-p5e-m1-mc-lm-416k;  RUN[M1]=P5E.M1-mc_lm_416k-s0;    LIST[M1]=h5list_v3_mc_only_train_tufts.txt
CFG[M2]=pretrain-sonata-p5e-m2-mc-lm-104k;  RUN[M2]=P5E.M2-mc_lm_104k-s0;    LIST[M2]=h5list_v3_mc_only_train_103920_tufts.txt
CFG[S1]=pretrain-sonata-p5e-s1-mc-lm-416k;  RUN[S1]=P5E.S1-mc_lm_416k-s0;    LIST[S1]=h5list_v3_mc_only_train_tufts.txt
CFG[S2]=pretrain-sonata-p5e-s2-mc-lm-104k;  RUN[S2]=P5E.S2-mc_lm_104k-s0;    LIST[S2]=h5list_v3_mc_only_train_103920_tufts.txt
CFG[S3]=pretrain-sonata-p5e-s3-mc-lm-26k;   RUN[S3]=P5E.S3-mc_lm_26k-s0;     LIST[S3]=h5list_v3_mc_only_train_25980_tufts.txt
CFG[S4]=pretrain-sonata-p5e-s4-mc-lm-6k5;   RUN[S4]=P5E.S4-mc_lm_6k5-s0;     LIST[S4]=h5list_v3_mc_only_train_6495_tufts.txt

CELLS=("$@")
[ ${#CELLS[@]} -eq 0 ] && CELLS=(L0 M1 M2 S1 S2 S3 S4)

mkdir -p logs
for CELL in "${CELLS[@]}"; do
    [ -n "${CFG[$CELL]:-}" ] || { echo "unknown cell: $CELL"; exit 1; }
    CONFIG=configs/lartpc/p05/${CFG[$CELL]}.py
    RUNDIR=sonata/p5e/${RUN[$CELL]}
    EXP="ALL,TRAIN_LIST=${FL}/${LIST[$CELL]},VAL_LIST=${FL}/h5list_v3_mc_only_val_tufts.txt"
    DEP=""
    CHAIN=""
    for i in $(seq 1 "$N_LINKS"); do
        JID=$(sbatch --parsable --export="$EXP" --exclude="$EXCLUDE" \
            --job-name="p05_P5E${CELL}_${i}" $DEP \
            submit_pretrain_tufts.sbatch "$CONFIG" "$RUNDIR")
        CHAIN="${CHAIN:+$CHAIN -> }$JID"
        DEP="--dependency=afterany:$JID"
    done
    echo "P5E.$CELL: $CHAIN"
done
