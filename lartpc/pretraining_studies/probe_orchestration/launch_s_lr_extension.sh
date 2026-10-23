#!/bin/bash
# Launch the S-width LR-sweep EXTENSION cells (P5E.S8 lr=8e-4, P5E.S9
# lr=1.6e-3, P5E.S10 lr=3.2e-3, P5E.S11 lr=6.4e-3; C/4 budget = 9 epochs of the 416k MC+LArMatch list, S width)
# as FRESH runs on 4 H200 GPUs, submitted ON HOLD so the GPU pacer releases
# them in CHAINS order (PI priority 2026-10-09: these go ahead of the
# paused P1A/P5B resumes -- do not kill running chains, hold their heads).
#
#   ./launch_s_lr_extension.sh            # M5 M6 L3 L4 (muP brackets; M4/L2 ran 2026-10-12..13)
#   ./launch_s_lr_extension.sh S9         # subset
#   ./launch_s_lr_extension.sh L7 L8 L9   # in-family L point + bracket (2026-10-23)
#   DRY_RUN=1 ./launch_s_lr_extension.sh  # print only
#
# Each cell: link 1 fresh (RESUME=0), link 2 resume (afterany) for safety --
# S5 at C/4 took ~18.6 h on 4 GH200, so one 24 h link normally suffices.
# Wall per cell ~19 h on 4xH200; probes continue in the remaining cap.
set -eu
cd "$(dirname "$0")"
FL=lartpc/filelists
EXCLUDE=${EXCLUDE:-pax009}
N_LINKS=${N_LINKS:-2}
DRY_RUN=${DRY_RUN:-0}
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}

declare -A CFG RUN
CFG[S8]=pretrain-sonata-p5e-s8-mc-lm-416k-c4-lr8;   RUN[S8]=sonata/p5e/P5E.S8-mc_lm_416k_c4_lr8-s0
CFG[S9]=pretrain-sonata-p5e-s9-mc-lm-416k-c4-lr16;  RUN[S9]=sonata/p5e/P5E.S9-mc_lm_416k_c4_lr16-s0
CFG[S10]=pretrain-sonata-p5e-s10-mc-lm-416k-c4-lr32; RUN[S10]=sonata/p5e/P5E.S10-mc_lm_416k_c4_lr32-s0
CFG[S11]=pretrain-sonata-p5e-s11-mc-lm-416k-c4-lr64; RUN[S11]=sonata/p5e/P5E.S11-mc_lm_416k_c4_lr64-s0
# S9P (2026-10-16): S9 recipe with label_version=precomplete (pre-expansion labels) -- data-version replicate, see gen_p05_configs.py
CFG[S9P]=pretrain-sonata-p5e-s9p-mc-lm-416k-c4-lr16-precomplete; RUN[S9P]=sonata/p5e/P5E.S9P-mc_lm_416k_c4_lr16_precomplete-s0
# relative-muP transfer check cells (2026-10-12): M ~1.5 d, L ~2.5 d on 4xH200
CFG[M4]=pretrain-sonata-p5e-m4-mc-lm-416k-c4-mup;  RUN[M4]=sonata/p5e/P5E.M4-mc_lm_416k_c4_mup-s0
CFG[L2]=pretrain-sonata-p5e-l2-mc-lm-416k-c4-mup;  RUN[L2]=sonata/p5e/P5E.L2-mc_lm_416k_c4_mup-s0
# muP brackets (2026-10-15): M at 0.8e-3 / 3.2e-3, L at 0.8e-3 / 0.4e-3; L2a = SP attention (config only, not queued by default)
CFG[M5]=pretrain-sonata-p5e-m5-mc-lm-416k-c4-mup-lr8;   RUN[M5]=sonata/p5e/P5E.M5-mc_lm_416k_c4_mup_lr8-s0
CFG[M6]=pretrain-sonata-p5e-m6-mc-lm-416k-c4-mup-lr32;  RUN[M6]=sonata/p5e/P5E.M6-mc_lm_416k_c4_mup_lr32-s0
CFG[L3]=pretrain-sonata-p5e-l3-mc-lm-416k-c4-mup-lr8;   RUN[L3]=sonata/p5e/P5E.L3-mc_lm_416k_c4_mup_lr8-s0
CFG[L4]=pretrain-sonata-p5e-l4-mc-lm-416k-c4-mup-lr4;   RUN[L4]=sonata/p5e/P5E.L4-mc_lm_416k_c4_mup_lr4-s0
CFG[L2a]=pretrain-sonata-p5e-l2a-mc-lm-416k-c4-mup-spattn; RUN[L2a]=sonata/p5e/P5E.L2a-mc_lm_416k_c4_mup_spattn-s0
CFG[L5]=pretrain-sonata-p5e-l5-mc-lm-416k-c4-mup-lr32;  RUN[L5]=sonata/p5e/P5E.L5-mc_lm_416k_c4_mup_lr32-s0
CFG[L6]=pretrain-sonata-p5e-l6-mc-lm-416k-c4-mup-fixheads; RUN[L6]=sonata/p5e/P5E.L6-mc_lm_416k_c4_mup_fixheads-s0
# XS1 (2026-10-20): fourth width point at C/4, muP from the S base; ~14 h (0.6 s/iter floor)
CFG[XS1]=pretrain-sonata-p5e-xs1-mc-lm-416k-c4-mup; RUN[XS1]=sonata/p5e/P5E.XS1-mc_lm_416k_c4_mup-s0
# L7/L8/L9 (2026-10-23): in-family L (head_dim 8, heads (6,12,24,48,64)) at 1.6e-3 and its +-2x bracket; ~1 d each on 4xH200
CFG[L7]=pretrain-sonata-p5e-l7-mc-lm-416k-c4-mup-hd8;      RUN[L7]=sonata/p5e/P5E.L7-mc_lm_416k_c4_mup_hd8-s0
CFG[L8]=pretrain-sonata-p5e-l8-mc-lm-416k-c4-mup-hd8-lr8;  RUN[L8]=sonata/p5e/P5E.L8-mc_lm_416k_c4_mup_hd8_lr8-s0
CFG[L9]=pretrain-sonata-p5e-l9-mc-lm-416k-c4-mup-hd8-lr32; RUN[L9]=sonata/p5e/P5E.L9-mc_lm_416k_c4_mup_hd8_lr32-s0
declare -A LINKS; LINKS[M4]=3; LINKS[L2]=4; LINKS[M5]=3; LINKS[M6]=3; LINKS[L3]=4; LINKS[L4]=4; LINKS[L2a]=4; LINKS[L5]=4; LINKS[L6]=4; LINKS[XS1]=2; LINKS[L7]=3; LINKS[L8]=3; LINKS[L9]=3

CELLS=("$@"); [ ${#CELLS[@]} -eq 0 ] && CELLS=(M5 M6 L3 L4)
EXP="ALL,TRAIN_LIST=${FL}/h5list_v3_mc_only_train_tufts.txt,VAL_LIST=${FL}/h5list_v3_mc_only_val_tufts.txt"
mkdir -p logs
for CELL in "${CELLS[@]}"; do
    [ -n "${CFG[$CELL]:-}" ] || { echo "unknown cell: $CELL (S8 S9 S9P S10 S11 M4 L2 M5 M6 L3 L4 L2a L5 L6 XS1 L7 L8 L9)"; exit 1; }
    CONFIG=configs/lartpc/p05/${CFG[$CELL]}.py; RUNDIR=${RUN[$CELL]}
    [ -e "$REPO/$CONFIG" ] || { echo "MISSING $CONFIG"; exit 1; }
    [ -e "$REPO/$RUNDIR/model/model_last.pth" ] && { echo "$CELL: $RUNDIR already has a checkpoint -- use launch_p5e_resumes.sh-style resume instead"; exit 1; }
    DEP=""; CHAIN=""
    NL=${LINKS[$CELL]:-$N_LINKS}
    for i in $(seq 1 "$NL"); do
        if [ "$i" = 1 ]; then E="$EXP,RESUME=0"; HOLD="--hold"; else E="$EXP"; HOLD=""; fi
        if [ "$DRY_RUN" = "1" ]; then
            echo "[dry-run] sbatch $HOLD --export=$E --exclude=$EXCLUDE --job-name=p05_P5E.${CELL}_${i} $DEP submit_pretrain_tufts.sbatch $CONFIG $RUNDIR"; continue
        fi
        JID=$(sbatch --parsable $HOLD --export="$E" --exclude="$EXCLUDE" \
            --job-name="p05_P5E.${CELL}_${i}" $DEP submit_pretrain_tufts.sbatch "$CONFIG" "$RUNDIR")
        CHAIN="${CHAIN:+$CHAIN -> }$JID"; DEP="--dependency=afterany:$JID"
    done
    [ "$DRY_RUN" = "1" ] || { echo "P5E.$CELL: $CHAIN (head on hold; pacer releases it)"; \
        echo "P5E.${CELL}-$(basename ${RUN[$CELL]} | cut -d- -f2-),$CONFIG,,${CHAIN%% *},held,$(date -Is),$RUNDIR,fresh C/4 cell (links $CHAIN; PI priority over paused resumes)" >> "$REPO/exp/registry_tufts.csv"; }
done
