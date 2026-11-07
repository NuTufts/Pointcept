#!/bin/bash
# pace_gpu_queue.sh -- keep this user's gpu-partition jobs inside the QOS cap
# (normal QOS: gres/gpu=12 per user, found 2026-10-03) with a split between
# 4-GPU pretraining cells and 1-GPU probes, so that 1-GPU probe backfill never
# starves the 4-GPU chains and vice versa.
#
#   MAX_CELLS  pretraining chains active (R, or PD not held/dependency);
#              every chain link asks for 4 GPUs (submit_pretrain_tufts.sbatch),
#              so under the 12-GPU cap 3 is the most that fits (0 probe GPUs);
#              2 leaves 4 GPUs for probes. Default 3 (PI request 2026-10-15).
#   MAX_PROBE  (default 8) probe GPUs active (R + eligible PD)
#   CHAINS     release order of held chain heads (job names p05_<cell>_<n>)
#
# Settings are taken, in increasing precedence, from the defaults below, the
# environment the pacer job was submitted with, and ./pacer.conf (sourced on
# every pass, so editing pacer.conf changes the running pacer within 5 min
# without resubmitting it).
#
# Pretraining chains are submitted normally (launch_p1a_resumes.sh etc.) and
# their heads put on hold (scontrol hold); the pacer releases the next head
# whenever fewer than MAX_CELLS chains are active. Probes get whatever the cap
# leaves after the active cells (running or waiting, 4 GPUs reserved each) and
# this user's other GPU jobs: it releases held probe jobs first, then submits
# new ones through launch_probe_sweep.py (frozen budget,
# label_version=precomplete) to fill the probe quota.
#
#   ./pace_gpu_queue.sh            # one pass
#   DRY_RUN=1 ./pace_gpu_queue.sh  # print only
#   sbatch pace_gpu_queue.sbatch   # loop every 5 min as a 1-CPU batch job
set -u
cd "$(dirname "$0")"
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
MAX_CELLS=${MAX_CELLS:-3}
MAX_PROBE=${MAX_PROBE:-8}
QOS_CAP=${QOS_CAP:-12}           # gres/gpu per user on the gpu partition (QOS normal)
CELL_GPUS=${CELL_GPUS:-4}        # GPUs per chain link (reserved while a link waits)
# Release order. 2026-10-15 PI priority: the muP C/4 brackets (M5 M6 L3 L4)
# go ahead of the paused resumes to settle the scaling-law fit plan.
# P5E.S9P first (PI 2026-10-16): data-version replicate of S9, decides reruns.
# 2026-10-19 PI: L2a (attention-rule check) and L5 (closes the L bracket); everything before them is finished.
CHAINS=${CHAINS:-"P5E.L2a P5E.L5 P5E.L6 P5E.XS1 P5E.S9P P5E.M5 P5E.M6 P5E.L3 P5E.L4 P1A.4 P5B.2 P05A.1x P5E.S11"}
BUDGET=${BUDGET:-"epoch=1 eval_epoch=1 optimizer.lr=0.001 scheduler.max_lr=[0.001]"}
PROBE_FIRST=${PROBE_FIRST:-""}   # cells whose probes jump the queue (launch_probe_sweep.py --first)
DRY_RUN=${DRY_RUN:-0}
# shellcheck disable=SC1091
[ -f ./pacer.conf ] && . ./pacer.conf
run() { if [ "$DRY_RUN" = "1" ]; then echo "[dry] $*"; else "$@"; fi; }
# Every SLURM query is time-limited and a failed query aborts the pass: on
# 2026-10-06 ~01:19 the volume hit its quota, 6 probes died and the pacer
# stalled for 8 h (0 GPU jobs running by morning).
SQ="timeout 120 squeue"; SA="timeout 60 sacct"

# jobid name state reason ngpus  (gpu + blackwell partitions: both draw on the same QOS gres/gpu=12 cap,
# found 2026-11-07; blackwell jobs (bw05_/p1g_ prefixes) count as other_gpus by their real gres)
Q=$($SQ -u "$USER" -h -p gpu,blackwell -o "%i %j %t %r %b" | sed -E 's/gres\/gpu(:[a-z0-9_]+)?:?([0-9]+)$/\2/; s/ N\/A$/ 0/') \
    || { echo "$(date -Is) squeue failed/timed out; skipping pass"; exit 1; }
# GPUs held by this user's OTHER jobs (e.g. kp2inf arrays) count against the
# same QOS cap (found 2026-10-09: 7 external GPUs starved the P1A.3 chain).
other_gpus=$(echo "$Q" | awk '$3=="R" && $2 !~ /^(probe_|p05_)/ {s+=$5} END{print s+0}')
# A chain link that is eligible but blocked by the per-user GPU cap (reason
# QOSMaxGRESPerUser etc.) gets priority: hold every pending probe and submit
# none until it starts. A link waiting for H200 nodes (reason Resources /
# Priority) is not blocked by the cap; its GPUs are reserved below instead.
cell_capped=$(echo "$Q" | awk '$2 ~ /^p05_/ && $3=="PD" && $4 ~ /QOS/' | wc -l)

# ---- requeue dead probes ----------------------------------------------------
# A probe dir with .submitted, no .done and its job gone from the queue died
# (e.g. the pax007 bad-GPU failures). Drop the marker so the launcher
# resubmits it; keep a note of the dead job id in .failed for triage.
for marker in "$REPO"/exp/probes/*/img*/.submitted; do
    [ -e "$marker" ] || continue
    d=$(dirname "$marker"); [ -e "$d/.done" ] && continue
    jid=$(head -1 "$marker")
    echo "$Q" | awk -v j="$jid" '$1==j' | grep -q . && continue
    st=$($SA -j "$jid" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
    case "$st" in RUNNING|PENDING|COMPLETING|"") continue;; esac
    echo "$(date -Is) probe $(basename "$(dirname "$d")")/$(basename "$d") job $jid $st -> requeue"
    run sh -c "echo '$jid $st $(date -Is)' >> '$d/.failed' && rm -f '$marker'"
done

# ---- pretraining chains -------------------------------------------------
# active = running, or pending for any reason other than a hold/dependency
# (waiting on nodes or on the cap). Each active link reserves CELL_GPUS.
active_cells=$(echo "$Q" | awk '$2 ~ /^p05_/ && ($3=="R" || ($3=="PD" && $4!="Dependency" && $4!="JobHeldUser"))' | wc -l)
cell_gpus=$(echo "$Q" | awk -v g="$CELL_GPUS" '$2 ~ /^p05_/ && ($3=="R" || ($3=="PD" && $4!="Dependency" && $4!="JobHeldUser")) {s+=($5>g?$5:g)} END{print s+0}')
if [ "$active_cells" -lt "$MAX_CELLS" ]; then
    for c in $CHAINS; do
        [ $((cell_gpus + CELL_GPUS)) -gt "$QOS_CAP" ] && { echo "$(date -Is) cells active=$active_cells < $MAX_CELLS but $cell_gpus+$CELL_GPUS GPUs > cap $QOS_CAP: not releasing"; break; }
        head=$(echo "$Q" | awk -v n="p05_${c}_" '$2 ~ "^"n && $3=="PD" && $4=="JobHeldUser" {print $1}' | sort -n | head -1)
        if [ -n "$head" ]; then
            echo "$(date -Is) cells active=$active_cells < $MAX_CELLS: release $c head $head"
            run scontrol release "$head"
            active_cells=$((active_cells+1)); cell_gpus=$((cell_gpus+CELL_GPUS))
            [ "$active_cells" -ge "$MAX_CELLS" ] && break
        fi
    done
fi

# ---- probes ---------------------------------------------------------------
active_probes=$(echo "$Q" | awk '$2 ~ /^probe_/ && ($3=="R" || ($3=="PD" && $4!="JobHeldUser"))' | wc -l)
probe_target=$((QOS_CAP - cell_gpus - other_gpus))
[ "$probe_target" -gt "$MAX_PROBE" ] && probe_target=$MAX_PROBE
[ "$probe_target" -lt 0 ] && probe_target=0
if [ "$cell_capped" -gt 0 ]; then
    pend=$(echo "$Q" | awk '$2 ~ /^probe_/ && $3=="PD" && $4!="JobHeldUser" {print $1}')
    if [ -n "$pend" ]; then
        echo "$(date -Is) chain link blocked by the GPU cap (other_gpus=$other_gpus): holding pending probes $(echo $pend | tr '\n' ' ')"
        run scontrol hold $pend
    fi
    deficit=0
else
    deficit=$((probe_target - active_probes))
fi
if [ "$deficit" -gt 0 ]; then
    held=$(echo "$Q" | awk '$2 ~ /^probe_/ && $3=="PD" && $4=="JobHeldUser" {print $1}' | sort -n | head -n "$deficit")
    for j in $held; do
        echo "$(date -Is) probes active=$active_probes < $probe_target: release held probe $j"
        run scontrol release "$j"; deficit=$((deficit-1))
    done
    if [ "$deficit" -gt 0 ]; then
        echo "$(date -Is) submitting $deficit new probe(s) via launch_probe_sweep.py"
        if [ "$DRY_RUN" = "1" ]; then
            python3 launch_probe_sweep.py --repo "$REPO" --budget-opts "$BUDGET" --max-submit "$deficit" ${PROBE_FIRST:+--first $PROBE_FIRST} --dry-run | tail -n 3
        else
            python3 launch_probe_sweep.py --repo "$REPO" --budget-opts "$BUDGET" --max-submit "$deficit" ${PROBE_FIRST:+--first $PROBE_FIRST} | tail -n "$((deficit+1))"
        fi
    fi
fi
echo "$(date -Is) status: max_cells=$MAX_CELLS cells_active=$active_cells cell_gpus=$cell_gpus cell_capped=$cell_capped probes_active=$active_probes probe_target=$probe_target other_gpus=$other_gpus gpu_jobs_running=$(echo "$Q" | awk '$3=="R"' | wc -l)"
