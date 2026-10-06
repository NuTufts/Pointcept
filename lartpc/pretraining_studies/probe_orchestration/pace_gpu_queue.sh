#!/bin/bash
# pace_gpu_queue.sh -- keep this user's gpu-partition jobs inside the QOS cap
# (normal QOS: gres/gpu=12 per user, found 2026-10-03) with a FIXED split
# between 4-GPU pretraining cells and 1-GPU probes, so that 1-GPU probe
# backfill never starves the 4-GPU chains and vice versa.
#
#   MAX_CELLS  (default 1) pretraining chains active (R, or PD not held/dependency)
#   MAX_PROBE  (default 8) probe GPUs active (R + eligible PD)
#   CHAINS     release order of held chain heads (job names p05_<cell>_<n>)
#
# Pretraining chains are submitted normally (launch_p1a_resumes.sh etc.) and
# their heads put on hold (scontrol hold); the pacer releases the next head
# whenever fewer than MAX_CELLS chains are active. Probes: it releases held
# probe jobs first, then submits new ones through launch_probe_sweep.py
# (frozen budget, label_version=precomplete) to fill the probe quota.
#
#   ./pace_gpu_queue.sh            # one pass
#   DRY_RUN=1 ./pace_gpu_queue.sh  # print only
#   sbatch pace_gpu_queue.sbatch   # loop every 5 min as a 1-CPU batch job
set -u
cd "$(dirname "$0")"
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
MAX_CELLS=${MAX_CELLS:-1}
MAX_PROBE=${MAX_PROBE:-8}
CHAINS=${CHAINS:-"P1A.4b P1A.3 P1A.4 P5B.2 P05A.1x"}
BUDGET=${BUDGET:-"epoch=1 eval_epoch=1 optimizer.lr=0.001 scheduler.max_lr=[0.001]"}
DRY_RUN=${DRY_RUN:-0}
run() { if [ "$DRY_RUN" = "1" ]; then echo "[dry] $*"; else "$@"; fi; }
# Every SLURM query is time-limited and a failed query aborts the pass: on
# 2026-10-06 ~01:19 the volume hit its quota, 6 probes died and the pacer
# stalled for 8 h (0 GPU jobs running by morning).
SQ="timeout 120 squeue"; SA="timeout 60 sacct"

# jobid name state reason  (gpu partition only)
Q=$($SQ -u "$USER" -h -p gpu -o "%i %j %t %r") || { echo "$(date -Is) squeue failed/timed out; skipping pass"; exit 1; }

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
active_cells=$(echo "$Q" | awk '$2 ~ /^p05_/ && ($3=="R" || ($3=="PD" && $4!="Dependency" && $4!="JobHeldUser"))' | wc -l)
if [ "$active_cells" -lt "$MAX_CELLS" ]; then
    for c in $CHAINS; do
        head=$(echo "$Q" | awk -v n="p05_${c}_" '$2 ~ "^"n && $3=="PD" && $4=="JobHeldUser" {print $1}' | sort -n | head -1)
        if [ -n "$head" ]; then
            echo "$(date -Is) cells active=$active_cells < $MAX_CELLS: release $c head $head"
            run scontrol release "$head"
            active_cells=$((active_cells+1))
            [ "$active_cells" -ge "$MAX_CELLS" ] && break
        fi
    done
fi

# ---- probes ---------------------------------------------------------------
active_probes=$(echo "$Q" | awk '$2 ~ /^probe_/ && ($3=="R" || ($3=="PD" && $4!="JobHeldUser"))' | wc -l)
deficit=$((MAX_PROBE - active_probes))
if [ "$deficit" -gt 0 ]; then
    held=$(echo "$Q" | awk '$2 ~ /^probe_/ && $3=="PD" && $4=="JobHeldUser" {print $1}' | sort -n | head -n "$deficit")
    for j in $held; do
        echo "$(date -Is) probes active=$active_probes < $MAX_PROBE: release held probe $j"
        run scontrol release "$j"; deficit=$((deficit-1))
    done
    if [ "$deficit" -gt 0 ]; then
        echo "$(date -Is) submitting $deficit new probe(s) via launch_probe_sweep.py"
        if [ "$DRY_RUN" = "1" ]; then
            python3 launch_probe_sweep.py --repo "$REPO" --budget-opts "$BUDGET" --max-submit "$deficit" --dry-run | tail -n 3
        else
            python3 launch_probe_sweep.py --repo "$REPO" --budget-opts "$BUDGET" --max-submit "$deficit" | tail -n "$((deficit+1))"
        fi
    fi
fi
echo "$(date -Is) status: cells_active=$active_cells probes_active=$active_probes gpu_jobs_running=$(echo "$Q" | awk '$3=="R"' | wc -l)"
