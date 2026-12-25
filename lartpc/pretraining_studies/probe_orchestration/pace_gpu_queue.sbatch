#!/bin/bash
# Runs pace_gpu_queue.sh every 5 min for up to 2 days, then resubmits itself.
# scancel the job (name gpu_pacer) to stop pacing; pending held jobs stay held.
#SBATCH --job-name=gpu_pacer
#SBATCH --partition=batch
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/gpu_pacer.%j.log
cd "$SLURM_SUBMIT_DIR"
END=$((SLURM_JOB_START_TIME + 2*24*3600 - 900))
while [ "$(date +%s)" -lt "$END" ]; do
    timeout 900 ./pace_gpu_queue.sh 2>&1 | tee -a logs/gpu_pacer.log
    [ "${PIPESTATUS[0]}" = "124" ] && echo "$(date -Is) PASS TIMED OUT (900 s) -- SLURM unresponsive?" | tee -a logs/gpu_pacer.log
    # refuse to refill when the repo volume is nearly full (probes write ~2.4 GB each before cleanup)
    AVAIL_GB=$(df -BG --output=avail "$SLURM_SUBMIT_DIR" | tail -1 | tr -dc 0-9)
    [ "${AVAIL_GB:-0}" -lt 100 ] && echo "$(date -Is) LOW DISK: ${AVAIL_GB} GB free on repo volume" | tee -a logs/gpu_pacer.log
    sleep 300
done
sbatch --dependency=afterany:$SLURM_JOB_ID pace_gpu_queue.sbatch
