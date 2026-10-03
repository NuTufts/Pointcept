#!/bin/bash
# Bridge job: push offline wandb run dirs to the cloud every 30 min while
# any p05_* pretraining job is running, then do a final sync and exit.
# Needed only for jobs launched with WANDB_MODE=offline (the first two
# resume jobs, 2130259/2130261); later jobs log online directly.
#   sbatch sync_wandb_offline.sbatch
#
#SBATCH --job-name=wandbsync
#SBATCH --partition=batch
#SBATCH --time=47:59:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/wandbsync.%j.log
#SBATCH --error=logs/wandbsync.%j.err

set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}

module load modtree/deprecated
module load apptainer/1.2.4-suid

sync_all () {
    apptainer exec --bind /cluster:/cluster "$CONTAINER" bash -c "
        cd ${REPO} && shopt -s nullglob
        for d in sonata/p5b/*/wandb/offline-run-*; do
            echo \"[sync] \$d\"
            wandb sync --include-synced --append \"\$d\" || true
        done"
}

while squeue -h -u "$USER" -o '%j' | grep -q '^p05_'; do
    sync_all
    sleep 1800
done
echo "[wandbsync] no p05_ jobs left -- final sync"
sync_all
echo "[wandbsync] done"
