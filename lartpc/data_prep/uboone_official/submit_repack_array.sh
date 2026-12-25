#!/bin/bash
#SBATCH --job-name=repack_h5
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --partition=batch,preempt,wongjiradlab
#SBATCH --output=logs/data_prep/repack.%A_%a.log
#SBATCH --error=logs/data_prep/repack.%A_%a.err
# Repack a list of per-event h5 files in place (repack_h5.py), NCHUNK array
# tasks each taking a contiguous slice of FILELIST.
#   sbatch --export=ALL,FILELIST=<list>,NCHUNK=<tasks>[,REPACK_ARGS="--columnar"] --array=1-<tasks>%60 \
#       lartpc/data_prep/uboone_official/submit_repack_array.sh
# REPACK_ARGS (default "--columnar"): extra flags for repack_h5.py; set to ""
# for the legacy label-only policy. Never run on a tree a chain or a training
# job is reading. Each task prints the per-chunk summary line + rc.
set -u -o pipefail
FILELIST=${FILELIST:?}; NCHUNK=${NCHUNK:?}
REPACK_ARGS=${REPACK_ARGS-"--columnar"}
I=${SLURM_ARRAY_TASK_ID:?}
KPV2=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/kpv2_pointcept
N=$(wc -l < "$FILELIST"); PER=$(( (N + NCHUNK - 1) / NCHUNK ))
FIRST=$(( (I-1)*PER + 1 )); LAST=$(( I*PER < N ? I*PER : N ))
[ $FIRST -le $N ] || { echo "chunk $I empty"; exit 0; }
SUB=$(mktemp /tmp/rp_XXXXXX.txt)
sed -n "${FIRST},${LAST}p" "$FILELIST" > "$SUB"
module load apptainer 2>/dev/null || true
# xargs splits the slice into several python calls; every call prints its
# own summary, so sum them below.
apptainer exec --bind /cluster:/cluster,/tmp:/tmp \
  /cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif bash -c "
  cd $KPV2 && export PYTHONPATH=$KPV2 && \
  xargs -a $SUB python3 lartpc/data_prep/uboone_official/repack_h5.py $REPACK_ARGS --h5" \
  2>&1 | grep -v "SINGULARITY_BIND" | tee "$SUB.log" | grep -E "^ERROR" | head -50
RC=${PIPESTATUS[0]}
awk '/^\[repack/ {ok+=$2+0; split($2,a,"/"); n+=a[2]; gb+=$(NF-1)} END {printf "chunk summary: ok=%d of %d files, reclaimed %.2f GB\n", ok, n, gb}' "$SUB.log"
grep -c "^ERROR" "$SUB.log" | xargs -I{} echo "errors: {}"
rm -f "$SUB" "$SUB.log"
echo "chunk $I ($FIRST-$LAST) rc=$RC"
exit $RC
