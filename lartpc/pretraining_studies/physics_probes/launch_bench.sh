#!/bin/bash
# Chain the physics-probes benchmark for an event set and a list of probe dirs.
#   launch_bench.sh <set name> <event list> <probe-dir list file> [aux root]
# Submits: target array (CPU, 50 shards) -> feature extraction per checkpoint (GPU, afterok) -> readouts per checkpoint (GPU, afterok).
set -eu
SET=$1; LIST=$(readlink -f $2); PDIRS=$(readlink -f $3); AUX=${4:-}
REPO=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept; B=$REPO/lartpc/pretraining_studies/physics_probes
CACHE=/cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts/hdf5/v3_larmatch_truthaux/physics_probes_cache/$SET
PO=$REPO/lartpc/pretraining_studies/probe_orchestration; mkdir -p $CACHE $B/results/$SET $PO/logs
CFG=$REPO/$(head -1 $PDIRS)/config.py
cd $PO
T=$(sbatch --parsable --array=0-49 $B/targets_cpu.sbatch $CFG $LIST $CACHE $AUX); echo "targets array $T"
CMDX=$B/results/$SET/cmds_extract.txt; CMDR=$B/results/$SET/cmds_readouts.txt; : > $CMDX; : > $CMDR
while read -r pd; do [ -z "$pd" ] && continue; run=$(basename $(dirname $pd)); img=$(basename $pd)
  echo "lartpc/pretraining_studies/physics_probes/extract_feature_cache.py --probe-dir $pd --event-list $LIST --cache-root $CACHE ${AUX:+--aux-root $AUX} --require-cache 1" >> $CMDX
  echo "lartpc/pretraining_studies/physics_probes/run_readouts.py --features-dir $CACHE/features/$run/$img --out lartpc/pretraining_studies/physics_probes/results/$SET/${run%%-*}_${img}.json" >> $CMDR
done < $PDIRS
N=$(($(wc -l < $CMDX) - 1))
X=$(sbatch --parsable --array=0-$N%6 --dependency=afterok:$T --job-name=phys_extract --time=01:30:00 --mem=96G analysis_gpu.sbatch --cmdfile $CMDX); echo "extract array $X"
R=$(sbatch --parsable --array=0-$N%6 --dependency=aftercorr:$X --job-name=phys_readout --time=01:30:00 --mem=96G analysis_gpu.sbatch --cmdfile $CMDR); echo "readout array $R"
