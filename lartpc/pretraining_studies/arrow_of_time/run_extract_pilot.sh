#!/bin/bash
# Extract step-table sidecars for every dlmerged ROOT file in pilot_pairs.tsv: 6 shards, one ROOT startup per shard.
cd /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/ubdl && source setenv_pointcept_container.sh >/dev/null 2>&1; source configure_container.sh >/dev/null 2>&1
cd /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
for s in lartpc/pretraining_studies/arrow_of_time/pilot_roots.shard0?; do
  python3 lartpc/pretraining_studies/arrow_of_time/extract_mcsteps_sidecar.py --root-list $s --out-dir /cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts/hdf5/v3_larmatch_truthaux/pilot_v0 --pairs lartpc/pretraining_studies/arrow_of_time/pilot_pairs.tsv 2>&1 | grep -v "NORMAL\|^\s*$" > $s.log &
done
wait; echo ALL_DONE
