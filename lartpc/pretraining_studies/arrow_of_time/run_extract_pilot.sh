#!/bin/bash
# Extract step-table sidecars for every dlmerged ROOT file in pilot_pairs.tsv (matched entries only). CPU only, ~25 min.
cd /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/ubdl && source setenv_pointcept_container.sh >/dev/null 2>&1; source configure_container.sh >/dev/null 2>&1
cd /cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept
cut -f2 lartpc/pretraining_studies/arrow_of_time/pilot_pairs.tsv | sort -u | while read r; do
  python3 lartpc/pretraining_studies/arrow_of_time/extract_mcsteps_sidecar.py --root "$r" --out-dir /cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts/hdf5/v3_larmatch_truthaux/pilot_v0 --pairs lartpc/pretraining_studies/arrow_of_time/pilot_pairs.tsv 2>&1 | grep -v "NORMAL\|^\s*$"
done
echo ALL_DONE
