#!/bin/bash
# Install pulled replacement files into the production MC tree, backing up
# the corrupted originals first. Deliberately SEPARATE from the pull step:
# it writes into shared data (/cluster/tufts/wongjiradlab/larbys/data/...).
#
#   ./install_repair_files.sh <pulled_dir> [--yes]
#
# For each *.h5 under <pulled_dir> (layout: .../ub_on_tufts/hdf5/<tail>):
#   1. resolve the production path by the /hdf5/<tail> join (same key the
#      filelist remap uses);
#   2. refuse unless the production file is currently BROKEN (verified with
#      h5py) -- never clobbers a healthy file;
#   3. move the broken original to <pulled_dir>/replaced_originals/<tail>;
#   4. copy the replacement in, preserving mode/timestamps;
#   5. re-verify the installed file opens.
#
# Dry-run by default; pass --yes to actually modify the tree.
set -euo pipefail

REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
PROD_ROOT=${PROD_ROOT:-/cluster/tufts/wongjiradlab/larbys/data/ub_on_tufts/hdf5}

SRC=${1:?usage: install_repair_files.sh <pulled_dir> [--yes]}
APPLY=${2:-}
[ -d "$SRC" ] || { echo "no such dir: $SRC" >&2; exit 1; }

opens () {  # 1 = opens fine, 0 = broken/missing
    apptainer exec --bind /cluster:/cluster "$CONTAINER" python3 -c "
import sys, h5py
try:
    with h5py.File(sys.argv[1], 'r') as f:
        d = f['/entry_0/triplet_data/pos']; _ = d[0]; _ = d[-1]
    print(1)
except Exception:
    print(0)
" "$1" 2>/dev/null | tail -1
}

BACKUP="${SRC}/replaced_originals"
n_ok=0; n_skip=0
while read -r new; do
    tail_path="${new#*/hdf5/}"
    prod="${PROD_ROOT}/${tail_path}"
    if [ ! -f "$prod" ]; then
        echo "SKIP (no production file): $tail_path"; n_skip=$((n_skip+1)); continue
    fi
    if [ "$(opens "$prod")" = "1" ]; then
        echo "SKIP (production file is healthy): $tail_path"; n_skip=$((n_skip+1)); continue
    fi
    if [ "$(opens "$new")" != "1" ]; then
        echo "SKIP (replacement itself is bad): $tail_path"; n_skip=$((n_skip+1)); continue
    fi
    if [ "$APPLY" != "--yes" ]; then
        echo "WOULD REPLACE: $prod"
        echo "         with: $new  ($(stat -c %s "$new") bytes, broken original $(stat -c %s "$prod"))"
        n_ok=$((n_ok+1)); continue
    fi
    mkdir -p "${BACKUP}/$(dirname "$tail_path")"
    mv "$prod" "${BACKUP}/${tail_path}"
    cp -p "$new" "$prod"
    if [ "$(opens "$prod")" = "1" ]; then
        echo "REPLACED OK: $tail_path"
        n_ok=$((n_ok+1))
    else
        echo "FAILED VERIFY, rolling back: $tail_path" >&2
        mv "${BACKUP}/${tail_path}" "$prod"
        n_skip=$((n_skip+1))
    fi
done < <(find "$SRC" -name '*.h5' -not -path "*/replaced_originals/*" | sort)

echo
if [ "$APPLY" != "--yes" ]; then
    echo "DRY RUN: $n_ok file(s) would be replaced, $n_skip skipped."
    echo "Re-run with --yes to apply:  $0 $SRC --yes"
else
    echo "Installed $n_ok file(s); $n_skip skipped."
    echo "Broken originals kept in: $BACKUP"
    echo "Re-run the full check to confirm the tree is clean:"
    echo "    cd ${REPO}/lartpc/filelists && sbatch check_h5_integrity.sbatch"
fi
