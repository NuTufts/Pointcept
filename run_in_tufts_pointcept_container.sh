#!/usr/bin/env bash
# Run any command inside the pointcept singularity container, with:
#   - NVIDIA GPU access (--nv)
#   - /cluster bound in
#   - this repo, pysbn-detinfo and pysbn-flashmodel on PYTHONPATH (scripts/pysbn_env.sh),
#     and PYSBN_DETINFO_PATH set to the detector-constants cache
#
# Usage:
#   ./run_in_tufts_pointcept_container.sh python tools/train.py --config-file configs/... 
#   ./run_in_tufts_pointcept_container.sh python lartpc/flashmatch/model/tests/test_uboone_regression.py
#
# The container path can be overridden by setting the CONDLDM_CONTAINER env var.
# This script uses `SINGULARITYENV_*` env forwarding (compatible with Singularity 3.5+).

set -euo pipefail

if module is-avail apptainer/1.2.4-suid ; then
    module load apptainer/1.2.4-suid     # old cluster
else
    module load apptainer                # new cluster
fi

: "${CONDLDM_CONTAINER:=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}"

if [[ ! -e "${CONDLDM_CONTAINER}" ]]; then
    echo "Container not found at ${CONDLDM_CONTAINER}" >&2
    echo "Set CONDLDM_CONTAINER=/path/to/sandbox to override." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Forward PYTHONPATH, PYSBN_DETINFO_PATH and CONDLDM_CACHE into the container via the
# APPTAINERENV_* prefix. pysbn_env.sh prepends the two package source trees to PYTHONPATH.
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/pysbn_env.sh"
export APPTAINERENV_PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYSBN_DETINFO_PATH="${PYSBN_DETINFO_PATH}"
export APPTAINERENV_CONDLDM_CACHE="${CONDLDM_CACHE:-${HOME}/.cache/condldm}"

# Bind-mount common data locations into the container.
# `/mnt/ddrive` holds the proton-track datasets and the container itself.
# Override / extend with CONDLDM_BINDS="-B /extra/path:/extra/path".
# DEFAULT_BINDS="-B /mnt/ddrive:/mnt/ddrive"
DEFAULT_BINDS="-B /cluster:/cluster"

exec apptainer exec --nv ${DEFAULT_BINDS} ${CONDLDM_BINDS:-} "${CONDLDM_CONTAINER}" "$@"
