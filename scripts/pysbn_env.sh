#!/bin/bash
# source scripts/pysbn_env.sh
#
# Make the standalone packages that lartpc/detinfo and lartpc/flashmatch/model now wrap
# importable, and point pysbn_detinfo at the detector-constants cache:
#   pysbn-detinfo    (import pysbn_detinfo)    https://github.com/NuTufts/pysbn-detinfo
#   pysbn-flashmodel (import pysbn_flashmodel) https://github.com/NuTufts/pysbn-flashmodel
#
# The packages are used from source checkouts (no pip install: the pointcept container is
# read-only). Resolution, first match wins:
#   PYSBN_DETINFO_SRC, PYSBN_FLASHMODEL_SRC   explicit .../src directories
#   PYSBN_SRC_ROOT/{pysbn-detinfo,pysbn-flashmodel}/src
#   <parent of this repo>/{pysbn-detinfo,pysbn-flashmodel}/src   (Tufts: sibling clones in pointcept_env/)
# PYSBN_DETINFO_PATH (colon list of cache roots) defaults to the Tufts shared cache. The
# MicroBooNE production chain reads no detinfo data files; SBND/ICARUS models and the SBND
# converter do (sbnd/, uboone/, icarus/ subdirectories of a cache root).
#
# Works on the host and inside the container (bash -c "cd $REPO && source scripts/pysbn_env.sh && ...").
# Idempotent. Missing directories give a warning, not an error, so unrelated jobs still run.
_pysbn_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${PYSBN_SRC_ROOT:=$(dirname "$_pysbn_repo")}"
: "${PYSBN_DETINFO_SRC:=$PYSBN_SRC_ROOT/pysbn-detinfo/src}"
: "${PYSBN_FLASHMODEL_SRC:=$PYSBN_SRC_ROOT/pysbn-flashmodel/src}"
export PYSBN_SRC_ROOT PYSBN_DETINFO_SRC PYSBN_FLASHMODEL_SRC
export PYSBN_DETINFO_PATH=${PYSBN_DETINFO_PATH:-/cluster/tufts/wongjiradlab/larbys/detinfo}
for _d in "$PYSBN_FLASHMODEL_SRC" "$PYSBN_DETINFO_SRC"; do
  if [ ! -d "$_d" ]; then
    echo "pysbn_env.sh: WARNING: $_d not found (set PYSBN_SRC_ROOT or PYSBN_*_SRC)" >&2
    continue
  fi
  case ":${PYTHONPATH:-}:" in
    *":$_d:"*) ;;
    *) export PYTHONPATH="$_d${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
done
unset _d _pysbn_repo
