#!/bin/bash
# Helpers sourced by the numbered scripts that run INSIDE the writable sandbox.
set -euo pipefail
export PIP_CONSTRAINT=${IN_SCRIPTS}/torch_constraints.txt
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1
mkdir -p "$IN_INFO" "$PIP_CACHE_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

PYTAG() { python -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")'; }

# arch_check <label> <path-to-.so> : prints the sm_ list, fails unless sm_90 and sm_100 are both present
arch_check() {
    local label=$1 so=$2
    local archs
    archs=$(cuobjdump --list-elf "$so" 2>/dev/null | grep -oE 'sm_[0-9]+[a-z]?' | sort -u | tr '\n' ' ')
    local ptx
    ptx=$(cuobjdump --list-ptx "$so" 2>/dev/null | grep -oE 'compute_[0-9]+' | sort -u | tr '\n' ' ')
    echo "ARCH ${label}: ${so##*/} sm=[${archs}] ptx=[${ptx}]" | tee -a "$IN_INFO/arch_table.txt"
    if [[ "$archs" != *sm_90* || "$archs" != *sm_100* ]]; then
        return 1
    fi
}

# first_cuda_so <dir>: path of the .so in <dir> (recursive) that carries CUDA ELF, or empty
first_cuda_so() {
    local f
    while IFS= read -r f; do
        if cuobjdump --list-elf "$f" >/dev/null 2>&1; then echo "$f"; return 0; fi
    done < <(find "$1" -name '*.so' 2>/dev/null)
    return 1
}

pkg_dir() { python -c "import importlib.util,os; print(os.path.dirname(importlib.util.find_spec('$1').origin))"; }

# cuda_sos_for <module>: every CUDA-bearing .so belonging to the module -- inside its
# package dir (pointops/_C*.so, torch_scatter/_scatter_cuda.so, ...) and as a top-level
# site-packages extension named after it (pointgroup_ops_cuda*.so, pointops2_cuda*.so,
# flash_attn_2_cuda*.so).
cuda_sos_for() {
    local mod=$1 d sp f
    sp=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    d=$(pkg_dir "$mod" 2>/dev/null || true)
    {
        [[ -n "$d" ]] && find "$d" -name '*.so*' 2>/dev/null
        find "$sp" -maxdepth 1 -name "${mod}*.so*" 2>/dev/null
        [[ $mod == flash_attn ]] && find "$sp" -maxdepth 1 -name 'flash_attn_2_cuda*.so*' 2>/dev/null
    } | sort -u | while IFS= read -r f; do
        cuobjdump --list-elf "$f" >/dev/null 2>&1 && echo "$f"
    done
}
