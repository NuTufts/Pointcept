#!/bin/bash
# Step 4 (inside sandbox): flash-attn pinned to the version in the current image.
# Try the prebuilt wheel first and VERIFY its arch list; if sm_100 is absent
# (expected), build from source for sm_90 + sm_100.
source "$(dirname "$0")/common.sh"
log "=== 40_flash_attn ${FLASH_ATTN_VERSION}"
TAG=$(cat "$IN_INFO/pytag")
ABI=$(python -c 'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
WHL="flash_attn-${FLASH_ATTN_VERSION}+cu12${FA_TORCH_TAG}cxx11abi${ABI}-${TAG}-${TAG}-linux_x86_64.whl"
URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/${WHL}"

have_fa_with_sm100() {
    local d so
    d=$(pkg_dir flash_attn) || return 1
    so=$(ls "$d"/../flash_attn_2_cuda*.so 2>/dev/null | head -1)
    [[ -n "$so" ]] || so=$(first_cuda_so "$d/..") || return 1
    arch_check flash_attn "$so"
}

if [[ "${FA_SKIP_PREBUILT:-0}" != 1 ]]; then
    log "trying prebuilt wheel $WHL"
    if pip install --no-deps "$URL"; then
        if have_fa_with_sm100; then
            log "prebuilt flash-attn wheel already carries sm_90 + sm_100; keeping it"
            python -c "import flash_attn; print('flash_attn', flash_attn.__version__)"
            log "40_flash_attn OK (prebuilt)"; exit 0
        fi
        log "prebuilt wheel lacks sm_100 -> uninstall, build from source"
        pip uninstall -y flash-attn flash_attn || true
    else
        log "prebuilt wheel not available for ${WHL}; building from source"
    fi
fi

log "source build: FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS} MAX_JOBS=${MAX_JOBS}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE
pip download --no-deps --no-build-isolation --no-binary :all: -d /tmp/fa-src "flash-attn==${FLASH_ATTN_VERSION}"
mkdir -p /tmp/fa-build && cd /tmp/fa-build && rm -rf flash-attn-* flash_attn-*
tar xzf /tmp/fa-src/flash*attn-${FLASH_ATTN_VERSION}.tar.gz
cd flash*attn-${FLASH_ATTN_VERSION}
grep -n "FLASH_ATTN_CUDA_ARCHS\|compute_100\|compute_90" setup.py | head -20 || true
if ! grep -q FLASH_ATTN_CUDA_ARCHS setup.py; then
    log "NOTE: this flash-attn version has no FLASH_ATTN_CUDA_ARCHS; it will compile its default list for nvcc 12.8 (sm_80/90/100/120) -- longer build, still correct"
fi
time pip install --no-build-isolation --no-deps -v . 2>&1 | tail -40
cd / && rm -rf /tmp/fa-build /tmp/fa-src
have_fa_with_sm100 || { log "FAIL: flash_attn built without sm_90+sm_100"; exit 1; }
python -c "import flash_attn; from flash_attn import flash_attn_varlen_qkvpacked_func; print('flash_attn', flash_attn.__version__)"
log "40_flash_attn OK (source)"
