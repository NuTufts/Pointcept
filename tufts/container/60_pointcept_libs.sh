#!/bin/bash
# Step 5b (inside sandbox): Pointcept's own CUDA extensions, compiled UNMODIFIED
# from a copy of $REPO/libs at $IN_LIBS (the host script makes the copy; the
# repo is never written). pointops + pointgroup_ops are required by the running
# code; pointops2 + pointseg are optional.
source "$(dirname "$0")/common.sh"
log "=== 60_pointcept_libs  TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
cat "$IN_LIBS/GIT_COMMIT" 2>/dev/null || true

# sparsehash headers for pointgroup_ops: try apt, fall back to the header-only source tree.
INCLUDE_FLAG=""
if ! [ -e /usr/include/sparsehash/dense_hash_map ]; then
    if (apt-get update -y && apt-get install -y --no-install-recommends libsparsehash-dev && apt-get clean) 2>&1 | tail -3; then
        log "libsparsehash-dev installed via apt"
    else
        log "apt install failed (rootless); unpacking the header-only libsparsehash-dev .deb without root"
        rm -rf /opt/sparsehash && mkdir -p /opt/sparsehash /tmp/sparsehash-deb && cd /tmp/sparsehash-deb && rm -f *.deb
        apt-get download libsparsehash-dev 2>&1 | tail -1 || true
        ls *.deb >/dev/null 2>&1 || python -c "import urllib.request; urllib.request.urlretrieve('http://archive.ubuntu.com/ubuntu/pool/universe/s/sparsehash/libsparsehash-dev_2.0.4-1_all.deb', 'libsparsehash-dev.deb')"
        dpkg -x ./*.deb /opt/sparsehash
        if [ -e /opt/sparsehash/usr/include/sparsehash/internal/sparseconfig.h ] && [ -e /opt/sparsehash/usr/include/google/dense_hash_map ]; then
            INCLUDE_FLAG="--include_dirs=/opt/sparsehash/usr/include"
        else
            log "deb route failed; configuring the sparsehash source tree instead"
            rm -rf /opt/sparsehash && mkdir -p /opt/sparsehash && cd /opt/sparsehash
            python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/sparsehash/sparsehash/archive/refs/tags/sparsehash-2.0.4.tar.gz', '/tmp/sparsehash.tar.gz')"
            tar xzf /tmp/sparsehash.tar.gz --strip-components=1 && rm -f /tmp/sparsehash.tar.gz
            ./configure --prefix=/opt/sparsehash/install >/dev/null && make install >/dev/null
            [ -e /opt/sparsehash/install/include/sparsehash/internal/sparseconfig.h ] || { log "FAIL sparsehash"; exit 1; }
            INCLUDE_FLAG="--include_dirs=/opt/sparsehash/install/include"
        fi
        rm -rf /tmp/sparsehash-deb
        log "sparsehash headers: $INCLUDE_FLAG"
    fi
fi

build_lib() {   # <dir> <module-import-name> <required|optional> [extra setup args]
    local d=$1 mod=$2 need=$3; shift 3
    log "--- building $d"
    cd "$IN_LIBS/$d" && rm -rf build dist *.egg-info
    if python setup.py "$@" install 2>&1 | tail -15; then
        local so n=0 bad=0
        while IFS= read -r so; do
            n=$((n+1)); arch_check "$d" "$so" || bad=1
        done < <(cuda_sos_for "$mod")
        if (( n > 0 && bad == 0 )); then log "$d OK"; return 0; fi
        log "$d built but arch check failed (cuda .so found: $n)"
    fi
    [[ $need == required ]] && { log "FAIL $d"; return 1; }
    log "WARNING optional $d failed"; return 0
}
build_lib pointops pointops required
build_lib pointgroup_ops pointgroup_ops required $INCLUDE_FLAG
build_lib pointops2 pointops2 optional
build_lib pointseg pointseg optional
python -c "import pointops, pointgroup_ops; print('pointops + pointgroup_ops import OK')"
log "60_pointcept_libs OK"
