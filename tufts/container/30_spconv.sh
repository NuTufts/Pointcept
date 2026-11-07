#!/bin/bash
# Step 3 (inside sandbox): spconv 2.3.8 / cumm 0.8.2 cu128 wheels from the
# Pointcept releases (the maintainer's recommended route, PTv3 issue #159).
# Fails unless the CUDA .so carries both sm_90 and sm_100.
source "$(dirname "$0")/common.sh"
log "=== 30_spconv"
TAG=$(cat "$IN_INFO/pytag")
CUMM_WHL="cumm_cu128-${CUMM_VERSION}-${TAG}-${TAG}-manylinux_2_28_x86_64.whl"
SPCONV_WHL="spconv_cu128-${SPCONV_VERSION}-${TAG}-${TAG}-manylinux_2_28_x86_64.whl"
pip install "https://github.com/Pointcept/cumm/releases/download/v${CUMM_VERSION}/${CUMM_WHL}"
pip install "https://github.com/Pointcept/spconv/releases/download/v${SPCONV_VERSION}/${SPCONV_WHL}"
python -c "import cumm, spconv, spconv.pytorch as sp; print('cumm', cumm.__version__, 'spconv', spconv.__version__)"
# The sparse-conv kernels live in spconv's core_cc.so; cumm's compiled part is
# host-side tooling (in the working cu124 image cumm carries no CUDA code at all,
# and the cu128 cumm wheel has only a vestigial sm_52 cubin). Enforce spconv only.
ok=1
d=$(pkg_dir spconv)
so=$(first_cuda_so "$d") || { log "no CUDA .so under $d"; ok=0; }
[[ -n "${so:-}" ]] && { arch_check spconv "$so" || ok=0; }
for f in $(find "$d" -name '*.so'); do [[ "$f" == "${so:-}" ]] || { cuobjdump --list-elf "$f" >/dev/null 2>&1 && { arch_check spconv "$f" || ok=0; }; } || true; done
for f in $(find "$(pkg_dir cumm)" -name '*.so'); do cuobjdump --list-elf "$f" >/dev/null 2>&1 && { arch_check cumm "$f" || log "(cumm arch list is informational only)"; } || true; done
[[ $ok == 1 ]] || { log "FAIL: spconv cu128 wheel lacks sm_90 or sm_100 -- fallback 3 in the plan (source build via Pointcept/spconv_package)"; exit 1; }
log "30_spconv OK"
