#!/bin/bash
# Step 5a (inside sandbox): torch_scatter / torch_cluster / torch_sparse at the
# versions of the current image, from the PyG pt27cu128 wheel index. The PyG
# wheels' arch list is not documented: check, and rebuild from source for
# sm_90+sm_100 if a wheel lacks either (scatter and cluster are what the
# running code imports; sparse is best-effort).
source "$(dirname "$0")/common.sh"
log "=== 50_pyg"
pip install torch_scatter==2.1.2 torch_sparse==0.6.18 torch_cluster==1.6.3 -f "$PYG_INDEX"
pip install torch-geometric==2.6.1

rebuild_from_source() {   # <pip name> <version>
    log "rebuilding $1==$2 from source for TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
    pip uninstall -y "$1" || true
    FORCE_CUDA=1 pip install --no-build-isolation --no-binary :all: "$1==$2"
}
ok=1
for spec in torch_scatter:2.1.2:required torch_cluster:1.6.3:required torch_sparse:0.6.18:optional; do
    IFS=: read -r name ver need <<<"$spec"
    d=$(pkg_dir $name)
    so=$(first_cuda_so "$d") || { log "$name: no CUDA .so"; so=""; }
    if [[ -z "$so" ]] || ! arch_check "$name" "$so"; then
        if rebuild_from_source "$name" "$ver"; then
            d=$(pkg_dir $name); so=$(first_cuda_so "$d") && arch_check "$name" "$so" || { [[ $need == required ]] && ok=0; }
        else
            [[ $need == required ]] && ok=0
        fi
    fi
done
python -c "import torch_scatter, torch_cluster, torch_geometric; print('torch_scatter', torch_scatter.__version__, 'torch_cluster', torch_cluster.__version__, 'pyg', torch_geometric.__version__)"
python -c "import torch_sparse; print('torch_sparse', torch_sparse.__version__)" || log "WARNING torch_sparse import failed (optional)"
[[ $ok == 1 ]] || { log "FAIL: torch_scatter/torch_cluster without sm_90+sm_100"; exit 1; }
log "50_pyg OK"
