#!/bin/bash
# Step 6b (inside sandbox): import everything, write the version table, and
# scan every CUDA .so in site-packages for sm_90 / sm_100. Required modules
# must carry both.
source "$(dirname "$0")/common.sh"
log "=== 90_cpu_smoke"
python - <<'PY' | tee "$IN_INFO/VERSIONS.txt"
import importlib, sys, torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "arch_list", torch.cuda.get_arch_list())
for m in ["torchvision","numpy","h5py","scipy","timm","spconv","cumm","flash_attn","torch_scatter","torch_cluster","torch_sparse",
          "torch_geometric","pointops","pointgroup_ops","pointops2","pointseg","open3d","SharedArray","wandb","tensorboardX","cuml","cupy","clip"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__, str(e)[:80])
PY
pip list --format=freeze > "$IN_INFO/pip_freeze.txt"
# torch.cuda.get_arch_list() is empty on a node without a GPU; the cuobjdump scan
# of libtorch_cuda.so below is the authoritative check here.
python -c "import torch; print('torch.cuda.get_arch_list() (empty without a GPU):', torch.cuda.get_arch_list())"

: > "$IN_INFO/arch_table.txt"
SP=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
fail=0
arch_check torch "$(pkg_dir torch)/lib/libtorch_cuda.so" || fail=1
for req in spconv flash_attn torch_scatter torch_cluster pointops pointgroup_ops; do
    python -c "import $req" 2>/dev/null || { log "MISSING $req"; fail=1; continue; }
    found=0
    while IFS= read -r f; do found=1; arch_check "$req" "$f" || fail=1; done < <(cuda_sos_for "$req")
    [[ $found == 1 ]] || { log "no CUDA .so found for $req"; fail=1; }
done
for opt in torch_sparse pointops2 pointseg; do
    while IFS= read -r f; do arch_check "$opt" "$f" || log "(optional $opt lacks an arch)"; done < <(cuda_sos_for "$opt" 2>/dev/null)
done
cat "$IN_INFO/arch_table.txt"
[[ $fail == 0 ]] || { log "FAIL: a required module lacks sm_90 or sm_100"; exit 1; }
log "90_cpu_smoke OK"
