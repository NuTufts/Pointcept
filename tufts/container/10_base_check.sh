#!/bin/bash
# Step 1 (inside sandbox): verify the base image is what the plan assumes.
source "$(dirname "$0")/common.sh"
log "=== 10_base_check"
uname -m; cat /etc/os-release | head -2
python --version
which python pip
nvcc --version | tail -2
which cuobjdump
python - <<'PY'
import os, sys, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("cxx11abi", torch._C._GLIBCXX_USE_CXX11_ABI)
try:
    import torchvision; print("torchvision", torchvision.__version__)
except Exception as e: print("torchvision missing:", e)
try:
    import torchaudio; print("torchaudio", torchaudio.__version__)
except Exception as e: print("torchaudio missing:", e)
exp_t, exp_c = os.environ["EXPECT_TORCH"], os.environ["EXPECT_CUDA"]
assert torch.__version__.startswith(exp_t), f"torch {torch.__version__} != {exp_t}"
assert torch.version.cuda.startswith(exp_c), f"cuda {torch.version.cuda} != {exp_c}"
assert sys.version_info[:2] in [(3, 11), (3, 12)], sys.version_info
if sys.version_info[:2] != (3, 11):
    print("WARNING: Python is not 3.11; wheels will use", f"cp{sys.version_info[0]}{sys.version_info[1]}")
PY
PYTAG > "$IN_INFO/pytag"
log "pytag $(cat $IN_INFO/pytag)"
# Confirm pip can write to site-packages (rootless sandbox: files are owned by us)
SP=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'); touch "$SP/.writetest" && rm "$SP/.writetest"
log "site-packages writable: $SP"
log "10_base_check OK"
