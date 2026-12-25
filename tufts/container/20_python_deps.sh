#!/bin/bash
# Step 2 (inside sandbox): architecture-independent Python deps, pinned to the
# versions in pointcept_cuml.sif (tufts/container/pins_from_pointcept_cuml.txt).
source "$(dirname "$0")/common.sh"
log "=== 20_python_deps"
pip install --upgrade pip setuptools wheel
pip install \
    numpy==2.0.2 \
    h5py==3.14.0 \
    scipy==1.15.2 \
    scikit-learn==1.8.0 \
    pandas==2.2.3 \
    einops==0.8.1 \
    addict==2.4.0 \
    yapf==0.43.0 \
    plyfile==1.1 \
    tensorboard==2.19.0 \
    tensorboardX==2.6.2.2 \
    wandb==0.20.1 \
    timm==1.0.15 \
    ftfy==6.3.1 \
    pyyaml termcolor regex tqdm \
    SharedArray \
    ninja packaging psutil \
    pccm ccimport pybind11 fire sympy
# open3d: the old image has a dev build (0.19.0+3c227d5); the PyPI release is the fallback
pip install open3d-cpu==0.19.0 || pip install open3d==0.19.0 || log "WARNING open3d not installed"
python - <<'PY'
import numpy, h5py, scipy, timm, einops, addict, yapf, plyfile, tensorboardX, wandb, SharedArray, torch
print("numpy", numpy.__version__, "h5py", h5py.__version__, "scipy", scipy.__version__, "timm", timm.__version__)
print("torch still", torch.__version__)
assert numpy.__version__ == "2.0.2"
PY
log "20_python_deps OK"
