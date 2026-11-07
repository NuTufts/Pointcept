#!/bin/bash
# Step 6a (inside sandbox): nice-to-haves. cuML/cuPy are used only by
# tools/visualize_sonata_*; CLIP by a few models we do not run. Allowed to fail,
# but torch must be unchanged afterwards (the constraints file enforces that).
source "$(dirname "$0")/common.sh"
log "=== 70_optional"

# X11 / GL runtime libraries for open3d (the slim PyTorch image has none). apt
# cannot install rootless, but downloading the .debs and unpacking them into the
# sandbox root works because we own every file in the sandbox.
if ! ldconfig -p 2>/dev/null | grep -q libX11.so.6; then
    mkdir -p /tmp/debs && cd /tmp/debs && rm -f *.deb
    apt-get download libx11-6 libxcb1 libxau6 libxdmcp6 libgl1 libglvnd0 libglx0 libgomp1 libbsd0 libmd0 2>&1 | tail -1 || true
    for d in *.deb; do dpkg -x "$d" / ; done
    cd / && rm -rf /tmp/debs
    ls /usr/lib/x86_64-linux-gnu/libX11.so.6 /usr/lib/x86_64-linux-gnu/libGL.so.1 && log "X11/GL libs unpacked" || log "WARNING X11/GL libs still missing"
fi
python -c "import open3d; print('open3d', open3d.__version__)" || log "WARNING open3d import still failing (optional; not on the LArTPC training path)"

# cuML / cuPy: used only by tools/visualize_sonata_*. Their import needs a GPU
# driver, so on a CPU build node only the install can be checked.
pip install --extra-index-url=https://pypi.nvidia.com "cuml-cu12==25.2.*" "cupy-cuda12x==13.6.0" \
    && pip show cuml-cu12 cupy-cuda12x | grep -E "^(Name|Version)" \
    || log "WARNING cuml/cupy not installed (optional)"
python -c "import cuml, cupy" 2>/dev/null && log "cuml/cupy import OK" || log "NOTE cuml/cupy import not testable without a GPU driver (checked in smoke_gpu)"

# CLIP: the image has no git -> install from the GitHub archive
pip install https://github.com/openai/CLIP/archive/refs/heads/main.zip || log "WARNING CLIP not installed (optional)"
python -c "import torch, numpy; assert torch.__version__.startswith('2.7.1'), torch.__version__; assert numpy.__version__=='2.0.2'; print('torch', torch.__version__, 'numpy', numpy.__version__, 'unchanged')"
log "70_optional done"
