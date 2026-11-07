#!/bin/bash
# Shared settings for the Tufts cu128 Pointcept container build.
# Sourced by build_sandbox.sbatch on the host; the same variables are exported
# into the sandbox for the numbered install scripts.
# See docs/B200_CONTAINER_BUILD_PLAN_2026-11-07.md.

export BUILD_ROOT=${BUILD_ROOT:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build}
export REPO=${REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
export SCRIPTS_DIR=${SCRIPTS_DIR:-$REPO/tufts/container}

export BASE_IMAGE=${BASE_IMAGE:-docker://pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel}
export IMAGE_TAG=${IMAGE_TAG:-cu128_torch2.7.1}
export SANDBOX=${SANDBOX:-$BUILD_ROOT/sandbox_${IMAGE_TAG}}
export OUT_SIF=${OUT_SIF:-$BUILD_ROOT/pointcept_${IMAGE_TAG}.sif}
# Final home after GPU validation (copied by hand, never overwrites pointcept_cuml.sif):
export FINAL_SIF=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_${IMAGE_TAG}.sif

# Apptainer scratch: never /tmp on a login node (tmpfs in RAM).
export APPTAINER_TMPDIR=$BUILD_ROOT/tmp
export APPTAINER_CACHEDIR=$BUILD_ROOT/cache
export TMPDIR=$BUILD_ROOT/tmp

# Expected base-image versions (10_base_check.sh aborts on a mismatch).
export EXPECT_TORCH=${EXPECT_TORCH:-2.7.1}
export EXPECT_CUDA=${EXPECT_CUDA:-12.8}
export EXPECT_TORCHVISION=${EXPECT_TORCHVISION:-0.22.1}
export EXPECT_TORCHAUDIO=${EXPECT_TORCHAUDIO:-2.7.1}
export PYG_INDEX=${PYG_INDEX:-https://data.pyg.org/whl/torch-2.7.0+cu128.html}
export FA_TORCH_TAG=${FA_TORCH_TAG:-torch2.7}

# GPU architectures: H200 (sm_90) + B200 (sm_100). No A100, no PTX.
export TORCH_CUDA_ARCH_LIST="9.0;10.0"
export CUMM_CUDA_ARCH_LIST="9.0;10.0"
export FLASH_ATTN_CUDA_ARCHS="90;100"
export MAX_JOBS=${MAX_JOBS:-8}
export FORCE_CUDA=1

# Pinned versions (architecture-independent packages copied from pointcept_cuml.sif).
export FLASH_ATTN_VERSION=2.8.0.post2
export SPCONV_VERSION=2.3.8
export CUMM_VERSION=0.8.2

# Inside-sandbox paths
export IN_SCRIPTS=/build_scripts          # bind of $SCRIPTS_DIR
export IN_LIBS=/opt/pointcept_libs        # copy of $REPO/libs (the repo itself is never written)
export IN_INFO=/opt/build_info            # version table, pip freeze, cuobjdump table
export PIP_CACHE_DIR=/tmp/pip-cache       # /tmp inside the sandbox is a bind of $BUILD_ROOT/tmp

mkdir -p "$BUILD_ROOT/tmp" "$BUILD_ROOT/cache" "$BUILD_ROOT/logs"
