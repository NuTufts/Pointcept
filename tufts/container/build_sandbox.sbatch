#!/bin/bash
# Build the cu128 Pointcept container (H200 + B200) as a rootless Apptainer
# sandbox in a CPU job, then pack it into a .sif.
# Plan: docs/B200_CONTAINER_BUILD_PLAN_2026-11-07.md.  Usage:
#   sbatch tufts/container/build_sandbox.sbatch            # full build
#   START_STEP=40 sbatch tufts/container/build_sandbox.sbatch   # resume at a step (sandbox kept)
#   STOP_STEP=60 ...   # stop after a step;  SKIP_SIF=1 to leave the sandbox unpacked
#SBATCH --job-name=pc_cu128_build
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/logs/build.%j.log
set -uo pipefail
# The cluster default umask is 0007: files pip writes in the sandbox would be mode 660 and
# unreadable when the image runs under the setuid apptainer (found 2026-11-07). Make
# everything created from here on world-readable; the pre-pack chmod below fixes the rest.
umask 022
# Slurm copies this script to /var/spool, so locate env.sh explicitly (SCRIPTS_DIR overrides).
HERE=${SCRIPTS_DIR:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept/tufts/container}
[[ -f "$HERE/env.sh" ]] || { echo "env.sh not found in $HERE"; exit 1; }
source "$HERE/env.sh"
START_STEP=${START_STEP:-0}; STOP_STEP=${STOP_STEP:-99}
echo "=== $(date) host $(hostname) job ${SLURM_JOB_ID:-none}  cpus ${SLURM_CPUS_PER_TASK:-?}"
echo "BASE_IMAGE=$BASE_IMAGE  SANDBOX=$SANDBOX  OUT_SIF=$OUT_SIF  START_STEP=$START_STEP STOP_STEP=$STOP_STEP"
module purge 2>/dev/null || true
APP=/usr/bin/apptainer; $APP --version
df -h "$BUILD_ROOT" | tail -1

# --- step 0: pull the base image as a writable sandbox
if (( START_STEP <= 0 )); then
    if [[ -d "$SANDBOX" && "${FORCE_PULL:-0}" != 1 ]]; then
        echo "sandbox exists, not re-pulling (FORCE_PULL=1 to redo)"
    else
        rm -rf "$SANDBOX"
        time $APP build --sandbox "$SANDBOX" "$BASE_IMAGE" || { echo "FAIL sandbox pull"; exit 1; }
    fi
fi
[[ -d "$SANDBOX" ]] || { echo "no sandbox at $SANDBOX"; exit 1; }

# --- copy libs/ (read-only use of the repo) and record provenance
mkdir -p "$SANDBOX$IN_LIBS" "$SANDBOX$IN_INFO" "$SANDBOX$IN_SCRIPTS"
rsync -a --delete --exclude build --exclude dist --exclude '*.egg-info' "$REPO/libs/" "$SANDBOX$IN_LIBS/"
{ echo "repo $REPO"; echo "commit $(git -C "$REPO" rev-parse HEAD)"; echo "libs status:"; git -C "$REPO" status --short libs/; echo "built $(date -Is) job ${SLURM_JOB_ID:-none}"; } > "$SANDBOX$IN_LIBS/GIT_COMMIT"
cp "$REPO/tufts/container/pins_from_pointcept_cuml.txt" "$SANDBOX$IN_INFO/" 2>/dev/null || true

# Environment passed into the sandbox (apptainer forwards the host env; make the important ones explicit)
ENVARGS=()
for v in TORCH_CUDA_ARCH_LIST CUMM_CUDA_ARCH_LIST FLASH_ATTN_CUDA_ARCHS MAX_JOBS FORCE_CUDA \
         FLASH_ATTN_VERSION SPCONV_VERSION CUMM_VERSION EXPECT_TORCH EXPECT_CUDA PYG_INDEX FA_TORCH_TAG \
         IN_SCRIPTS IN_LIBS IN_INFO PIP_CACHE_DIR FA_SKIP_PREBUILT; do
    [[ -n "${!v:-}" ]] && ENVARGS+=(--env "$v=${!v}")
done
run_step() {   # <NN> <script>
    local n=$1 s=$2
    (( n < START_STEP || n > STOP_STEP )) && { echo "skip $s"; return 0; }
    echo "=== $(date) step $s"
    $APP exec --writable --no-home --cleanenv "${ENVARGS[@]}" \
        --bind "$SCRIPTS_DIR:$IN_SCRIPTS" --bind "$BUILD_ROOT/tmp:/tmp" \
        "$SANDBOX" bash "$IN_SCRIPTS/$s" 2>&1 | tee "$BUILD_ROOT/logs/${s%.sh}.${SLURM_JOB_ID:-x}.log"
    local rc=${PIPESTATUS[0]}
    (( rc == 0 )) || { echo "FAIL step $s rc=$rc  (fix, then START_STEP=$n sbatch ...)"; exit $rc; }
}
run_step 10 10_base_check.sh
run_step 20 20_python_deps.sh
run_step 30 30_spconv.sh
run_step 40 40_flash_attn.sh
run_step 50 50_pyg.sh
run_step 60 60_pointcept_libs.sh
run_step 70 70_optional.sh
run_step 90 90_cpu_smoke.sh

# --- runtime environment + labels baked into the image
mkdir -p "$SANDBOX/.singularity.d/env"
cat > "$SANDBOX/.singularity.d/env/95-pointcept.sh" <<EOF
# pointcept_${IMAGE_TAG}: H200 (sm_90) + B200 (sm_100)
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
export PYTHONUNBUFFERED=1
# torch>=2.6 defaults torch.load(weights_only=True); Pointcept's checkpoint hooks
# call torch.load without the flag. Restore the torch 2.5 behaviour without a code change.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# \$HOME is bind-mounted and ~/.local/lib/python3.11/site-packages holds eggs built for the
# old image (pointops sm_60/80/90, pointgroup_ops, xformers): Python's user site would
# shadow this image's packages (found on B200 2026-11-07: "no kernel image" from the
# user-site pointops). Ignore the user site inside this image.
export PYTHONNOUSERSITE=1
EOF
chmod 755 "$SANDBOX/.singularity.d/env/95-pointcept.sh"
cp "$SANDBOX$IN_INFO/VERSIONS.txt" "$BUILD_ROOT/pointcept_${IMAGE_TAG}.VERSIONS.txt" 2>/dev/null || true
cp "$SANDBOX$IN_INFO/arch_table.txt" "$BUILD_ROOT/pointcept_${IMAGE_TAG}.arch_table.txt" 2>/dev/null || true
cp "$SANDBOX$IN_INFO/pip_freeze.txt" "$BUILD_ROOT/pointcept_${IMAGE_TAG}.pip_freeze.txt" 2>/dev/null || true

# --- pack
if [[ "${SKIP_SIF:-0}" == 1 || STOP_STEP -lt 90 ]]; then echo "SKIP_SIF / STOP_STEP: sandbox left at $SANDBOX"; exit 0; fi
echo "=== $(date) making the sandbox world-readable (files a+r, dirs a+rx) before packing"
time chmod -R a+rX "$SANDBOX" 2>&1 | grep -v "Operation not permitted" | head -5
echo "mode histogram of site-packages after chmod:"; find "$SANDBOX/opt/conda/lib/python3.11/site-packages" -maxdepth 2 -type f | head -3000 | xargs stat -c "%a" | sort | uniq -c | sort -rn | head -4
echo "=== $(date) packing $OUT_SIF"
rm -f "$OUT_SIF"
time $APP build "$OUT_SIF" "$SANDBOX" || { echo "FAIL sif build"; exit 1; }
ls -la "$OUT_SIF"
# open it with the runtime version the launchers use
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid 2>/dev/null
apptainer exec "$OUT_SIF" python -c "import torch, spconv, flash_attn, pointops, torch_scatter; print('sif opens under', '$(apptainer --version)', torch.__version__)" \
    || echo "WARNING: sif did not open under apptainer/1.2.4-suid"
echo "=== $(date) DONE. Next: GPU validation -- tufts/container/smoke_gpu.sbatch (see README)"
