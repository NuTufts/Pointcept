#!/bin/bash
#SBATCH --job-name=kernelprobe
#SBATCH --partition=gpu,preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kernel_probe_%j.log
# Op-level determinism probe (test 5 in ../README.md). Runs the deghoster / whole slicer on ONE
# event in several processes, fingerprints every module's input/output, and reports the first op
# whose output differs with identical input, plus which spconv kernel each process picked.
#   sbatch --gres=gpu:l40s:1 submit_kernel_probe.sh            # pin a GPU type with --gres / --nodelist
# env: CONFIG, WEIGHTS, EVENT_LIST (one merged_h5 path), REPO (default: this checkout),
#      CONTAINER, OUTDIR (default workdir/kernel_probe_<jobid>)
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd $HERE/../../../../.. && pwd)}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
CONFIG=${CONFIG:-configs/lartpc/larformer/stage3_particle/larformer-fullcascade-v6lantern-envslicer-tau020.py}
WEIGHTS=${WEIGHTS:?set WEIGHTS=<particle_segmenter .pth>}
EVENT_LIST=${EVENT_LIST:?set EVENT_LIST=<txt with one merged_h5 path>}
OUT=${OUTDIR:-$HERE/../workdir/kernel_probe_${SLURM_JOB_ID:-local}}; mkdir -p $OUT
module load apptainer 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; hostname
export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG=:4096:8 APPTAINERENV_HDF5_USE_FILE_LOCKING=FALSE
export APPTAINERENV_PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
for v in LARFORMER_KPV2_ROOT LARFORMER_OLD_REPO LARFORMER_BATTERY_SLICER_CKPT LARFORMER_KP_PARTICLE_CKPT \
         LARFORMER_KP_KEYPOINT_CKPT LARFORMER_SONATA_PRETRAIN PYSBN_DETINFO_PATH; do
  [ -n "${!v:-}" ] && export APPTAINERENV_$v=${!v}
done
PROBE=$HERE/../probe_kernel_determinism.py
COMMON="--config $CONFIG --weights $WEIGHTS --input-list $EVENT_LIST --repeats 2 --fresh 1 --perturb 1 --self-repeat 0 --dump-spconv"
px() { apptainer exec --nv -B /cluster:/cluster $CONTAINER bash -c "cd $REPO && python3 $PROBE --repo $REPO $*" 2>&1 \
       | grep -v "SINGULARITY\|\[LoRA\]\|first missing\|first unexpected\|missing=\|Loaded\|Injecting\|Stripping\|Total\|Trainable\|Base backbone\|LoRA A/B\|=====\|^\s*$"; }
for P in A B C; do echo "########## $P: deghoster, spconv C++ tuner (default)  $(date)"; px $COMMON --stage deghoster --out $OUT/dg_cpp_$P.json; done
echo "########## compare (default tuner)"; px --compare $OUT/dg_cpp_A.json $OUT/dg_cpp_B.json $OUT/dg_cpp_C.json
for P in A B C; do echo "########## $P: deghoster, Python tuner, timing choice  $(date)"; px $COMMON --stage deghoster --pin-spconv pyfree --out $OUT/dg_pyfree_$P.json; done
echo "########## compare (Python tuner, shows kernel picks)"; px --compare $OUT/dg_pyfree_A.json $OUT/dg_pyfree_B.json $OUT/dg_pyfree_C.json
for P in A B; do echo "########## $P: deghoster, canonical pinned  $(date)"; px $COMMON --stage deghoster --pin-spconv canonical --out $OUT/dg_canon_$P.json; done
echo "########## compare (canonical) -- PASS = IDENTICAL trace"; px --compare $OUT/dg_canon_A.json $OUT/dg_canon_B.json
for P in A B; do echo "########## $P: whole slicer, canonical pinned  $(date)"; px $COMMON --stage cascade --pin-spconv canonical --out $OUT/cas_canon_$P.json; done
echo "########## compare (canonical, whole slicer) -- PASS = IDENTICAL trace"; px --compare $OUT/cas_canon_A.json $OUT/cas_canon_B.json
echo "=== done $(date)"
