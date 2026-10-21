#!/bin/bash
#SBATCH --job-name=s3pair
#SBATCH --partition=gpu,preempt
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=pax007,pax051
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/m4_scratch/determinism/study/logs/%x_%A_%a.log
# Paired base-vs-knobs Stage-3 study: each array task takes SHARD events of LIST and runs them
# TWICE on the SAME GPU, in one python process per arm (pinned spconv, --deterministic):
#   base  : historical handoff (exact centroid, hard tau_loose cut)
#   knobs : --stage3-recenter-snap-cm 8 --stage3-nu-keep-band 0.05 --stage3-nu-keep-radius-cm 1.5
# ARM / ARMFLAGS rename and re-flag the second arm (e.g. ARM=snap ARMFLAGS="--stage3-recenter-snap-cm 8"),
# RUN_BASE=0 skips the base arm when its outputs already exist; pair_summary.py --arm ARM reads the result.
# then distills both arms with particle_eval/analyze_event.py. Idempotent (skip-existing), requeue-safe.
# Study dir layout (ST): lists/<LIST>, out/<NAME>/{base,knobs}, analysis/<NAME>/{base,knobs}, logs/.
#   NAME=isogamma  LIST=lists/isogamma_conv3000.txt SHARD=250 EXTRA="--flash-recover-gamma-scale 0.8325" sbatch --array=0-11 submit_pair_study.sh
#   NAME=confusion LIST=lists/confusion2000.txt      SHARD=250 EXTRA=""                                   sbatch --array=0-7  submit_pair_study.sh
# then: python3 pair_summary.py isogamma --truth lists/isogamma_conv3000_truth.csv --study-dir $ST ; python3 pair_summary.py confusion
# (lists: select_isogamma_events.py; confusion2000 = larformer_reco/inputlists/merged_sp_confusion_test2000.txt in kpv2)
set -u
E=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env; S=$E/m4_scratch; R=$S/det_fix; K=$E/kpv2_pointcept
ST=$S/determinism/study; C=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
: "${NAME:?}" "${LIST:?}" "${SHARD:?}"; EXTRA=${EXTRA:-}
ARM=${ARM:-knobs}; ARMFLAGS=${ARMFLAGS-"--stage3-recenter-snap-cm 8 --stage3-nu-keep-band 0.05 --stage3-nu-keep-radius-cm 1.5"}; RUN_BASE=${RUN_BASE:-1}
T=${SLURM_ARRAY_TASK_ID:-0}; O=$ST/out/$NAME; A=$ST/analysis/$NAME; mkdir -p $O/base $O/$ARM $A/base $A/$ARM $ST/lists/shards
SL=$ST/lists/shards/${NAME}_$T.txt; sed -n "$((T*SHARD+1)),$(((T+1)*SHARD))p" $ST/$LIST > $SL
echo "task $T: $(wc -l < $SL) events  $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)  $(date)"
module load apptainer 2>/dev/null || true
export APPTAINERENV_LARFORMER_KPV2_ROOT=$K APPTAINERENV_LARFORMER_OLD_REPO=$E/pointcept
export APPTAINERENV_LARFORMER_BATTERY_SLICER_CKPT=$K/exp/larformer_slicer_s1_mixenriched_v1/model/epoch_2.pth
export APPTAINERENV_LARFORMER_KP_PARTICLE_CKPT=$K/exp/larformer_particle_s1cache_m2frecipe_rebal_v2_warm2_cew/model/epoch_6.pth
export APPTAINERENV_LARFORMER_KP_KEYPOINT_CKPT=$K/exp/larformer_keypoint2_particle_cachedpredmask_v1/model/epoch_30.pth
export APPTAINERENV_LARFORMER_SONATA_PRETRAIN=$E/pointcept/sonata/lartpc_v6_h200_noghosts_pretrain_logspace_resume/model/epoch_42.pth
export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG=:4096:8 APPTAINERENV_HDF5_USE_FILE_LOCKING=FALSE
export APPTAINERENV_PYTHONPATH=$R
# drop any output a killed job left unreadable (writes are atomic, so this is belt and braces)
apptainer exec -B /cluster:/cluster $C python3 - $O/base $O/$ARM <<'PY'
import sys, os, glob, h5py
for d in sys.argv[1:]:
    for p in glob.glob(os.path.join(d, "stage3pred_*.h5")):
        try:
            h5py.File(p, "r").close()
        except Exception:
            print("removing unreadable", p); os.remove(p)
PY
run_arm() { # arm extra...
  local arm=$1; shift
  echo "=== $arm  $(date)"
  apptainer exec --nv -B /cluster:/cluster $C bash -c "cd $R && python3 tools/larformer/run_larformer_stage3_inference.py --input-mode full-cascade \
    --config configs/lartpc/larformer/stage3_particle/larformer-fullcascade-v6lantern-envslicer-tau020.py \
    --weights $S/smoke/epoch_6.particle_segmenter.pth --input-list $SL --output-dir $O/$arm \
    --flash-recover-k 3 --deterministic --device cuda $EXTRA $*" > $O/$arm/shard_$T.log 2>&1
  echo "    $arm exit $?  tracebacks=$(grep -c -i traceback $O/$arm/shard_$T.log)  $(grep -o 'recenter_snap_cm.*' $O/$arm/shard_$T.log | head -1 | cut -c1-80)"
  tail -2 $O/$arm/shard_$T.log
}
[ "$RUN_BASE" = 1 ] && run_arm base
run_arm $ARM $ARMFLAGS
echo "=== analyze  $(date)"
apptainer exec -B /cluster:/cluster $C bash -c "cd $R && python3 - $SL $O $A $ARM" <<'PY'
import sys, os
sys.path.insert(0, "lartpc/larformer_analysis/particle_eval")
from analyze_event import analyze_event
sl, O, A, arm2 = sys.argv[1:5]
n = 0
for ln in open(sl):
    stem = os.path.basename(ln.strip())[:-3]
    for arm in ("base", arm2):
        src = os.path.join(O, arm, f"stage3pred_{stem}.h5")
        if not os.path.exists(src): print("missing", src); continue
        if os.path.exists(os.path.join(A, arm, f"perevent_{stem}.h5")) or os.path.exists(os.path.join(A, arm, f"skipped_{stem}.h5")): continue
        analyze_event(src, os.path.join(A, arm), arm); n += 1
print("analyzed", n)
PY
echo "=== done $(date)"
