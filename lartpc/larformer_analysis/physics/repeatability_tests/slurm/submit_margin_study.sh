#!/bin/bash
#SBATCH --job-name=marginval
#SBATCH --partition=gpu,preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/m4_scratch/determinism/logs/margin_%j.log
# Cross-GPU margin study. Runs the six smoke events twice on this GPU:
#   base   : pinned spconv, historical Stage-3 handoff (exact centroid, hard τ_loose cut)
#   margin : + --stage3-recenter-snap-cm 8 --stage3-nu-keep-band 0.05 --stage3-nu-keep-radius-cm 1.5
# Submit once with --gres=gpu:l40s:1 and once with --gres=gpu:a100:1, then compare the two
# job directories with xarch_report.py.
#   sbatch --gres=gpu:l40s:1 submit_margin_study.sh l40s ; sbatch --gres=gpu:a100:1 submit_margin_study.sh a100
# Paths below are the 2026-10-21 scratch layout (m4_scratch worktree, smoke lists, weights); adjust E/S/R/K/O.
set -u
TAG=${1:-run}
E=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env; S=$E/m4_scratch; R=$S/det_fix; K=$E/kpv2_pointcept
C=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
O=$S/determinism/out/margin_${TAG}_$SLURM_JOB_ID; mkdir -p $O
module load apptainer 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; hostname
export APPTAINERENV_LARFORMER_KPV2_ROOT=$K APPTAINERENV_LARFORMER_OLD_REPO=$E/pointcept
export APPTAINERENV_LARFORMER_BATTERY_SLICER_CKPT=$K/exp/larformer_slicer_s1_mixenriched_v1/model/epoch_2.pth
export APPTAINERENV_LARFORMER_KP_PARTICLE_CKPT=$K/exp/larformer_particle_s1cache_m2frecipe_rebal_v2_warm2_cew/model/epoch_6.pth
export APPTAINERENV_LARFORMER_KP_KEYPOINT_CKPT=$K/exp/larformer_keypoint2_particle_cachedpredmask_v1/model/epoch_30.pth
export APPTAINERENV_LARFORMER_SONATA_PRETRAIN=$E/pointcept/sonata/lartpc_v6_h200_noghosts_pretrain_logspace_resume/model/epoch_42.pth
export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG=:4096:8 APPTAINERENV_HDF5_USE_FILE_LOCKING=FALSE
export APPTAINERENV_PYTHONPATH=$R
run_ev() { # ev outdir extra...
  local ev=$1 OUT=$2; shift 2; mkdir -p $OUT
  apptainer exec --nv -B /cluster:/cluster $C bash -c "cd $R && python3 tools/larformer/run_larformer_stage3_inference.py --input-mode full-cascade \
    --config configs/lartpc/larformer/stage3_particle/larformer-fullcascade-v6lantern-envslicer-tau020.py \
    --weights $S/smoke/epoch_6.particle_segmenter.pth --input-list $S/smoke/lists/s3/$ev.txt --output-dir $OUT --max-events 1 \
    --flash-recover-k 3 --deterministic --device cuda $*" > $OUT/$ev.log 2>&1
  echo "    $ev exit $?  $(grep -c -i traceback $OUT/$ev.log) tracebacks  $(grep -o 'recenter_snap_cm.*' $OUT/$ev.log | head -1 | cut -c1-90)"
}
echo "=================== base  $(date)"
for ev in ev0 ev1 ev2 ev3 ev4 ev5; do run_ev $ev $O/base; done
echo "=================== margin  $(date)"
for ev in ev0 ev1 ev2 ev3 ev4 ev5; do run_ev $ev $O/margin --stage3-recenter-snap-cm 8 --stage3-nu-keep-band 0.05 --stage3-nu-keep-radius-cm 1.5; done
echo "=================== same-GPU base vs margin (expect only Stage-3 input/recentering-driven differences)"
apptainer exec -B /cluster:/cluster $C python3 $S/compare_h5.py $O/base $O/margin --max-print 12 2>&1 | grep -v SINGULARITY
echo "=== done $(date)"
