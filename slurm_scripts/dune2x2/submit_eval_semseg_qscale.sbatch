#!/bin/bash
# Inference-time charge-scale test (final hits): 6.5 with Q*QS and 6.2 with Q/QS, for several models.
#   sbatch slurm_scripts/dune2x2/submit_eval_semseg_qscale.sbatch   (env QS, default 0.835 = 6.2/6.5 charge per hit)
# MODELS: space-separated  name:dir[:ckpt]  (ckpt for fully trained / LoRA models, omitted for frozen probes)
#SBATCH --job-name=2x2_qscale
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=logs/2x2_qscale.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
F=/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/filelists
QS=${QS:-0.835}; INV=$(python3 -c "print(1/$QS)")
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
for m in $MODELS; do
  IFS=: read name dir ck <<< "$m"; CK=${ck:+--ckpt $dir/model/$ck}
  O=exp/dune2x2/shift_semseg/qscale_${QS}/$name
  echo "=== $name"
  apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO WANDB_MODE=disabled && \
    python3 tools/dune2x2/eval_semseg_shift.py --probe-dir $dir $CK --out $O --workers 9 --lists cv65=$F/MiniRun6.5_1E19_RHC.final.pairedtest.txt cv62=$F/MiniRun6.2_1E19_RHC.final.pairedtest.txt 2>&1 | grep '^cv' ; \
    python3 tools/dune2x2/eval_semseg_shift.py --probe-dir $dir $CK --out $O --workers 9 --q-scale $QS --lists cv65scaled=$F/MiniRun6.5_1E19_RHC.final.pairedtest.txt 2>&1 | grep '^cv' ; \
    python3 tools/dune2x2/eval_semseg_shift.py --probe-dir $dir $CK --out $O --workers 9 --q-scale $INV --lists cv62scaled=$F/MiniRun6.2_1E19_RHC.final.pairedtest.txt 2>&1 | grep '^cv'"
done
echo "=== rc=$? $(date)"
