#!/bin/bash
# One 2x2 linear probe on one A100 (cu124 image, xformers), as the MicroBooNE probes (PI rule: probes on A100s).
#   sbatch slurm_scripts/dune2x2/submit_probe.sbatch <config.py> <weight.pth|None> <save_path> [extra --options tokens]
# B200 instead (cu128 image + flash_attn; often a shorter queue):
#   sbatch --partition=blackwell --constraint=b200 --export=ALL,PROBE_ARCH=b200 slurm_scripts/dune2x2/submit_probe.sbatch ...
# On success only the linear head is kept (probe checkpoints carry a copy of the frozen backbone).
#SBATCH --job-name=2x2_probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --exclude=pax007,pax050
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=logs/2x2_probe.%j.log
set -u
REPO=/cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
IMG=/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif
ARCH_OPT=""
if [ "${PROBE_ARCH:-a100}" = "b200" ]; then
  IMG=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif
  ARCH_OPT="model.backbone.backbone.flash_backend=flash_attn"
fi
CONFIG=${1:?config}; WEIGHT=${2:?weight}; SAVE_PATH=${3:?save_path}; shift 3
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
cd $REPO
echo "=== $(date) $(hostname) weight=$WEIGHT save=$SAVE_PATH extra=$*"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind /cluster:/cluster "$IMG" bash -c "cd $REPO && export PYTHONPATH=$REPO && \
  python3 tools/train.py --config-file $CONFIG --num-gpus 1 --options weight=$WEIGHT save_path=$SAVE_PATH $ARCH_OPT $*"
RC=$?; echo "probe rc=$RC $(date)"
if [ $RC -eq 0 ] && [ -f $SAVE_PATH/model/model_best.pth ]; then
  apptainer exec --bind /cluster:/cluster "$IMG" python3 -c "
import torch,sys; c=torch.load('$SAVE_PATH/model/model_best.pth',map_location='cpu',weights_only=False)
sd={k:v for k,v in c['state_dict'].items() if 'seg_head' in k}
torch.save(dict(state_dict=sd,epoch=c.get('epoch'),best_metric=c.get('best_metric_value')),'$SAVE_PATH/seg_head_best.pth'); print('head kept',list(sd))" \
  && rm -f $SAVE_PATH/model/*.pth
  touch $SAVE_PATH/.done
fi
exit $RC
