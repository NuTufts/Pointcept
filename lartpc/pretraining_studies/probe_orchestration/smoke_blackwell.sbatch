#!/bin/bash
# Blackwell (B200) container smoke test (PI 2026-11-06; CONFIG/RUN_DIR/NGPU/CONTAINER env overrides 2026-11-07): does pointcept_cuml.sif
# (torch 2.5.0+cu124, spconv 2.3.8, flash_attn 2.8.0.post2, local pointops) run on
# sm_100?  Step 1: device + kernel probes for each CUDA extension.  Step 2: a
# 2-GPU training start of the ttramp config into a throw-away run dir; the time
# limit ends it after a few hundred iterations.  Not a fit cell.
#SBATCH --job-name=smoke_blackwell
#SBATCH --partition=blackwell
#SBATCH --constraint=b200
#SBATCH --gres=gpu:2
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --output=logs/smoke_blackwell.%j.log
#SBATCH --error=logs/smoke_blackwell.%j.err
set -u
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
CONFIG=${CONFIG:-configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32-ttramp-bw-mc-lm-416k.py}
RUN_DIR=${RUN_DIR:-sonata/p5e/_smoke_blackwell_ttramp}
NGPU=${NGPU:-2}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) host $(hostname)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "=== step 1: kernel probes"
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-} && python3 - <<'PY'
import torch, traceback
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
print('device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0), 'arch_list', torch.cuda.get_arch_list())
def t(name, fn):
    try: r = fn(); torch.cuda.synchronize(); print('OK  ', name, r)
    except Exception as e: print('FAIL', name, type(e).__name__, str(e).splitlines()[0][:200])
t('torch matmul', lambda: (torch.randn(2048,2048,device='cuda') @ torch.randn(2048,2048,device='cuda')).sum().item())
t('torch sdpa', lambda: torch.nn.functional.scaled_dot_product_attention(*[torch.randn(1,4,256,64,device='cuda',dtype=torch.float16) for _ in range(3)]).sum().item())
def fa():
    from flash_attn import flash_attn_func
    q,k,v=[torch.randn(1,256,4,64,device='cuda',dtype=torch.float16) for _ in range(3)]
    return flash_attn_func(q,k,v).sum().item()
t('flash_attn', fa)
def sp():
    import spconv.pytorch as spconv
    n=4096; idx=torch.stack([torch.zeros(n,dtype=torch.int32), *[torch.randint(0,64,(n,),dtype=torch.int32) for _ in range(3)]],1).cuda()
    x=spconv.SparseConvTensor(torch.randn(n,16,device='cuda'), idx, [64,64,64], 1)
    conv=spconv.SubMConv3d(16,32,3,padding=1,indice_key='s').cuda()
    return conv(x).features.sum().item()
t('spconv SubMConv3d', sp)
def po():
    import pointops
    xyz=torch.rand(8192,3,device='cuda'); off=torch.tensor([8192],dtype=torch.int32,device='cuda')
    return pointops.knn_query(16, xyz, off, xyz, off)[0].shape
t('pointops knn_query', po)
PY"
echo "=== step 2: ${NGPU}-GPU training start into ${RUN_DIR} (ends at the time limit)"
( while true; do echo "$(date +%FT%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 60; done ) > logs/smoke_blackwell.${SLURM_JOB_ID}.mem 2>&1 &
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-} && export WANDB_MODE=disabled
exec python3 tools/train.py --config-file ${CONFIG} --num-gpus ${NGPU} --options \
    save_path=${RUN_DIR} enable_wandb=False \
    data.train.data_list_file=${REPO}/lartpc/filelists/h5list_v3_mc_only_train_tufts.txt \
    data.val.data_list_file=${REPO}/lartpc/filelists/h5list_v3_mc_only_val_tufts.txt
"
RC=$?; echo "=== train exited rc=$RC $(date)"; exit $RC
