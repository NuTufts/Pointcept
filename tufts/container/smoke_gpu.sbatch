#!/bin/bash
# GPU smoke test for a Pointcept container, partition-agnostic. Pass the
# partition / GRES on the sbatch line:
#   B200: sbatch -p blackwell --gres=gpu:b200:2 tufts/container/smoke_gpu.sbatch
#   H200: sbatch -p gpu       --gres=gpu:h200:2 tufts/container/smoke_gpu.sbatch
# Env: CONTAINER (default: the new cu128 image in container_build), CKPT (a
# checkpoint to torch.load; default: newest model_last.pth under sonata/),
# CONFIG + NUM_GPUS (optional 2-GPU training start into a throw-away run dir).
# Step 1 = per-extension kernel probes (same as smoke_blackwell.sbatch), step 2 =
# torch.load of CKPT (torch>=2.6 weights_only change), step 3 = training start.
# Never writes into an existing run dir; not a fit cell.
#SBATCH --job-name=smoke_container
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --output=/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/logs/smoke_gpu.%j.log
set -u
REPO=${REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/pointcept_cu128_torch2.7.1.sif}
CONFIG=${CONFIG:-configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32-ttramp-bw-mc-lm-416k.py}
NUM_GPUS=${NUM_GPUS:-2}
RUN_DIR=${RUN_DIR:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/container_build/smoke_runs/smoke_${SLURM_JOB_ID}}
module load modtree/deprecated 2>/dev/null; module load apptainer/1.2.4-suid
echo "=== $(date) host $(hostname) container $CONTAINER"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "=== step 1: kernel probes"
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-} && python3 - <<'PY'
import torch, os
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
print('device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0), 'arch_list', torch.cuda.get_arch_list())
print('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD =', os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'))
def t(name, fn):
    try: r = fn(); torch.cuda.synchronize(); print('OK  ', name, r)
    except Exception as e: print('FAIL', name, type(e).__name__, str(e).splitlines()[0][:200])
t('torch matmul', lambda: (torch.randn(2048,2048,device='cuda') @ torch.randn(2048,2048,device='cuda')).sum().item())
t('torch sdpa', lambda: torch.nn.functional.scaled_dot_product_attention(*[torch.randn(1,4,256,64,device='cuda',dtype=torch.float16) for _ in range(3)]).sum().item())
def fa():
    from flash_attn import flash_attn_func, flash_attn_varlen_qkvpacked_func
    q,k,v=[torch.randn(1,256,4,64,device='cuda',dtype=torch.float16) for _ in range(3)]
    a=flash_attn_func(q,k,v).sum().item()
    qkv=torch.randn(512,3,4,64,device='cuda',dtype=torch.float16,requires_grad=True)
    cu=torch.tensor([0,256,512],dtype=torch.int32,device='cuda')
    o=flash_attn_varlen_qkvpacked_func(qkv,cu,256,0.0); o.sum().backward()
    return (a, 'varlen fwd+bwd ok')
t('flash_attn', fa)
def sp():
    import spconv.pytorch as spconv
    n=4096; idx=torch.stack([torch.zeros(n,dtype=torch.int32), *[torch.randint(0,64,(n,),dtype=torch.int32) for _ in range(3)]],1).cuda()
    x=spconv.SparseConvTensor(torch.randn(n,16,device='cuda',requires_grad=True), idx, [64,64,64], 1)
    conv=spconv.SubMConv3d(16,32,3,padding=1,indice_key='s').cuda()
    y=conv(x).features; y.sum().backward(); return y.sum().item()
t('spconv SubMConv3d fwd+bwd', sp)
def po():
    import pointops
    xyz=torch.rand(8192,3,device='cuda'); off=torch.tensor([8192],dtype=torch.int32,device='cuda')
    return pointops.knn_query(16, xyz, off, xyz, off)[0].shape
t('pointops knn_query', po)
def ts():
    import torch_scatter
    return torch_scatter.scatter_mean(torch.randn(1000,8,device='cuda'), torch.randint(0,10,(1000,),device='cuda'), dim=0).shape
t('torch_scatter', ts)
def pg():
    import pointgroup_ops; return 'import ok'
t('pointgroup_ops', pg)
PY"
echo "=== step 2: torch.load of an existing checkpoint"
CKPT=${CKPT:-$(ls -t ${REPO}/sonata/p5e/*/model/model_last.pth 2>/dev/null | head -1)}
if [[ -n "${CKPT:-}" && -f "$CKPT" ]]; then
    apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" python3 -c "
import torch; ck=torch.load('$CKPT', map_location='cpu'); print('OK   torch.load', '$CKPT'.split('/')[-3], 'keys', list(ck.keys())[:8], 'epoch', ck.get('epoch'))"
else
    echo "no checkpoint found for step 2 (set CKPT=...)"
fi
if [[ "${SKIP_TRAIN:-0}" == 1 ]]; then echo "SKIP_TRAIN=1"; exit 0; fi
echo "=== step 3: ${NUM_GPUS}-GPU training start into ${RUN_DIR} (ends at the time limit)"
mkdir -p "$RUN_DIR"
apptainer exec --nv --bind /cluster:/cluster "$CONTAINER" bash -c "
cd ${REPO} && export PYTHONPATH=${REPO}:\${PYTHONPATH:-} && export WANDB_MODE=disabled
exec python3 tools/train.py --config-file ${CONFIG} --num-gpus ${NUM_GPUS} --options \
    save_path=${RUN_DIR} enable_wandb=False \
    data.train.data_list_file=${REPO}/lartpc/filelists/h5list_v3_mc_only_train_tufts.txt \
    data.val.data_list_file=${REPO}/lartpc/filelists/h5list_v3_mc_only_val_tufts.txt
"
RC=$?; echo "=== train exited rc=$RC $(date)"; exit $RC
