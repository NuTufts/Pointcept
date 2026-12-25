#!/usr/bin/env python3
"""Tests for the CAPI-style decoupled clustering head (target_head="cluster", 2026-11-25). GPU (pointops), one batch of
real val events through the config's training pipeline:
  1. target_head="ema" (default): state-dict keys AND values and the forward loss on a fixed batch / seed are identical
     to the pre-patch module (--old-module = a copy of sonata_v1m1_base.py before the patch).
  2. "cluster": L_cluster gives zero gradient to every student parameter; the student terms give zero gradient to the
     cluster head; the EMA step leaves the cluster head unchanged (and moves the teacher); one optimizer step changes it;
     the cluster head sits in its own optimizer group at lr x cluster_head_lr_scale; target statistics are recorded.
Run (A100 analysis container):
  python3 lartpc/pretraining_studies/test_cluster_head.py --config configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr32son-mc-lm-416k.py \
      --old-module exp/scratch/sonata_v1m1_base_pre_cluster_2026-11-25.py --list lartpc/filelists/h5list_v3_mc_only_val_tufts.txt"""
import argparse, copy, functools, re, sys, types, logging
sys.path.insert(0, ".")
import numpy as np, torch
from pointcept.utils.config import Config
from pointcept.models import build_model
from pointcept.datasets import build_dataset, point_collate_fn
from pointcept.utils.optimizer import build_optimizer

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--old-module", required=True); ap.add_argument("--list", required=True)
ap.add_argument("--n-events", type=int, default=4)
a = ap.parse_args()
fails = 0
def check(name, cond, detail=""):
    global fails
    print(("PASS" if cond else "FAIL"), name, detail, flush=True); fails += (not cond)

cfg = Config.fromfile(a.config)
dcfg = copy.deepcopy(cfg.data.train); dcfg.data_list_file, dcfg.loop = a.list, 1
ds = build_dataset(dcfg)
torch.manual_seed(0); np.random.seed(0)
batch = point_collate_fn([ds[i] for i in range(a.n_events)], mix_prob=0)
batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

def fake_trainer():
    t = types.SimpleNamespace()
    t.cfg = Config(dict(gradient_accumulation_steps=1, scheduler=dict(total_steps=1000)))
    t.start_epoch, t.start_iter, t.writer = 0, 0, None
    t.train_loader = types.SimpleNamespace(__len__=lambda self: 1000); t.logger = logging.getLogger("t")
    t._gradient_accumulation_counter = 0
    return t

def seeded_build(model_cfg, module=None):
    torch.manual_seed(1); np.random.seed(1)
    if module is None:
        return build_model(model_cfg).cuda()
    kw = {k: v for k, v in model_cfg.items() if k != "type"}
    return module.Sonata(**copy.deepcopy(kw)).cuda()

def seeded_forward(model):
    torch.manual_seed(2); np.random.seed(2); torch.cuda.manual_seed_all(2)
    return model(copy.deepcopy(batch))

# ---- 1. ema identity vs the pre-patch module
src = re.sub(r"^@MODELS\.register_module\(.*\)\n", "", open(a.old_module).read(), flags=re.M)
old = types.ModuleType("sonata_old"); exec(compile(src, a.old_module, "exec"), old.__dict__)
m_new = seeded_build(cfg.model); m_old = seeded_build(cfg.model, old)
m_new.train(); m_old.train()
sd_n, sd_o = m_new.state_dict(), m_old.state_dict()
check("ema: state-dict keys identical", list(sd_n.keys()) == list(sd_o.keys()), f"{len(sd_n)} keys")
check("ema: state-dict values identical", all(torch.equal(sd_n[k], sd_o[k]) for k in sd_n))
check("ema: no cluster_head attribute / target_head default", not hasattr(m_new, "cluster_head") and m_new.target_head == "ema")
o_n = seeded_forward(m_new); o_o = seeded_forward(m_old)
# GPU kernels with atomics (scatter / pointops) are not bit-reproducible run to run: measure the same-model repeat noise
# (same seed, same module) and require new-vs-old to sit inside it; also compare the per-term losses.
o_n2 = seeded_forward(m_new); o_o2 = seeded_forward(m_old)
rep_noise = max(abs(float(o_n["loss"]) - float(o_n2["loss"])), abs(float(o_o["loss"]) - float(o_o2["loss"])))
diff = abs(float(o_n["loss"]) - float(o_o["loss"]))
check("ema: forward loss identical on a fixed batch (within the same-model repeat noise)", diff <= max(2 * rep_noise, 1e-6),
      f"new {float(o_n['loss']):.6f} vs old {float(o_o['loss']):.6f} (diff {diff:.2e}); same-model repeats differ by {rep_noise:.2e}; "
      f"terms new/old " + " ".join(f"{k} {float(o_n[k]):.5f}/{float(o_o[k]):.5f}" for k in ("mask_loss", "roll_mask_loss", "unmask_loss")))
check("ema: result keys identical", sorted(o_n) == sorted(o_o), f"{sorted(o_n)}")
del m_old

# ---- 2. cluster mode
ccfg = copy.deepcopy(cfg.model); ccfg["target_head"] = "cluster"
m = seeded_build(ccfg); m.train()
keys = list(m.state_dict().keys())
extra = [k for k in keys if k not in sd_n]
check("cluster: checkpoint keys = ema keys + cluster_head.*", [k for k in keys if k in sd_n] == list(sd_n.keys()) and extra
      and all(k.startswith("cluster_head.") for k in extra), f"extra {extra}")
check("cluster: head is linear (no MLP) on 352-d input with unit-norm prototypes",
      isinstance(m.cluster_head.mlp, torch.nn.Identity) and m.cluster_head.prototype.weight.shape[1] == cfg.model.head_in_channels
      and torch.allclose(m.cluster_head.prototype.weight.norm(dim=1), torch.ones(cfg.model.head_num_prototypes, device="cuda"), atol=1e-4))
out = seeded_forward(m)
check("cluster: result has cluster_loss and student terms", "cluster_loss" in out and "mask_loss" in out and "unmask_loss" in out,
      " ".join(f"{k} {float(v):.4f}" for k, v in out.items()))
check("cluster: target statistics recorded for mask and unmask", set(m._cluster_stats) == {"mask", "unmask"},
      {t: {k: round(float(v), 4) for k, v in st.items()} for t, st in m._cluster_stats.items()})
student_params = [p for p in m.student.parameters() if p.requires_grad]
head_params = [p for p in m.cluster_head.parameters() if p.requires_grad]
check("cluster: cluster head has trainable parameters", len(head_params) > 0, f"{sum(p.numel() for p in head_params):,} params")
# (a) L_cluster -> no student gradient
m.zero_grad(set_to_none=True)
out["cluster_loss"].backward(retain_graph=True)
g_student = [p.grad for p in student_params if p.grad is not None and p.grad.abs().sum() > 0]
check("cluster: L_cluster gives zero gradient to every student parameter", len(g_student) == 0, f"{len(g_student)} student params with grad")
check("cluster: L_cluster gives a non-zero gradient to the cluster head", any(p.grad is not None and p.grad.abs().sum() > 0 for p in head_params))
# (b) student terms -> no cluster-head gradient
m.zero_grad(set_to_none=True)
student_loss = out["loss"] - out["cluster_loss"] * m.cluster_loss_weight
student_loss.backward()
g_head = [p.grad for p in head_params if p.grad is not None and p.grad.abs().sum() > 0]
check("cluster: student terms give zero gradient to the cluster head", len(g_head) == 0, f"{len(g_head)} head params with grad")
check("cluster: student terms give gradient to the student", any(p.grad is not None and p.grad.abs().sum() > 0 for p in student_params))
# (c) EMA step leaves the cluster head unchanged and moves the teacher
m.trainer = fake_trainer(); m.momentum = 0.9
with torch.no_grad():
    for p in m.student.parameters(): p.add_(0.1)
h_before = [p.detach().clone() for p in m.cluster_head.parameters()]
t_before = [p.detach().clone() for p in m.teacher.parameters()]
m.after_step()
check("cluster: EMA step leaves the cluster head unchanged", all(torch.equal(x, p) for x, p in zip(h_before, m.cluster_head.parameters())))
check("cluster: EMA step moves the teacher", any(not torch.equal(x, p) for x, p in zip(t_before, m.teacher.parameters())))
# (d) optimizer: own group at lr x scale; one step changes the head
opt = build_optimizer(cfg.optimizer, m, cfg.param_dicts)
grp = [g for g in opt.param_groups if any(p is head_params[0] for p in g["params"])]
check("cluster: cluster head in its own optimizer group at lr x cluster_head_lr_scale", len(grp) == 1 and abs(grp[0]["lr"] - cfg.optimizer.lr * m.cluster_head_lr_scale) < 1e-12
      and all(any(p is q for q in head_params) or not p.requires_grad for p in grp[0]["params"]),
      f"group lr {grp[0]['lr'] if grp else None} vs base {cfg.optimizer.lr} x {m.cluster_head_lr_scale}; {len(grp[0]['params']) if grp else 0} params")
m.zero_grad(set_to_none=True)
out2 = seeded_forward(m); out2["loss"].backward(); opt.step()
check("cluster: one optimizer step changes the cluster head", any(not torch.equal(x, p) for x, p in zip(h_before, m.cluster_head.parameters())))
# (e) eval mode: no cluster loss in the total (analysis tools reconstruct the student terms)
m.eval()
with torch.no_grad():
    oe = seeded_forward(m)
check("cluster: eval-mode loss excludes the cluster term", "cluster_loss" not in oe and abs(float(oe["loss"]) - sum(float(oe[k]) * w for k, w in
      (("mask_loss", m.mask_loss_weight), ("roll_mask_loss", m.roll_mask_loss_weight), ("unmask_loss", m.unmask_loss_weight)) if k in oe)) < 1e-4)
print("FAILS", fails); sys.exit(1 if fails else 0)
