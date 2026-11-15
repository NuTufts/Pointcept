"""CPU unit test (2026-11-15) of the WSD cooldown-BRANCH mechanics: WSDLR(stable_end), the
WeightDecaySchedular(cooldown_start) and Sonata momentum_cooldown_start schedules, and StopAtIter.
Run inside the analysis container from the repo root: python3 lartpc/pretraining_studies/test_wsd_branch.py"""
import sys, types, math
sys.path.insert(0, ".")
import torch
from pointcept.utils.scheduler import WSDLR, CosineScheduler
from pointcept.engines.hooks.misc import WeightDecaySchedular, StopAtIter

IPE = 8660
B, CD = 3 * IPE, 5196           # branch at epoch 3, 20% cooldown
TOTAL = 4 * IPE                 # the branch config's epoch = 4
p = torch.nn.Parameter(torch.zeros(1)); opt = torch.optim.AdamW([p], lr=1.0, weight_decay=0.04)

# 1 WSDLR default = total - cooldown (byte-identical) ; with stable_end the cooldown starts at B
s0 = WSDLR(opt, total_steps=TOTAL, warmup_iters=1560, cooldown_iters=CD)
s1 = WSDLR(torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0), total_steps=TOTAL, warmup_iters=1560, cooldown_iters=CD, stable_end=B)
f0, f1 = s0.lr_lambdas[0], s1.lr_lambdas[0]
assert f0(TOTAL - CD - 1) == 1.0 and f0(TOTAL - CD) == 1.0 and f0(TOTAL) < 1e-4
assert f1(B - 1) == 1.0 and f1(B) == 1.0 and abs(f1(B + CD // 4) - (1e-5 + (1 - 1e-5) * 0.5)) < 1e-6 and f1(B + CD) < 1e-4 and f1(TOTAL) < 1e-4
# stable-only main run: cooldown_iters=0 -> constant to the end
s2 = WSDLR(torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0), total_steps=3 * IPE, warmup_iters=1560, cooldown_iters=0)
assert s2.lr_lambdas[0](3 * IPE - 1) == 1.0 and abs(s2.lr_lambdas[0](780) - (0.01 + 0.99 * 0.5)) < 1e-9
print("WSDLR ok")

# 2 WD hook: fake trainer with the fields before_train reads
def fake_trainer(total_steps, start_epoch=0, start_iter=0):
    t = types.SimpleNamespace()
    t.cfg = types.SimpleNamespace(scheduler=types.SimpleNamespace(total_steps=total_steps), gradient_accumulation_steps=1)
    t.train_loader = [None] * IPE; t.start_epoch = start_epoch; t.start_iter = start_iter
    t.logger = types.SimpleNamespace(info=lambda *a, **k: None); t.writer = None; t.optimizer = opt
    t._gradient_accumulation_counter = 0; t.epoch = start_epoch; t.comm_info = {"iter": 0}; t._stop_requested = False
    return t
wd = WeightDecaySchedular(base_value=0.04, final_value=0.2, cooldown_iters=CD, cooldown_start=B); wd.trainer = fake_trainer(TOTAL, start_epoch=3)
wd.before_train(); sch = wd.scheduler
eq = lambda a, b: abs(a - b) < 1e-9
assert eq(sch.get(B - 1), 0.04) and eq(sch.get(B), 0.04) and eq(sch.get(B + CD // 2), 0.12) and eq(sch.get(B + CD), 0.2) and eq(sch.get(TOTAL), 0.2) and sch.iter == B, (sch.get(B-1), sch.get(B), sch.get(B+CD//2), sch.get(B+CD), sch.iter)
wd0 = WeightDecaySchedular(base_value=0.04, final_value=0.2, cooldown_iters=CD); wd0.trainer = fake_trainer(TOTAL); wd0.before_train()
assert eq(wd0.scheduler.get(TOTAL - CD - 1), 0.04) and eq(wd0.scheduler.get(TOTAL - CD // 2), 0.12)   # default path unchanged
wdc = WeightDecaySchedular(base_value=0.04, final_value=0.2, cooldown_iters=0); wdc.trainer = fake_trainer(3 * IPE); wdc.before_train()
assert all(eq(wdc.scheduler.get(i), 0.04) for i in (0, IPE, 3 * IPE - 1)) and eq(wdc.scheduler.get(3 * IPE), 0.2)   # constant main run
print("WD hook ok")

# 3 momentum schedule (same CosineScheduler arithmetic as Sonata.before_train with momentum_cooldown_start)
m = CosineScheduler(base_value=0.994, final_value=1.0, total_iters=B + CD, start_value=0.994, warmup_iters=B)
assert eq(m.get(B - 1), 0.994) and eq(m.get(B), 0.994) and eq(m.get(B + CD // 2), 0.997) and eq(m.get(B + CD), 1.0)
mc = CosineScheduler(base_value=0.994, final_value=1.0, total_iters=3 * IPE, start_value=0.994, warmup_iters=3 * IPE)
assert eq(mc.get(3 * IPE - 1), 0.994)
print("momentum ok")

# 4 StopAtIter: fires at the global step, saves via the patched routine, sets the flag
import pointcept.engines.hooks.misc as misc
saved = []
misc._save_resumable_checkpoint = lambda trainer, it, **k: saved.append((trainer.epoch, it))
hk = StopAtIter(stop_iter=B + CD); hk.trainer = fake_trainer(TOTAL, start_epoch=3); hk.before_train()
hk.trainer.epoch = 3
for it in (CD - 2, CD - 1):      # global = 3*IPE + it + 1
    hk.trainer.comm_info["iter"] = it; hk.after_step()
    assert hk.trainer._stop_requested == (3 * IPE + it + 1 >= B + CD), it
assert saved == [(3, CD)], saved
print("StopAtIter ok")
print("ALL OK")
