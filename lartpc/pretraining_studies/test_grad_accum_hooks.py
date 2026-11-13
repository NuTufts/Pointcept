#!/usr/bin/env python3
"""Unit test (2026-11-13): under gradient_accumulation_steps=A the Sonata model hooks (mask/temp/momentum
schedulers + EMA teacher update) and WeightDecaySchedular tick once per OPTIMIZER step, and the
resume pointer converts micro-batches to optimizer steps; with A=1 behaviour is unchanged.
Run from the repo root inside the analysis container (CPU):
  python3 lartpc/pretraining_studies/test_grad_accum_hooks.py [config]"""
import sys, types, logging, math, torch
sys.path.insert(0, ".")
from pointcept.utils.config import Config
from pointcept.models import build_model
from pointcept.engines.hooks.misc import WeightDecaySchedular

CFG = sys.argv[1] if len(sys.argv) > 1 else "configs/lartpc/p05/pretrain-sonata-p5e-sc4-lr32-ga4-mc-lm-416k.py"
LEN_LOADER = 8660

class FakeLoader:
    def __len__(self): return LEN_LOADER

def fake_trainer(accum, total_steps, start_iter=0, start_epoch=0):
    t = types.SimpleNamespace()
    t.cfg = Config(dict(gradient_accumulation_steps=accum, scheduler=dict(total_steps=total_steps)))
    t.start_epoch, t.start_iter, t.train_loader, t.writer = start_epoch, start_iter, FakeLoader(), None
    t.logger = logging.getLogger("test"); t._gradient_accumulation_counter = 0
    t.optimizer = types.SimpleNamespace(param_groups=[{"weight_decay": 0.0}])
    return t

def micro_batch_loop(t, accum, n_micro, before, after, on_boundary=None):
    """Mimic Trainer.train_epoch: before_step -> train_step (counter) -> after_step, per micro-batch."""
    for _ in range(n_micro):
        before()
        t._gradient_accumulation_counter += 1
        if t._gradient_accumulation_counter >= accum:
            t._gradient_accumulation_counter = 0
            if on_boundary: on_boundary()
        after()

cfg = Config.fromfile(CFG)
assert cfg.gradient_accumulation_steps == 4, cfg.gradient_accumulation_steps
fails = 0
def check(name, cond, detail=""):
    global fails
    print(("PASS" if cond else "FAIL"), name, detail); fails += (not cond)

for accum in (1, 4):
    total_steps = (LEN_LOADER * cfg.epoch) // accum
    model = build_model(cfg.model)
    t = fake_trainer(accum, total_steps); model.trainer = t
    model.before_train()
    # constant student = 1, teacher = 0 -> after k EMA updates with momenta m_i: teacher = 1 - prod(m_i)
    with torch.no_grad():
        for p in model.student.parameters(): p.fill_(1.0)
        for p in model.teacher.parameters(): p.zero_()
    n_micro = 12
    expected = [1.0]
    def on_boundary(): expected[0] *= model.momentum
    it0 = model.momentum_scheduler.iter
    micro_batch_loop(t, accum, n_micro, model.before_step, model.after_step, on_boundary)
    k = n_micro // accum
    check(f"A={accum}: model schedulers advanced {k} (optimizer steps), not {n_micro}",
          model.momentum_scheduler.iter - it0 == k and model.teacher_temp_scheduler.iter - it0 == k
          and model.mask_size_scheduler.iter - it0 == k and model.mask_ratio_scheduler.iter - it0 == k,
          f"momentum iter {model.momentum_scheduler.iter - it0}")
    tv = next(iter(model.teacher.parameters())).flatten()[0].item()
    check(f"A={accum}: EMA applied exactly {k} times", abs(tv - (1 - expected[0])) < 1e-6,
          f"teacher {tv:.6f} expected {1 - expected[0]:.6f} (m={model.momentum:.4f}); {n_micro} per-micro-batch updates would give {1 - model.momentum ** n_micro:.6f}")
    # WD hook
    wd = WeightDecaySchedular(base_value=0.04, final_value=0.2); wd.trainer = t
    t._gradient_accumulation_counter = 0; wd.before_train()
    micro_batch_loop(t, accum, n_micro, wd.before_step, lambda: None)
    check(f"A={accum}: WD schedule advanced {k}", wd.scheduler.iter == k, f"iter {wd.scheduler.iter}, wd {t.optimizer.param_groups[0]['weight_decay']:.5f}")
    # resume pointer: start_iter counts micro-batches
    t2 = fake_trainer(accum, total_steps, start_iter=400, start_epoch=1); model.trainer = t2
    model.before_train()
    exp_iter = (LEN_LOADER + 400) // accum
    check(f"A={accum}: resume pointer {exp_iter} optimizer steps from epoch 1 + 400 micro-batches",
          model.momentum_scheduler.iter == exp_iter and model.teacher_temp_scheduler.iter == exp_iter, f"got {model.momentum_scheduler.iter}")
    wd2 = WeightDecaySchedular(base_value=0.04, final_value=0.2); wd2.trainer = t2; wd2.before_train()
    check(f"A={accum}: WD resume pointer", wd2.scheduler.iter == exp_iter, f"got {wd2.scheduler.iter}")
    del model
print("ALL PASS" if fails == 0 else f"{fails} FAILURES"); sys.exit(fails != 0)
