#!/usr/bin/env python3
"""Unit test of the mixed target (soft-map + assignment_mix_weight x per-point assignment loss), CPU, synthetic tensors:
    PYTHONPATH=. python3 lartpc/pretraining_studies/test_mixed_target.py"""
import inspect, os, sys
import torch, torch.nn.functional as F
import torch_scatter
sys.path.insert(0, os.getcwd())
from pointcept.models.sonata.sonata_v1m1_base import Sonata

torch.manual_seed(0)
m = Sonata.__new__(Sonata)  # no backbones: only the loss helpers are exercised
m.teacher_temp, m.student_temp, m.prototype_prior, m.softmap_num_iter = 0.07, 0.1, None, 3
n, K = 300, 64
seg = torch.cat([torch.zeros(120, dtype=torch.long), torch.ones(180, dtype=torch.long)])
teacher = torch.randn(n, K); pred = torch.randn(n, K)
# (1) weight 0: byte-identical soft-map path
m.assignment_mix_weight = 0.0
tot0, sm0, as0 = m.mixed_target_loss(pred, teacher, seg)
assert as0 is None and torch.equal(tot0, sm0) and torch.equal(sm0, m.softmap_loss(pred, teacher, seg))
# (2) weight 0.5: total = softmap + 0.5 x assignment; assignment = the assignment-mode formula with a uniform prior
m.assignment_mix_weight = 0.5
tot, sm, asg = m.mixed_target_loss(pred, teacher, seg)
assert torch.allclose(tot, sm + 0.5 * asg) and torch.equal(sm, sm0)
with torch.no_grad():
    tgt = Sonata.sinkhorn_knopp(teacher, 0.07, prior=None)
ref = torch_scatter.segment_coo(-(tgt * F.log_softmax(pred / 0.1, dim=-1).clamp(min=-100)).sum(-1), index=seg, reduce="mean").mean()
assert torch.allclose(asg, ref), (asg.item(), ref.item())
# (3) the per-point target is sharp-ish (Sinkhorn at 0.07 on random logits) and a matching student scores lower than a random one
asg_match = m.assignment_loss(teacher * (0.1 / 0.07), teacher, seg)
assert asg_match < asg, (asg_match.item(), asg.item())
# (4) gradient flows through both parts
p2 = pred.clone().requires_grad_(True); tot2, _, _ = m.mixed_target_loss(p2, teacher, seg); tot2.backward(); assert torch.isfinite(p2.grad).all()
# (5) default off
assert inspect.signature(Sonata.__init__).parameters["assignment_mix_weight"].default == 0.0
print(f"mixed target OK: softmap {sm.item():.4f}, assignment {asg.item():.4f} (matching student {asg_match.item():.4f}), total(w=0.5) {tot.item():.4f}")
