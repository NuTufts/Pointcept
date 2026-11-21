#!/usr/bin/env python3
"""Unit test of the prototype-repulsion term (prototype_repulsion_weight x KoLeo / hinge on the student prototype matrix), CPU:
    PYTHONPATH=. python3 lartpc/pretraining_studies/test_prototype_repulsion.py"""
import inspect, os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd())
from pointcept.models.sonata.sonata_v1m1_base import Sonata, OnlineCluster

torch.manual_seed(0)
# (1) defaults off
sig = inspect.signature(Sonata.__init__).parameters
assert sig["prototype_repulsion_weight"].default == 0.0 and sig["prototype_repulsion"].default == "koleo"
# (2) KoLeo value against a direct computation; duplicated prototypes raise it, a spread set lowers it
K, d = 256, 32
w = torch.randn(K, d)
q = F.normalize(w, dim=1); c = q @ q.t(); eye = torch.eye(K, dtype=torch.bool)
dmin = torch.sqrt((2 - 2 * c).clamp(min=1e-12)).masked_fill(eye, float("inf")).min(1).values
ref = -torch.log(dmin + 1e-8).mean()
kol = Sonata.prototype_repulsion_loss(w, "koleo", eps=1e-8)
assert torch.allclose(kol, ref), (kol.item(), ref.item())
w_dup = w.clone(); w_dup[1::2] = w_dup[0::2] * 3.0 + 1e-4 * torch.randn(K // 2, d)   # pairs of near-duplicates (scale must not matter)
kol_dup = Sonata.prototype_repulsion_loss(w_dup, "koleo")
assert kol_dup > kol + 3, (kol_dup.item(), kol.item())
assert torch.allclose(Sonata.prototype_repulsion_loss(w * 7.0, "koleo"), kol)    # row-scale invariant
# (3) hinge: zero when all cosines are below the margin, positive and growing with duplicates
hinge = Sonata.prototype_repulsion_loss(w, "hinge", margin=0.999)
assert hinge.item() == 0.0, hinge.item()
hinge_dup = Sonata.prototype_repulsion_loss(w_dup, "hinge", margin=0.9)
pen_ref = (F.relu(F.normalize(w_dup, dim=1) @ F.normalize(w_dup, dim=1).t() - 0.9).masked_fill(eye, 0.0) ** 2).sum(1).mean()
assert torch.allclose(hinge_dup, pen_ref) and hinge_dup > 0, (hinge_dup.item(), pen_ref.item())
# (4) gradient reaches the weight-normed prototype's direction parameter and separates duplicates
head = OnlineCluster(in_channels=16, hidden_channels=32, embed_channels=d, num_prototypes=K)
with torch.no_grad():
    v = head.prototype.parametrizations.weight.original1; v.copy_(w_dup)
loss = Sonata.prototype_repulsion_loss(head.prototype.weight, "koleo"); loss.backward()
g = head.prototype.parametrizations.weight.original1.grad
assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
with torch.no_grad():
    v2 = v - 0.5 * g / g.norm(dim=1, keepdim=True).clamp_min(1e-12) * v.norm(dim=1, keepdim=True)   # one normalised step
after = Sonata.prototype_repulsion_loss(v2, "koleo")
assert after < loss, (after.item(), loss.item())
# (5) the forward block only runs when the weight is > 0 (attribute check; the forward itself needs a backbone)
src = inspect.getsource(Sonata.forward)
assert "self.prototype_repulsion_weight > 0 and self.training" in src and "proto_repulsion_loss" in src
print(f"prototype repulsion OK: koleo random {kol.item():.3f}, duplicated {kol_dup.item():.3f} -> after one step {after.item():.3f}; hinge dup(m0.9) {hinge_dup.item():.4f}")
