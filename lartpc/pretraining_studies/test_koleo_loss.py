#!/usr/bin/env python3
"""Unit test of Sonata.koleo_loss (CPU, synthetic tensors). Run inside the pointcept container:
    PYTHONPATH=. python3 lartpc/pretraining_studies/test_koleo_loss.py"""
import math, sys, os
import torch
sys.path.insert(0, os.getcwd())
from pointcept.models.sonata.sonata_v1m1_base import Sonata

torch.manual_seed(0)
kl = Sonata.koleo_loss
# (1) random unit features in 400-D, one cloud: nearest-neighbour chord distance ~ sqrt(2 - 2 max cos) ~ 1.2 -> loss ~ -0.2
f = torch.randn(300, 400); c = torch.rand(300, 3); seg = torch.zeros(300, dtype=torch.long)
l1 = kl(f, c, seg, num_points=512).item(); assert -0.6 < l1 < 0.3, l1
# (2) collapsed features (all identical up to tiny noise) -> large loss; spreading them lowers it
f2 = torch.randn(1, 400).repeat(300, 1) + 1e-4 * torch.randn(300, 400)
l2 = kl(f2, c, seg).item(); assert l2 > 3.0, l2
# (3) duplicates (up-cast cells: two points with the same feature 0.3 units apart in space) -> exclusion radius 0.35 removes them
f3 = torch.cat([f, f]); c3 = torch.cat([c, c + torch.tensor([0.3, 0.0, 0.0])]); seg3 = torch.zeros(600, dtype=torch.long)
l3a = kl(f3, c3, seg3, num_points=4096).item(); l3b = kl(f3, c3, seg3, num_points=4096, exclude_radius=0.35).item()
assert l3a > 10.0, l3a          # exact duplicates: -log(1e-6 + eps)
assert abs(l3b - l1) < 0.15, (l3b, l1)  # duplicates excluded -> back to the random-feature value
# (4) two clouds averaged; a cloud with < 2 points is skipped; subsampling respects num_points
segm = torch.cat([torch.zeros(300, dtype=torch.long), torch.ones(1, dtype=torch.long), torch.full((300,), 2, dtype=torch.long)])
fm = torch.cat([f, f[:1], f2]); cm = torch.cat([c, c[:1], c])
lm = kl(fm, cm, segm).item(); assert abs(lm - 0.5 * (l1 + l2)) < 1e-4, (lm, l1, l2)
ls = kl(f, c, seg, num_points=64); assert torch.isfinite(ls)
# (5) gradient flows and one step along -grad increases the nearest-neighbour distances (loss falls)
f5 = (torch.randn(1, 400).repeat(64, 1) + 0.05 * torch.randn(64, 400)).requires_grad_(True)
seg5 = torch.zeros(64, dtype=torch.long); c5 = torch.rand(64, 3)
loss = kl(f5, c5, seg5); loss.backward(); assert f5.grad is not None and torch.isfinite(f5.grad).all()
with torch.no_grad():
    f6 = f5 - 0.5 * f5.grad
assert kl(f6, c5, seg5).item() < loss.item(), (kl(f6, c5, seg5).item(), loss.item())
# (6b) batch scope: two clouds with the SAME features far apart in space -> pooled search finds the cross-cloud twin
fb = torch.cat([f, f]); cb = torch.cat([c, c + 100.0]); segb = torch.cat([torch.zeros(300, dtype=torch.long), torch.ones(300, dtype=torch.long)])
lb_cloud = kl(fb, cb, segb, scope="cloud").item(); lb_batch = kl(fb, cb, segb, scope="batch").item()
assert abs(lb_cloud - l1) < 1e-4, (lb_cloud, l1)   # per cloud: each cloud alone = the random value
assert lb_batch > 10.0, lb_batch                    # pooled: every point has an exact twin in the other cloud
lb_batch_r = kl(fb, cb, segb, scope="batch", exclude_radius=0.35).item(); assert lb_batch_r > 10.0  # exclusion is within-cloud only
# (6) defaults are off
m = Sonata.__init__.__defaults__
import inspect
sig = inspect.signature(Sonata.__init__); assert sig.parameters["koleo_loss_weight"].default == 0.0 and sig.parameters["koleo_scope"].default == "cloud"
print(f"koleo_loss OK: batch scope twins {lb_batch:.1f} (per cloud {lb_cloud:+.3f}); random {l1:+.3f}, collapsed {l2:.2f}, duplicates {l3a:.1f} -> excluded {l3b:+.3f}, two clouds {lm:+.3f}, grad step {loss.item():.3f} -> {kl(f6, c5, seg5).item():.3f}")
