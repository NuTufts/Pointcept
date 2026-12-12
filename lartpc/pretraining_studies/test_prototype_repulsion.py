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

# ---- "decorr" mode (2026-11-21, PI: Barlow-Twins-type decorrelation along the prototype axis) ----
assert sig["prototype_repulsion_detach_features"].default is False and sig["prototype_repulsion_num_points"].default == 16384
n, K2 = 4000, 64
sim = torch.randn(n, K2)
dec = Sonata.prototype_decorrelation_loss(sim, 10**9)
floor = (K2 - 1) / n
assert 0.3 * floor < dec.item() < 3 * floor, (dec.item(), floor)          # independent columns: finite-sample floor
sim_dup = sim.clone(); sim_dup[:, 1::2] = 2.0 * sim_dup[:, 0::2] + 0.3    # every odd column = affine copy of the even one
dec_dup = Sonata.prototype_decorrelation_loss(sim_dup, 10**9)
assert abs(dec_dup.item() - (1.0 + floor)) < 0.1, (dec_dup.item(), floor)  # one perfectly correlated sibling per column -> +1
assert torch.allclose(Sonata.prototype_decorrelation_loss(sim * 5 + 3, 10**9), dec)   # affine invariance per column
torch.manual_seed(1); dec_sub = Sonata.prototype_decorrelation_loss(sim_dup, 1000)      # subsample path
assert abs(dec_sub.item() - (1.0 + (K2 - 1) / 1000)) < 0.2, dec_sub.item()
l, c = Sonata.prototype_decorrelation_loss(sim_dup, 10**9, return_corr=True); assert c.shape == (K2, K2) and torch.allclose(torch.diagonal(c), torch.ones(K2), atol=1e-4)
# gradient reaches the similarity (hence features and prototypes) and one step lowers the duplication
s2 = sim_dup.clone().requires_grad_(True); l2 = Sonata.prototype_decorrelation_loss(s2, 10**9); l2.backward()
assert torch.isfinite(s2.grad).all() and s2.grad.abs().sum() > 0
with torch.no_grad(): s3 = s2 - 50.0 * s2.grad
assert Sonata.prototype_decorrelation_loss(s3, 10**9) < l2, "step did not lower it"
# detach variant in the forward: head MLP under no_grad, similarity recomputed from the prototype layer only
src = inspect.getsource(Sonata.forward)
assert 'self.prototype_repulsion == "decorr"' in src and "prototype_repulsion_detach_features" in src and "with torch.no_grad():" in src
print(f"decorr OK: random {dec.item():.3f} (floor {floor:.3f}), duplicated {dec_dup.item():.3f}, subsample {dec_sub.item():.3f}")
# margin (hinge on |C|): zero for independent columns at m=0.5, +1 per perfect sibling at m -> (1-m)^2 each, default 0 = plain
assert sig["prototype_repulsion_corr_margin"].default == 0.0
assert Sonata.prototype_decorrelation_loss(sim, 10**9, margin=0.5).item() == 0.0
hm = Sonata.prototype_decorrelation_loss(sim_dup, 10**9, margin=0.9)
assert abs(hm.item() - (1 - 0.9) ** 2) < 0.01, hm.item()
assert torch.allclose(Sonata.prototype_decorrelation_loss(sim_dup, 10**9, margin=0.0), dec_dup)
print(f"decorr margin OK: dup at m0.9 {hm.item():.4f} (expected {(1-0.9)**2:.4f})")
# head-only geometry: with features F (n, d) confined to an r-dim subspace, the gradient of the decorr/hinge loss w.r.t.
# a prototype q lies IN that subspace (correlation is shift- and scale-free in each column, and d sim/dq = F^T), so the
# term cannot push a prototype off the data subspace (KoLeo's escape); it only rotates its in-subspace projection.
n_, d_, r_ = 3000, 64, 12
basis = torch.linalg.qr(torch.randn(d_, r_))[0]                 # (d, r) orthonormal
Fe = torch.randn(n_, r_) @ basis.t()                             # features in the subspace
Q = torch.randn(48, d_); Q[1] = Q[0] + 0.01 * torch.randn(d_)     # a near-duplicate pair
Q = Q.requires_grad_(True)
simQ = Fe @ Q.t()                                                # (n, K) similarities
lossQ = Sonata.prototype_decorrelation_loss(simQ, 10**9, margin=0.9); lossQ.backward()
g = Q.grad; g_in = (g @ basis) @ basis.t(); g_out = g - g_in
assert g.norm() > 0 and g_out.norm() < 1e-4 * g.norm(), (g_out.norm().item(), g.norm().item())
qin = (Q.detach() @ basis) @ basis.t()                           # in-subspace components
rad = (g * qin).sum(1) / qin.norm(dim=1)                          # radial (norm-changing) part of the in-subspace gradient
assert rad.abs().max() < 1e-3 * g.norm(dim=1).max(), rad.abs().max().item()   # first-order rotation only
print(f"head-only geometry OK: |grad| {g.norm():.3e}, out-of-subspace {g_out.norm():.1e}, radial {rad.abs().max():.1e}")
