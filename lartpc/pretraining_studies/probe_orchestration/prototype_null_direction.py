#!/usr/bin/env python3
"""Null direction of the Sonata prototype matrix (2026-11-08): the ln-4096 fixed point of the sharp temperature pairs is a
ONE-dimensional near-null direction dug into the (4096 x 256) prototype matrix (smallest singular value 0.46 vs 3.0 for the other
255 and for a random unit-row matrix) with every point feature parked in it (|cos| <= 0.013 against all prototypes).
Pairwise prototype statistics do not show it (each prototype moves very little).  CPU only:
    prototype_null_direction.py <checkpoint> [<checkpoint> ...]
"""
torch.set_grad_enabled(False)
for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", weights_only=False); sd = ck.get("state_dict", ck)
    for k in sd:
        if "student.mask_head.prototype.parametrizations.weight.original1" in k:
            v = sd[k].float(); g = sd[k.replace("original1", "original0")].float()
            W = g * v / v.norm(dim=1, keepdim=True)
            U, s, Vh = torch.linalg.svd(W, full_matrices=False)
            print(f"== {path.split('/')[-3]}/{path.split('/')[-1]}  W {tuple(W.shape)}  sv max {s[0]:.3f} median {s[len(s)//2]:.3f} min5 {[round(float(x),4) for x in s[-5:]]}")
            u = Vh[-1]                       # quietest direction
            c = W @ u
            for t in (0.021, 0.014, 0.057, 0.1):
                z = c / t; print(f"   u_min: |cos| max {c.abs().max():.4f} std {c.std():.5f} -> logit std at temp {t}: {z.std():.3f}, excess over lnK {0.5*float(z.var()):.4f}")
                break
            # how many directions are that quiet?
            print("   n singular values < 0.5:", int((s < 0.5).sum()), " < 1:", int((s < 1).sum()), " < 2:", int((s < 2).sum()))
            # random reference with the same shape
            R = torch.nn.functional.normalize(torch.randn_like(W), dim=1); sr = torch.linalg.svdvals(R)
            print(f"   random unit-row reference: sv max {sr[0]:.3f} min {sr[-1]:.3f}")
