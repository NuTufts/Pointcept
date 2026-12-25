#!/usr/bin/env python3
"""Sanity checks of the LoRA segmentor on one GPU: adapter placement, zero-delta at init (LoRA model == frozen
SonataSegmentor with the same weights), which parameters receive gradient, and merge_lora_weights() equivalence.
  python tools/dune2x2/check_lora.py <lora config> <ssl snapshot.pth>"""
import os
import sys
from collections import OrderedDict, Counter
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.datasets.utils import point_collate_fn  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.utils.optimizer import build_optimizer  # noqa: E402
from pointcept.utils.scheduler import build_scheduler  # noqa: E402

cfg = default_config_parser(sys.argv[1], None)
ref_cfg = default_config_parser(os.path.join(os.path.dirname(sys.argv[1]), "supervised-ceiling-sonata-2x2-s-sem8.py"), None)
sd = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["state_dict"]
sd = OrderedDict(("backbone." + (k[7:] if k.startswith("module.") else k), v) for k, v in sd.items())
torch.manual_seed(0)
lora = build_model(cfg.model)
rm = dict(ref_cfg.model); rm["freeze_backbone"] = True
ref = build_model(rm)
i1 = lora.load_state_dict(sd, strict=False); i2 = ref.load_state_dict(sd, strict=False)
print("lora missing non-lora/head:", [k for k in i1.missing_keys if "lora_" not in k and "seg_head" not in k],
      "unexpected:", len(i1.unexpected_keys), "| ref missing:", [k for k in i2.missing_keys if "seg_head" not in k])
ref.seg_head.load_state_dict(lora.seg_head.state_dict())
lora, ref = lora.cuda(), ref.cuda()
ds = build_dataset(cfg.data.val)
b = point_collate_fn([ds[i] for i in range(8)], mix_prob=0)
b = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
lora.eval(); ref.eval()
def fwd(m):  # the encoder shuffles its serialisation orders on every forward: fix the seed to compare models
    torch.manual_seed(1)
    with torch.no_grad():
        return m(dict(b))["seg_logits"].float()
a, r = fwd(lora), fwd(ref)
with torch.no_grad():
    r2 = ref(dict(b))["seg_logits"].float()
print(f"reference vs itself with a different order shuffle: {(r - r2).abs().max():.3e}; argmax flips {(r.argmax(1) != r2.argmax(1)).float().mean():.4f}")
print(f"init: max |lora - frozen reference| = {(a - r).abs().max():.3e} (logit scale {r.abs().mean():.2f})")
# gradient flow + optimizer / scheduler groups
opt = build_optimizer(cfg.optimizer, lora, cfg.param_dicts)
cfg.scheduler.total_steps = 1000
sch = build_scheduler(cfg.scheduler, opt)
print("groups (n trainable tensors, lr now, max_lr):",
      [(sum(p.requires_grad for p in g["params"]), f"{g['lr']:.2e}", f"{g.get('max_lr', 0):.2e}") for g in opt.param_groups])
lora.train()
loss = lora(dict(b))["loss"]; loss.backward()
c = Counter()
for n, p in lora.named_parameters():
    if p.requires_grad:
        key = "lora_B" if "lora_B" in n else "lora_A" if "lora_A" in n else n.split(".")[0]
        c[(key, "grad" if p.grad is not None and p.grad.abs().sum() > 0 else "zero/None grad")] += 1
    else:
        assert p.grad is None, n
print("loss", float(loss), "trainable tensors by gradient:", dict(c))
# after a few steps the delta is non-zero; merged model must reproduce it
for _ in range(5):
    opt.zero_grad(); lora(dict(b))["loss"].backward(); opt.step()
lora.eval()
a = fwd(lora)
lora.merge_lora_weights()
m = fwd(lora)
print(f"after 5 steps: max |lora - reference| = {(a - r).abs().max():.3e}; max |merged - unmerged| = {(m - a).abs().max():.3e}")
