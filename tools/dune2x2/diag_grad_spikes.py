#!/usr/bin/env python3
"""Where do LArFormer gradient-norm spikes come from? Runs N training batches through a saved checkpoint (no
optimizer step) and records, per batch, the gradient norm per parameter group and activation magnitudes at the
encoder output and inside the trainable PT-v3 decoder blocks.
  python tools/dune2x2/diag_grad_spikes.py <run_dir> [n_batches] [ckpt name]"""
import os
import sys
from collections import OrderedDict, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.models.LArFormer.trainer import larformer_collate  # noqa: E402

run = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ck = sys.argv[3] if len(sys.argv) > 3 else "model_last.pth"
cfg = default_config_parser(os.path.join(run, "config.py"), None)
model = build_model(cfg.model)
sd = torch.load(os.path.join(run, "model", ck), map_location="cpu", weights_only=False)
print("checkpoint epoch", sd.get("epoch"), "iter", sd.get("iter_in_epoch"))
sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd["state_dict"].items())
print(model.load_state_dict(sd, strict=True))
model = model.cuda().train()


def group(n):
    p = n.split(".")
    if p[0] == "backbone":
        for i, t in enumerate(p):
            if t in ("enc", "dec") and i + 1 < len(p):
                return f"backbone.{p[i + 1]}"
        return "backbone.other"
    return ".".join(p[:2]) if p[0] in ("tokenizer", "decoder") else p[0]


acts = {}


def mk(name):
    def h(_m, _i, out):
        f = out.feat if hasattr(out, "feat") else out
        if isinstance(f, torch.Tensor):
            ff = f.detach().float()
            fin = torch.isfinite(ff)
            acts[name] = (float(ff[fin].abs().max()) if fin.any() else float("nan"), int((~fin).sum()),
                          float(ff[fin].pow(2).mean().sqrt()) if fin.any() else float("nan"))
    return h


for n, m in model.named_modules():
    if ".teacher" in n and ".student" in n:
        continue
    leaf = n.split(".")[-1]
    if leaf in ("attn", "mlp", "cpe") and ".dec." in n:
        m.register_forward_hook(mk(n.split("backbone.")[-1]))
    if leaf in ("enc4", "enc3", "enc2", "enc1", "enc0", "dec0", "dec1", "dec2", "dec3"):
        m.register_forward_hook(mk("stage:" + n.split("backbone.")[-1]))

d = dict(cfg.data.train)
ds = build_dataset(d)
torch.manual_seed(0); np.random.seed(0)
dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size // 2, shuffle=True, num_workers=6,
                                 collate_fn=larformer_collate)
rows, G, A = [], defaultdict(list), defaultdict(list)
for bi, b in enumerate(dl):
    if bi >= N:
        break
    b = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
    model.zero_grad(set_to_none=True)
    acts.clear()
    loss = model(b)["loss"]
    loss.backward()
    g2 = defaultdict(float)
    nonfin = 0
    for n, p in model.named_parameters():
        if p.grad is not None:
            gg = p.grad.detach().float()
            nonfin += int((~torch.isfinite(gg)).sum())
            g2[group(n)] += float(torch.nan_to_num(gg, nan=0.0, posinf=0.0, neginf=0.0).pow(2).sum())
    tot = sum(g2.values()) ** 0.5
    rows.append((tot, float(loss), int(b["coord"].shape[0]), nonfin))
    for k, v in g2.items():
        G[k].append(v ** 0.5)
    for k, v in acts.items():
        A[k].append(v)
rows = np.array(rows)
tot = rows[:, 0]
med = np.median(tot)
spike = tot > 10 * med
print(f"\nbatches {len(tot)}  grad norm median {med:.1f}  p90 {np.percentile(tot, 90):.1f}  max {tot.max():.3g}  "
      f"spikes(>10x median) {spike.sum()}  non-finite grad entries total {int(rows[:, 3].sum())}")
print("loss on spike batches %.1f vs others %.1f; hits per batch %.0f vs %.0f" % (
    rows[spike, 1].mean() if spike.any() else float("nan"), rows[~spike, 1].mean(),
    rows[spike, 2].mean() if spike.any() else float("nan"), rows[~spike, 2].mean()))
print("\ngrad norm by parameter group: median on normal batches | median on spike batches | max")
for k in sorted(G, key=lambda k: -np.max(G[k])):
    v = np.array(G[k])
    print(f"  {k:28s} {np.median(v[~spike]):10.2f} | {np.median(v[spike]) if spike.any() else float('nan'):12.4g} | {v.max():12.4g}")
print("\nactivations (abs max): median normal | median spike | overall max | batches with non-finite values")
for k in sorted(A, key=lambda k: -np.nanmax([x[0] for x in A[k]]))[:28]:
    v = np.array(A[k])
    print(f"  {k:44s} {np.nanmedian(v[~spike, 0]):10.3g} | {np.nanmedian(v[spike, 0]) if spike.any() else float('nan'):10.3g} | "
          f"{np.nanmax(v[:, 0]):10.3g} | {(v[:, 1] > 0).sum()}  rms {np.nanmedian(v[:, 2]):.3g}")
