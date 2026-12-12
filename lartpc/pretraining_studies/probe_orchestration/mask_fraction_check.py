import sys, copy, functools, torch, numpy as np
sys.path.insert(0, "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept")
from pointcept.utils.config import Config
from pointcept.models import build_model
from pointcept.datasets import build_dataset, point_collate_fn
cfg = Config.fromfile("sonata/p5e/P5E.Sc12.lr32tt04s057m08-mc_lm_416k_c12_lr32_tt04s057m08-s0/config.py")
m = build_model(cfg.model); m.eval()
dcfg = copy.deepcopy(cfg.data.train); dcfg.loop = 1
ds = build_dataset(dcfg)
idx = np.random.RandomState(1).choice(len(ds), 24, replace=False)
batch = point_collate_fn([ds[int(i)] for i in idx], mix_prob=0)
coord, offset = batch["global_coord"], batch["global_offset"]
print("global views:", len(offset), " points:", coord.shape[0], " grid_size:", float(batch["grid_size"][0]), " mask_size_base:", m.mask_size_base, " coord range per view ~", float((coord.max(0)[0]-coord.min(0)[0]).mean()))
m.mask_size = m.mask_size_base
for r in (0.7, 0.8, 0.9):
    m.mask_ratio = r
    fr = []
    for rep in range(5):
        torch.manual_seed(rep)
        mask, cluster = m.generate_mask(coord, offset)
        fr.append(float(mask.float().mean()))
    counts = torch.bincount(cluster)
    print(f"mask_ratio {r}: masked POINT fraction {np.mean(fr):.3f} +- {np.std(fr):.3f} over 5 draws; patches {counts.numel()} ({counts.numel()/len(offset):.0f} per view), points/patch median {int(counts.median())} mean {float(counts.float().mean()):.1f} max {int(counts.max())}")
# what the student still sees: coordinates of masked points (jitter) vs patch size / grid
print("mask_jitter:", m.mask_jitter, " = jitter/mask_size", m.mask_jitter / m.mask_size_base, " jitter/grid_size", m.mask_jitter / float(batch["grid_size"][0]))
