#!/usr/bin/env python3
"""Unit test of PrototypeUsageLogger._get_stats (CPU): PYTHONPATH=. python3 lartpc/pretraining_studies/test_prototype_usage_stats.py"""
import math, os, sys
import torch
sys.path.insert(0, os.getcwd())
from pointcept.engines.hooks.prototype_usage_logger import PrototypeUsageLogger
h = PrototypeUsageLogger.__new__(PrototypeUsageLogger)
K, n = 4096, 100_000
torch.manual_seed(0)
# (1) hubbed logits: argmax on 50 prototypes, soft mass still spread -> effP ~50, effP_soft large, point entropy high
logits = 0.02 * torch.randn(n, K); hubs = torch.randint(0, 50, (n,)); logits[torch.arange(n), hubs] += 0.2
s = h._get_stats(logits, temp=0.07)
assert 40 < s["effective_prototypes"] < 51 and s["used_count"] <= 50, s
assert s["effective_prototypes_soft"] > 3000 and s["point_entropy"] > 7.0, s
# (2) sharp one-hot-ish logits spread over all prototypes -> effP ~4096 (sampling-limited), point entropy small
logits2 = torch.zeros(n, K); logits2[torch.arange(n), torch.randint(0, K, (n,))] = 2.0
s2 = h._get_stats(logits2, temp=0.07)
assert s2["effective_prototypes"] > 3900 and s2["point_entropy"] < 0.5 and abs(math.exp(s2["assignment_entropy"]) - s2["effective_prototypes"]) < 1e-3, s2
print(f"prototype usage stats OK: hubbed effP {s['effective_prototypes']:.0f} / soft {s['effective_prototypes_soft']:.0f} / H_point {s['point_entropy']:.2f}; "
      f"sharp effP {s2['effective_prototypes']:.0f} / soft {s2['effective_prototypes_soft']:.0f} / H_point {s2['point_entropy']:.2f}")
