#!/usr/bin/env python3
"""
Profile a Sonata pretraining step inside the real trainer (one GPU).

Phases (global steps):
  1 .. warmup                      plain training (cudnn/allocator warm-up)
  warmup+1 .. warmup+prof_steps    torch.profiler (CPU+CUDA, with python stacks), no syncs
  next timer_steps                 cuda-synchronised wall timers around Sonata sub-steps
Then the run stops (StopAtIter) and the report is written to <save_path>/profile/.

Usage (same arguments as tools/train.py):
  python tools/dune2x2/profile_sonata_step.py --config-file <cfg> --num-gpus 1 \
      --options save_path=<dir> [prof_warmup=20 prof_steps=10 prof_timer_steps=30]
"""
import json
import os
import sys
import time
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import torch  # noqa: E402
from pointcept.engines.defaults import default_argument_parser, default_config_parser, default_setup  # noqa: E402
from pointcept.engines.train import TRAINERS  # noqa: E402
from pointcept.engines.hooks.builder import HOOKS  # noqa: E402
from pointcept.engines.hooks.default import HookBase  # noqa: E402

TIMES = defaultdict(list)
_TIMING = {"on": False}


def _timed(name, fn):
    def wrapper(*a, **k):
        if not _TIMING["on"]:
            return fn(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        TIMES[name].append(time.perf_counter() - t)
        return out
    return wrapper


@HOOKS.register_module()
class SonataProfileHook(HookBase):
    def __init__(self, warmup=20, prof_steps=10, timer_steps=30, out_dir=None):
        self.warmup, self.prof_steps, self.timer_steps = warmup, prof_steps, timer_steps
        self.out_dir = out_dir
        self.prof = None
        self.step = 0
        self.t_step = None
        self.step_times = []

    def before_train(self):
        m = self.trainer.model
        m = m.module if hasattr(m, "module") else m
        self.out_dir = self.out_dir or os.path.join(self.trainer.cfg.save_path, "profile")
        os.makedirs(self.out_dir, exist_ok=True)
        cls = type(m)
        # model sub-steps
        for name in ("generate_mask", "match_neighbour", "roll_point", "up_cast"):
            if hasattr(m, name):
                setattr(m, name, _timed(name, getattr(m, name)))
        sk = cls.__dict__.get("sinkhorn_knopp")
        if isinstance(sk, staticmethod):
            cls.sinkhorn_knopp = staticmethod(_timed("sinkhorn_knopp", sk.__func__))
        for side in ("teacher", "student"):
            for k, mod in (getattr(m, side).items() if hasattr(m, side) else ()):
                mod.forward = _timed(f"{side}.{k}.forward", mod.forward)
        m.forward = _timed("model.forward(total)", m.forward)

    def before_step(self):
        self.step += 1
        if self.step == self.warmup + 1:
            self.prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                with_stack=True, record_shapes=False, profile_memory=False)
            self.prof.__enter__()
        if self.step == self.warmup + self.prof_steps + 1:
            _TIMING["on"] = True
        if _TIMING["on"]:
            torch.cuda.synchronize()
        self.t_step = time.perf_counter()

    def after_step(self):
        if _TIMING["on"]:
            torch.cuda.synchronize()
        dt = time.perf_counter() - self.t_step
        if self.prof is not None:
            self.prof.step()
            if self.step == self.warmup + self.prof_steps:
                self.prof.__exit__(None, None, None)
                self._write_profile()
                self.prof = None
        if _TIMING["on"]:
            self.step_times.append(dt)
            if len(self.step_times) == self.timer_steps:
                self._write_timers()
                _TIMING["on"] = False

    def _write_profile(self):
        ka = self.prof.key_averages()
        n = self.prof_steps
        with open(os.path.join(self.out_dir, "ops_by_cuda.txt"), "w") as f:
            f.write(ka.table(sort_by="cuda_time_total", row_limit=60))
        with open(os.path.join(self.out_dir, "ops_by_self_cpu.txt"), "w") as f:
            f.write(ka.table(sort_by="self_cpu_time_total", row_limit=60))
        with open(os.path.join(self.out_dir, "ops_by_stack.txt"), "w") as f:
            f.write(self.prof.key_averages(group_by_stack_n=6).table(sort_by="self_cpu_time_total", row_limit=60))
        # totals per step
        cuda_total = sum(e.self_device_time_total if hasattr(e, "self_device_time_total") else e.self_cuda_time_total
                         for e in ka) / 1e6 / n
        cpu_total = sum(e.self_cpu_time_total for e in ka) / 1e6 / n
        launches = sum(e.count for e in ka if e.key.startswith("cudaLaunchKernel") or e.key == "cuLaunchKernel") / n
        syncs = sum(e.count for e in ka if "Synchronize" in e.key or e.key in ("aten::item", "aten::_local_scalar_dense")) / n
        summ = dict(steps=n, gpu_busy_s_per_step=round(cuda_total, 3), cpu_self_s_per_step=round(cpu_total, 3),
                    kernel_launches_per_step=launches, host_syncs_per_step=syncs)
        json.dump(summ, open(os.path.join(self.out_dir, "profile_summary.json"), "w"), indent=1)
        try:
            self.prof.export_chrome_trace(os.path.join(self.out_dir, "trace.json"))
        except Exception as e:  # trace is optional
            print("trace export failed:", e)
        self.trainer.logger.info(f"[SonataProfileHook] profile written: {summ}")

    def _write_timers(self):
        st = sum(self.step_times) / len(self.step_times)
        rows = {k: dict(calls_per_step=len(v) / len(self.step_times), s_per_step=sum(v) / len(self.step_times))
                for k, v in TIMES.items()}
        rows = dict(sorted(rows.items(), key=lambda kv: -kv[1]["s_per_step"]))
        out = dict(step_s=st, parts=rows)
        json.dump(out, open(os.path.join(self.out_dir, "timers.json"), "w"), indent=1)
        self.trainer.logger.info(f"[SonataProfileHook] timers (synced): step {st:.3f}s " +
                                 " ".join(f"{k}={v['s_per_step']:.3f}" for k, v in rows.items()))


def main():
    args = default_argument_parser().parse_args()
    cfg = default_config_parser(args.config_file, args.options)
    w = int(cfg.get("prof_warmup", 20)); p = int(cfg.get("prof_steps", 10)); t = int(cfg.get("prof_timer_steps", 30))
    cfg.hooks = [h for h in cfg.hooks if h["type"] not in ("StopAtIter",)]
    cfg.hooks.append(dict(type="SonataProfileHook", warmup=w, prof_steps=p, timer_steps=t))
    cfg.hooks.append(dict(type="StopAtIter", stop_iter=w + p + t + 1, save_rng_state=False))
    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    trainer.train()


if __name__ == "__main__":
    main()
