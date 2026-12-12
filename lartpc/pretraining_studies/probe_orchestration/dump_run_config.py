#!/usr/bin/env python3
"""Write <run_dir>/config.py for a run that was started with resume=True (the trainer skips the dump on
resume: pointcept/engines/defaults.py default_config_parser). Needed by pretext_val_loss.py and friends for
the DOS cooldown BRANCHES (resumed from the parent's model/epoch_N.pth).

usage (container, CPU):  dump_run_config.py <config file> <run_dir> [key=value ...]
The key=value options are merged exactly as tools/train.py --options would (values parsed as Python literals
when possible), save_path is set to <run_dir>, and data.train.loop is set as the trainer does."""
import ast
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from pointcept.utils.config import Config  # noqa: E402


def main():
    cfg_file, run_dir, opts = sys.argv[1], sys.argv[2], sys.argv[3:]
    cfg = Config.fromfile(cfg_file)
    options = {"save_path": run_dir}
    for kv in opts:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        options[k] = v
    cfg.merge_from_dict(options)
    cfg.data.train.loop = cfg.epoch // cfg.eval_epoch
    os.makedirs(run_dir, exist_ok=True)
    out = os.path.join(run_dir, "config.py")
    if os.path.exists(out):
        print(f"exists, not overwritten: {out}")
        return
    cfg.dump(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
