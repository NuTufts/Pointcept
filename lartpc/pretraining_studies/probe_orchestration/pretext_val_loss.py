#!/usr/bin/env python3
"""Pretext (Sonata) loss of a finished pretraining checkpoint on FIXED event sets.

Why: the per-epoch "Train result" loss in the train logs is an average over a
moving student (drop_path on, EMA teacher drifting, schedule mid-flight) on
whatever inputs that cell was fed. Two checkpoints with the same train loss can
differ in generalisation, and Isambard cells were fed pre-expansion inputs
(~0.06 lower loss for the same model). This tool evaluates ONE frozen
checkpoint, in eval mode (no drop_path / dropout), with the END-OF-SCHEDULE
model parameters (mask_size, mask_ratio, teacher_temp at their final values),
on a fixed subset of events drawn with a fixed seed from each list, with the
same crops/masks for every checkpoint (same --seed / --num-workers / --batch-size).

    pretext_val_loss.py --run-dir sonata/p5e/<run> [--weight model/model_last.pth]
        [--lists val=<list> train=<list>] [--n-events 5000] [--label-version asis]
        [--batch-size 48] [--num-workers 12] [--seed 0] [--out <json>]

Defaults: val = the Tufts 5,000-event val list (all of it), train = a fixed
5,000-event random subset (--subset-seed) of the Tufts train list; inputs read
with label_version=asis (what every Tufts pretraining cell saw), so Isambard
checkpoints get the common-input re-evaluation that the loss-axis offset needs.
Writes JSON: per list, mean of loss / mask_loss / roll_mask_loss / unmask_loss
over batches, plus the gap (train - val).
"""
import argparse, re, copy, functools, json, os, sys, time
from collections import defaultdict
import numpy as np
import torch

REPO = os.environ.get("LOCAL_REPO", "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept")
VAL_LIST = f"{REPO}/lartpc/filelists/h5list_v3_mc_only_val_tufts.txt"
TRAIN_LIST = f"{REPO}/lartpc/filelists/h5list_v3_mc_only_train_tufts.txt"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="sonata/<family>/<run_id> (has config.py, model/)")
    ap.add_argument("--weight", default="model/model_last.pth", help="relative to run-dir, or absolute")
    ap.add_argument("--lists", nargs="+", default=[f"val={VAL_LIST}", f"train={TRAIN_LIST}"], help="name=path")
    ap.add_argument("--n-events", type=int, default=5000, help="events per list (random subset if the list is longer)")
    ap.add_argument("--subset-seed", type=int, default=12345, help="seed of the random subset (same for every checkpoint)")
    ap.add_argument("--label-version", default="asis", choices=["asis", "precomplete", "expanded", "cfg"],
                    help="loader label_version for the inputs; 'cfg' keeps the run's own setting")
    ap.add_argument("--batch-size", type=int, default=48, help="events per batch; MUST be the training GLOBAL batch (48 = 4 GPUs x 12): sinkhorn_knopp equipartitions over the whole batch, so the loss scale depends on it (bs 12 -> +0.4)")
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0, help="crops / masks seed (same for every checkpoint)")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: stop early")
    ap.add_argument("--out", default=None, help="default <run-dir>/pretext_loss_<label_version>_seed<seed>.json")
    ap.add_argument("--model-mode", default="eval", choices=["eval", "train", "droppath"],
                    help="eval (default) = model.eval(): no drop_path, deterministic student; "
                         "train = model.train() (drop_path on, as during training; the EMA update lives in "
                         "after_step so nothing is modified); droppath = eval + only the DropPath modules in train mode")
    ap.add_argument("--mask-size-cm", type=float, default=None,
                    help="override the mask patch (island) size, in cm (scaled by the config's coord_scale); default = the run's mask_size_base")
    ap.add_argument("--mask-ratio", type=float, default=None, help="override the mask ratio; default = the run's mask_ratio_base")
    ap.add_argument("--amp", action="store_true", help="run the forward under fp16 autocast, as a training run with enable_amp=True did")
    return ap.parse_args()


def load_checkpoint(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["state_dict"].items()}
    info = model.load_state_dict(sd, strict=False)
    if info.missing_keys:
        raise RuntimeError(f"missing keys in {path}: {info.missing_keys[:5]} ...")
    if info.unexpected_keys:
        print(f"[warn] {len(info.unexpected_keys)} unexpected keys ignored, e.g. {info.unexpected_keys[:3]}")
    return ck.get("epoch"), ck.get("iter_in_epoch")


def main():
    args = parse()
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.engines.defaults import worker_init_fn

    run_dir = os.path.abspath(args.run_dir.rstrip("/"))
    run = os.path.basename(run_dir)
    weight = args.weight if os.path.isabs(args.weight) else os.path.join(run_dir, args.weight)
    # default name carries the weight's img<N> tag when it has one (2026-11-21: four parent snapshots run in parallel
    # without --out all wrote the same untagged file); untagged weights (model/epoch_N.pth) still need --out
    _tag = re.search(r"_img(\d+)\.pth$", os.path.basename(args.weight))
    out = args.out or os.path.join(run_dir, f"pretext_loss_{args.label_version}_seed{args.seed}{'_img' + _tag.group(1) if _tag else ''}.json")
    cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
    t0 = time.time()
    model = build_model(cfg.model).cuda()
    ep, it = load_checkpoint(model, weight)
    # end-of-schedule values of the four scheduled model parameters (CosineScheduler
    # final_value == base_value for mask_size / mask_ratio / teacher_temp)
    model.mask_size = model.mask_size_base
    model.mask_ratio = model.mask_ratio_base
    model.teacher_temp = model.teacher_temp_base
    coord_scale = float(cfg.get("coord_scale", 1.0))
    if args.mask_size_cm is not None:  # island-size diagnostic (2026-11-20): evaluate at a different patch size / ratio
        model.mask_size = args.mask_size_cm / coord_scale
    if args.mask_ratio is not None:
        model.mask_ratio = args.mask_ratio
    model.eval()
    if args.model_mode == "train":
        model.train()
    elif args.model_mode == "droppath":
        from timm.layers import DropPath
        for m in model.modules():
            if isinstance(m, DropPath):
                m.train()
    print(f"[{run}] {os.path.relpath(weight, run_dir)} (epoch {ep}, iter {it}) loaded in {time.time()-t0:.0f}s; "
          f"mask_size {model.mask_size:.4g} (= {model.mask_size * coord_scale:.3g} cm) mask_ratio {model.mask_ratio} teacher_temp {model.teacher_temp}", flush=True)

    results = dict(run_id=run, weight=weight, epoch=ep, iter_in_epoch=it, seed=args.seed,
                   mask_size_cm=float(model.mask_size * coord_scale), mask_ratio=float(model.mask_ratio),
                   subset_seed=args.subset_seed, n_events=args.n_events, batch_size=args.batch_size,
                   num_workers=args.num_workers, mode=args.model_mode, amp=args.amp, lists={}, label_version=None)
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    for spec in args.lists:
        name, path = spec.split("=", 1)
        dcfg = copy.deepcopy(cfg.data.train)
        dcfg.data_list_file = path
        dcfg.loop = 1
        if args.label_version != "cfg":
            dcfg.label_version = args.label_version
        results["label_version"] = dcfg.get("label_version", "asis")
        ds = build_dataset(dcfg)
        n = len(ds)
        if n > args.n_events:
            idx = np.sort(np.random.RandomState(args.subset_seed).choice(n, args.n_events, replace=False))
        else:
            idx = np.arange(n)
        sub = torch.utils.data.Subset(ds, idx.tolist())
        loader = torch.utils.data.DataLoader(
            sub, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True,
            collate_fn=functools.partial(point_collate_fn, mix_prob=0), worker_init_fn=init_fn, drop_last=False)
        set_seed(args.seed)  # mask patch selection + mask jitter inside model.forward
        sums, nb, t1 = defaultdict(float), 0, time.time()
        for bi, input_dict in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            for k in input_dict:
                if isinstance(input_dict[k], torch.Tensor):
                    input_dict[k] = input_dict[k].cuda(non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                od = model(input_dict)
            for k, v in od.items():
                sums[k] += float(v)
            nb += 1
            if bi % 20 == 0:
                print(f"  {name}: batch {bi+1}/{len(loader)}  loss {float(od['loss']):.4f}  {time.time()-t1:.0f}s", flush=True)
        res = {k: v / nb for k, v in sums.items()}
        res.update(n_events=len(idx), n_batches=nb, list=path, seconds=time.time() - t1)
        results["lists"][name] = res
        print(f"  {name}: " + " ".join(f"{k} {v:.4f}" for k, v in res.items() if isinstance(v, float) and k.endswith("loss")), flush=True)
    if "train" in results["lists"] and "val" in results["lists"]:
        results["gap_train_minus_val"] = results["lists"]["train"]["loss"] - results["lists"]["val"]["loss"]
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
