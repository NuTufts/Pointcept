#!/usr/bin/env python3
"""Localize run-to-run non-determinism in the LArFormer cascade forward.

Builds the full-cascade model exactly like run_larformer_stage3_inference.py
(--deterministic, shuffle_orders off, max_spacepoints=None), loads ONE event, then
runs the chosen stage repeatedly IN-PROCESS while fingerprinting the input and output
of every nn.Module (pre/post forward hooks) and of the suspicious functionals
(torch_scatter.segment_csr, torch.sort/argsort/unique, flash_attn varlen).  A fingerprint
is a bit-exact integer hash computed on the GPU, so the whole trace is cheap.

For every repeat the trace is compared against repeat 0 and the FIRST differing event is
reported, together with whether that op's input was identical (=> the op itself is
non-deterministic) or already different (=> inherited).  The first diverging module is
then re-run K times on its captured input (same buffers, and fresh copies) to tell
"atomic/non-associative kernel" from "allocation/alignment dependent kernel selection".

Run variants (in order): plain repeats, repeats with the batch re-uploaded to the GPU
(fresh allocations), repeats after perturbing the caching allocator.

    python probe_determinism.py --config CFG --weights W --input-list LIST \
        --stage deghoster|cascade --repeats 4 --fresh 2 --perturb 2 --out run.json
    python probe_determinism.py --compare a.json b.json      # cross-process compare
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
# repo root = 4 levels up (lartpc/larformer_analysis/physics/repeatability_tests)
REPO_DEFAULT = os.path.abspath(os.path.join(HERE, *([".."] * 4)))


# --------------------------------------------------------------------------- fingerprint
class FP:
    """Bit-exact GPU fingerprint of arbitrary nested tensor containers."""
    _w = {}

    @classmethod
    def weights(cls, n, device):
        key = str(device)
        w = cls._w.get(key)
        if w is None or w.numel() < n:
            import torch
            m = max(n, 1 << 20)
            w = (torch.arange(m, device=device, dtype=torch.int64) % 1000003) + 1
            cls._w[key] = w
        return w[:n]

    @classmethod
    def tensor(cls, t):
        import torch
        t = t.detach()
        n = t.numel()
        if n == 0:
            return ["T", list(t.shape), str(t.dtype), 0, 0]
        v = t.contiguous().view(-1)
        if v.dtype == torch.float32:
            v = v.view(torch.int32)
        elif v.dtype in (torch.float16, torch.bfloat16):
            v = v.view(torch.int16)
        elif v.dtype == torch.float64:
            v = v.view(torch.int64)
        elif v.dtype == torch.bool:
            v = v.to(torch.int8)
        v = v.to(torch.int64)
        s1 = int(v.sum().item())
        s2 = int((v * cls.weights(n, v.device)).sum().item())
        return ["T", list(t.shape), str(t.dtype), s1, s2]

    @classmethod
    def of(cls, obj, depth=0):
        import torch
        if depth > 6:
            return "deep"
        if torch.is_tensor(obj):
            return cls.tensor(obj)
        tn = type(obj).__name__
        if tn == "SparseConvTensor":
            return ["SCT", cls.tensor(obj.features), cls.tensor(obj.indices), list(obj.spatial_shape)]
        if isinstance(obj, dict):
            out = {}
            for k in sorted(obj.keys(), key=str):
                if k in ("pooling_parent", "unpooling_parent"):
                    continue
                out[str(k)] = cls.of(obj[k], depth + 1)
            return out
        if isinstance(obj, (list, tuple)):
            return [cls.of(o, depth + 1) for o in obj]
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        return tn


# --------------------------------------------------------------------------- tracer
class Tracer:
    def __init__(self, root, names_root):
        self.events = []
        self.handles = []
        self.active = False
        for name, m in root.named_modules():
            full = f"{names_root}.{name}" if name else names_root
            cls_name = type(m).__name__
            self.handles.append(m.register_forward_pre_hook(self._pre(full, cls_name)))
            self.handles.append(m.register_forward_hook(self._post(full, cls_name)))
        self._patch_functionals()

    def _pre(self, name, cls_name):
        def hook(mod, args):
            if self.active:
                self.events.append(["pre", name, cls_name, FP.of(args)])
        return hook

    def _post(self, name, cls_name):
        def hook(mod, args, out):
            if self.active:
                self.events.append(["post", name, cls_name, FP.of(out)])
        return hook

    def _wrap(self, modname, fname, fn):
        tracer = self

        def wrapped(*a, **k):
            if tracer.active:
                tracer.events.append(["pre", f"fn:{modname}.{fname}", "function",
                                      FP.of([a, {kk: vv for kk, vv in k.items()}])])
            out = fn(*a, **k)
            if tracer.active:
                tracer.events.append(["post", f"fn:{modname}.{fname}", "function", FP.of(out)])
            return out
        wrapped.__wrapped_orig__ = fn
        return wrapped

    def _patch_functionals(self):
        import torch
        import torch_scatter
        self._orig = []
        for mod, fname in ((torch_scatter, "segment_csr"), (torch, "sort"), (torch, "argsort"),
                           (torch, "unique")):
            fn = getattr(mod, fname)
            self._orig.append((mod, fname, fn))
            setattr(mod, fname, self._wrap(mod.__name__, fname, fn))
        try:
            import flash_attn
            fn = flash_attn.flash_attn_varlen_qkvpacked_func
            self._orig.append((flash_attn, "flash_attn_varlen_qkvpacked_func", fn))
            w = self._wrap("flash_attn", "flash_attn_varlen_qkvpacked_func", fn)
            flash_attn.flash_attn_varlen_qkvpacked_func = w
            # the backbone imported the module object, so patching the attribute suffices
        except Exception as e:  # pragma: no cover
            print("[probe] flash_attn not patched:", e)

    def close(self):
        for h in self.handles:
            h.remove()
        for mod, fname, fn in self._orig:
            setattr(mod, fname, fn)


def first_divergence(ref, run):
    n = min(len(ref), len(run))
    for i in range(n):
        if ref[i] != run[i]:
            return i
    if len(ref) != len(run):
        return n
    return None


def count_divergent(ref, run):
    return sum(1 for a, b in zip(ref, run) if a != b)


def describe(ref, run, i):
    if i is None:
        return "IDENTICAL trace"
    kind, name, cls_name, _ = run[i] if i < len(run) else ref[i]
    msg = f"first differing event #{i}: {kind} {name} ({cls_name})"
    if kind == "post":
        # look back for this module's pre event
        for j in range(i - 1, -1, -1):
            if ref[j][0] == "pre" and ref[j][1] == name:
                same_in = ref[j] == run[j]
                msg += f"  | its input was {'IDENTICAL -> op itself non-deterministic' if same_in else 'DIFFERENT (inherited)'}"
                break
    else:
        msg += "  | input differs although every earlier hooked op matched -> un-hooked code between hooks"
    return msg


# --------------------------------------------------------------------------- model build
def build(args):
    sys.path.insert(0, os.path.join(args.repo, "tools", "larformer"))
    import run_larformer_stage3_inference as s3   # inserts repo root into sys.path
    import torch
    s3.set_deterministic()
    from pointcept.utils.config import Config
    from pointcept.datasets import build_dataset, larformer_collate
    from pointcept.models.builder import build_model
    import pointcept.models    # noqa
    import pointcept.datasets  # noqa

    cfg = Config.fromfile(args.config)
    ds_cfg = dict(cfg.data["test"])
    ds_cfg["data_list_file"] = os.path.abspath(args.input_list)
    ds_cfg["max_spacepoints"] = None
    dataset = build_dataset(ds_cfg)
    model = build_model(cfg.model).to("cuda").eval()
    s3._load_weights_into(model, args.weights, allow_partial=True)
    n_shuf = 0
    for m in model.modules():
        if getattr(m, "shuffle_orders", False):
            m.shuffle_orders = False
            n_shuf += 1
    print(f"[probe] shuffle_orders disabled on {n_shuf} modules")
    cs = s3._resolve_cascaded_slicer(model)
    sample = dataset[args.event_index]
    cpu_batch = larformer_collate([sample])
    return s3, cs, cpu_batch


def perturb_allocator(keep, rng):
    import torch
    # allocate a handful of odd-sized tensors; keep some alive so later allocations shift
    for _ in range(8):
        n = int(rng.integers(1, 5_000_000))
        t = torch.empty(n, dtype=torch.uint8, device="cuda")
        if rng.random() < 0.5:
            keep.append(t)


def run_probe(args):
    import numpy as np
    import torch
    sys.path.insert(0, args.repo)
    from pointcept.utils.spconv_determinism import (pin_spconv_kernel_choice,
                                                    dump_spconv_kernel_choices as dump_spconv_tuner_caches)
    if args.pin_spconv != "off":
        pin_spconv_kernel_choice(args.pin_spconv)
    s3, cs, cpu_batch = build(args)
    stage_root = cs.deghoster if args.stage == "deghoster" else cs
    tracer = Tracer(stage_root, args.stage)
    print(f"[probe] hooked {len(tracer.handles)//2} modules under {args.stage}; "
          f"GPU={torch.cuda.get_device_name(0)}")

    def forward(batched):
        with torch.no_grad():
            if args.stage == "deghoster":
                return cs._run_deghoster_p_real(batched)
            return cs(batched)

    plan = [("plain", i) for i in range(args.repeats)] + \
           [("fresh", i) for i in range(args.fresh)] + \
           [("perturb", i) for i in range(args.perturb)]
    rng = np.random.default_rng(1234)
    keep_alive = []
    batched = s3._move_batch(cpu_batch, torch.device("cuda"))
    runs = []
    outputs = []
    for label, i in plan:
        if label == "fresh":
            batched = s3._move_batch(cpu_batch, torch.device("cuda"))
        if label == "perturb":
            perturb_allocator(keep_alive, rng)
        s3.reseed_per_event()
        tracer.events = []
        tracer.active = True
        torch.cuda.synchronize(); t0 = time.time()
        out = forward(batched)
        torch.cuda.synchronize(); dt = time.time() - t0
        tracer.active = False
        in_fp = FP.of(batched)
        out_fp = FP.of(out)
        runs.append({"label": f"{label}{i}", "input_fp": in_fp, "output_fp": out_fp,
                     "events": tracer.events, "dt": dt})
        outputs.append(out.detach().float().cpu().numpy() if torch.is_tensor(out) else None)
        print(f"[probe] run {label}{i}: {len(tracer.events)} events, {dt:.1f}s")
        if not args.no_empty_cache:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ report
    ref = runs[0]
    print("\n================ in-process comparison vs run 0 (%s) ================" % ref["label"])
    first_names = []
    for r in runs[1:]:
        same_in = r["input_fp"] == ref["input_fp"]
        i = first_divergence(ref["events"], r["events"])
        nd = count_divergent(ref["events"], r["events"])
        extra = ""
        if outputs[0] is not None and outputs[runs.index(r)] is not None:
            a, b = outputs[0], outputs[runs.index(r)]
            if a.shape == b.shape:
                d = np.abs(a - b)
                extra = f"  output: n_diff={int((d > 0).sum())}/{a.size} max|d|={d.max():.3g}"
            else:
                extra = f"  output shape {a.shape} vs {b.shape}"
        print(f"{r['label']:10s} input {'same' if same_in else 'DIFFERENT'}; "
              f"{nd}/{len(ref['events'])} events differ; {describe(ref['events'], r['events'], i)}{extra}")
        if i is not None:
            ev = r["events"][i] if i < len(r["events"]) else ref["events"][i]
            first_names.append(ev[1])

    # ------------------------------------------------------------------ self-repeat of culprit
    culprit = None
    for nm in first_names:
        if not nm.startswith("fn:"):
            culprit = nm
            break
    if culprit and args.self_repeat > 0:
        # find module object
        rel = culprit[len(args.stage) + 1:] if culprit.startswith(args.stage + ".") else ""
        mod = stage_root
        for part in rel.split(".") if rel else []:
            mod = getattr(mod, part) if not part.isdigit() else mod[int(part)]
        captured = {}

        def grab(m, a):
            if "args" not in captured:
                captured["args"] = a
        h = mod.register_forward_pre_hook(grab)
        tracer.active = False
        s3.reseed_per_event()
        with torch.no_grad():
            forward(batched)
        h.remove()
        a0 = captured.get("args")
        if a0 is None:
            print(f"[self-repeat] could not capture input of {culprit}")
        else:
            def clone_args(a):
                def c(o):
                    if torch.is_tensor(o):
                        return o.clone()
                    tn = type(o).__name__
                    if tn == "SparseConvTensor":
                        import spconv.pytorch as spconv
                        return spconv.SparseConvTensor(o.features.clone(), o.indices.clone(),
                                                       o.spatial_shape, o.batch_size)
                    if isinstance(o, dict):
                        d = type(o)()
                        for k, v in o.items():
                            d[k] = v if k in ("pooling_parent", "unpooling_parent") else c(v)
                        return d
                    if isinstance(o, (list, tuple)):
                        return type(o)(c(x) for x in o)
                    return o
                return c(a)
            print(f"\n================ self-repeat of {culprit} ({type(mod).__name__}) ================")
            with torch.no_grad():
                base = clone_args(a0)
                fps_same, fps_fresh = [], []
                for k in range(args.self_repeat):
                    inp = clone_args(base)          # module may mutate a Point in place
                    fps_same.append(FP.of(mod(*inp)))
                for k in range(args.self_repeat):
                    junk = torch.empty(int(rng.integers(1, 3_000_000)), dtype=torch.uint8, device="cuda")
                    inp = clone_args(base)
                    fps_fresh.append(FP.of(mod(*inp)))
                    del junk
            n_same = len({json.dumps(f) for f in fps_same})
            n_fresh = len({json.dumps(f) for f in fps_fresh})
            print(f"same-input repeats: {n_same} distinct outputs of {len(fps_same)}  "
                  f"(>1 => kernel itself non-deterministic)")
            print(f"with allocator perturbation: {n_fresh} distinct outputs of {len(fps_fresh)}")

    tracer.close()
    tuner_rows = dump_spconv_tuner_caches() if args.dump_spconv else []
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "stage": args.stage,
                       "input_list": os.path.abspath(args.input_list),
                       "pin_spconv": args.pin_spconv, "spconv_tuner": tuner_rows,
                       "runs": [{k: v for k, v in r.items()} for r in runs]}, f)
        print(f"[probe] wrote {args.out}")


def compare_files(paths):
    data = [json.load(open(p)) for p in paths]
    ref = data[0]["runs"][0]
    print(f"reference: {paths[0]} run {ref['label']} ({data[0]['gpu']}) pin_spconv={data[0].get('pin_spconv')}")
    t0 = data[0].get("spconv_tuner") or []
    for p, d in zip(paths[1:], data[1:]):
        t1 = d.get("spconv_tuner") or []
        if t0 and t1:
            a = {(r[0], r[1]): (r[2], r[3]) for r in t0}
            b = {(r[0], r[1]): (r[2], r[3]) for r in t1}
            diff = [k for k in sorted(a) if k in b and a[k] != b[k]]
            print(f"spconv tuner choices vs {os.path.basename(p)}: {len(diff)}/{len(a)} shapes picked a different kernel")
            for k in diff:
                print(f"    {k[0]} {k[1]}:\n        ref {a[k]}\n        cmp {b[k]}")
    for p, d in zip(paths[1:], data[1:]):
        for r in d["runs"]:
            same_in = r["input_fp"] == ref["input_fp"]
            i = first_divergence(ref["events"], r["events"])
            nd = count_divergent(ref["events"], r["events"])
            print(f"{os.path.basename(p)}:{r['label']:8s} ({d['gpu']}) input {'same' if same_in else 'DIFFERENT'}; "
                  f"{nd}/{len(ref['events'])} events differ; {describe(ref['events'], r['events'], i)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", nargs="+", help="compare saved run json files (first = reference)")
    ap.add_argument("--repo", default=os.environ.get("PROBE_REPO", REPO_DEFAULT))
    ap.add_argument("--config")
    ap.add_argument("--weights")
    ap.add_argument("--input-list")
    ap.add_argument("--event-index", type=int, default=0)
    ap.add_argument("--stage", choices=["deghoster", "cascade"], default="deghoster")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--fresh", type=int, default=2)
    ap.add_argument("--perturb", type=int, default=2)
    ap.add_argument("--self-repeat", type=int, default=10)
    ap.add_argument("--no-empty-cache", action="store_true")
    ap.add_argument("--pin-spconv", choices=["off", "pyfree", "canonical"], default="off",
                    help="route spconv GEMMs through the Python tuner (pyfree) and pin the choice (canonical)")
    ap.add_argument("--dump-spconv", action="store_true", help="print spconv tuner cache after the runs")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.compare:
        compare_files(args.compare)
        return
    run_probe(args)


if __name__ == "__main__":
    main()
