#!/usr/bin/env python3
"""Per-class split of the held-out Sonata pretext loss (PI question 2026-10-31).

Question: is the full-C bend of the (point-averaged) pretext loss a class-imbalance
effect -- muon-like points (61% of labelled points) stop improving early, and the
late learning that still lifts the linear probe (michel, proton, pion) is invisible
in a per-point average?  Test: split each pretext term (mask / roll_mask / unmask)
per TEACHER-SIDE point by the ssnet class of that point and compare tiers.

Mechanics: same loader, seeds, crops and masks as pretext_val_loss.py (so the
official per-term means reproduce those jsons), but the forward is instrumented:
  * torch_scatter.segment_coo in the Sonata module is proxied to capture the
    per-point loss vector of each term before its batch reduction;
  * match_neighbour is wrapped to capture the (student, teacher) match index;
  * up_cast is wrapped to capture the teacher's up-cast global point (level-2
    pooled); each pooled point takes the ssnet label of its nearest original
    global point (data_dict["global_segment"], already in the Collect keys);
  * sinkhorn_knopp is wrapped to record the entropy H(q) of each teacher target,
    so loss - H(q) = KL(q || p) is the part of the loss the student can still remove
    (H(q) is the objective's floor at this teacher temperature).
Rolled (roll_mask) labels are obtained by applying roll_point's view swap to the
pooled labels; unmask labels index the principal-view subset.

Class x prototype tables (2026-11-02, PI question: a prototype<->class map valid across
the Sonata assignment objective and the DOS softmap objective). Per term, four (class, P)
tables are accumulated over the matched teacher points and saved in the npz:
  * counts     -- argmax of the balanced target (legacy; in softmap mode the argmax of the
                  row-normalised S_T, which the prior makes hard to interpret);
  * raw_hard   -- argmax_k of the RAW teacher prototype similarity s_ik (no balancing; the
                  prototype monitor's quantity) -- a property of the head's partition of
                  feature space, identical in construction for every objective;
  * raw_soft   -- softmax_k(s_ik / proto_temp) summed per class (proto_temp fixed, default
                  0.07 = the final teacher temperature of every cell): the un-balanced
                  teacher posterior, the same object in both objectives;
  * loss_joint -- the joint J(i,k) the loss integrates over, collapsed onto the class of i:
                  assignment J = q_ik (each point mass 1); softmap J = S_T(i,k) * n_cloud / K
                  (each cloud mass n_cloud, so the total is the point count in both modes).
                  In softmap mode its class marginal is the loss mass per class, not the
                  class frequency -- the prior's reweighting of the classes.
Each table gets the prototype_summary statistics plus mutual information I(class; prototype)
over the labelled classes, normalised by H(class) and by H(prototype).

    pretext_loss_by_class.py --run-dir sonata/p5e/<run> [--weight model/model_last.pth]
        [--lists val=<list> train=<list>] [--n-events 5000] [--batch-size 48] [--seed 0]
        [--out <json>]

Writes <run-dir>/pretext_loss_byclass_<label_version>_seed<seed>[_img<N>].json:
per list: official per-term means (as pretext_val_loss.py), and per term the
point-weighted mean loss, target entropy and KL, plus per class: n, fraction,
loss, entropy, kl.
"""
import argparse, copy, functools, json, os, re, sys, time
from collections import defaultdict
from itertools import chain
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretext_val_loss import load_checkpoint, VAL_LIST, TRAIN_LIST  # noqa: E402

CLASS_NAMES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led", "ghost", "other"]
TERMS = ["mask_loss", "roll_mask_loss", "unmask_loss"]
CHUNK = 8192   # rows per chunk of the (n, P) softmax / joint reductions


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--weight", default="model/model_last.pth", help="relative to run-dir, or absolute")
    ap.add_argument("--lists", nargs="+", default=[f"val={VAL_LIST}", f"train={TRAIN_LIST}"], help="name=path")
    ap.add_argument("--n-events", type=int, default=5000)
    ap.add_argument("--subset-seed", type=int, default=12345)
    ap.add_argument("--label-version", default="asis", choices=["asis", "precomplete", "expanded", "cfg"])
    ap.add_argument("--batch-size", type=int, default=48, help="MUST be the training global batch (sinkhorn equipartition)")
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--proto-temp", type=float, default=0.07, help="fixed temperature of the raw_soft table (same for every cell)")
    ap.add_argument("--teacher-temp", type=float, default=None,
                    help="evaluate the frozen checkpoint with this teacher temperature instead of the config's teacher_temp_base "
                         "(2026-11-05 target-entropy-floor baseline: pure re-temperature shift of H(q) / KL, no retraining)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mask-size-cm", type=float, default=None, help="override the mask patch (island) size in cm (scaled by the config's coord_scale)")
    ap.add_argument("--mask-ratio", type=float, default=None, help="override the mask ratio")
    return ap.parse_args()


class Recorder:
    """Instruments one Sonata-v1m1 forward; see the module docstring."""

    def __init__(self, model):
        import pointcept.models.sonata.sonata_v1m1_base as mod
        import torch_scatter
        self.model, self.mod, self.ts = model, mod, torch_scatter
        self.reset()

    def reset(self):
        self.losses, self.entropies, self.matches, self.upcasts, self.protos = [], [], [], [], []
        self.sims, self.joints = [], []   # raw teacher prototype similarities (n, K); loss-weighted joint J(i, k) (n, K)

    def __enter__(self):
        m, rec, ts = self.model, self, self.ts
        self._orig = (self.mod.torch_scatter, m.match_neighbour, m.up_cast, m.sinkhorn_knopp)
        # Mixed target (assignment_mix_weight > 0 in softmap mode): every term runs softmap_loss THEN assignment_loss, so the
        # soft-map hooks record the term (comparable with the DOS ladder) and the assignment-component hooks are skipped.
        self.mixing = getattr(m, "target_mode", "assignment") == "softmap" and float(getattr(m, "assignment_mix_weight", 0.0)) > 0

        class TS:  # proxy for the torch_scatter module inside the Sonata namespace
            def __getattr__(self, name):
                return getattr(ts, name)

            def segment_coo(self, src, index, reduce="sum", **kw):
                if reduce in ("mean", "sum") and src.dim() == 1:   # the three per-point loss reductions (sum = softmap mode)
                    if not (rec.mixing and reduce == "mean"):   # mixed target: skip the assignment component (reduce=mean)
                        rec.losses.append(src.detach())
                return ts.segment_coo(src, index, reduce=reduce, **kw)

        self.mod.torch_scatter = TS()
        om, ou, osk = m.match_neighbour, m.up_cast, m.sinkhorn_knopp

        def match(*a, **k):
            idx = om(*a, **k); rec.matches.append(idx); return idx

        def up(point):
            p = ou(point); rec.upcasts.append(p); return p

        def sk(feat, temp, num_iter=3, **kw):
            q = osk(feat, temp, num_iter, **kw)
            if rec.mixing:   # mixed target: sinkhorn_knopp is only the assignment component; the soft-map hook records the term
                return q
            rec.entropies.append(-(q * q.clamp(min=1e-12).log()).sum(-1).detach()); rec.protos.append(q.argmax(-1).detach())
            rec.sims.append(feat.detach()); rec.joints.append(q.detach())   # assignment: J = q (rows sum to 1)
            return q

        m.match_neighbour, m.up_cast, m.sinkhorn_knopp = match, up, sk
        self._orig_softmap = m.zipf_sinkhorn_softmap

        def softmap(sim, seg, temp, prior=None, num_iter=3):
            t = self._orig_softmap(sim, seg, temp, prior, num_iter)
            r = t / t.sum(-1, keepdim=True).clamp_min(1e-12)   # row-normalised: the point's distribution over prototypes
            rec.entropies.append(-(r * r.clamp(min=1e-12).log()).sum(-1).detach()); rec.protos.append(r.argmax(-1).detach())
            n_cloud = torch.bincount(seg, minlength=int(seg.max()) + 1).to(t.dtype)
            rec.sims.append(sim.detach()); rec.joints.append((t * (n_cloud[seg] / t.shape[1]).unsqueeze(1)).detach())  # softmap: J = S_T n_cloud / K
            return t

        m.zipf_sinkhorn_softmap = softmap
        return self

    def __exit__(self, *a):
        self.mod.torch_scatter, self.model.match_neighbour, self.model.up_cast, self.model.sinkhorn_knopp = self._orig
        self.model.zipf_sinkhorn_softmap = self._orig_softmap


def pooled_labels(global_point_, data_dict):
    """ssnet label of each up-cast (pooled) teacher global point = label of its nearest original point."""
    import pointops
    from pointcept.models.utils import offset2bincount
    idx, _ = pointops.knn_query(1, data_dict["global_origin_coord"].float(), data_dict["global_offset"].int(),
                                global_point_.origin_coord.float(), global_point_.offset.int())
    lab = data_dict["global_segment"].long().view(-1)[idx.view(-1).long()]
    # roll_point's view swap ([v0, v1] -> [v1, v0] per sample) applied to the labels
    counts = offset2bincount(global_point_.offset).tolist()
    chunks = lab.split(counts)
    n = len(counts) // 2
    rolled = torch.cat(list(chain(*[chunks[2 * b: 2 * b + 2][::-1] for b in range(n)])))
    principal = lab[global_point_.batch % 2 == 0]
    return lab, rolled, principal


def mutual_information(cp, names, skip=("unlabelled",)):
    """I(class; prototype) of the (class, prototype) table over the labelled classes, with the normalisations
    I/H(class) (share of the class information the prototypes carry) and I/H(prototype), the occupancy entropy,
    the purity sum_k max_c P(c, k), and the class marginal of the table (= loss mass per class for loss_joint)."""
    keep = np.array([n not in skip for n in names]); T = cp.astype(np.float64)[keep]
    tot = T.sum()
    if tot <= 0:
        return None
    P = T / tot; pc = P.sum(1); pk = P.sum(0); nz = P > 0
    I = float((P[nz] * np.log(P[nz] / (pc[:, None] * pk[None, :])[nz])).sum())
    Hc = float(-(pc[pc > 0] * np.log(pc[pc > 0])).sum()); Hk = float(-(pk[pk > 0] * np.log(pk[pk > 0])).sum())
    return dict(I=I, H_class=Hc, H_proto=Hk, I_over_H_class=I / Hc if Hc > 0 else None, I_over_H_proto=I / Hk if Hk > 0 else None,
                H_proto_over_log_P=Hk / np.log(cp.shape[1]), effective_prototypes=float(np.exp(Hk)), purity=float(P.max(0).sum()),
                class_marginal={n: float(v) for n, v in zip([n for n in names if n not in skip], pc)})


def prototype_summary(cp, names):
    """Occupancy of the teacher's argmax prototype assignments: cp[class, prototype] counts.
    Per class: effective number of prototypes exp(H(class histogram)), prototypes holding 90% of the class mass,
    prototypes where the class has the plurality of the class-NORMALISED share (so the dominant class does not win
    every prototype by raw count). Overall: occupancy entropy relative to uniform, raw purity, Zipf slope of the
    rank-sorted occupancy (log count vs log rank, least squares over occupied prototypes)."""
    cp = cp.astype(np.float64); P = cp.shape[1]; occ = cp.sum(0); tot = occ.sum()
    out = {"num_prototypes": int(P), "occupied": int((occ > 1e-9).sum()), "total_mass": float(tot), "mutual_information": mutual_information(cp, names)}
    pocc = occ / max(tot, 1); nz = pocc > 0
    out["occupancy_entropy_over_log_P"] = float(-(pocc[nz] * np.log(pocc[nz])).sum() / np.log(P))
    out["raw_purity"] = float(cp.max(0).sum() / max(tot, 1))
    srt = np.sort(occ[occ > 0])[::-1]; r = np.arange(1, len(srt) + 1)
    out["zipf_slope"] = float(np.polyfit(np.log(r), np.log(srt), 1)[0]) if len(srt) > 2 else None
    share = cp / np.maximum(cp.sum(1, keepdims=True), 1)      # class-normalised: each class's distribution over prototypes
    plural = share.argmax(0); plural[occ == 0] = -1
    out["by_class"] = {}
    for ci, name in enumerate(names):
        n = cp[ci].sum()
        if n == 0: continue
        h = cp[ci] / n; nz = h > 0
        srt_c = np.sort(h)[::-1]; k90 = int(np.searchsorted(np.cumsum(srt_c), 0.9) + 1)
        out["by_class"][name] = dict(n=int(n), effective_prototypes=float(np.exp(-(h[nz] * np.log(h[nz])).sum())),
                                     prototypes_for_90pct=k90, prototypes_plurality_normalised=int((plural == ci).sum()),
                                     top10_mass=float(srt_c[:10].sum()))
    return out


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
    m_img = re.search(r"img(\d+)", os.path.basename(weight))
    tag = f"_img{int(m_img.group(1))}" if m_img else ""
    out = args.out or os.path.join(run_dir, f"pretext_loss_byclass_{args.label_version}_seed{args.seed}{tag}.json")
    cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
    assert cfg.model.type == "Sonata-v1m1", cfg.model.type
    assert "global_segment" in cfg.data.train.transform[-1]["keys"], "Collect must carry global_segment"
    assert cfg.model.num_global_view == 2
    t0 = time.time()
    model = build_model(cfg.model).cuda()
    ep, it = load_checkpoint(model, weight)
    model.mask_size, model.mask_ratio, model.teacher_temp = model.mask_size_base, model.mask_ratio_base, model.teacher_temp_base
    coord_scale = float(cfg.get("coord_scale", 1.0))
    if args.mask_size_cm is not None:  # island-size diagnostic (2026-11-20)
        model.mask_size = args.mask_size_cm / coord_scale
    if args.mask_ratio is not None:
        model.mask_ratio = args.mask_ratio
    print(f"mask_size {model.mask_size:.4g} (= {model.mask_size * coord_scale:.3g} cm) mask_ratio {model.mask_ratio}", flush=True)
    if args.teacher_temp is not None:
        model.teacher_temp = args.teacher_temp
    model.eval()
    terms = [t for t, w in zip(TERMS, (model.mask_loss_weight, model.roll_mask_loss_weight, model.unmask_loss_weight)) if w > 0]
    print(f"[{run}] {os.path.relpath(weight, run_dir)} (epoch {ep}, iter {it}) loaded in {time.time()-t0:.0f}s; terms {terms}; "
          f"teacher_temp {model.teacher_temp} student_temp {model.student_temp}", flush=True)
    K = len(CLASS_NAMES) + 1   # +1 for the -1 (unlabelled) bin at index 0

    results = dict(run_id=run, weight=weight, epoch=ep, iter_in_epoch=it, images_seen=int(m_img.group(1)) if m_img else None,
                   mask_size_cm=float(model.mask_size * coord_scale), mask_ratio=float(model.mask_ratio),
                   seed=args.seed, subset_seed=args.subset_seed, n_events=args.n_events, batch_size=args.batch_size,
                   mode="eval", class_names=["unlabelled"] + CLASS_NAMES, terms=terms,
                   teacher_temp=float(model.teacher_temp), student_temp=float(model.student_temp), lists={}, label_version=None)
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    rec = Recorder(model)
    for spec in args.lists:
        name, path = spec.split("=", 1)
        dcfg = copy.deepcopy(cfg.data.train)
        dcfg.data_list_file, dcfg.loop = path, 1
        if args.label_version != "cfg":
            dcfg.label_version = args.label_version
        results["label_version"] = dcfg.get("label_version", "asis")
        ds = build_dataset(dcfg)
        n = len(ds)
        idx = np.sort(np.random.RandomState(args.subset_seed).choice(n, args.n_events, replace=False)) if n > args.n_events else np.arange(n)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=True, collate_fn=functools.partial(point_collate_fn, mix_prob=0), worker_init_fn=init_fn, drop_last=False)
        set_seed(args.seed)
        official, nb, t1 = defaultdict(float), 0, time.time()
        P = int(cfg.model.head_num_prototypes)
        acc = {t: dict(n=np.zeros(K), loss=np.zeros(K), ent=np.zeros(K), cp=np.zeros(K * P, dtype=np.int64),
                       raw_hard=np.zeros(K * P, dtype=np.int64), raw_soft=torch.zeros(K, P, dtype=torch.float64, device="cuda"),
                       loss_joint=torch.zeros(K, P, dtype=torch.float64, device="cuda")) for t in terms}
        for bi, input_dict in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            for k in input_dict:
                if isinstance(input_dict[k], torch.Tensor):
                    input_dict[k] = input_dict[k].cuda(non_blocking=True)
            rec.reset()
            with torch.no_grad(), rec:
                od = model(input_dict)
            for k, v in od.items():
                official[k] += float(v)
            assert len(rec.losses) == len(rec.matches) == len(rec.entropies) == len(rec.sims) == len(rec.joints) == len(terms), \
                (len(rec.losses), len(rec.matches), len(rec.entropies), len(rec.sims), len(rec.joints))
            lab, rolled, principal = pooled_labels(rec.upcasts[0], input_dict)
            src = {"mask_loss": lab, "roll_mask_loss": rolled, "unmask_loss": principal}
            for ti, (t, loss, ent, match, proto) in enumerate(zip(terms, rec.losses, rec.entropies, rec.matches, rec.protos)):
                sim, J = rec.sims[ti], rec.joints[ti]
                lt = src[t][match[:, 1]]
                assert lt.shape[0] == loss.shape[0] == ent.shape[0] == proto.shape[0] == sim.shape[0] == J.shape[0]
                b = (lt + 1).clamp(0, K - 1)   # -1 -> 0, classes 0..9 -> 1..10
                a = acc[t]
                a["cp"] += torch.bincount(b * P + proto, minlength=K * P).cpu().numpy()
                a["raw_hard"] += torch.bincount(b * P + sim.argmax(-1), minlength=K * P).cpu().numpy()
                for c0 in range(0, sim.shape[0], CHUNK):   # chunked: a full (n, P) float64 softmax OOMs a 40 GB A100
                    sl = slice(c0, c0 + CHUNK)
                    a["raw_soft"].index_add_(0, b[sl], torch.softmax(sim[sl].float() / args.proto_temp, dim=-1).double())
                    a["loss_joint"].index_add_(0, b[sl], J[sl].double())
                rec.sims[ti] = rec.joints[ti] = None; del sim, J   # release the held (n, P) tensors before the next term
                a["n"] += np.bincount(b.cpu().numpy(), minlength=K)
                a["loss"] += np.bincount(b.cpu().numpy(), weights=loss.double().cpu().numpy(), minlength=K)
                a["ent"] += np.bincount(b.cpu().numpy(), weights=ent.double().cpu().numpy(), minlength=K)
            nb += 1
            if bi % 20 == 0:
                print(f"  {name}: batch {bi+1}/{len(loader)}  loss {float(od['loss']):.4f}  {time.time()-t1:.0f}s", flush=True)
        res = {"official": {k: v / nb for k, v in official.items()}, "n_events": len(idx), "n_batches": nb, "list": path,
               "seconds": time.time() - t1, "by_term": {}}
        for t in terms:
            a = acc[t]; N = a["n"].sum()
            per = {}
            for ci, cname in enumerate(["unlabelled"] + CLASS_NAMES):
                if a["n"][ci] == 0:
                    continue
                l, e = a["loss"][ci] / a["n"][ci], a["ent"][ci] / a["n"][ci]
                per[cname] = dict(n=int(a["n"][ci]), frac=float(a["n"][ci] / N), loss=float(l), entropy=float(e), kl=float(l - e))
            tables = {"counts": a["cp"].reshape(K, P), "raw_hard": a["raw_hard"].reshape(K, P),
                      "raw_soft": a["raw_soft"].cpu().numpy(), "loss_joint": a["loss_joint"].cpu().numpy()}
            names = ["unlabelled"] + CLASS_NAMES
            res["by_term"][t] = dict(n_points=int(N), loss_pointwise=float(a["loss"].sum() / N), entropy_pointwise=float(a["ent"].sum() / N),
                                      kl_pointwise=float((a["loss"].sum() - a["ent"].sum()) / N), by_class=per,
                                      prototypes=prototype_summary(tables["counts"], names),
                                      prototype_tables={k: prototype_summary(v, names) for k, v in tables.items()},
                                      proto_temp=args.proto_temp, target_mode=getattr(model, "target_mode", "assignment"))
            np.savez_compressed(out.replace(".json", f"_{name}_{t}_class_x_prototype.npz"), class_names=np.array(names), **tables)
        results["lists"][name] = res
        print(f"  {name}: official " + " ".join(f"{k} {v:.4f}" for k, v in res["official"].items()), flush=True)
        for t in terms:
            bt = res["by_term"][t]
            print(f"  {name} {t}: pointwise loss {bt['loss_pointwise']:.4f} H(q) {bt['entropy_pointwise']:.4f} KL {bt['kl_pointwise']:.4f}  | " +
                  " ".join(f"{c} {v['loss']:.3f}({v['frac']:.3f})" for c, v in bt["by_class"].items()), flush=True)
            for k, v in bt["prototype_tables"].items():
                mi = v["mutual_information"]
                print(f"    {k:<10} I/H(class) {mi['I_over_H_class']:.3f}  I {mi['I']:.3f}  H(proto)/lnP {mi['H_proto_over_log_P']:.3f}  "
                      f"purity {mi['purity']:.3f}  occupied {v['occupied']}  class mass " +
                      " ".join(f"{c[:4]} {m:.3f}" for c, m in mi["class_marginal"].items()), flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
