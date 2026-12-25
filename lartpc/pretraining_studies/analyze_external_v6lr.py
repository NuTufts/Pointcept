#!/usr/bin/env python3
"""External checkpoint V6LR (deployed MicroBooNE reco backbone) measured with the
P5E scaling-study protocol, next to the fit cells.

Inputs (all produced by the probe_orchestration tools, 2026-11-03):
  sonata/ext/V6LR-mc_prod4_390k_noghost-s0/PROVENANCE.md          training history of the checkpoint
  exp/probes/V6LR-mc_prod4_390k_noghost-s0/img035880000/train.log   linear probe (frozen protocol)
  exp/probes/<run>/img*/feature_stats_seed0.json                    effective rank + LDA mIoU
  sonata/ext/V6LR-.../pretext_loss_asis_seed0*.json                 held-out pretext loss, own / fit / common pipelines
  sonata/ext/V6LR-.../pretext_loss_byclass_asis_seed0_xeval_*.json  per-class H(q)/KL + prototype tables, common pipeline
  exp/probes/analysis/p5e_cells_2026-10-23.json                     fit-cell probes
  exp/probes/analysis/compute_surface_2026-10-31.json               linear-in-logs probe law

Run inside the pointcept container from the repo root:
  python3 lartpc/pretraining_studies/analyze_external_v6lr.py [--out exp/probes/analysis/external_v6lr_2026-11-03]
"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V6 = "sonata/ext/V6LR-mc_prod4_390k_noghost-s0"
V6_PROBE = "exp/probes/V6LR-mc_prod4_390k_noghost-s0/img035880000"
V6_IMAGES = 35_880_000
CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
WCOL = {"XS": "#999999", "S": "#0072B2", "M": "#E69F00", "L": "#D55E00"}
NPAR = {"XS": 2.43e6, "S": 9.68e6, "M": 22.7e6, "L": 90.8e6}
TIER_MK = {"c36": "v", "c12": "s", "c4": "o", "c1": "D"}
FIT = {"c36": {"S": "P5E.Sc36.lr32", "M": "P5E.Mc36.lr32", "L": "P5E.Lc36.lr32"},
       "c12": {"S": "P5E.Sc12.lr32", "M": "P5E.Mc12.lr32", "L": "P5E.Lc12.lr32"},
       "c4": {"XS": "P5E.XS1", "S": "P5E.S9", "M": "P5E.M4", "L": "P5E.L7"},
       "c1": {"S": "P5E.Sc1.lr8"}}
D_PROBE = {"c36": 415680, "c12": 1247040, "c4": 3072000, "c1": 14964480}
# reference cells shown next to V6LR: (label, width, run short id, probe snapshot dir)
REFS = [("L0 (L at C, untuned lr)", "L", "P5E.L0", "img013824000"),
        ("S at C (Sc1.lr8)", "S", "P5E.Sc1.lr8", "img014964480"),
        ("L at C/4 (L7)", "L", "P5E.L7", "img003072000")]

CELLS = json.load(open("exp/probes/analysis/p5e_cells_2026-10-23.json"))
LAW = json.load(open("exp/probes/analysis/compute_surface_2026-10-31.json"))["probe"]["linear_in_logs"]


def run_of(short):
    m = [k for k in CELLS if k.startswith(short + "-")]
    assert len(m) == 1, (short, m)
    return m[0]


def probe_from_log(path):
    """final (last eval) and best val mIoU + final per-class IoU of a probe train.log."""
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    vals = [float(v) for v in re.findall(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)/", txt)]
    if not vals:
        return None
    idx = txt.rfind("Val result")
    cls = {c: float(v) for c, v in re.findall(r"Class_\d-(\w+) Result: iou/accuracy ([0-9.]+)", txt[idx:])}
    return dict(final=vals[-1], best=max(vals), n_evals=len(vals), per_class=cls, done="Train result" in txt or len(vals) >= 60)


def fstats(probe_dir):
    f = f"{probe_dir}/feature_stats_seed0.json"
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    return dict(eff_rank=d["global"]["effective_rank"], lda=d["lda"]["miou"], lda_acc=d["lda"]["accuracy"],
                lda_per_class=d["lda"].get("per_class_iou"))


def jload(f):
    return json.load(open(f)) if os.path.exists(f) else None


def heldout(f, lst="val"):
    d = jload(f)
    if d is None or lst not in d["lists"]:
        return None
    return {k: d["lists"][lst][k] for k in ("loss", "mask_loss", "roll_mask_loss", "unmask_loss")} | {"bs": d["batch_size"]}


def byclass(f, term="mask_loss"):
    d = jload(f)
    if d is None:
        return None
    bt = d["lists"]["val"]["by_term"][term]
    rh = bt["prototype_tables"]["raw_hard"]["mutual_information"]
    return dict(H=bt["entropy_pointwise"], KL=bt["kl_pointwise"], loss=bt["loss_pointwise"],
                by_class={c: bt["by_class"][c] for c in bt["by_class"]},
                I_over_H=rh["I_over_H_class"], purity=rh["purity"], effP=rh["effective_prototypes"],
                occupied=bt["prototypes"]["occupied"])


def law_probe(width, D):
    return LAW["c"] + LAW["per_decade_N"] * np.log10(NPAR[width]) + LAW["per_decade_D"] * np.log10(D)


def f3(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/probes/analysis/external_v6lr_2026-11-03")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    L = []

    # ------------------------------------------------------------ gather
    rows = {}
    pv6 = probe_from_log(f"{V6_PROBE}/train.log")
    rows["V6LR"] = dict(label="V6LR (deployed v6, 92 ep of 390k)", width="L", images=V6_IMAGES, probe=pv6,
                        fs=fstats(V6_PROBE),
                        own=heldout(f"{V6}/pretext_loss_asis_seed0_v6pipeline.json"),
                        fit=heldout(f"{V6}/pretext_loss_asis_seed0.json"),
                        common=heldout(f"{V6}/pretext_loss_asis_seed0_xeval_v6lr_fitng_all3.json"),
                        common_bs48=heldout(f"{V6}/pretext_loss_asis_seed0_xeval_v6lr_v6pipe_norot_bs48.json"),
                        bc_common={t: byclass(f"{V6}/pretext_loss_byclass_asis_seed0_xeval_v6lr_fitng_all3.json", t)
                                   for t in ("mask_loss", "roll_mask_loss", "unmask_loss")},
                        bc_fit={t: byclass(f"{V6}/pretext_loss_byclass_asis_seed0_protomap.json", t)
                                for t in ("mask_loss", "roll_mask_loss", "unmask_loss")})
    for lab, w, short, img in REFS:
        run = run_of(short)
        pd = f"exp/probes/{run}/{img}"
        r = dict(label=lab, width=w, images=int(img[3:]), probe=probe_from_log(f"{pd}/train.log"), fs=fstats(pd),
                 own=heldout(f"sonata/p5e/{run}/pretext_loss_asis_seed0.json"), fit=None, common=None, common_bs48=None,
                 bc_common=None, bc_fit={t: byclass(f"sonata/p5e/{run}/pretext_loss_byclass_asis_seed0_protomap.json", t)
                                         for t in ("mask_loss", "roll_mask_loss", "unmask_loss")})
        if short == "P5E.L0":
            r["fit"] = r["own"]
            r["common"] = heldout(f"{V6}/pretext_loss_asis_seed0_xeval_L0_fitng_all3_bs48.json")
            r["common_bs64"] = heldout(f"{V6}/pretext_loss_asis_seed0_xeval_L0_fitng_all3_bs64.json")
            r["v6pipe"] = heldout(f"{V6}/pretext_loss_asis_seed0_xeval_L0_on_v6pipeline.json")
            r["bc_common"] = {t: byclass(f"{V6}/pretext_loss_byclass_asis_seed0_xeval_L0_fitng_all3.json", t)
                              for t in ("mask_loss", "roll_mask_loss", "unmask_loss")}
        rows[short] = r

    # ------------------------------------------------------------ A. headline table
    L.append("# External checkpoint V6LR measured with the P5E protocol (2026-11-03)\n")
    L.append("V6LR = `pointcept/sonata/lartpc_v6_h200_noghosts_pretrain_logspace_resume/model/epoch_42.pth`, the backbone "
             "every kpv2 LoRA-deghost / larformer config loads. L-family architecture (90.8M params). 92 epochs x 390k "
             "events = 35.9M images (50 at lr 2e-3 with the linear-space charge jitter, then 42 at lr 2e-4 with the "
             "log-space fix), 2x H200, global batch 64. Trained on ghost-free prod4 MC with cosmics kept, nu-anchored "
             "crops and 3-axis rotations (see sonata/ext/V6LR-mc_prod4_390k_noghost-s0/PROVENANCE.md). "
             "Probe protocol: frozen budget (1 epoch, lr 1e-3, batch 64, A100, precomplete labels), same lists as every cell.\n")
    L.append("## A. Headline metrics\n")
    L.append("| cell | images | probe final | probe best | LDA mIoU | eff. rank | law (lin-logs) | probe - law |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        p, fs = r["probe"], r["fs"]
        law = law_probe(r["width"], r["images"])
        L.append(f"| {r['label']} | {r['images']/1e6:.2f}M | {f3(p['final'] if p else None, 4)} | {f3(p['best'] if p else None, 4)} | "
                 f"{f3(fs['lda'] if fs else None, 4)} | {f3(fs['eff_rank'] if fs else None, 1)} | {law:.3f} | "
                 f"{f3((p['final'] - law) if p else None, 3)} |")
    L.append("\nLaw = the 10-cell linear-in-logs probe law mIoU = c + a log10 N + b log10 D evaluated at the cell's N and "
             "images seen; V6LR's 35.9M images are repeated epochs of 390k events, outside the law's data range.\n")

    # ------------------------------------------------------------ B. per-class probe IoU
    L.append("## B. Per-class probe IoU (final eval) and LDA IoU\n")
    L.append("| cell | " + " | ".join(CLASSES) + " |")
    L.append("|---|" + "---|" * len(CLASSES))
    for k, r in rows.items():
        p = r["probe"]
        if p and p["per_class"]:
            L.append(f"| {r['label']} probe | " + " | ".join(f"{p['per_class'].get(c, float('nan')):.3f}" for c in CLASSES) + " |")
        fs = r["fs"]
        if fs and fs.get("lda_per_class"):
            L.append(f"| {r['label']} LDA | " + " | ".join(f"{fs['lda_per_class'].get(c, float('nan')):.3f}" for c in CLASSES) + " |")

    # ------------------------------------------------------------ C. held-out pretext loss by pipeline
    L.append("\n## C. Held-out eval-mode pretext loss (5k val events) by input pipeline\n")
    L.append("Sonata's pretext loss is only meaningful on a pipeline the model was trained for: the Sinkhorn target and the "
             "student softmax disagree by 2-4 nats per point on out-of-distribution inputs (section D of the note). "
             "'common' = fit-cell pipeline with ghosts removed, no larmatch filter, no cosmic drop, no flips, nu-anchored "
             "crops; both models are in-distribution on it (identical to the v6 pipeline without rotations to 0.001). "
             "All numbers in C and D read the files with label_version=asis (today's partly expanded labels); section E shows the "
             "comparison with pre-expansion labels, where the V6LR-vs-L0 common-pipeline ranking flips.\n")
    L.append("| model | pipeline | batch | loss | mask | roll | unmask |")
    L.append("|---|---|---|---|---|---|---|")
    def hrow(lab, pipe, h):
        if h:
            L.append(f"| {lab} | {pipe} | {h['bs']} | {h['loss']:.3f} | {h['mask_loss']:.3f} | {h['roll_mask_loss']:.3f} | {h['unmask_loss']:.3f} |")
    v, l0 = rows["V6LR"], rows["P5E.L0"]
    hrow("V6LR", "own (v6 training pipeline)", v["own"])
    hrow("V6LR", "fit-cell pipeline", v["fit"])
    hrow("V6LR", "common", v["common"])
    hrow("V6LR", "common", v["common_bs48"])
    hrow("L0", "own (fit-cell pipeline)", l0["own"])
    hrow("L0", "v6 training pipeline", l0.get("v6pipe"))
    hrow("L0", "common", l0["common"])
    hrow("L0", "common", l0.get("common_bs64"))
    for lab, w, short, img in REFS[1:]:
        hrow(rows[short]["label"], "own (fit-cell pipeline)", rows[short]["own"])
    # pipeline ablation ladder
    L.append("\nPipeline ablation (V6LR, fit-cell pipeline with ghosts removed, val, batch 64):\n")
    L.append("| variant | loss |")
    L.append("|---|---|")
    for lab, f in [("fit-cell, ghosts removed", "xeval_v6lr_fitpipe_noghost"),
                   ("+ nu-anchored crops", "xeval_v6lr_fitng_nuanchor"),
                   ("+ no larmatch filter, no cosmic drop", "xeval_v6lr_fitng_nofilter"),
                   ("+ no flip / u-v swap", "xeval_v6lr_fitng_noflip"),
                   ("+ all three (= common)", "xeval_v6lr_fitng_all3"),
                   ("L0 on v6 pipeline", "xeval_L0_on_v6pipeline"),
                   ("L0 on v6 pipeline without rotations", "xeval_L0_v6pipe_norot"),
                   ("L0 on fit-cell pipeline, ghosts removed", "xeval_L0_fitpipe_noghost")]:
        h = heldout(f"{V6}/pretext_loss_asis_seed0_{f}.json")
        if h:
            L.append(f"| {lab} | {h['loss']:.3f} |")

    # ------------------------------------------------------------ D. decomposition on the common pipeline
    L.append("\n## D. Loss decomposition H(q) + KL on the common pipeline (val), per term and per class\n")
    L.append("| model | term | loss | H(q) | KL | raw_hard I/H(class) | purity | eff. prototypes |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in ("V6LR", "P5E.L0"):
        bc = rows[k]["bc_common"]
        if not bc:
            continue
        for t, b in bc.items():
            if b:
                L.append(f"| {rows[k]['label']} | {t} | {b['loss']:.3f} | {b['H']:.3f} | {b['KL']:.3f} | {b['I_over_H']:.3f} | {b['purity']:.3f} | {b['effP']:.0f} |")
    L.append("\nPer class, mask term (loss / H(q) / KL):\n")
    L.append("| class | V6LR | L0 |")
    L.append("|---|---|---|")
    bv, bl = rows["V6LR"]["bc_common"]["mask_loss"], rows["P5E.L0"]["bc_common"]["mask_loss"]
    if bv and bl:
        for c in CLASSES + ["ghost"]:
            a, b = bv["by_class"].get(c), bl["by_class"].get(c)
            if a and b:
                L.append(f"| {c} | {a['loss']:.2f} / {a['entropy']:.2f} / {a['kl']:.2f} | {b['loss']:.2f} / {b['entropy']:.2f} / {b['kl']:.2f} |")
    L.append("\nSame quantities on the fit-cell pipeline (V6LR out of distribution there; L0 in distribution), mask term:\n")
    L.append("| model | loss | H(q) | KL | raw_hard I/H | purity | eff. P |")
    L.append("|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        b = r["bc_fit"]["mask_loss"] if r["bc_fit"] else None
        if b:
            L.append(f"| {r['label']} | {b['loss']:.3f} | {b['H']:.3f} | {b['KL']:.3f} | {b['I_over_H']:.3f} | {b['purity']:.3f} | {b['effP']:.0f} |")

    # ------------------------------------------------------------ E. train-log vs held-out (2026-11-03, PI question)
    # Last-epoch mean of the per-iteration train-log loss (grep "Train: [<last>/" of each train.log; the
    # per-epoch "Train result" line is the same mean). V6LR = stage-2 epoch 42 (the deployed checkpoint);
    # stage 1 (too-large jitter) logged 2.5283 at ITS epoch 42, which is the wandb number first quoted.
    TRAINLOG = {"V6LR": 2.3079, "P5E.L0": 3.8466, "P5E.Sc1.lr8": 4.0976}
    L.append("\n## E. Train-log loss vs held-out loss: protocol and label-version tests\n")
    L.append("The train log averages a moving student (drop_path on, autocast for v6) over the training inputs; the held-out "
             "number re-runs the frozen checkpoint in eval mode, fp32, end-of-schedule mask/temperature, on 5k val events. "
             "Tested here: model mode (train = drop_path on; droppath = eval + DropPath modules only), autocast, and the label "
             "version the files are read with (asis = labels as stored today, ~half the files were label-expanded in place "
             "since 2026-08-19, which also rewrites `hasmatch`, the flag the v6 pipeline's ghost removal uses; precomplete = "
             "the pre-expansion labels). The v6 model trained on the v2_expandedclasses production (390k files), which no "
             "longer exists on Tufts storage; every held-out number is on the v3_larmatch files of the fit cells.\n")
    L.append("| model | train log (last epoch) | held-out own pipeline, asis | mode train | mode droppath | eval + autocast | train + autocast | own pipeline, precomplete |")
    L.append("|---|---|---|---|---|---|---|---|")
    E_files = {
        "V6LR": dict(asis=f"{V6}/pretext_loss_asis_seed0_v6pipeline.json", train=f"{V6}/pretext_loss_asis_seed0_v6pipeline_modetrain.json",
                     dp=f"{V6}/pretext_loss_asis_seed0_v6pipeline_modedroppath.json", amp=f"{V6}/pretext_loss_asis_seed0_v6pipeline_amp.json",
                     trainamp=f"{V6}/pretext_loss_asis_seed0_v6pipeline_modetrain_amp.json", pre=f"{V6}/pretext_loss_precomplete_seed0_v6pipeline.json"),
        "P5E.L0": dict(asis=f"sonata/p5e/{run_of('P5E.L0')}/pretext_loss_asis_seed0.json", train=f"sonata/p5e/{run_of('P5E.L0')}/pretext_loss_asis_seed0_modetrain.json",
                       dp=f"sonata/p5e/{run_of('P5E.L0')}/pretext_loss_asis_seed0_modedroppath.json", amp=None, trainamp=None,
                       pre=f"sonata/p5e/{run_of('P5E.L0')}/pretext_loss_precomplete_seed0_valonly.json"),
        "P5E.Sc1.lr8": dict(asis=f"sonata/p5e/{run_of('P5E.Sc1.lr8')}/pretext_loss_asis_seed0.json", train=None, dp=None, amp=None, trainamp=None, pre=None),
    }
    for k, fs in E_files.items():
        hs = {n: (heldout(f) if f else None) for n, f in fs.items()}
        rows[k]["trainlog_last_epoch"] = TRAINLOG[k]
        rows[k]["own_precomplete"] = hs["pre"]
        rows[k]["mode_tests"] = {n: (h["loss"] if h else None) for n, h in hs.items()}
        L.append(f"| {rows[k]['label']} | {TRAINLOG[k]:.3f} | " + " | ".join(f3(hs[n]["loss"] if hs[n] else None) for n in ("asis", "train", "dp", "amp", "trainamp", "pre")) + " |")
    L.append("\nTerms, own pipeline (mask / roll / unmask): train log vs held-out asis vs held-out precomplete:\n")
    L.append("| model | train log | asis | precomplete |")
    L.append("|---|---|---|---|")
    TERMS_LOG = {"V6LR": (2.1861, 2.4243, 2.3106), "P5E.L0": (3.7458, 4.0689, 3.7858)}
    for k in ("V6LR", "P5E.L0"):
        a, pr = heldout(E_files[k]["asis"]), rows[k]["own_precomplete"]
        tl = TERMS_LOG[k]
        fmt = lambda h: f"{h['mask_loss']:.2f} / {h['roll_mask_loss']:.2f} / {h['unmask_loss']:.2f}" if h else "-"
        L.append(f"| {rows[k]['label']} | {tl[0]:.2f} / {tl[1]:.2f} / {tl[2]:.2f} | {fmt(a)} | {fmt(pr)} |")
    L.append("\nCommon pipeline with pre-expansion labels (val, batch 64), loss and decomposition:\n")
    L.append("| model | loss | mask | roll | unmask | term | H(q) | KL |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, lf, bf in (("V6LR", f"{V6}/pretext_loss_precomplete_seed0_xeval_v6lr_fitng_all3.json", f"{V6}/pretext_loss_byclass_precomplete_seed0_xeval_v6lr_fitng_all3.json"),
                      ("P5E.L0", f"{V6}/pretext_loss_precomplete_seed0_xeval_L0_fitng_all3_bs64.json", f"{V6}/pretext_loss_byclass_precomplete_seed0_xeval_L0_fitng_all3.json")):
        h = heldout(lf)
        rows[k]["common_precomplete"] = h
        rows[k]["bc_common_precomplete"] = {t: byclass(bf, t) for t in ("mask_loss", "roll_mask_loss", "unmask_loss")}
        if h:
            first = True
            for t, b in rows[k]["bc_common_precomplete"].items():
                if b:
                    L.append(f"| {rows[k]['label'] if first else ''} | {h['loss']:.3f} | {h['mask_loss']:.3f} | {h['roll_mask_loss']:.3f} | {h['unmask_loss']:.3f} | {t} | {b['H']:.3f} | {b['KL']:.3f} |" if first else
                             f"| | | | | | {t} | {b['H']:.3f} | {b['KL']:.3f} |")
                    first = False
            if first:
                L.append(f"| {rows[k]['label']} | {h['loss']:.3f} | {h['mask_loss']:.3f} | {h['roll_mask_loss']:.3f} | {h['unmask_loss']:.3f} | - | - | - |")

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for tier, cells in FIT.items():
        for w, s in cells.items():
            p = CELLS[run_of(s)]["probes"]
            D = D_PROBE[tier]
            y = p.get(str(D)) or p[max(p, key=int)]
            ax.plot(D, y, TIER_MK[tier], color=WCOL[w], ms=6, mec="white", mew=0.6)
    for s, w, ls in (("P5E.Sc1.lr8", "S", "-"), ("P5E.Lc1.lr8", "L", "-"), ("P5E.L0", "L", "--")):
        p = CELLS[run_of(s)]["probes"]
        xs = sorted(int(k) for k in p)
        ax.plot(xs, [p[str(x)] for x in xs], ls, color=WCOL[w], lw=1.2, alpha=0.8)
    Dg = np.logspace(5.5, 7.65, 50)
    for w in ("S", "L"):
        ax.plot(Dg, law_probe(w, Dg), ":", color=WCOL[w], lw=1.0)
    if pv6:
        ax.plot(V6_IMAGES, pv6["final"], "*", color="#000000", ms=13, mec="white", mew=0.6, zorder=5)
        ax.annotate(f"V6LR {pv6['final']:.3f}\n(law {law_probe('L', V6_IMAGES):.3f})", (V6_IMAGES, pv6["final"]),
                    xytext=(-108, 14), textcoords="offset points", fontsize=8)
    l0 = CELLS[run_of("P5E.L0")]["probes"]
    ax.annotate("L0", (13824000, l0["13824000"]), xytext=(4, 6), textcoords="offset points", fontsize=8, color=WCOL["L"])
    ax.annotate("S at C", (14964480, CELLS[run_of("P5E.Sc1.lr8")]["probes"]["14964480"]), xytext=(4, -12),
                textcoords="offset points", fontsize=8, color=WCOL["S"])
    ax.set_xscale("log"); ax.set_xlabel("images seen"); ax.set_ylabel("linear-probe val mIoU (final)")
    ax.set_title("Probe vs images: fit cells, C ladders, L0 and V6LR", fontsize=10)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=WCOL[w], marker="o", ls="", label=f"{w} width") for w in ("XS", "S", "M", "L")]
    hs += [Line2D([], [], color="#555555", marker=TIER_MK[t], ls="", mfc="white", label=n) for t, n in
           (("c36", "C/36"), ("c12", "C/12"), ("c4", "C/4"), ("c1", "C"))]
    hs += [Line2D([], [], color="#555555", ls=":", label="linear-in-logs law (S, L)"),
           Line2D([], [], color="#000000", marker="*", ls="", ms=10, label="V6LR (deployed v6)")]
    ax.legend(handles=hs, fontsize=7, ncol=2, loc="lower right", frameon=False)
    ax.grid(True, color="#e5e7eb", lw=0.6)

    ax = axes[1]
    bars = [(k, rows[k]) for k in ("V6LR", "P5E.L0", "P5E.Sc1.lr8") if rows[k]["probe"] and rows[k]["probe"]["per_class"]]
    x = np.arange(len(CLASSES)); wbar = 0.8 / max(1, len(bars))
    cols = {"V6LR": "#000000", "P5E.L0": WCOL["L"], "P5E.Sc1.lr8": WCOL["S"]}
    for i, (k, r) in enumerate(bars):
        ys = [r["probe"]["per_class"].get(c, np.nan) for c in CLASSES]
        ax.bar(x + (i - (len(bars) - 1) / 2) * wbar, ys, wbar * 0.92, color=cols[k], label=r["label"])
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=30, ha="right"); ax.set_ylabel("probe IoU (final eval)")
    ax.set_title("Per-class probe IoU", fontsize=10); ax.legend(fontsize=7, frameon=False); ax.grid(True, axis="y", color="#e5e7eb", lw=0.6)
    for a in axes:
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(args.out + ".png", dpi=170); plt.close(fig)

    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    json.dump(rows, open(args.out + ".json", "w"), indent=1, default=str)
    print("\n".join(L)); print(f"\nwrote {args.out}.md/.json/.png")


if __name__ == "__main__":
    main()
