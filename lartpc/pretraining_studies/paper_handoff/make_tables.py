"""Tables for the paper / talk session (2026-12-02). Run from the repo root:  python3 -u lartpc/pretraining_studies/paper_handoff/make_tables.py
  probes_all.csv     one row per linear-probe run (pretraining run x snapshot): final / best mIoU, per-class IoU, epochs done (64 = complete)
  runs_config.csv    one row per pretraining run: settings parsed from <run>/config.py
  heldout_loss.csv   one row per held-out pretext evaluation (pretext_loss_byclass_asis_seed0[_img<N>].json): losses, entropy, prototype usage
"""
import csv, glob, json, os, re
OUT = os.path.dirname(os.path.abspath(__file__))
CM_PER_UNIT = 5.0 / 0.027864395231159547     # mask_size_base model units -> cm

def cell_of(run): return re.sub(r"-s\d+$", "", run).split("-")[0]

# ---- probes
rows, classes = [], []
for d in sorted(glob.glob("exp/probes/*/img*")):
    lg = os.path.join(d, "train.log")
    if not os.path.exists(lg): continue
    txt = open(lg, errors="replace").read()
    vals = [float(v) for v in re.findall(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)", txt)]
    if not vals: continue
    cls = re.findall(r"Class_\d+-([a-z_]+) Result: iou/accuracy ([0-9.]+)", txt)
    n = len(cls) // len(vals) if vals else 0
    last = cls[-n:] if n else []
    run = os.path.basename(os.path.dirname(d))
    r = dict(run=run, cell=cell_of(run), images_seen=int(re.search(r"img0*(\d+)", d).group(1)), probe_epochs_done=len(vals),
             complete=int(len(vals) >= 64), final_mIoU=vals[-1], best_mIoU=max(vals))
    for k, v in last:
        r["iou_" + k] = float(v)
        if "iou_" + k not in classes: classes.append("iou_" + k)
    rows.append(r)
hdr = ["run", "cell", "images_seen", "probe_epochs_done", "complete", "final_mIoU", "best_mIoU"] + classes
with open(os.path.join(OUT, "probes_all.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, hdr, restval=""); w.writeheader(); w.writerows(rows)
print("probes", len(rows), "runs", len({r["run"] for r in rows}))

# ---- configs
KEYS = ["batch_size", "gradient_accumulation_steps", "epoch", "eval_epoch", "enc_channels", "enc_num_head", "enc_depths", "head_in_channels",
        "head_num_prototypes", "student_input", "target_mode", "sinkhorn_prior", "zipf_alpha", "assignment_mix_weight", "prototype_repulsion",
        "prototype_repulsion_weight", "prototype_repulsion_corr_margin", "prototype_repulsion_heads", "gram_weight", "gram_loss_weight",
        "num_global_view", "num_local_view", "mask_mode", "mask_size_base", "mask_ratio_base", "teacher_temp_start", "teacher_temp_base",
        "student_temp", "mask_loss_weight", "roll_mask_loss_weight", "unmask_loss_weight", "momentum_base", "momentum_final", "mup", "mup_rel"]
crow = []
probed = {r["run"] for r in rows}
for cfg in sorted(glob.glob("sonata/*/*/config.py")):
    run = os.path.basename(os.path.dirname(cfg))
    s = open(cfg, errors="replace").read()
    r = dict(run=run, cell=cell_of(run), family=cfg.split("/")[1], has_probe=int(run in probed))
    for k in KEYS:
        m = re.search(r"^\s*%s\s*=\s*(.+?),?\s*$" % re.escape(k), s, re.M)
        r[k] = m.group(1).strip("'\"") if m else ""
    m = re.search(r"optimizer = dict\(type='(\w+)', lr=([0-9.e-]+), weight_decay=([0-9.e-]+)", s)
    if m: r["optimizer"], r["lr"], r["weight_decay"] = m.groups()
    m = re.search(r"scheduler = dict\(\s*type='(\w+)'", s); r["scheduler"] = m.group(1) if m else ""
    m = re.search(r"global_view_scale=(\([^)]*\))", s); r["global_view_scale"] = m.group(1) if m else ""
    try: r["mask_size_cm"] = round(float(r["mask_size_base"]) * CM_PER_UNIT, 2)
    except ValueError: r["mask_size_cm"] = ""
    crow.append(r)
hdr = ["run", "cell", "family", "has_probe", "optimizer", "lr", "weight_decay", "scheduler", "global_view_scale", "mask_size_cm"] + KEYS
with open(os.path.join(OUT, "runs_config.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, hdr, restval=""); w.writeheader(); w.writerows(crow)
print("configs", len(crow))

# ---- held-out pretext loss
hrow = []
for jf in sorted(glob.glob("sonata/*/*/pretext_loss_byclass_asis_seed0.json") + glob.glob("sonata/*/*/pretext_loss_byclass_asis_seed0_img*.json")):
    try: t = json.load(open(jf))
    except Exception: continue
    run = os.path.basename(os.path.dirname(jf)); m = re.search(r"img(\d+)\.json", jf)
    r = dict(run=run, cell=cell_of(run), images_seen=int(m.group(1)) if m else "", snapshot="img" if m else "final", epoch=t.get("epoch", ""))
    for lst in ("val", "train"):
        L = t.get("lists", {}).get(lst)
        if not L: continue
        for k, v in L.get("official", {}).items(): r[f"{lst}_{k}"] = v
        for term, T in L.get("by_term", {}).items():
            r[f"{lst}_{term}_entropy_pointwise"] = T.get("entropy_pointwise", ""); r[f"{lst}_{term}_kl_pointwise"] = T.get("kl_pointwise", "")
            mi = T.get("prototype_tables", {}).get("raw_hard", {}).get("mutual_information", {})
            for k, v in mi.items():
                if isinstance(v, (int, float)): r[f"{lst}_{term}_{k}"] = v
    hrow.append(r)
hdr = []
for r in hrow:
    for k in r:
        if k not in hdr: hdr.append(k)
with open(os.path.join(OUT, "heldout_loss.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, hdr, restval=""); w.writeheader(); w.writerows(hrow)
print("heldout", len(hrow), len(hdr), "cols")
