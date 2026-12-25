import json, math, os, numpy as np
R="/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept"
Z="P5E.Sc12.lr32z-mc_lm_416k_c12_lr32_zipf13-s0"; U="P5E.Sc12.lr32-mc_lm_416k_c12_lr32-s0"
print("### feature_stats (val split, backbone features)")
print(f"{'cell':<8}{'img':>9} {'effrank':>8} {'PR':>6} {'dims90':>7} {'Sb/Sw':>7} {'LDA mIoU':>9} {'LDA acc':>8}")
for tag,base in (("uniform",f"{R}/exp/probes/{U}"),("zipf",f"{R}/exp/probes/_adhoc/{Z}")):
    for img in ("000384000","000768000","001247040"):
        f=f"{base}/img{img}/feature_stats_seed0.json"
        if not os.path.exists(f): print(tag,img,"missing"); continue
        j=json.load(open(f)); g=j["global"]; l=j["lda"]
        print(f"{tag:<8}{int(img):>9} {g['effective_rank']:>8.1f} {g['participation_ratio']:>6.1f} {g['dims_for_90pct']:>7d} {j['trace_Sb_over_trace_Sw']:>7.4f} {l['miou']:>9.4f} {l['accuracy']:>8.4f}")
        if img=="001247040": print("   per-class LDA IoU:", {k:round(v,3) for k,v in l["per_class_iou"].items()} if isinstance(l["per_class_iou"],dict) else [round(v,3) for v in l["per_class_iou"]])
print("\n### held-out pretext terms (val): loss = H(q) + KL, pointwise")
def bc(path):
    j=json.load(open(path)); return j["lists"]["val"]
files={"uniform":f"{R}/sonata/p5e/{U}/pretext_loss_byclass_asis_seed0_proto.json",
       "zipf@384k":f"{R}/sonata/p5e/{Z}/pretext_loss_byclass_asis_seed0_img384000.json",
       "zipf@768k":f"{R}/sonata/p5e/{Z}/pretext_loss_byclass_asis_seed0_img768000.json",
       "zipf":f"{R}/sonata/p5e/{Z}/pretext_loss_byclass_asis_seed0.json"}
for tag,f in files.items():
    if not os.path.exists(f):
        alt=[x for x in os.listdir(os.path.dirname(f)) if x.startswith("pretext_loss_byclass")] if os.path.isdir(os.path.dirname(f)) else []
        print(tag,"missing",f, alt); continue
    v=bc(f); print(f"-- {tag}: official", {k:round(x,3) for k,x in v["official"].items()})
    for t,d in v["by_term"].items():
        print(f"   {t:<15} loss {d['loss_pointwise']:.3f}  H(q) {d['entropy_pointwise']:.3f}  KL {d['kl_pointwise']:.3f}")
    t=v["by_term"]["mask_loss"]["by_class"]
    print("   mask by class (loss|H|KL):", {c:(round(d['loss'],2),round(d['entropy'],2),round(d['kl'],2)) for c,d in t.items()})
    for t,d in v["by_term"].items():
        pp=d.get("prototypes")
        if not pp: continue
        print(f"   prototypes[{t}]:", {k:(round(x,3) if isinstance(x,float) else x) for k,x in pp.items() if not isinstance(x,dict)})
        if t=="mask_loss":
            for c,cv in pp["by_class"].items(): print(f"      {c:<11}", {k:(round(x,2) if isinstance(x,float) else x) for k,x in cv.items()})
