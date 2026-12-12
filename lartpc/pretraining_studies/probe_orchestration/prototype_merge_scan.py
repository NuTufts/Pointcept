# Prototype-matrix scan of Sonata checkpoints (teacher mask_head prototypes, unit rows): by-index teacher/student cosine, teacher
# nearest-neighbour cosine quantiles, distinct directions by single-linkage at cos>thr, spectral effective rank. CPU, container:
#   PYTHONPATH=. apptainer exec --bind /cluster:/cluster <pointcept_cuml.sif> python3 lartpc/pretraining_studies/probe_orchestration/prototype_merge_scan.py <ckpt.pth> ...
# 2026-11-21: answers the PI question whether teacher/student prototype mismatch smears the DOS target (no: cos 0.9995 by index);
# the DOS head instead merges its prototypes onto each other (4,096 -> 246 distinct directions at cos 0.99 over 36 epochs).
import torch, sys, re
torch.set_grad_enabled(False)
def protos(sd, who, head):
    ks=[k for k in sd if k.startswith(f"{who}.{head}.prototype.") and ("original1" in k or "weight_v" in k)]
    return torch.nn.functional.normalize(sd[ks[0]].float(), dim=1)
def n_clusters(P, thr):
    # greedy single-linkage count of directions: union-find over pairs with cos>thr
    C=P@P.T; K=P.shape[0]; parent=list(range(K))
    def find(a):
        while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    ii,jj=torch.triu_indices(K,K,1); m=C[ii,jj]>thr
    for a,b in zip(ii[m].tolist(), jj[m].tolist()):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[ra]=rb
    return len({find(a) for a in range(K)})
print(f"{'run':14s} {'ckpt':9s} {'head':7s} | cos(T_k,S_k) med | T-T nearest: q10 med q90 | distinct dirs @0.99 @0.999 | effective rank (p>0.01 of spectrum)")
for path in sys.argv[1:]:
    ck=torch.load(path, map_location="cpu", weights_only=False); sd=ck.get("state_dict", ck)
    sd={re.sub(r"^module\.","",k):v for k,v in sd.items()}
    run=path.split('/')[-3]; tag=run.split('-')[0].replace("P5E.Sc1.","")[:14]
    for head in ("mask_head",):
        T=protos(sd,"teacher",head); S=protos(sd,"student",head)
        diag=(T*S).sum(1); TT=T@T.T; TT.fill_diagonal_(-2); nn_=TT.max(1).values
        sv=torch.linalg.svdvals(T); p=sv**2/ (sv**2).sum(); er=torch.exp(-(p*torch.log(p.clamp_min(1e-30))).sum())
        print(f"{tag:14s} {path.split('/')[-1][:-4]:9s} {head[:7]:7s} |     {diag.median():.4f}      |  {nn_.quantile(0.1):.3f} {nn_.median():.3f} {nn_.quantile(0.9):.3f} |   {n_clusters(T,0.99):5d}  {n_clusters(T,0.999):5d} | {er:.1f}")
