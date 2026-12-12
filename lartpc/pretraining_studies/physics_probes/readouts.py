"""Readouts of a physics-probes feature cache and their metrics.

  ridge     one affine direction per target (closed form, lambda picked on the select split)        "is it LINEAR"
  mlp       2x512 GELU head per target (AdamW, equal weight per particle)                            "is it THERE"
  knn       k-NN regression on L2-normalised features (fit subset)                                   non-parametric check
  pairwise  which of a track's two ends is the START, from the two endpoint mean features            direction test
  input     the ridge/MLP on the model INPUT (event-centred coord + the log-strength channels, quadratic) = no-pretraining control
Class-restricted fits ("class fit", run_readouts --class-fit) fit and score a readout on ONE class (optionally one origin):
the pooled fit is dominated by cosmic muons, whose ordering is geometry (down-going), so per-class fits are the physics read.
Metrics per target / readout / class on the TEST split: within-particle Spearman (median, mean, fraction > 0, event-
bootstrap 68 % interval on the median), global Spearman, R^2; pairwise accuracy with a bootstrap interval.
Splits are by event index: fit = event % 5 in {0,1,2}, select = 3, test = 4 (same for every checkpoint -> paired).
Per-particle rho arrays are returned so checkpoints can be compared on identical particles."""
import glob, json, os, time
import numpy as np, torch
from scipy.stats import spearmanr

TARGETS = {  # name: (cache key, kind, transform, min within-particle range for the Spearman metric)
    "s_track": ("phys_s", 1, None, 0.3), "s_shower": ("phys_s", 2, None, 0.3),
    "logdstart_track": ("phys_dstart", 1, "log1p", 0.7), "logdend_track": ("phys_dend", 1, "log1p", 0.7),
    "logdstart_shower": ("phys_dstart", 2, "log1p", 0.7), "kefrac_track": ("phys_kefrac", 1, None, 0.1),
}


def load_cache(fdir, max_points=0):
    sh = sorted(glob.glob(os.path.join(fdir, "shard_*.npz"))); ps = sorted(glob.glob(os.path.join(fdir, "particle_*.npz")))
    if not sh: raise RuntimeError(f"no shards in {fdir}")
    zs = [np.load(f) for f in sh]; C = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files}
    P = None
    if ps:
        zp = [np.load(f) for f in ps]; P = {k: np.concatenate([z[k] for z in zp]) for k in zp[0].files}
    if max_points and len(C["X"]) > max_points:
        rng = np.random.default_rng(0); sel = np.sort(rng.choice(len(C["X"]), max_points, replace=False)); C = {k: v[sel] for k, v in C.items()}
    meta = json.load(open(os.path.join(fdir, "meta.json"))) if os.path.exists(os.path.join(fdir, "meta.json")) else {}
    return C, P, meta


def splits(event):
    r = event % 5; return r <= 2, r == 3, r == 4


def particle_weights(pid):
    _, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True); return (1.0 / cnt[inv]).astype(np.float32)


def standardiser(X, fit_mask, dev, chunk=1_000_000):
    s = torch.zeros(X.shape[1], device=dev, dtype=torch.float64); s2 = torch.zeros_like(s); n = 0
    idx = np.flatnonzero(fit_mask)
    for i in range(0, len(idx), chunk):
        x = torch.as_tensor(X[idx[i:i + chunk]], device=dev).double(); s += x.sum(0); s2 += (x * x).sum(0); n += len(x)
    mu = s / n; sd = (s2 / n - mu * mu).clamp(min=1e-12).sqrt()
    return mu.float(), sd.float()


def ridge_readout(X, y, w, fit, sel, dev, lams=(0.1, 1, 10, 100, 1000), chunk=500_000):
    """Closed-form weighted ridge on standardised features; returns predictions for all rows and the chosen lambda."""
    mu, sd = standardiser(X, fit, dev); d = X.shape[1]
    A = torch.zeros(d, d, device=dev, dtype=torch.float64); b = torch.zeros(d, device=dev, dtype=torch.float64); wsum = 0.0; ysum = 0.0; xsum = torch.zeros(d, device=dev, dtype=torch.float64)
    idx = np.flatnonzero(fit)
    for i in range(0, len(idx), chunk):
        j = idx[i:i + chunk]; x = ((torch.as_tensor(X[j], device=dev).float() - mu) / sd).double(); ww = torch.as_tensor(w[j], device=dev).double(); yy = torch.as_tensor(y[j], device=dev).double()
        xw = x * ww[:, None]; A += x.T @ xw; b += xw.T @ yy; xsum += xw.sum(0); wsum += ww.sum(); ysum += (ww * yy).sum()
    xbar = xsum / wsum; ybar = ysum / wsum; Ac = A - wsum * torch.outer(xbar, xbar); bc = b - wsum * xbar * ybar
    def predict(W, b0):
        out = np.empty(len(X), np.float32)
        for i in range(0, len(X), chunk):
            x = (torch.as_tensor(X[i:i + chunk], device=dev).float() - mu) / sd; out[i:i + chunk] = (x @ W.float() + b0).cpu().numpy()
        return out
    best = None
    for lam in lams:
        W = torch.linalg.solve(Ac + lam * torch.eye(d, device=dev, dtype=torch.float64), bc); b0 = (ybar - (xbar * W).sum()).float()
        pred = predict(W, b0); sc = spearmanr(pred[sel], y[sel]).correlation if sel.sum() > 50 else -1
        if best is None or sc > best[0]: best = (sc, lam, pred)
    return best[2], best[1]


class _MLP(torch.nn.Module):
    def __init__(self, d, h=512, p=0.1):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
    def forward(self, x): return self.net(x).squeeze(1)


def mlp_readout(X, y, w, fit, sel, dev, epochs=4, bs=8192, lr=1e-3, seed=0, min_steps=400):
    torch.manual_seed(seed); mu, sd = standardiser(X, fit, dev); d = X.shape[1]
    net = _MLP(d).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    idx = np.flatnonzero(fit); bs = min(bs, max(256, len(idx) // 8)); nb = max(1, len(idx) // bs); epochs = max(epochs, int(np.ceil(min_steps / nb))); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb)
    rng = np.random.default_rng(seed); ymu = float(np.average(y[fit], weights=w[fit])); ysd = float(np.sqrt(np.average((y[fit] - ymu) ** 2, weights=w[fit])) + 1e-6)
    for ep in range(epochs):
        rng.shuffle(idx); net.train()
        for i in range(nb):
            j = np.sort(idx[i * bs:(i + 1) * bs]); x = (torch.as_tensor(X[j], device=dev).float() - mu) / sd
            yy = (torch.as_tensor(y[j], device=dev) - ymu) / ysd; ww = torch.as_tensor(w[j], device=dev)
            loss = (ww * (net(x) - yy) ** 2).sum() / ww.sum(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); out = np.empty(len(X), np.float32)
    with torch.no_grad():
        for i in range(0, len(X), 500_000):
            x = (torch.as_tensor(X[i:i + 500_000], device=dev).float() - mu) / sd; out[i:i + 500_000] = (net(x) * ysd + ymu).cpu().numpy()
    return out


def knn_readout(X, y, w, fit, sel, dev, k=20, n_fit=1_000_000, seed=0):
    rng = np.random.default_rng(seed); idx = np.flatnonzero(fit)
    if len(idx) > n_fit: idx = np.sort(rng.choice(idx, n_fit, replace=False))
    Xf = torch.nn.functional.normalize(torch.as_tensor(X[idx], device=dev).float(), dim=1).half(); yf = torch.as_tensor(y[idx], device=dev).float()
    out = np.empty(len(X), np.float32)
    for i in range(0, len(X), 4096):
        q = torch.nn.functional.normalize(torch.as_tensor(X[i:i + 4096], device=dev).float(), dim=1).half()
        top, j = (q @ Xf.T).topk(k, dim=1); wt = torch.softmax(top.float() / 0.07, dim=1); out[i:i + 4096] = (wt * yf[j]).sum(1).cpu().numpy()
    return out


def input_features(C):
    """No-pretraining control: what a readout sees without a backbone. Per-event centred coordinates (/100) + the model's
    log-strength input channels when the cache has them (``instr``), with all quadratic terms."""
    xyz = C["xyz"].astype(np.float32); ev = C["event"]
    for e in np.unique(ev):
        m = ev == e; xyz[m] -= xyz[m].mean(0)
    xyz /= 100.0; base = xyz
    if "instr" in C: base = np.concatenate([xyz, C["instr"].astype(np.float32)], 1)
    quad = np.concatenate([base, base ** 2, (base[:, :, None] * base[:, None, :]).reshape(len(base), -1)], 1)
    return quad.astype(np.float16)


def within_particle(pred, y, pid, min_pts=20, min_range=0.0):
    rows = []
    order = np.argsort(pid, kind="stable"); ps = pid[order]; cuts = np.flatnonzero(np.diff(ps)) + 1
    for grp in np.split(order, cuts):
        if len(grp) < min_pts: continue
        yy = y[grp]
        if np.nanstd(yy) < 1e-6 or (np.nanmax(yy) - np.nanmin(yy)) < min_range: continue
        r = spearmanr(pred[grp], yy).correlation
        if np.isfinite(r): rows.append((int(pid[grp[0]]), float(r)))
    return np.array([r[0] for r in rows], np.int64), np.array([r[1] for r in rows], np.float32)


def bootstrap_median(vals, groups, reps=200, seed=0):
    """68 % interval on the median by resampling groups (events)."""
    rng = np.random.default_rng(seed); ug = np.unique(groups); meds = []
    for _ in range(reps):
        pick = rng.choice(ug, len(ug), replace=True); cnt = np.bincount(np.searchsorted(ug, pick), minlength=len(ug))
        wgt = cnt[np.searchsorted(ug, groups)]; v = np.repeat(vals, wgt)
        if len(v): meds.append(np.median(v))
    return [float(np.percentile(meds, 16)), float(np.percentile(meds, 84))] if meds else [float("nan")] * 2


def evaluate(pred, y, pid, cls, event, names, min_range):
    ok = np.isfinite(y) & np.isfinite(pred); pred, y, pid, cls, event = pred[ok], y[ok], pid[ok], cls[ok], event[ok]
    res = {}
    def block(m):
        if m.sum() < 50: return None
        pids, rhos = within_particle(pred[m], y[m], pid[m], min_range=min_range)
        if len(rhos) < 5: return dict(n_points=int(m.sum()), n_particles=int(len(rhos)))
        ev_of = event[m][np.searchsorted(pid[m][np.argsort(pid[m], kind="stable")], pids)] if False else None
        # event of each particle = pid >> 21
        grp = pids >> 21
        return dict(n_points=int(m.sum()), n_particles=int(len(rhos)), rho_median=float(np.median(rhos)), rho_median_ci68=bootstrap_median(rhos, grp),
                    rho_mean=float(rhos.mean()), frac_pos=float((rhos > 0).mean()), global_spearman=float(spearmanr(pred[m], y[m]).correlation),
                    r2=float(1 - ((y[m] - pred[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()), _pids=pids, _rhos=rhos)
    b = block(np.ones(len(y), bool))
    if b: res["all"] = b
    for ci, nm in enumerate(names):
        b = block(cls == ci)
        if b: res[nm] = b
    return res


def pairwise_endpoint(P, names, dev, min_end=8, lam=10.0, reps=200, seed=0, control=False, mode=None, restrict=None, min_length=10.0):
    """Which end is the START: ridge classifier on q(start) - q(end) with antisymmetric augmentation.
    mode 'features': q = mean up_cast feature near the end;  'coords': q = quadratic in the endpoint coordinates (/100), the
    geometry control (coordinates are an input channel and a cosmic's entry end is 'high y');  'strength': q = quadratic in
    the mean input strength near the end = the Bragg-peak control (a stopping track's end is brighter).
    restrict: boolean mask over particles -> fit AND score only inside it (class / origin restricted test).
    min_length: tracks shorter than this (cm) are excluded: with 5 cm end caps a shorter track has overlapping caps and
    start - end is (near) zero -> the test is undefined (58 % of protons are < 8 cm; v2 counted those ties as wrong)."""
    mode = mode or ("coords" if control else "features")
    m = (P["kind"] == 1) & (P["n_start"] >= min_end) & (P["n_end"] >= min_end) & (P["length"] >= min_length)
    if restrict is not None: m &= restrict
    if m.sum() < 50: return {}
    q = lambda u: np.concatenate([u, u ** 2, (u[:, :, None] * u[:, None, :]).reshape(len(u), -1)], 1)
    if mode == "coords":
        if "xyz_start" not in P: return {}
        dlt = q(P["xyz_start"][m].astype(np.float32) / 100.0) - q(P["xyz_end"][m].astype(np.float32) / 100.0)
    elif mode == "strength":
        if "str_start" not in P: return {}
        dlt = q(P["str_start"][m].astype(np.float32)) - q(P["str_end"][m].astype(np.float32))
    else:
        dlt = (P["feat_start"][m].astype(np.float32) - P["feat_end"][m].astype(np.float32))
    ev = P["event"][m]; cls = P["cls"][m]
    fit, sel, test = splits(ev)
    if fit.sum() < 30 or test.sum() < 20: return {}
    Xf = np.concatenate([dlt[fit], -dlt[fit]]); yf = np.concatenate([np.ones(fit.sum()), -np.ones(fit.sum())]).astype(np.float32)
    sd = Xf.std(0) + 1e-6; Xf = torch.as_tensor(Xf / sd, device=dev); yf = torch.as_tensor(yf, device=dev); G = Xf.T @ Xf; g = Xf.T @ yf
    best = None  # ridge strength picked on the select split (falls back to the given lam when select is too small)
    for lm in ((lam,) if sel.sum() < 30 else (1.0, 10.0, 100.0, 1000.0)):
        W = torch.linalg.solve(G + lm * torch.eye(Xf.shape[1], device=dev), g); sc = (torch.as_tensor(dlt / sd, device=dev) @ W).cpu().numpy()
        acc = float((sc[sel] > 0).mean()) if sel.sum() else 0.0
        if best is None or acc > best[0]: best = (acc, lm, sc)
    _, lam, score = best; correct = np.where(score == 0, 0.5, (score > 0).astype(np.float64))  # start side should score +; exact ties = 0.5
    out = {}
    rng = np.random.default_rng(seed)
    def acc_block(mm):
        if mm.sum() < 20: return None
        c = correct[mm]; e = ev[mm]; ue = np.unique(e); accs = []
        for _ in range(reps):
            pick = rng.choice(ue, len(ue), replace=True); cnt = np.bincount(np.searchsorted(ue, pick), minlength=len(ue)); wgt = cnt[np.searchsorted(ue, e)]
            accs.append(np.average(c, weights=wgt) if wgt.sum() else np.nan)
        return dict(n_particles=int(mm.sum()), accuracy=float(c.mean()), accuracy_ci68=[float(np.nanpercentile(accs, 16)), float(np.nanpercentile(accs, 84))])
    b = acc_block(test)
    if b: out["all"] = b
    for ci, nm in enumerate(names):
        b = acc_block(test & (cls == ci))
        if b: out[nm] = b
    out["_fit_accuracy"] = float(correct[fit].mean()); out["lambda"] = lam; out["mode"] = mode; out["min_length"] = min_length
    return out


def load_particles(fdir):
    ps = sorted(glob.glob(os.path.join(fdir, "particle_*.npz")))
    zp = [np.load(f) for f in ps]; P = {k: np.concatenate([z[k] for z in zp]) for k in zp[0].files}
    meta = json.load(open(os.path.join(fdir, "meta.json"))) if os.path.exists(os.path.join(fdir, "meta.json")) else {}
    return P, meta


def class_mask(spec, cls, origin, names):
    """'proton' / 'muon:nu' / 'muon:cosmic' / 'all:nu' -> boolean mask (origin 1 = neutrino, 2 = cosmic)."""
    name, _, org = spec.partition(":")
    m = np.ones(len(cls), bool) if name == "all" else (cls == names.index(name))
    if org and origin is not None: m &= origin == {"nu": 1, "cosmic": 2}[org]
    return m
