"""SWOTxAI evolve candidate: cell-attention CNN with a physics-constrained complex-gain head (2026-12-03).

CONTRACT - the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d); may contain NaN (stencil padding at swath edges, missing SWOT).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid component.
  X_test  : float32 (n_test, d).
  params  : dict with seed (int), device ("cuda"/"cpu"), max_epochs (int), time_budget_s (float).
            The harness kills the process at time_budget_s / 0.9 seconds: any search loop must
            check time.time() against params["time_budget_s"] and stop early.
  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports: numpy, torch, math,
random, time, copy, typing, dataclasses, collections, itertools, functools, warnings, sklearn,
scipy. No file, network, or OS access.

INPUT LAYOUT. Columns are FEATURES x (9 x 9) stencil cells, feature-major, cells row-major
(centre at index 40), followed by ONE extra column, f_1e4.

THIS CANDIDATE (wildcard). A small CNN reads a 4-channel 9x9 image (ssha minus its window mean,
capped ugos, capped vgos, validity mask) and outputs

  * a masked softmax ATTENTION over the 81 cells: g = sum_c w_c (ugos_c + i vgos_c), and
  * three bounded complex gains a_g, a_w, a_e from pooled conv features + (wind, coverage),

and the prediction is constrained to   u + i v = a_g g + a_w W + a_e W / sqrt(|f|)
(W = 10 m wind x 0.01). No bias, no mdt, no anomaly fields, no latitude input: the network
can only rotate / rescale observed vectors, so it cannot learn a per-location mean current.

Transfer safeguards:
  * training rows sampled with probability ~ 1 / sqrt(latitude-band count);
  * 180-degree rotation augmentation (flip both image axes, negate all vectors and targets),
    exact on an f-plane and independent of the stencil's axis orientation;
  * best epoch chosen on HELD-OUT LATITUDE BANDS with the fitness' floored R2;
  * blend weight against a 4-regressor complex ridge (3x3 and 9x9 mean geostrophy, wind,
    Ekman-scaled wind) chosen on the same held-out bands; weight 0 = the linear control.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
GEO_CAP = 1.5        # m/s cap on per-cell geostrophic speed
GS = 0.2             # m/s scale of the geostrophic image channels
H_SCALE = 0.05       # m scale of the ssha channel
F_MIN = 0.2          # floor on |f_1e4|
BIN = 0.05           # latitude band width in f_1e4 units
NG = 32
N_SUB = 600_000      # training rows sampled for the network
GATHER = 50_000      # rows gathered / featurised per chunk
BATCH = 2048
EPOCHS = 10
LR = 2e-3
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BASE_GAIN = (0.5, 0.0, 1.0, -0.7, 0.0, 0.0)   # geostrophy; wind (about 1.2 % at 35 deg right); Ekman
GAIN_RANGE = 2.0
C3 = np.array([r * K + q for r in range(3, 6) for q in range(3, 6)])


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _prep(X):
    """Return img (n,4,9,9), sc (n,4), vec (n,4), P (n,4), Q (n,4), all float32 and finite."""
    X = np.asarray(X, dtype=np.float32)
    n = len(X)

    def blk(name):
        i = FEATURES.index(name) * NC
        return X[:, i:i + NC]

    gu, gv = blk("ugos_filtered"), blk("vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(gu, gv), 1e-9))
    gu = gu * s
    gv = gv * s
    okf = ok.astype(np.float32)

    h = blk("ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    hm = hz.sum(1) / np.maximum(hok.sum(1), 1)
    hz = np.where(hok, np.clip((hz - hm[:, None]) / H_SCALE, -10.0, 10.0), 0.0)

    img = np.stack([hz, gu / GS, gv / GS, okf], 1).reshape(n, 4, K, K)

    wu, wv = blk("era5_u"), blk("era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    c = NC // 2
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    cu = np.clip(np.nan_to_num(cu), -60.0, 60.0)
    cv = np.clip(np.nan_to_num(cv), -60.0, 60.0)
    sp = np.hypot(cu, cv)

    f = X[:, -1].astype(np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    e = 1.0 / np.sqrt(np.maximum(np.abs(f), F_MIN))

    cnt9 = okf.sum(1)
    m9u = gu.sum(1) / np.maximum(cnt9, 1.0)
    m9v = gv.sum(1) / np.maximum(cnt9, 1.0)
    cnt3 = okf[:, C3].sum(1)
    m3u = np.where(cnt3 > 0, gu[:, C3].sum(1) / np.maximum(cnt3, 1.0), m9u)
    m3v = np.where(cnt3 > 0, gv[:, C3].sum(1) / np.maximum(cnt3, 1.0), m9v)

    sc = np.column_stack([cu / 10.0, cv / 10.0, sp / 10.0, cnt9 / NC])
    vec = np.column_stack([cu * 0.01, cv * 0.01, cu * e * 0.01, cv * e * 0.01])
    P = np.column_stack([m3u, m9u, cu * 0.01, cu * e * 0.01])
    Q = np.column_stack([m3v, m9v, cv * 0.01, cv * e * 0.01])
    return _clean(img), _clean(sc), _clean(vec), _clean(P), _clean(Q)


# ------------------------------------------------------------------ linear control (complex ridge)

def _ridge_fit(P, Q, Y):
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)
    m = P.shape[1]
    G = np.zeros((2 * m, 2 * m))
    b = np.zeros(2 * m)
    for c, (A, B) in enumerate(((P, -Q), (Q, P))):      # u = P.ar - Q.ai ; v = Q.ar + P.ai
        ok = np.isfinite(Y[:, c])
        if not ok.any():
            continue
        D = np.hstack([A[ok], B[ok]])
        G += D.T @ D
        b += D.T @ Y[ok, c].astype(np.float64)
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return np.zeros(2 * m)
    G[np.diag_indices_from(G)] += 1e-3 * dg + 1e-9 * dg.max()
    th = np.linalg.lstsq(G, b, rcond=None)[0]
    return th if np.all(np.isfinite(th)) else np.zeros(2 * m)


def _ridge_predict(P, Q, th):
    m = P.shape[1]
    ar, ai = th[:m], th[m:]
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _score(pred, Y, groups):
    """Mean over groups of mean(R2_u, R2_v), each group floored at -1 (as the fitness does)."""
    out = []
    for g in np.unique(groups):
        r = groups == g
        r2 = []
        for c in range(2):
            ok = r & np.isfinite(Y[:, c])
            if ok.sum() < 50:
                continue
            y = Y[ok, c].astype(np.float64)
            st = float(((y - y.mean()) ** 2).sum())
            if st <= 0:
                continue
            r2.append(1.0 - float(((pred[ok, c] - y) ** 2).sum()) / st)
        if r2:
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


# ------------------------------------------------------------------------------------ network

class CellAttentionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(4, 24, 3, padding=1)
        self.c2 = nn.Conv2d(24, 32, 3, padding=1)
        self.att = nn.Conv2d(32, 1, 1)
        self.h1 = nn.Linear(32 * 2 + 4, 64)
        self.h2 = nn.Linear(64, 6)
        nn.init.zeros_(self.att.weight)      # start: uniform mean over the valid cells
        nn.init.zeros_(self.att.bias)
        nn.init.zeros_(self.h2.weight)       # start: the fixed physical gains
        nn.init.zeros_(self.h2.bias)
        self.register_buffer("base", torch.tensor(BASE_GAIN, dtype=torch.float32))

    def forward(self, img, sc, vec):
        m = img[:, 3].flatten(1)
        h = F.gelu(self.c1(img))
        h = F.gelu(self.c2(h))
        logit = self.att(h).flatten(1).masked_fill(m < 0.5, -1e4)
        w = torch.softmax(logit, 1) * m                       # all-invalid rows: zero weight
        gu = (w * img[:, 1].flatten(1)).sum(1) * GS
        gv = (w * img[:, 2].flatten(1)).sum(1) * GS
        hf = h.flatten(2)
        mean = (hf * m[:, None, :]).sum(2) / m.sum(1, keepdim=True).clamp(min=1.0)
        mx = hf.amax(2)
        z = F.gelu(self.h1(torch.cat([mean, mx, sc], 1)))
        a = self.base + GAIN_RANGE * torch.tanh(self.h2(z))
        u = a[:, 0] * gu - a[:, 1] * gv + a[:, 2] * vec[:, 0] - a[:, 3] * vec[:, 1] + a[:, 4] * vec[:, 2] - a[:, 5] * vec[:, 3]
        v = a[:, 0] * gv + a[:, 1] * gu + a[:, 2] * vec[:, 1] + a[:, 3] * vec[:, 0] + a[:, 4] * vec[:, 3] + a[:, 5] * vec[:, 2]
        return torch.stack([u, v], 1)


def _net_predict(net, img, sc, vec, dev, bs=8192):
    net.eval()
    out = np.zeros((len(img), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(img), bs):
            p = net(torch.from_numpy(img[i:i + bs]).to(dev), torch.from_numpy(sc[i:i + bs]).to(dev),
                    torch.from_numpy(vec[i:i + bs]).to(dev))
            out[i:i + bs] = p.float().cpu().numpy()
    return out


def _train_net(tr, va, dev, seed, epochs, deadline):
    """tr / va = (img, sc, vec, Y[, groups]). Returns (net, best validation score)."""
    torch.manual_seed(seed)
    net = CellAttentionNet().to(dev)
    img, sc, vec, Y = (torch.from_numpy(a) for a in tr[:4])
    n = len(img)
    steps = max(1, (n + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * steps, pct_start=0.15)
    gen = torch.Generator().manual_seed(seed)
    s_img = torch.tensor([1.0, -1.0, -1.0, 1.0], device=dev).view(1, 4, 1, 1)
    s_sc = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev).view(1, 4)
    best, best_state = -np.inf, None
    stop = False
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for k in range(steps):
            if time.time() > deadline:
                stop = True
                break
            ix = perm[k * BATCH:(k + 1) * BATCH]
            bi, bs_, bv, by = img[ix].to(dev), sc[ix].to(dev), vec[ix].to(dev), Y[ix].to(dev)
            if torch.rand(1, generator=gen).item() < 0.5:     # 180-degree rotation of the scene
                bi = bi.flip(2, 3) * s_img
                bs_ = bs_ * s_sc
                bv = -bv
                by = -by
            ok = torch.isfinite(by)
            d = torch.where(ok, net(bi, bs_, bv) - torch.nan_to_num(by), torch.zeros_like(by))
            loss = (d * d).sum() / ok.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        if va is not None:
            sc_v = _score(_net_predict(net, va[0], va[1], va[2], dev), va[3], va[4])
            if sc_v > best:
                best, best_state = sc_v, copy.deepcopy(net.state_dict())
        if stop:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if (str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    epochs = max(1, min(int(params.get("max_epochs", EPOCHS)), EPOCHS))
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    n = len(X_train)
    if n < 100:
        return out

    # ---- band-balanced row sample (Efraimidis-Spirakis keys, p ~ 1 / sqrt(band count))
    fcol = np.abs(np.nan_to_num(np.asarray(X_train[:, -1], dtype=np.float64)))
    band = np.clip(fcol / BIN, 0, NG - 1).astype(np.int64)
    Yall = np.asarray(Y_train, dtype=np.float32)
    valid = np.isfinite(Yall).any(1)
    cnt = np.bincount(band[valid], minlength=NG).astype(np.float64)
    p = np.where(valid, 1.0 / np.sqrt(np.maximum(cnt[band], 1.0)), 0.0)
    nv = int(valid.sum())
    if nv < 100:
        return out
    k = min(N_SUB, nv)
    key = np.where(p > 0, np.log(np.maximum(rng.random(n), 1e-300)) / np.maximum(p, 1e-300), -np.inf)
    idx = np.sort(np.argpartition(-key, k - 1)[:k]) if k < n else np.nonzero(valid)[0]
    del key, p, fcol

    chunks = [idx[i:i + GATHER] for i in range(0, len(idx), GATHER)]
    parts, kept = [], []
    rows = 0
    for c in chunks[::2] + chunks[1::2]:       # interleaved: an early stop still spans the record
        if parts and time.time() - t0 > 0.25 * budget:
            break
        parts.append(_prep(X_train[c]))
        kept.append(c)
        rows += len(c)
    rate = (time.time() - t0) / max(rows, 1)
    kept = np.concatenate(kept)
    img, sc, vec, P, Q = (np.concatenate([q[i] for q in parts]) for i in range(5))
    del parts
    Y = Yall[kept]
    b = band[kept]

    # ---- validation: held-out latitude bands (residue of band index mod 4), else chronological tail
    val, groups = None, b
    best_gap = np.inf
    for r in range(4):
        m = (b % 4) == r
        fr = float(m.mean())
        if 0.05 <= fr <= 0.5 and abs(fr - 0.2) < best_gap:
            best_gap, val = abs(fr - 0.2), m
    if val is None:
        val = kept >= np.quantile(kept, 0.9)
        groups = np.zeros(len(kept), dtype=np.int64)
    tr = ~val
    if tr.sum() < 1000 or val.sum() < 200:
        tr = np.ones(len(kept), dtype=bool)
        val = None

    theta = _ridge_fit(P[tr], Q[tr], Y[tr])
    del P, Q

    # ---- network, then the blend weight against the linear control on the held-out bands
    net, alpha = None, 0.0
    reserve = 2.0 * rate * nt + 0.06 * budget + 5.0
    deadline = min(t0 + 0.62 * budget, t0 + 0.90 * budget - reserve)
    try:
        if time.time() < deadline:
            va = None if val is None else (img[val], sc[val], vec[val], Y[val], groups[val])
            net, _ = _train_net((img[tr], sc[tr], vec[tr], Y[tr]), va, dev, seed, epochs, deadline)
            if va is None:
                alpha = 0.5
            else:
                pn = _net_predict(net, va[0], va[1], va[2], dev).astype(np.float64)
                _, _, _, Pv, Qv = None, None, None, None, None
                # ridge regressors of the validation rows: recompute from the cached arrays
                # (first two columns are window means; rebuild from the image and vec)
                mv = va[0][:, 3].reshape(len(pn), NC)
                gu = va[0][:, 1].reshape(len(pn), NC) * GS
                gv = va[0][:, 2].reshape(len(pn), NC) * GS
                c9 = np.maximum(mv.sum(1), 1.0)
                m9u, m9v = gu.sum(1) / c9, gv.sum(1) / c9
                c3 = mv[:, C3].sum(1)
                m3u = np.where(c3 > 0, gu[:, C3].sum(1) / np.maximum(c3, 1.0), m9u)
                m3v = np.where(c3 > 0, gv[:, C3].sum(1) / np.maximum(c3, 1.0), m9v)
                Pv = np.column_stack([m3u, m9u, va[2][:, 0], va[2][:, 2]])
                Qv = np.column_stack([m3v, m9v, va[2][:, 1], va[2][:, 3]])
                pr = _ridge_predict(Pv, Qv, theta)
                best = -np.inf
                for a in ALPHAS:
                    s = _score(a * pn + (1.0 - a) * pr, va[3], va[4])
                    if s > best + 1e-9:
                        best, alpha = s, a
    except Exception:
        net, alpha = None, 0.0                                   # any failure: linear control
    del img, sc, vec

    # ---- test predictions
    CH = 100_000
    for i in range(0, nt, CH):
        ti, ts, tv, Pt, Qt = _prep(X_test[i:i + CH])
        pred = _ridge_predict(Pt, Qt, theta)
        if net is not None and alpha > 0 and time.time() - t0 < 0.88 * budget:
            try:
                pred = alpha * _net_predict(net, ti, ts, tv, dev).astype(np.float64) + (1.0 - alpha) * pred
            except Exception:
                pass
        out[i:i + CH] = pred.astype(np.float32)
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -3.0, 3.0)
