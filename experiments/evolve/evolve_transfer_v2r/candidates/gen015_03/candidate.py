"""SWOTxAI evolve candidate: wide-and-deep, complex ridge + C4-equivariant stencil CNN residual (2026-12-03).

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
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4.
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE (wildcard: new predictive core).

  WIDE PATH. Complex ridge, closed form, pooled over all training rows:
      u + i v = sum_k a_k z_k,  z = total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1
      (capped), 10 m wind W and |W| W.

  DEEP PATH. A small CNN (four valid 3x3 convolutions, 9 -> 7 -> 5 -> 3 -> 1, then a two-layer
  head) reads the stencil as a 6-channel image and predicts the ridge RESIDUAL:
      ch 0 ssha minus its window mean   ch 1-2 ugos, vgos (clipped)   ch 3 validity mask
      ch 4-5 centre wind, broadcast
  It never sees mdt, ugosa, vgosa or f (location keys). The image is flipped to a canonical
  orientation (dx east, dy north; signs found from geostrophy on the first chunk), training
  applies a random 90-degree rotation per batch (image rotated, vector channels and targets
  rotated with it) and prediction averages over the four rotations, so the residual is exactly
  C4-equivariant. Output is bounded (tanh) at OUT_CLIP residual standard deviations.

  GATE. The CNN is trained on a strided subsample of the latitude bands with (band // 2) % 3 != 1
  only. On the held-out bands the amplitude alpha in ALPHAS is chosen by the fitness formula
  (mean over bands of mean(R2_u, R2_v), floored at -1); alpha = 0 (ridge only) unless the CNN
  raises that score. The CNN is NOT retrained on all bands afterwards (time; upgrade path if
  the gate opens).

  Final prediction = ridge + alpha * sigma * CNN.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
IH = FEATURES.index("ssha_filtered") * NC
IU = FEATURES.index("ugos_filtered") * NC
IV = FEATURES.index("vgos_filtered") * NC
IUA = FEATURES.index("ugosa_filtered") * NC
IVA = FEATURES.index("vgosa_filtered") * NC
IWU = FEATURES.index("era5_u") * NC
IWV = FEATURES.index("era5_v") * NC
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAP = 1.5               # m/s cap on geostrophic speed (coastal SWOT outliers)
CHUNK = 100_000
M = 6                       # complex regressors of the wide path
RIDGE = 1e-2                # relative ridge of the wide path

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
SUB_ROWS = 360_000          # strided row subsample kept as images for the CNN
SSH_SCALE = 10.0            # m -> network units
VEL_SCALE = 3.0             # m/s -> network units
WIND_SCALE = 0.1
IN_CLIP = 3.0
OUT_CLIP = 3.0              # bound on the CNN output, in residual standard deviations
BATCH = 1024
EPOCHS = 10
LR = 2e-3
WD = 1e-4
HUBER = 1.5
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_DEFAULT = 0.5         # used only when no latitude holdout can be formed
MIN_GAIN = 1e-4
BAND_MIN = 200              # finite rows a held-out band needs to count in the gate


def _window_idx(w):
    h = w // 2
    c = K // 2
    return np.array([r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)])


WIN_IDX = {w: _window_idx(w) for w in WINDOWS}
DX = (np.arange(NC) % K - K // 2).astype(np.float64)
DY = (np.arange(NC) // K - K // 2).astype(np.float64)


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _geo(X):
    gu = np.asarray(X[:, IU:IU + NC], dtype=np.float32)
    gv = np.asarray(X[:, IV:IV + NC], dtype=np.float32)
    ok = np.isfinite(gu) & np.isfinite(gv)
    return np.where(ok, gu, np.float32(0.0)), np.where(ok, gv, np.float32(0.0)), ok


def _wind(X):
    """Centre-cell wind, falling back on the mean of the valid cells."""
    wu = np.asarray(X[:, IWU:IWU + NC], dtype=np.float64)
    wv = np.asarray(X[:, IWV:IWV + NC], dtype=np.float64)
    ok = np.isfinite(wu) & np.isfinite(wv)
    d = np.maximum(ok.sum(1), 1)
    mu = np.where(ok, wu, 0.0).sum(1) / d
    mv = np.where(ok, wv, 0.0).sum(1) / d
    c = NC // 2
    return _clean(np.where(ok[:, c], wu[:, c], mu)), _clean(np.where(ok[:, c], wv[:, c], mv))


def _base(X):
    """(P, Q): real / imaginary parts of the M complex regressors of the wide path."""
    gu, gv, ok = _geo(X)
    n = len(X)
    P, Q = [], []
    pu, pv = np.zeros(n), np.zeros(n)
    for w in WINDOWS:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, gu[:, idx].sum(1, dtype=np.float64) / d, pu)
        mv = np.where(have, gv[:, idx].sum(1, dtype=np.float64) / d, pv)
        pu, pv = mu, mv
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(mu, mv), 1e-9))
        P.append(mu * s)
        Q.append(mv * s)
    cu, cv = _wind(X)
    sp = np.hypot(cu, cv)
    P += [cu * 0.01, cu * sp * 0.001]
    Q += [cv * 0.01, cv * sp * 0.001]
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q))


def _images(X, xs, ys):
    """float32 (n, 6, 9, 9) image in canonical orientation: axis 2 northward, axis 3 eastward."""
    n = len(X)
    h = np.asarray(X[:, IH:IH + NC], dtype=np.float32)
    hok = np.isfinite(h)
    hz = np.where(hok, h, np.float32(0.0))
    hm = hz.sum(1, dtype=np.float64) / np.maximum(hok.sum(1), 1)
    hs = np.where(hok, np.clip((hz - hm[:, None]) * SSH_SCALE, -IN_CLIP, IN_CLIP), 0.0)
    gu, gv, ok = _geo(X)
    cu, cv = _wind(X)
    img = np.empty((n, 6, NC), dtype=np.float32)
    img[:, 0] = hs
    img[:, 1] = np.clip(gu, -GEO_CAP, GEO_CAP) * VEL_SCALE
    img[:, 2] = np.clip(gv, -GEO_CAP, GEO_CAP) * VEL_SCALE
    img[:, 3] = ok
    img[:, 4] = np.clip(cu * WIND_SCALE, -IN_CLIP, IN_CLIP)[:, None]
    img[:, 5] = np.clip(cv * WIND_SCALE, -IN_CLIP, IN_CLIP)[:, None]
    img = _clean(img).reshape(n, 6, K, K)
    if xs < 0:
        img = img[:, :, :, ::-1]
    if ys < 0:
        img = img[:, :, ::-1, :]
    return np.ascontiguousarray(img)


def _orient(X):
    """Signs of the stencil axes from geostrophy: v_a ~ (g/f) h_x, u_a ~ -(g/f) h_y on the 3x3
    window. Default +1 when undetermined."""
    idx = WIN_IDX[3]
    c = NC // 2
    h3 = np.asarray(X[:, IH:IH + NC], dtype=np.float64)[:, idx]
    ua = np.asarray(X[:, IUA + c], dtype=np.float64)
    va = np.asarray(X[:, IVA + c], dtype=np.float64)
    f = np.asarray(X[:, -1], dtype=np.float64)
    m = np.isfinite(h3).all(1) & np.isfinite(ua) & np.isfinite(va) & np.isfinite(f)
    if not m.any():
        return 1.0, 1.0
    sg = np.where(f[m] < 0, -1.0, 1.0)
    hx = h3[m] @ DX[idx]
    hy = h3[m] @ DY[idx]
    xs = -1.0 if float((va[m] * hx * sg).sum()) < 0 else 1.0
    ys = -1.0 if float((-ua[m] * hy * sg).sum()) < 0 else 1.0
    return xs, ys


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _predict_base(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


# ------------------------------------------------------------------------------- deep path

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3), nn.GELU(),
            nn.Conv2d(32, 48, 3), nn.GELU(),
            nn.Conv2d(48, 64, 3), nn.GELU(),
            nn.Conv2d(64, 96, 3), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.head[-1].weight)       # start at the ridge: residual = 0
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        o = self.head(self.conv(x).flatten(1))
        return OUT_CLIP * torch.tanh(o / OUT_CLIP)


def _rot(x):
    """Rotate the scene 90 degrees counter-clockwise: I'[r, q] = I[-q, r]; (u, v) -> (-v, u)."""
    x = x.transpose(2, 3).flip(3)
    return torch.stack([x[:, 0], -x[:, 2], x[:, 1], x[:, 3], -x[:, 5], x[:, 4]], 1)


def _rot_vec(y):
    return torch.stack([-y[:, 1], y[:, 0]], 1)


def _sym(net, x):
    """C4-symmetrised prediction: mean over k of R^-k net(R^k x)."""
    out = 0.0
    for k in range(4):
        o = net(x)
        for _ in range(k):
            o = torch.stack([o[:, 1], -o[:, 0]], 1)
        out = out + o
        if k < 3:
            x = _rot(x)
    return out / 4.0


def _cnn_predict(net, img, device, sym=True, bs=8192):
    out = np.zeros((len(img), 2), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(img), bs):
            x = torch.from_numpy(img[i:i + bs]).to(device)
            out[i:i + bs] = (_sym(net, x) if sym else net(x)).float().cpu().numpy()
    return out


def _train_cnn(img, T, rows, device, seed, max_epochs, deadline):
    """Masked-Huber fit of the residual targets T (in sigma units) on `rows` of `img`."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(img)
    Yt = torch.from_numpy(T)
    rows_t = torch.from_numpy(rows)
    n = len(rows)
    spe = max(1, n // BATCH)
    total = max(1, min(int(max_epochs), EPOCHS)) * spe
    step = 0
    t_start = time.time()
    net.train()
    while step < total:
        perm = rows_t[torch.randperm(n, generator=gen)]
        for b in range(spe):
            if step >= total or time.time() > deadline:
                return net, step
            idx = perm[b * BATCH:(b + 1) * BATCH]
            x = Xt[idx].to(device)
            y = Yt[idx].to(device)
            for _ in range(int(rng.randint(4))):
                x = _rot(x)
                y = _rot_vec(y)
            m = torch.isfinite(y)
            y0 = torch.where(m, y, torch.zeros_like(y))
            for g in opt.param_groups:
                g["lr"] = LR * 0.5 * (1.0 + math.cos(math.pi * step / total))
            loss = (F.huber_loss(net(x), y0, delta=HUBER, reduction="none") * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step == 30:
                # Shorten the cosine schedule to what the time budget affords.
                per = (time.time() - t_start) / 30.0
                total = max(step + 1, min(total, step + int((deadline - time.time()) / max(per, 1e-6))))
    return net, step


def _pick_alpha(base, corr, Y, g):
    """Amplitude of the CNN residual by the fitness formula on held-out bands."""
    scores = [[] for _ in ALPHAS]
    for h in np.unique(g):
        r = g == h
        per = [[] for _ in ALPHAS]
        for c in range(2):
            y = Y[r, c]
            m = np.isfinite(y)
            if m.sum() < BAND_MIN:
                continue
            y = y[m]
            st = float(((y - y.mean()) ** 2).sum())
            if st <= 0:
                continue
            b, d = base[r, c][m], corr[r, c][m]
            for k, a in enumerate(ALPHAS):
                per[k].append(1.0 - float(((b + a * d - y) ** 2).sum()) / st)
        if per[0]:
            for k in range(len(ALPHAS)):
                scores[k].append(max(float(np.mean(per[k])), -1.0))
    if not scores[0]:
        return 0.0
    means = [float(np.mean(s)) for s in scores]
    best = int(np.argmax(means))
    return ALPHAS[best] if means[best] > means[0] + MIN_GAIN else 0.0


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    device = str(params.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # ---- one pass: ridge sufficient statistics + strided image subsample
    G = np.zeros((2 * M, 2 * M))
    bvec = np.zeros(2 * M)
    stride = max(1, n // SUB_ROWS)
    Is, Ps, Qs, Ys, Gs = [], [], [], [], []
    xs = ys = None
    rows = 0
    t_img, n_img = 0.0, 0
    starts = list(range(0, n, CHUNK))
    # Interleaved chunk order: an early stop on the time budget still spans the whole record.
    for i in starts[::2] + starts[1::2]:
        if rows > 0 and time.time() - t0 > 0.45 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        Yc = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        if xs is None:
            xs, ys = _orient(Xc)
        P, Q = _base(Xc)
        for c, (A, B) in enumerate(((P, -Q), (Q, P))):
            m = np.isfinite(Yc[:, c])
            if m.any():
                D = np.hstack([A[m], B[m]])
                G += D.T @ D
                bvec += D.T @ Yc[m, c]
        Xs = Xc[::stride]
        t1 = time.time()
        Is.append(_images(Xs, xs, ys))
        t_img += time.time() - t1
        n_img += len(Xs)
        Ps.append(P[::stride])
        Qs.append(Q[::stride])
        Ys.append(Yc[::stride])
        Gs.append(_bands(Xs))
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    feat_rate = (time.time() - t0) / max(rows, 1)
    img_rate = t_img / max(n_img, 1)

    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return out
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, bvec, rcond=None)[0]
    if not np.all(np.isfinite(theta)):
        return out

    # ---- deep path: CNN on the ridge residual, gated on held-out latitude bands
    net, alpha, sigma = None, 0.0, 1.0
    try:
        img = np.concatenate(Is)
        del Is
        Psub, Qsub = np.concatenate(Ps), np.concatenate(Qs)
        Ysub, gsub = np.concatenate(Ys), np.concatenate(Gs)
        base_sub = _predict_base(Psub, Qsub, theta)
        R = Ysub - base_sub
        fin = np.isfinite(R)
        sigma = float(np.sqrt((np.where(fin, R, 0.0) ** 2).sum() / max(fin.sum(), 1)))
        if sigma > 1e-6:
            T = (R / sigma).astype(np.float32)
            hold = (gsub // 2) % 3 == 1
            if not 0.05 <= hold.mean() <= 0.6:
                hold = gsub % 2 == 1
            if not 0.05 <= hold.mean() <= 0.6:
                hold = None
            valid = fin.any(1)
            tr = np.nonzero(valid if hold is None else (valid & ~hold))[0]
            if len(tr) >= 5000:
                # Measure symmetrised inference speed, then reserve test-time cost.
                probe = Net().to(device)
                _cnn_predict(probe, img[:2048], device)
                t1 = time.time()
                _cnn_predict(probe, img[:8192], device)
                inf_rate = (time.time() - t1) / max(min(len(img), 8192), 1)
                del probe
                n_hold = 0 if hold is None else int(hold.sum())
                reserve = 1.5 * (feat_rate + img_rate) * nt + 1.5 * inf_rate * (nt + n_hold) + 5.0
                deadline = t0 + 0.82 * budget - reserve
                if time.time() + 5.0 < deadline:
                    net, steps = _train_cnn(img, T, tr, device, seed,
                                            int(params.get("max_epochs", EPOCHS)), deadline)
                    if steps < 50:
                        net = None
                if net is not None:
                    if hold is None:
                        alpha = ALPHA_DEFAULT
                    else:
                        hi = np.nonzero(hold)[0]
                        corr = _cnn_predict(net, img[hi], device).astype(np.float64) * sigma
                        alpha = _pick_alpha(base_sub[hi], corr, Ysub[hi], gsub[hi])
        del img
    except Exception:
        net, alpha = None, 0.0                       # any failure: ridge only
    if net is None or not np.isfinite(sigma):
        alpha = 0.0

    # ---- predict
    hard = t0 + 0.95 * budget
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _base(Xc)
        pred = _predict_base(P, Q, theta)
        if alpha > 0.0 and time.time() < hard:
            try:
                corr = _cnn_predict(net, _images(Xc, xs, ys), device)
                if np.all(np.isfinite(corr)):
                    pred = pred + alpha * sigma * corr.astype(np.float64)
            except Exception:
                pass
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
