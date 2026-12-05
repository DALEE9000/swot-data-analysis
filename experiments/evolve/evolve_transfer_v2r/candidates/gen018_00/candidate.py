"""SWOTxAI evolve candidate: wide-and-deep, complex ridge + rotation-symmetrised stencil CNN (2026-12-04).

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

WIDE PATH. A pooled complex ridge, closed form, on six rotation-equivariant regressors:
total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped), the 10 m wind W and
|W| W.   u + i v = sum_k a_k z_k,  a_k complex (gain + veering angle).

DEEP PATH. A small CNN over the stencil IMAGE, trained on the residual of the wide path, on a
strided subsample of the training rows. Channels (9 x 9 each): ssha minus its stencil mean,
total geostrophic u, v (clipped), validity mask, and the centre wind (u, v) broadcast over the
window. The CNN never sees mdt, the geostrophic anomaly or f: nothing that is a fixed map of
location. Stencil axes are put in a canonical orientation (x east, y north; detected from the
sign of the geostrophic relation between the ssha slope and the anomaly velocity).

ROTATION SYMMETRY. A quarter turn of the physical scene moves the image cells and turns every
vector (u, v) -> (-v, u). Training applies a random number of quarter turns to image, wind
and target; prediction averages the four turned copies (turned back), which makes the deep
path exactly equivariant to quarter turns, so coast orientation cannot be memorised. Mirror
images are NOT used: Coriolis veering has a handedness.

GATE. The CNN trains on all latitude bands but every fourth populated one. On the held-out
bands a single gain alpha = <residual, cnn> / <cnn, cnn>, clipped to [0, 1], is fitted in
closed form; it is set to zero when the CNN removes less than MIN_GAIN of the held-out
residual energy. Prediction = ridge + alpha * cnn. If anything in the deep path fails or the
time runs out, the prediction is the ridge alone.

TEST-SUPPORT SHRINK (kept from the reference, ungated, label-free). Predictions on test rows
whose location-key neighbourhood (fine latitude bin x mdt bin, 3x3 cells) holds fewer than
SUPPORT_N test rows are scaled by n / SUPPORT_N: a patch of one or two passes (gak, 108 rows)
is scored on its mean offset, which no gain fitted across coasts gets right.
"""
import copy
import time

import torch
import torch.nn as nn
import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAP = 1.5               # m/s cap on geostrophic speed (coastal SWOT outliers)
CHUNK = 200_000
MR = 6                      # complex regressors of the wide path
RIDGE = 1e-3                # relative ridge of the wide path

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
BAND_MIN = 500              # subsample rows a band needs to count as populated

SUB_ROWS = 600_000          # strided subsample the CNN trains on (about 0.6 GB of images)
H_SCALE = 20.0              # demeaned ssha (m) -> order one
H_CLIP = 3.0
W_SCALE = 0.1               # wind (m/s) -> order one
Y_SCALE = 10.0              # residual (m/s) -> order one
Y_CLIP = 10.0               # clip on the scaled residual target (1 m/s)
COR_CAP = 0.5               # m/s cap on the CNN correction
BATCH = 2048
EVAL_BATCH = 8192
LR = 2e-3
WD = 1e-4
EPOCHS = 30
PATIENCE = 5
MIN_GAIN = 0.005            # fraction of held-out residual energy the CNN must remove

# Location key and test-support shrink
FINE = 0.0125
N_FINE = 128
N_MDT = 64
MDT_BIN = 0.1
SUPPORT_N = 500.0


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float32)


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------------- wide path

def _base(X):
    """(P, Q, cu, cv): real / imaginary parts of the MR complex regressors (float64) and the
    centre wind in m/s."""
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    P, Q = [], []
    prev_u = np.zeros(len(X))
    prev_v = np.zeros(len(X))
    for w in WINDOWS:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, gu[:, idx].sum(1, dtype=np.float64) / d, prev_u)
        mv = np.where(have, gv[:, idx].sum(1, dtype=np.float64) / d, prev_v)
        prev_u, prev_v = mu, mv
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(mu, mv), 1e-9))
        P.append(mu * s)
        Q.append(mv * s)
    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1, dtype=np.float64) / wc
    mwv = np.where(wok, wv, 0.0).sum(1, dtype=np.float64) / wc
    cu = _clean(np.where(wok[:, c], wu[:, c], mwu).astype(np.float64))
    cv = _clean(np.where(wok[:, c], wv[:, c], mwv).astype(np.float64))
    sp = np.hypot(cu, cv)
    P += [cu * 0.01, cu * sp * 0.001]
    Q += [cv * 0.01, cv * sp * 0.001]
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q)), cu, cv


def _predict(P, Q, theta):
    ar, ai = theta[:MR], theta[MR:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _gkey(X):
    """Location-group key: fine latitude bin x mdt bin (mdt is a grouping key only)."""
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    fb = np.clip(f / FINE, 0, N_FINE - 1).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1, dtype=np.float64) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, N_MDT - 1).astype(np.int64)
    return fb * N_MDT + mb


def _support_scale(keys):
    """Per row, min(1, n / SUPPORT_N), n = test rows in the 3x3 neighbourhood of the row's key."""
    cnt = np.bincount(keys, minlength=N_FINE * N_MDT).astype(np.float64).reshape(N_FINE, N_MDT)
    pad = np.pad(cnt, 1)
    nb = np.zeros_like(cnt)
    for a in range(3):
        for b in range(3):
            nb += pad[a:a + N_FINE, b:b + N_MDT]
    return np.minimum(1.0, nb.ravel()[keys] / SUPPORT_N)


# ---------------------------------------------------------------------------------- deep path

def _orient(X):
    """Orientation (xs, ys = +-1) of the stencil axes from geostrophy at the centre cell:
    v_anom ~ +(g/f) dh/dx and u_anom ~ -(g/f) dh/dy. +1 when undetermined."""
    c = NC // 2
    h0 = FEATURES.index("ssha_filtered") * NC
    u0 = FEATURES.index("ugosa_filtered") * NC
    v0 = FEATURES.index("vgosa_filtered") * NC

    def col(j):
        return np.asarray(X[:, j], dtype=np.float64)

    sf = np.where(col(X.shape[1] - 1) < 0, -1.0, 1.0)
    sx = np.nansum(sf * (col(h0 + c + 1) - col(h0 + c - 1)) * col(v0 + c))
    sy = np.nansum(-sf * (col(h0 + c + K) - col(h0 + c - K)) * col(u0 + c))
    return (-1.0 if sx < 0 else 1.0), (-1.0 if sy < 0 else 1.0)


def _image(X, xs, ys):
    """Stencil image (n, 4, 9, 9) float32: demeaned ssha, geostrophic u, v, validity mask, in
    canonical orientation (columns eastward, rows northward)."""
    h = _block(X, "ssha_filtered")
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(h) & np.isfinite(gu) & np.isfinite(gv)
    cnt = np.maximum(ok.sum(1), 1).astype(np.float32)
    hm = np.where(ok, h, 0.0).sum(1) / cnt
    h = np.where(ok, np.clip((h - hm[:, None]) * H_SCALE, -H_CLIP, H_CLIP), 0.0)
    gu = np.where(ok, np.clip(gu, -GEO_CAP, GEO_CAP), 0.0)
    gv = np.where(ok, np.clip(gv, -GEO_CAP, GEO_CAP), 0.0)
    img = np.stack([h, gu, gv, ok.astype(np.float32)], 1).reshape(len(X), 4, K, K)
    if xs < 0:
        img = img[:, :, :, ::-1]
    if ys < 0:
        img = img[:, :, ::-1, :]
    return np.ascontiguousarray(img, dtype=np.float32)


def _rot(img, w):
    """One counter-clockwise quarter turn of the scene: cells move (new[y, x] = old[-x, y]) and
    vectors turn (u, v) -> (-v, u). Rows are y (northward), columns x (eastward)."""
    img = img.transpose(-1, -2).flip(-1)
    img = torch.stack([img[:, 0], -img[:, 2], img[:, 1], img[:, 3]], 1)
    return img, torch.stack([-w[:, 1], w[:, 0]], 1)


def _turn(v):
    return torch.stack([-v[:, 1], v[:, 0]], 1)


def _unturn(v):
    return torch.stack([v[:, 1], -v[:, 0]], 1)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3), nn.GELU(),      # 9 -> 7
            nn.Conv2d(32, 48, 3), nn.GELU(),     # 7 -> 5
            nn.Conv2d(48, 64, 3), nn.GELU(),     # 5 -> 3
        )
        self.head = nn.Sequential(nn.Linear(64 * 9, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.head[-1].weight)     # the residual starts at zero
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, w):
        x = torch.cat([img, w[:, :, None, None].expand(-1, -1, K, K)], 1)
        return self.head(self.conv(x).flatten(1))


def _apply(net, img, w, dev):
    """Rotation-averaged CNN output (scaled units) for CPU tensors img, w; returns numpy."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(img), EVAL_BATCH):
            a = img[i:i + EVAL_BATCH].to(dev)
            b = w[i:i + EVAL_BATCH].to(dev)
            acc = 0.0
            for k in range(4):
                p = net(a, b)
                for _ in range(k):
                    p = _unturn(p)
                acc = acc + p
                a, b = _rot(a, b)
            out.append((acc / 4.0).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 2), dtype=np.float32)


def _train_cnn(img, w, R, bands, params, deadline):
    """Train the residual CNN; return (net, alpha) or (None, 0.0)."""
    seed = int(params.get("seed", 0))
    dev = torch.device(params.get("device", "cpu") if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    gen = torch.Generator().manual_seed(seed)

    n = len(img)
    cnt = np.bincount(bands, minlength=NG)
    pop = [h for h in range(NG) if cnt[h] >= BAND_MIN]
    if len(pop) >= 4:
        val = np.isin(bands, pop[2::4])            # every fourth populated latitude band
    else:
        val = np.arange(n) >= int(0.8 * n)
    tr_idx = torch.from_numpy(np.nonzero(~val)[0])
    va_idx = torch.from_numpy(np.nonzero(val)[0])
    if len(tr_idx) < 5000 or len(va_idx) < 1000:
        return None, 0.0

    M = torch.from_numpy(np.isfinite(R).astype(np.float32))
    Y = torch.from_numpy(np.clip(_clean(R) * Y_SCALE, -Y_CLIP, Y_CLIP).astype(np.float32))
    img_t = torch.from_numpy(img)
    w_t = torch.from_numpy(w)
    yv, mv = Y[va_idx].numpy().astype(np.float64), M[va_idx].numpy().astype(np.float64)
    img_v, w_v = img_t[va_idx], w_t[va_idx]

    net = _Net().to(dev)
    epochs = max(1, min(int(params.get("max_epochs", EPOCHS)), EPOCHS))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=gen)]
        stop = False
        for s in range(0, len(perm), BATCH):
            if time.time() > deadline:
                stop = True
                break
            b = perm[s:s + BATCH]
            a, ww, y, m = img_t[b].to(dev), w_t[b].to(dev), Y[b].to(dev), M[b].to(dev)
            for _ in range(int(torch.randint(0, 4, (1,), generator=gen))):
                a, ww = _rot(a, ww)
                y = _turn(y)
                m = torch.stack([m[:, 1], m[:, 0]], 1)
            loss = (((net(a, ww) - y) ** 2) * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        pv = _apply(net, img_v, w_v, dev).astype(np.float64)
        sse = float((((pv - yv) ** 2) * mv).sum())
        if np.isfinite(sse) and sse < best:
            best, best_state, bad = sse, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
        if stop or bad >= PATIENCE or time.time() > deadline:
            break
    if best_state is None:
        return None, 0.0
    net.load_state_dict(best_state)
    pv = _apply(net, img_v, w_v, dev).astype(np.float64)
    num = float((mv * yv * pv).sum())
    den = float((mv * pv * pv).sum())
    tot = float((mv * yv * yv).sum())
    if not (np.isfinite(num) and den > 0 and tot > 0) or num <= 0:
        return None, 0.0
    alpha = min(num / den, 1.0)
    gain = (2.0 * alpha * num - alpha * alpha * den) / tot   # removed fraction of held-out energy
    if gain < MIN_GAIN:
        return None, 0.0
    return net, float(alpha)


# --------------------------------------------------------------------------------------- main

def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    np.random.seed(int(params.get("seed", 0)))
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    stride = max(1, n // SUB_ROWS)

    G = np.zeros((2 * MR, 2 * MR))
    b = np.zeros(2 * MR)
    imgs, winds, Ps, Qs, Ys, Bs = [], [], [], [], [], []
    xs = ys = None
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.40 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        if xs is None:
            try:
                xs, ys = _orient(Xc)
            except Exception:
                xs = ys = 1.0
        P, Q, cu, cv = _base(Xc)
        Yc = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
        for c, (A, B) in enumerate(((P, -Q), (Q, P))):
            m = np.isfinite(Yc[:, c])
            if m.any():
                D = np.hstack([A[m], B[m]])
                G += D.T @ D
                b += D.T @ Yc[m, c]
        s = slice(None, None, stride)
        imgs.append(_image(Xc[s], xs, ys))
        winds.append((np.column_stack([cu[s], cv[s]]) * W_SCALE).astype(np.float32))
        Ps.append(P[s])
        Qs.append(Q[s])
        Ys.append(Yc[s])
        Bs.append(_bands(Xc[s]))
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    dg = np.diag(G).copy()
    if rows == 0 or not np.all(np.isfinite(G)) or dg.max() <= 0:
        return out
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    if not np.all(np.isfinite(theta)):
        return out

    rate = (time.time() - t0) / max(rows, 1)
    # Leave room for the test rows: features, full-rate images and four CNN passes.
    deadline = t0 + 0.85 * budget - (4.0 * rate * nt + 20.0)

    net, alpha = None, 0.0
    try:
        if time.time() < deadline:
            img = np.concatenate(imgs)
            del imgs
            R = np.concatenate(Ys) - _predict(np.concatenate(Ps), np.concatenate(Qs), theta)
            net, alpha = _train_cnn(img, np.concatenate(winds), R, np.concatenate(Bs), params, deadline)
            del img, R
    except Exception:
        net, alpha = None, 0.0                       # any failure: the ridge alone
    imgs = winds = Ps = Qs = Ys = Bs = None
    dev = next(net.parameters()).device if net is not None else None

    keyt = np.zeros(nt, dtype=np.int64)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q, cu, cv = _base(Xc)
        pred = _predict(P, Q, theta)
        if net is not None and time.time() - t0 < 0.97 * budget:
            try:
                w = (np.column_stack([cu, cv]) * W_SCALE).astype(np.float32)
                c = _apply(net, torch.from_numpy(_image(Xc, xs, ys)), torch.from_numpy(w), dev)
                c = np.clip(_clean(c.astype(np.float64)) / Y_SCALE, -COR_CAP, COR_CAP)
                pred = pred + alpha * c
            except Exception:
                net = None                           # e.g. out of memory: ridge for the rest
        out[i:i + len(Xc)] = pred.astype(np.float32)
        keyt[i:i + len(Xc)] = _gkey(Xc)

    # Test-support shrink (ungated): thinly sampled patches of coast are pulled toward zero.
    if nt > 0:
        try:
            s = _support_scale(keyt)
            if np.all(np.isfinite(s)):
                out *= s[:, None].astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
