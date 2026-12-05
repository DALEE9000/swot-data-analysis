"""SWOTxAI evolve candidate: wide-and-deep, complex ridge + C4-equivariant stencil CNN residual (2026-12-03).

CONTRACT - the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d); may contain NaN (stencil padding at swath edges, missing SWOT).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid component.
  X_test  : float32 (n_test, d).
  params  : dict with seed (int), device ("cuda"/"cpu"), max_epochs (int), time_budget_s (float).
            The harness kills the process at time_budget_s / 0.9 seconds: any loop must
            check time.time() against params["time_budget_s"] and stop early.
  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports: numpy, torch, math,
random, time, copy, typing, dataclasses, collections, itertools, functools, warnings, sklearn,
scipy. No file, network, or OS access.

INPUT LAYOUT. Columns are FEATURES x (9 x 9) stencil cells, feature-major, cells row-major
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4.

THIS CANDIDATE (wildcard). prediction = ridge + alpha * CNN.

  WIDE PATH: complex ridge u + i v = sum_k a_k z_k on six rotation-equivariant regressors:
  capped geostrophic velocity averaged over 9x9 and 3x3, wind W, |W| W, and both scaled by
  1/sqrt(|f|) (Ekman).

  DEEP PATH: a small CNN over the stencil image, trained on the ridge residual. Image channels:
  ssha anomaly (window mean removed, multiplied by g / (dx f) so slopes are velocities), capped
  ugos, capped vgos, validity mask; the wind and the Ekman-scaled wind are broadcast as four
  constant channels. mdt, ugosa, vgosa and f itself are NOT inputs (location keys).

  SYMMETRY: the stencil axes are brought to a canonical orientation (x east, y north) by a
  geostrophy check, then every training batch is rotated by a random multiple of 90 degrees
  (image by rot90, every vector input and the target by the matching rotation). Predictions
  are averaged over the four rotations, each rotated back: exact C4 equivariance, so the
  network cannot key on the orientation of the coast it trained on.

  PSEUDO-COAST VALIDATION: rows whose |f| lies between the 40 % and 60 % quantiles are held
  out. They select the epoch and the blend alpha in ALPHAS; alpha = 0 (ridge only) unless the
  CNN raises held-out R2 by MIN_GAIN.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
GEO_CAP = 1.5               # m/s, isotropic per-cell cap on geostrophic speed
F_MIN = 0.2                 # floor on |f_1e4|
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)
H_CLIP = 3.0                # clip on the velocity-scaled ssha anomaly
V_SCALE = 0.2               # m/s, input scale of the velocity channels
Y_SCALE = 0.1               # m/s, scale of the residual target
RES_CAP = 0.5               # m/s, cap on the CNN residual at inference
RIDGE = 1e-3
M = 6

CHUNK = 200_000
SUB_ROWS = 1_000_000        # rows of the strided training subsample
VAL_Q = (0.40, 0.60)        # |f| quantile block held out as a pseudo-coast
VAL_ROWS = 100_000
ALPHAS = (0.25, 0.5, 0.75, 1.0)
MIN_GAIN = 0.002
BATCH = 2048
PBATCH = 8192
LR = 2e-3
MAX_EP = 12

DX = (np.arange(NC) % K - K // 2).astype(np.float32)
DY = (np.arange(NC) // K - K // 2).astype(np.float32)
_c = K // 2
WIN3 = np.array([r * K + q for r in range(_c - 1, _c + 2) for q in range(_c - 1, _c + 2)])


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.array(X[:, i:i + NC], dtype=np.float32)


def _fs(X):
    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    return np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)


def _orient(X):
    """Stencil axis signs (xs, ys): +1 when dx runs east / dy runs north. From geostrophy:
    v ~ (g/f) h_x and u ~ -(g/f) h_y on rows with a complete inner 3x3."""
    h = _block(X, "ssha_filtered")
    gu = _block(X, "ugos_filtered")[:, NC // 2]
    gv = _block(X, "vgos_filtered")[:, NC // 2]
    ok = np.isfinite(h[:, WIN3]).all(1) & np.isfinite(gu) & np.isfinite(gv)
    if ok.sum() < 10:
        return 1.0, 1.0
    fs = _fs(X)[ok]
    h3 = h[ok][:, WIN3].astype(np.float64)
    hx = h3 @ DX[WIN3].astype(np.float64)
    hy = h3 @ DY[WIN3].astype(np.float64)
    xs = -1.0 if float((gv[ok] * hx / fs).sum()) < 0 else 1.0
    ys = -1.0 if float((-gu[ok] * hy / fs).sum()) < 0 else 1.0
    return xs, ys


def _build(X, xs, ys):
    """Return img (n, 4, 9, 9) canonical orientation, sc (n, 4) wind scalars, and (P, Q) the
    real / imaginary parts of the M ridge regressors."""
    n = len(X)
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(gu, gv), 1e-9)).astype(np.float32)
    gu *= s
    gv *= s
    okf = ok.astype(np.float32)
    fs = _fs(X)

    h = _block(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    mean = hz.sum(1) / np.maximum(hok.sum(1), 1)
    hs = (hz - mean[:, None]) * (G_OVER_DXF / fs).astype(np.float32)[:, None]
    hs = np.where(hok, np.clip(hs, -H_CLIP, H_CLIP), 0.0).astype(np.float32)

    img = np.stack([hs, gu / V_SCALE, gv / V_SCALE, okf], 1).reshape(n, 4, K, K)
    if ys < 0:
        img = img[:, :, ::-1, :]
    if xs < 0:
        img = img[:, :, :, ::-1]
    img = np.ascontiguousarray(np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu).astype(np.float64)
    cv = np.where(wok[:, c], wv[:, c], mwv).astype(np.float64)
    sp = np.hypot(cu, cv)
    e = 1.0 / np.sqrt(np.abs(fs))
    sc = np.column_stack([cu * 0.1, cv * 0.1, cu * e * 0.1, cv * e * 0.1])
    sc = np.nan_to_num(sc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    c9 = np.maximum(okf.sum(1), 1.0)
    m9u, m9v = gu.sum(1) / c9, gv.sum(1) / c9
    n3 = okf[:, WIN3].sum(1)
    d3 = np.maximum(n3, 1.0)
    m3u = np.where(n3 > 0, gu[:, WIN3].sum(1) / d3, m9u)
    m3v = np.where(n3 > 0, gv[:, WIN3].sum(1) / d3, m9v)
    P = np.column_stack([m9u, m3u, cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001])
    Q = np.column_stack([m9v, m3v, cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001])
    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return img, sc, P, Q


def _ridge(P, Q, Y):
    G = np.zeros((2 * M, 2 * M))
    b = np.zeros(2 * M)
    for c, (A, B) in enumerate(((P, -Q), (Q, P))):   # u = P.ar - Q.ai ; v = Q.ar + P.ai
        m = np.isfinite(Y[:, c])
        if not m.any():
            continue
        D = np.hstack([A[m], B[m]]).astype(np.float64)
        G += D.T @ D
        b += D.T @ Y[m, c].astype(np.float64)
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    return theta if np.all(np.isfinite(theta)) else None


def _lin(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    P, Q = P.astype(np.float64), Q.astype(np.float64)
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _r2(pred, Y):
    r = []
    for c in range(2):
        m = np.isfinite(Y[:, c])
        if m.sum() < 50:
            continue
        y = Y[m, c].astype(np.float64)
        st = float(((y - y.mean()) ** 2).sum())
        if st > 0:
            r.append(1.0 - float(((pred[m, c] - y) ** 2).sum()) / st)
    return float(np.mean(r)) if r else -np.inf


def _rv(u, v, k):
    """Rotate a vector by k quarter turns in the sense that matches torch.rot90 on a
    (y north, x east) image: one turn maps (u, v) -> (v, -u)."""
    k %= 4
    if k == 0:
        return u, v
    if k == 1:
        return v, -u
    if k == 2:
        return -u, -v
    return -v, u


def _rot(img, sc, k):
    if k % 4 == 0:
        return img, sc
    img = torch.rot90(img, k, dims=(2, 3))
    u, v = _rv(img[:, 1], img[:, 2], k)
    img = torch.stack([img[:, 0], u, v, img[:, 3]], 1)
    a, b = _rv(sc[:, 0], sc[:, 1], k)
    c, d = _rv(sc[:, 2], sc[:, 3], k)
    return img, torch.stack([a, b, c, d], 1)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(8, 32, 3), nn.GELU(),
            nn.Conv2d(32, 48, 3), nn.GELU(),
            nn.Conv2d(48, 64, 3), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(64 * 9, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.head[-1].weight)        # start at the ridge
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, sc):
        x = torch.cat([img, sc[:, :, None, None].expand(-1, -1, K, K)], 1)
        return self.head(self.conv(x).flatten(1))


def _predict_sym(model, img, sc, dev):
    """C4-symmetrised residual prediction in m/s for numpy inputs."""
    model.eval()
    out = np.zeros((len(img), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(img), PBATCH):
            xb = torch.from_numpy(img[i:i + PBATCH]).to(dev)
            sb = torch.from_numpy(sc[i:i + PBATCH]).to(dev)
            acc = 0.0
            for k in range(4):
                xr, sr = _rot(xb, sb, k)
                o = model(xr, sr)
                a, b = _rv(o[:, 0], o[:, 1], 4 - k)
                acc = acc + torch.stack([a, b], 1)
            out[i:i + PBATCH] = (acc / 4.0).float().cpu().numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0) * Y_SCALE


def _train_cnn(IMG, SC, RES, tr, va, dev, seed, max_epochs, left):
    """Train on rows `tr`, select the epoch on rows `va`. `left(per_row)` returns the seconds
    left for training. Returns (model, symmetrised residual prediction on va) or None."""
    g = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = _Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    T_img, T_sc, T_res = torch.from_numpy(IMG), torch.from_numpy(SC), torch.from_numpy(RES)
    tr_t = torch.from_numpy(tr)
    ntr = len(tr)
    v_img, v_sc, v_res = IMG[va], SC[va], RES[va] * Y_SCALE
    vm = np.isfinite(v_res)
    n_ep = max(1, min(int(max_epochs), MAX_EP))
    best, best_state, best_pred = np.inf, None, None
    t_start, rows_done, ep, stop = time.time(), 0, 0, False
    while ep < n_ep and not stop:
        for pg in opt.param_groups:
            pg["lr"] = LR * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ep / n_ep)))
        model.train()
        perm = torch.randperm(ntr, generator=g)
        for b in range(0, ntr, BATCH):
            per_row = (time.time() - t_start) / rows_done if rows_done else 2e-5
            if left(per_row) <= 0:
                stop = True
                break
            idx = tr_t[perm[b:b + BATCH]]
            xb, sb, rb = T_img[idx].to(dev), T_sc[idx].to(dev), T_res[idx].to(dev)
            k = int(rng.randint(4))
            xb, sb = _rot(xb, sb, k)
            ru, rw = _rv(rb[:, 0], rb[:, 1], k)
            rb = torch.stack([ru, rw], 1)
            m = torch.isfinite(rb)
            if not bool(m.any()):
                continue
            d = (model(xb, sb) - torch.nan_to_num(rb, nan=0.0)) * m
            loss = (d * d).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rows_done += len(idx)
        if rows_done == 0:
            break
        pv = np.clip(_predict_sym(model, v_img, v_sc, dev), -RES_CAP, RES_CAP)
        mse = float((((pv - np.where(vm, v_res, 0.0)) * vm) ** 2).sum() / max(vm.sum(), 1))
        if np.isfinite(mse) and mse < best:
            best, best_pred = mse, pv
            best_state = copy.deepcopy(model.state_dict())
        ep += 1
        if ep == 1 and not stop:                     # fit the cosine schedule to the time left
            ep_time = time.time() - t_start
            n_ep = max(1, min(n_ep, int(left(ep_time / max(rows_done, 1)) / max(ep_time, 1e-3)) + 1))
    if best_state is None:
        return None
    model.load_state_dict(best_state)
    return model, best_pred


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available() else "cpu")
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # ---- strided training subsample -> images, scalars, ridge regressors
    stride = max(1, -(-n // SUB_ROWS))
    span = CHUNK * stride
    starts = list(range(0, n, span))
    xs = ys = None
    Is, Ss, Ps, Qs, Ys, Fs = [], [], [], [], [], []
    rows = 0
    for a in starts[::2] + starts[1::2]:             # interleaved: an early stop spans the record
        if time.time() - t0 > 0.30 * budget:
            break
        Xc = np.asarray(X_train[a:a + span:stride])
        if xs is None:
            xs, ys = _orient(Xc)
        img, sc, P, Q = _build(Xc, xs, ys)
        Is.append(img)
        Ss.append(sc)
        Ps.append(P)
        Qs.append(Q)
        Ys.append(np.asarray(Y_train[a:a + span:stride], dtype=np.float32))
        Fs.append(np.abs(_fs(Xc)))
        rows += len(Xc)
    if not rows:
        return out
    rate = (time.time() - t0) / rows
    IMG, SC = np.concatenate(Is), np.concatenate(Ss)
    P, Q, Y, F = np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Fs)
    del Is, Ss, Ps, Qs, Ys, Fs

    # ---- pseudo-coast validation block
    lo, hi = np.quantile(F, VAL_Q)
    val = (F >= lo) & (F < hi)
    if val.sum() < 1000 or val.mean() > 0.5:
        val = np.random.RandomState(seed).rand(len(F)) < 0.15
    tr = np.nonzero(~val)[0]
    va = np.nonzero(val)[0]
    va = va[::max(1, len(va) // VAL_ROWS)]

    use_cnn = len(tr) >= 1000 and len(va) >= 200
    theta = _ridge(P[tr], Q[tr], Y[tr]) if use_cnn else _ridge(P, Q, Y)
    if theta is None:
        theta, use_cnn = _ridge(P, Q, Y), False
    if theta is None:
        return out

    model, alpha = None, 0.0
    if use_cnn:
        try:
            lin = _lin(P, Q, theta)
            RES = ((Y - lin) / Y_SCALE).astype(np.float32)

            def left(per_row):
                reserve = 1.5 * rate * nt + 4.0 * per_row * (nt + len(va)) + 10.0
                return t0 + 0.88 * budget - reserve - time.time()

            fit = _train_cnn(IMG, SC, RES, tr, va, dev, seed, int(params.get("max_epochs", MAX_EP)), left)
            if fit is not None:
                model, pv = fit
                base = _r2(lin[va], Y[va])
                best = base + MIN_GAIN
                for a in ALPHAS:
                    sc_a = _r2(lin[va] + a * pv, Y[va])
                    if sc_a > best:
                        best, alpha = sc_a, a
        except Exception:
            model, alpha = None, 0.0                 # any failure: ridge only
    del IMG, SC, P, Q, Y, F

    for i in range(0, nt, CHUNK):
        Xc = np.asarray(X_test[i:i + CHUNK])
        img, sc, Pt, Qt = _build(Xc, xs, ys)
        pred = _lin(Pt, Qt, theta)
        if model is not None and alpha > 0:
            try:
                pred = pred + alpha * np.clip(_predict_sym(model, img, sc, dev), -RES_CAP, RES_CAP)
            except Exception:
                pass
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
