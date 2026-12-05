"""SWOTxAI evolve candidate: rotation-equivariant varying-coefficient network (gated complex gains) on a complex-ridge base (2026-12-04, wildcard).

CONTRACT - the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d); may contain NaN (stencil padding at swath edges, missing SWOT).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid component.
  X_test  : float32 (n_test, d).
  params  : dict with seed (int), device ("cuda"/"cpu"), max_epochs (int), time_budget_s (float).
            The harness kills the process at time_budget_s / 0.9 seconds: every loop checks
            time.time() against params["time_budget_s"] and stops early.
  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports: numpy, torch, math,
random, time, copy, typing, dataclasses, collections, itertools, functools, warnings, sklearn,
scipy. No file, network, or OS access.

INPUT LAYOUT. Columns are FEATURES x (9 x 9) stencil cells, feature-major, cells row-major
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4.

THIS CANDIDATE. The prediction is always a sum of complex gains times rotation-equivariant
vectors,

    u + i v = sum_k (a_k + alpha * d_k(s)) z_k,

  z_k (KR = 13): total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped); 10 m wind
       W and |W| W; Ekman-scaled W / sqrt(|f|) and |W| W / sqrt(|f|); geostrophic anomaly over
       9x9 and 3x3; i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3.
  a_k : global complex gains from a closed-form, variance-weighted complex ridge.
  d_k(s) : bounded complex gain corrections from a small MLP that reads ONLY rotation-invariant
       scalars s (NS = 13): |z9|, |z3|, |z9 - z3|, |W|, |anomaly9|, coherence of the 9x9 and 5x5
       windows, valid-cell fraction, vort/f, div/f, |strain|/f, cos and sin of the angle from
       the wind to the 9x9 current. No mdt, no f, no location key enters the gate, and the output
       has no additive offset, so the network cannot memorise a coast's mean current.

The MLP is trained on the ridge residual of the training latitude bands (loss weighted by the
inverse target variance of each band, so it tracks R2), its last layer starts at zero, and it is
selected by epoch and blend alpha in {0.5, 1} on held-out latitude bands. If it does not beat the
ridge there by MIN_GAIN, alpha = 0 and the prediction is the plain ridge.

Kept from the parent: the stencil featurisation, the axis-orientation check, and the ungated
test-support shrink (predictions of thinly sampled test patches are pulled toward zero).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
GEO_CAP = 1.5
F_MIN = 0.2
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)
INV_DXF = 1.0 / (2000.0 * 1e-4)
RO_CLIP = 3.0
CHUNK = 200_000

KR = 13                     # complex regressors
NS = 13                     # rotation-invariant gate inputs
BIN = 0.05                  # latitude band width in f_1e4 units
NG = 32
N_MIN = 2000                # rows a band needs to count as a validation candidate
RIDGE = 1e-2                # relative ridge of the base
MIN_GAIN = 0.002            # held-out-band gain the network must show to be admitted
S_CLIP = 4.0                # clip on standardised gate inputs
HID = 64
BATCH = 16384
MAX_EPOCHS = 10
PATIENCE = 3
LR = 2e-3
WD = 1e-2
VAL_ROWS = 500_000
ALPHAS = (0.5, 1.0)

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
DX = (np.arange(NC) % K - K // 2).astype(np.float64)
DY = (np.arange(NC) // K - K // 2).astype(np.float64)
R2 = DX * DX + DY * DY
MASK = {}
for _w in WINDOWS:
    _m = np.zeros(NC)
    _m[WIN_IDX[_w]] = 1.0
    MASK[_w] = _m


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _cap(a, b):
    s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(a, b), 1e-9))
    return a * s, b * s


def _multiscale(X, name_u, name_v, windows):
    gu, gv = _block(X, name_u), _block(X, name_v)
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    P, Q = [], []
    prev_u = np.zeros(len(X))
    prev_v = np.zeros(len(X))
    for w in windows:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, gu[:, idx].sum(1) / d, prev_u)
        mv = np.where(have, gv[:, idx].sum(1) / d, prev_v)
        prev_u, prev_v = mu, mv
        cu, cv = _cap(mu, mv)
        P.append(cu)
        Q.append(cv)
    return P, Q, gu, gv, ok.astype(np.float64)


def _grad(v, okf, w, xs, ys):
    m = MASK[w]
    cnt = okf @ m
    mean = (v @ m) / np.maximum(cnt, 1.0)
    norm = 0.5 * (okf @ (R2 * m))
    good = (cnt >= 3) & (norm > 0)
    inv = np.where(good, 1.0 / np.where(good, norm, 1.0), 0.0)
    gx = xs * (v @ (DX * m) - mean * (okf @ (DX * m))) * inv
    gy = ys * (v @ (DY * m) - mean * (okf @ (DY * m))) * inv
    return gx, gy


def _coherence(gu, gv, e2, okf, w):
    m = MASK[w]
    cnt = okf @ m
    d = np.maximum(cnt, 1.0)
    mu = (gu @ m) / d
    mv = (gv @ m) / d
    m2 = mu * mu + mv * mv
    var = np.maximum((e2 @ m) / d - m2, 0.0)
    q = np.where(cnt >= 3, m2 / (m2 + var + 1e-8), 0.0)
    return np.clip(q, 0.0, 1.0), cnt


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _features(X, xs=1.0, ys=1.0):
    """Return (P, Q, S): real / imaginary parts of the KR complex regressors (float32) and the
    NS rotation-invariant gate inputs (float32, unstandardised)."""
    P, Q, gu, gv, okf = _multiscale(X, "ugos_filtered", "vgos_filtered", WINDOWS)

    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)

    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    sgn = np.where(f < 0, -1.0, 1.0)
    fs = sgn * np.maximum(np.abs(f), F_MIN)
    e = 1.0 / np.sqrt(np.abs(fs))

    Pa, Qa, _, _, _ = _multiscale(X, "ugosa_filtered", "vgosa_filtered", ANOM_WINDOWS)

    h = _block(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    hokf = hok.astype(np.float64)
    Pg, Qg = [], []
    for w in GRAD_WINDOWS:
        hx, hy = _grad(hz, hokf, w, xs, ys)
        a, b = _cap(-G_OVER_DXF * hy / fs, G_OVER_DXF * hx / fs)
        Pg.append(a)
        Qg.append(b)

    ux, uy = _grad(gu, okf, 5, xs, ys)
    vx, vy = _grad(gv, okf, 5, xs, ys)
    k = INV_DXF / fs                                   # carries sign(f): vort/f, not vort/|f|
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    strain = np.clip(np.hypot(ux - vy, vx + uy) * np.abs(k), 0.0, RO_CLIP)

    e2 = gu * gu + gv * gv
    q9, cnt9 = _coherence(gu, gv, e2, okf, 9)
    q5, _ = _coherence(gu, gv, e2, okf, 5)

    a9 = np.hypot(P[0], Q[0])
    den = sp * a9 + 1e-4
    S = [a9, np.hypot(P[2], Q[2]), np.hypot(P[0] - P[2], Q[0] - Q[2]), sp * 0.1,
         np.hypot(Pa[0], Qa[0]), q9, q5, cnt9 / float(NC), vort, div, strain,
         (cu * P[0] + cv * Q[0]) / den, sgn * (cu * Q[0] - cv * P[0]) / den]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg
    return (_clean(np.column_stack(P)).astype(np.float32), _clean(np.column_stack(Q)).astype(np.float32),
            _clean(np.column_stack(S)).astype(np.float32))


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _gkey(X):
    """Location key (fine latitude bin x mdt bin), used only by the test-support shrink."""
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    fb = np.clip(f / FINE, 0, N_FINE - 1).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, N_MDT - 1).astype(np.int64)
    return fb * N_MDT + mb


def _support_scale(keys):
    cnt = np.bincount(keys, minlength=N_FINE * N_MDT).astype(np.float64).reshape(N_FINE, N_MDT)
    pad = np.pad(cnt, 1)
    nb = np.zeros_like(cnt)
    for a in range(3):
        for b in range(3):
            nb += pad[a:a + N_FINE, b:b + N_MDT]
    return np.minimum(1.0, nb.ravel()[keys] / SUPPORT_N)


def _row_weights(Y, g, rows):
    """Per row and component, about 1 / (target variance of the row's latitude band), clipped
    to a factor 4 either side of the median band; zero where the target is invalid."""
    Wt = np.zeros(Y.shape, dtype=np.float32)
    for c in range(2):
        m = np.isfinite(Y[:, c]) & rows
        if not m.any():
            continue
        y = Y[m, c].astype(np.float64)
        cnt = np.bincount(g[m], minlength=NG).astype(np.float64)
        sy = np.bincount(g[m], weights=y, minlength=NG)
        syy = np.bincount(g[m], weights=y * y, minlength=NG)
        d = np.maximum(cnt, 1.0)
        var = syy / d - (sy / d) ** 2
        ok = (cnt >= 50) & (var > 0)
        if not ok.any():
            Wt[m, c] = 1.0
            continue
        med = float(np.median(var[ok]))
        wb = np.where(ok, np.clip(med / np.where(ok, var, 1.0), 0.25, 4.0), 1.0) / med
        Wt[m, c] = wb[g[m]]
    return Wt


def _ridge(P, Q, Y, Wt, sel, lam):
    """Weighted complex ridge on the rows where sel is True; theta = [Re a, Im a]."""
    G = np.zeros((2 * KR, 2 * KR))
    b = np.zeros(2 * KR)
    for i in range(0, len(P), 500_000):
        m = sel[i:i + 500_000]
        if not m.any():
            continue
        p = P[i:i + 500_000][m].astype(np.float64)
        q = Q[i:i + 500_000][m].astype(np.float64)
        y = np.nan_to_num(Y[i:i + 500_000][m].astype(np.float64))
        w = Wt[i:i + 500_000][m].astype(np.float64)
        # u = P.ar - Q.ai ; v = Q.ar + P.ai
        for c, (A, B) in enumerate(((p, -q), (q, p))):
            D = np.hstack([A, B])
            Dw = D * w[:, c:c + 1]
            G += Dw.T @ D
            b += Dw.T @ y[:, c]
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += lam * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    return theta if np.all(np.isfinite(theta)) else None


def _predict(P, Q, theta):
    ar, ai = theta[:KR], theta[KR:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (as the harness floors)."""
    out = []
    for h in bands:
        r = g == h
        r2 = []
        for c in range(2):
            m = r & np.isfinite(Y[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c].astype(np.float64)
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[m, c] - y) ** 2).sum()) / st)
        if r2:
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


class _Gate(nn.Module):
    """Invariants -> bounded complex gain corrections; output = sum_k d_k z_k (no offset)."""

    def __init__(self, dmax):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NS, HID), nn.SiLU(), nn.Linear(HID, HID), nn.SiLU(),
                                 nn.Linear(HID, 2 * KR))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.dmax = float(dmax)

    def forward(self, s, p, q):
        d = self.dmax * torch.tanh(self.net(s))
        dr, di = d[:, :KR], d[:, KR:]
        return torch.stack([(p * dr - q * di).sum(1), (q * dr + p * di).sum(1)], 1)


def _delta(net, S, P, Q, dev):
    out = np.zeros((len(S), 2), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(S), 262144):
            sl = slice(i, i + 262144)
            out[sl] = net(torch.from_numpy(np.ascontiguousarray(S[sl])).to(dev),
                          torch.from_numpy(np.ascontiguousarray(P[sl])).to(dev),
                          torch.from_numpy(np.ascontiguousarray(Q[sl])).to(dev)).float().cpu().numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _train_gate(PA, QA, SA, YA, GA, Wt, tr_rows, va_rows, val_bands, a0, params, deadline):
    """Train the gate on the ridge residual of the training bands; return (net, alpha) or None
    when it does not beat the ridge on the held-out bands."""
    seed = int(params.get("seed", 0))
    dev = torch.device(params.get("device", "cpu") if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(seed)

    vi = np.nonzero(va_rows)[0]
    vi = vi[::max(1, len(vi) // VAL_ROWS)]
    Pv, Qv, Sv, Yv, gv = PA[vi], QA[vi], SA[vi], YA[vi], GA[vi]
    base_v = _predict(Pv, Qv, a0)
    score0 = _score(base_v, Yv, gv, val_bands)
    if not np.isfinite(score0):
        return None

    ti = np.nonzero(tr_rows)[0]
    if len(ti) < 10 * BATCH // 4:
        return None
    R = np.zeros((len(ti), 2), dtype=np.float32)        # ridge residual of the training rows
    for i in range(0, len(ti), 500_000):
        r = ti[i:i + 500_000]
        R[i:i + 500_000] = np.nan_to_num(YA[r] - _predict(PA[r], QA[r], a0)).astype(np.float32)
    tP, tQ, tS = torch.from_numpy(PA), torch.from_numpy(QA), torch.from_numpy(SA)
    tW, tR = torch.from_numpy(Wt), torch.from_numpy(R)
    tti = torch.from_numpy(ti)

    net = _Gate(2.0 * float(np.abs(a0).max()) + 1e-6).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    n_ep = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
    steps = max(1, len(ti) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=n_ep * steps, pct_start=0.1)
    best = (score0 + MIN_GAIN, 0.0, None)
    bad = 0
    for _ in range(n_ep):
        net.train()
        perm = torch.randperm(len(ti), generator=gen)
        stop = False
        for s in range(steps):
            if s % 20 == 0 and time.time() > deadline:
                stop = True
                break
            loc = perm[s * BATCH:(s + 1) * BATCH]
            idx = tti[loc]
            w = tW[idx].to(dev)
            out = net(tS[idx].to(dev), tP[idx].to(dev), tQ[idx].to(dev))
            loss = (w * (out - tR[loc].to(dev)) ** 2).sum() / w.sum().clamp_min(1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        dv = _delta(net, Sv, Pv, Qv, dev)
        improved = False
        for alpha in ALPHAS:
            sc = _score(base_v + alpha * dv, Yv, gv, val_bands)
            if np.isfinite(sc) and sc > best[0]:
                best = (sc, alpha, copy.deepcopy(net.state_dict()))
                improved = True
        bad = 0 if improved else bad + 1
        if stop or bad >= PATIENCE or time.time() > deadline:
            break
    if best[2] is None:
        return None
    net.load_state_dict(best[2])
    return net, best[1], dev


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    PA = np.zeros((n, KR), dtype=np.float32)
    QA = np.zeros((n, KR), dtype=np.float32)
    SA = np.zeros((n, NS), dtype=np.float32)
    GA = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    xs = ys = None
    starts = list(range(0, n, CHUNK))
    # Interleaved chunk order: an early stop on the time budget still spans the whole record.
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.45 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        if xs is None:
            # Axis orientation: the 3x3 ssha-gradient velocity (regressor 12) must correlate
            # positively with the 3x3 geostrophic anomaly (regressor 9).
            P, Q, S = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q, S = _features(Xc, xs, ys)
        else:
            P, Q, S = _features(Xc, xs, ys)
        j1 = i + len(Xc)
        PA[i:j1], QA[i:j1], SA[i:j1] = P, Q, S
        GA[i:j1] = _bands(Xc)
        done[i:j1] = True
    if xs is None:
        return out
    rows = int(done.sum())
    rate = (time.time() - t0) / max(rows, 1)
    deadline = t0 + 0.85 * budget - (1.4 * rate * nt + 10.0)

    # Scale each complex regressor to unit rms and standardise the gate inputs.
    sc = np.ones(KR)
    for k in range(KR):
        p, q = PA[:, k].astype(np.float64), QA[:, k].astype(np.float64)
        sc[k] = np.sqrt((p @ p + q @ q) / max(rows, 1))
    sc = np.where(sc > 1e-9, sc, 1.0).astype(np.float32)
    PA /= sc
    QA /= sc
    sub = SA[done][::max(1, rows // 500_000)].astype(np.float64)
    mu = sub.mean(0).astype(np.float32)
    sd = np.maximum(sub.std(0), 1e-6).astype(np.float32)
    del sub
    SA -= mu
    SA /= sd
    np.clip(SA, -S_CLIP, S_CLIP, out=SA)
    SA[~done] = 0.0

    YA = np.asarray(Y_train, dtype=np.float32)
    Wt = _row_weights(YA, GA, done)
    theta = _ridge(PA, QA, YA, Wt, done, RIDGE)
    if theta is None:
        return out

    gate = None
    try:
        cnt = np.bincount(GA[done], minlength=NG)
        pop = [h for h in range(NG) if cnt[h] >= N_MIN]
        val_bands = pop[1::3]
        if len(pop) >= 4 and len(val_bands) >= 1 and time.time() < deadline:
            va_rows = done & np.isin(GA, val_bands)
            tr_rows = done & ~va_rows
            a0 = _ridge(PA, QA, YA, Wt, tr_rows, RIDGE)
            if a0 is not None:
                gate = _train_gate(PA, QA, SA, YA, GA, Wt, tr_rows, va_rows, val_bands, a0, params, deadline)
    except Exception:
        gate = None                                    # any failure: plain ridge
    del PA, QA, SA, GA, Wt

    keyt = np.zeros(nt, dtype=np.int64)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q, S = _features(Xc, xs, ys)
        P /= sc
        Q /= sc
        pred = _predict(P, Q, theta)
        if gate is not None:
            try:
                S = np.clip((S - mu) / sd, -S_CLIP, S_CLIP).astype(np.float32)
                pred = pred + gate[1] * _delta(gate[0], S, P, Q, gate[2])
            except Exception:
                pass
        out[i:i + len(Xc)] = pred.astype(np.float32)
        keyt[i:i + len(Xc)] = _gkey(Xc)

    # Test-support shrink (ungated, kept from the parent): thin patches are pulled toward zero.
    if nt > 0:
        try:
            s = _support_scale(keyt)
            if np.all(np.isfinite(s)):
                out *= s[:, None].astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
