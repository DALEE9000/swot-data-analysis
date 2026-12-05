"""SWOTxAI evolve candidate: varying-coefficient equivariant network over the steerable complex ridge (2026-12-04, wildcard).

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

PLUMBING (reused from gen017_03). Rotation-equivariant complex regressors z_k of the stencil
image, a complex ridge u + i v = sum_k a_k z_k with leave-one-latitude-band-out choice of
regressors / weighting / ridge, the row-level Mahalanobis extrapolation guard, and the ungated
test-support shrink. Regressors:

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)        [group "grad"]
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z), z the 5x5 mean velocity    [group "tensor"]
    16-18 : q9 z9, q5 z5, c9 z9 (Wiener coherence, coverage)                      [group "coh"]
    19-21 : d^2 conj(z9), d^2 conj(z3), d^2 conj(W), d the mean-current direction [group "aniso"]
    22-24 : T conj(z9), T conj(z3), T conj(W), T the group polarisation           [group "polar"]

NEW PREDICTIVE CORE: VARYING-COEFFICIENT NETWORK. The ridge gives each regressor one complex
gain for every row. Here a small multilayer perceptron reads N_INV rotation-invariant,
location-free scalars s of the row (speeds, wind speed, coherence, coverage, wind-to-current
and anomaly-to-current angles, vort/f, div/f; never f, mdt or position) and outputs a bounded
complex correction to the gain of every selected regressor:

    u + i v = sum_k (a_k + alpha tanh(delta_k(s))) z_k

The prediction stays rotation-equivariant (invariant gains times equivariant regressors). The
network is trained on the ridge residual with a zero-initialised last layer (it starts as the
ridge), on a strided row subsample with band-tempered sampling, early-stopped on whole held-out
latitude bands. alpha in ALPHAS is admitted only if it raises the held-out-band score by
MIN_GAIN over the pure ridge; otherwise alpha = 0 and the candidate is ridge + guard + support
shrink. The learned two-channel group shrink of the parent is dropped.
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
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
COH_WINDOWS = (9, 5)
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)
INV_DXF = 1.0 / (2000.0 * 1e-4)
RO_CLIP = 3.0
DIR_EPS = 0.02
CHUNK = 200_000

M0 = 22                     # regressors computed row by row in _features
M = 25                      # size of the regressor superset (M0 + the "polar" group)
SUBSETS = (
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
)
GROUPS = (
    ("grad", (10, 11, 12)),
    ("tensor", (13, 14, 15)),
    ("coh", (16, 17, 18)),
    ("aniso", (19, 20, 21)),
    ("polar", (22, 23, 24)),
)
MIN_GAIN = 0.002

POL_ANOM = 8
POL_SRC = (0, 2, 4)
POL_N0 = 50.0

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
N_MIN = 2000
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 400_000          # strided row subsample used by the guard and the network
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)
DEFAULT_Q = 0.99
MAHA_EPS = 1e-2

FINE = 0.0125
N_FINE = 128
N_MDT = 64
MDT_BIN = 0.1

SUPPORT_N = 500.0           # test rows in a 3x3 key neighbourhood needed for full amplitude

# Varying-coefficient network
N_INV = 13                  # rotation-invariant inputs
HIDDEN = 64
BATCH = 4096
STEPS_PER_EPOCH = 150
NET_EPOCHS = 25
PATIENCE = 4
LR = 2e-3
WD = 1e-3
ALPHAS = (0.25, 0.5, 1.0)
NET_TIME_FRAC = 0.2         # share of the budget the network may use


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
    """Return (P, Q): real / imaginary parts of the first M0 complex regressors."""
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
    fs = np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)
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
    k = INV_DXF / fs
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    sr = np.clip((ux - vy) * k, -RO_CLIP, RO_CLIP)
    si = np.clip((vx + uy) * k, -RO_CLIP, RO_CLIP)
    zu, zv = P[1], Q[1]
    Pt = [vort * zu, div * zu, sr * zu + si * zv]
    Qt = [vort * zv, div * zv, si * zu - sr * zv]

    e2 = gu * gu + gv * gv
    q9, cnt9 = _coherence(gu, gv, e2, okf, COH_WINDOWS[0])
    q5, _ = _coherence(gu, gv, e2, okf, COH_WINDOWS[1])
    c9 = cnt9 / float(NC)
    Pc = [q9 * P[0], q5 * P[1], c9 * P[0]]
    Qc = [q9 * Q[0], q5 * Q[1], c9 * Q[0]]

    mcu = P[0] - Pa[0]
    mcv = Q[0] - Qa[0]
    wgt = 1.0 / (mcu * mcu + mcv * mcv + DIR_EPS * DIR_EPS)
    dr = (mcu * mcu - mcv * mcv) * wgt
    di = 2.0 * mcu * mcv * wgt
    Pn = [dr * P[0] + di * Q[0], dr * P[2] + di * Q[2], (dr * cu + di * cv) * 0.01]
    Qn = [di * P[0] - dr * Q[0], di * P[2] - dr * Q[2], (di * cu - dr * cv) * 0.01]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q))


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _gkey(X):
    """Location-group key: fine latitude bin x mdt bin (a grouping key only, never a regressor)."""
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    fb = np.clip(f / FINE, 0, N_FINE - 1).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, N_MDT - 1).astype(np.int64)
    return fb * N_MDT + mb


def _polar_table(au, av, keys, n_rows):
    au = np.asarray(au, dtype=np.float64)
    av = np.asarray(av, dtype=np.float64)
    nk = N_FINE * N_MDT
    e = au * au + av * av
    sr = np.bincount(keys, weights=au * au - av * av, minlength=nk)
    si = np.bincount(keys, weights=2.0 * au * av, minlength=nk)
    se = np.bincount(keys, weights=e, minlength=nk)
    e0 = float(e.sum()) / max(float(n_rows), 1.0)
    den = se + POL_N0 * e0 + 1e-12
    return _clean(sr / den), _clean(si / den)


def _polar_fill(P, Q, keys, tab):
    tr, ti = tab[0][keys], tab[1][keys]
    for c, k in enumerate(POL_SRC):
        a = P[:, k].astype(np.float64)
        b = Q[:, k].astype(np.float64)
        P[:, M0 + c] = tr * a + ti * b
        Q[:, M0 + c] = ti * a - tr * b


def _support_scale(keys):
    cnt = np.bincount(keys, minlength=N_FINE * N_MDT).astype(np.float64).reshape(N_FINE, N_MDT)
    pad = np.pad(cnt, 1)
    nb = np.zeros_like(cnt)
    for a in range(3):
        for b in range(3):
            nb += pad[a:a + N_FINE, b:b + N_MDT]
    return np.minimum(1.0, nb.ravel()[keys] / SUPPORT_N)


def _accumulate(P, Q, g, Y, S):
    for h in np.unique(g):
        r = g == h
        Ph, Qh, Yh = P[r], Q[r], Y[r]
        for c, (A, B) in enumerate(((Ph, -Qh), (Qh, Ph))):
            m = np.isfinite(Yh[:, c])
            if not m.any():
                continue
            D = np.hstack([A[m], B[m]])
            y = Yh[m, c]
            S["G"][h, c] += D.T @ D
            S["b"][h, c] += D.T @ y
            S["n"][h, c] += m.sum()
            S["sy"][h, c] += y.sum()
            S["syy"][h, c] += (y * y).sum()


def _solve(S, W, lam, cols):
    j = np.array(list(cols) + [c + M for c in cols])
    G = np.einsum("gc,gcij->ij", W, S["G"])[np.ix_(j, j)]
    b = np.einsum("gc,gci->i", W, S["b"])[j]
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += lam * dg + 1e-12 * dg.max()
    sol = np.linalg.lstsq(G, b, rcond=None)[0]
    if not np.all(np.isfinite(sol)):
        return None
    theta = np.zeros(2 * M)
    theta[j] = sol
    return theta


def _predict(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _weights(S, sst, mode):
    has = S["n"] > 0
    if mode == "pooled":
        return has.astype(np.float64)
    good = has & (sst > 0)
    return np.where(good, np.minimum(1.0, S["n"] / N_MIN) / np.where(good, sst, 1.0), 0.0)


def _cv(S, sst, cols, folds, deadline):
    best = (-np.inf, MODES[0], RIDGES[0])
    for mode in MODES:
        W = _weights(S, sst, mode)
        for lam in RIDGES:
            if time.time() > deadline:
                return best
            scores = []
            for h in folds:
                W2 = W.copy()
                W2[h] = 0.0
                if W2.sum() <= 0:
                    continue
                theta = _solve(S, W2, lam, cols)
                if theta is None:
                    continue
                r2 = []
                for c in range(2):
                    if S["n"][h, c] < 50 or sst[h, c] <= 0:
                        continue
                    sse = S["syy"][h, c] - 2.0 * theta @ S["b"][h, c] + theta @ S["G"][h, c] @ theta
                    r2.append(1.0 - sse / sst[h, c])
                if r2:
                    scores.append(max(float(np.mean(r2)), -1.0))
            if len(scores) >= 3 and np.mean(scores) > best[0] + 1e-9:
                best = (float(np.mean(scores)), mode, lam)
    return best


def _select(S, sst, deadline):
    cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 3:
        return cols, mode, lam
    score = -np.inf
    for _, cand in SUBSETS:
        sc, md, lm = _cv(S, sst, cand, folds, deadline)
        if sc > score + 1e-9:
            score, cols, mode, lam = sc, cand, md, lm
    if not np.isfinite(score):
        return cols, mode, lam
    for _, extra in GROUPS:
        if time.time() > deadline:
            break
        cand = tuple(cols) + tuple(extra)
        sc, md, lm = _cv(S, sst, cand, folds, deadline)
        if sc > score + MIN_GAIN:
            score, cols, mode, lam = sc, cand, md, lm
    return cols, mode, lam


# ------------------------------------------------------------------------ extrapolation guard

def _hinv(G2, n, j):
    Gu, Gv = G2[0], G2[1]
    PP = Gu[:M, :M] + Gv[M:, M:]
    QQ = Gu[M:, M:] + Gv[:M, :M]
    PQ = -Gu[:M, M:] + Gv[M:, :M]
    H = ((PP + QQ) + 1j * (PQ.T - PQ))[np.ix_(j, j)] / max(float(n), 1.0)
    dg = np.real(np.diag(H)).copy()
    if not np.all(np.isfinite(dg)) or dg.max() <= 0:
        return None
    H[np.diag_indices_from(H)] += MAHA_EPS * dg + 1e-12 * dg.max()
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    return Hi if np.all(np.isfinite(Hi)) else None


def _d2(P, Q, j, Hi):
    Z = P[:, j].astype(np.float64) + 1j * Q[:, j].astype(np.float64)
    return np.maximum(np.real(((Z.conj() @ Hi) * Z).sum(1)), 0.0)


def _shrink(d2, tau):
    return np.minimum(1.0, np.sqrt(tau / np.maximum(d2, 1e-12)))


def _fold_setup(S, W, sub, cols, lam, h, j):
    P, Q, Y, g = sub
    rows = g == h
    if rows.sum() < 100 or (~rows).sum() < 1000:
        return None
    W2 = W.copy()
    W2[h] = 0.0
    if W2.sum() <= 0:
        return None
    theta = _solve(S, W2, lam, cols)
    keep = np.ones(NG, dtype=bool)
    keep[h] = False
    Hi = _hinv(S["G"][keep].sum(0), S["n"][keep].sum(), j)
    if theta is None or Hi is None:
        return None
    d2 = _d2(P, Q, j, Hi)
    Ph, Qh = P[rows].astype(np.float64), Q[rows].astype(np.float64)
    Yh = Y[rows].astype(np.float64)
    pred = _predict(Ph, Qh, theta)
    comps = []
    for c in range(2):
        m = np.isfinite(Yh[:, c])
        if m.sum() < 50:
            continue
        y = Yh[m, c]
        st = float(((y - y.mean()) ** 2).sum())
        if st > 0:
            comps.append((m, y, st, c))
    if not comps:
        return None
    return rows, d2, pred, comps


def _guard(S, sst, sub, cols, mode, lam, deadline):
    """Row guard: choose the d2 quantile by leave-one-band-out on the subsample; returns
    (Hinv, tau) or None when no guard is best."""
    P, Q, Y, g = sub
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    W = _weights(S, sst, mode)
    scores = [[] for _ in range(len(QUANTS) + 1)]     # index 0 = no guard
    for h in folds:
        if time.time() > deadline:
            break
        fs = _fold_setup(S, W, sub, cols, lam, h, j)
        if fs is None:
            continue
        rows, d2, pred, comps = fs
        taus = [np.inf] + list(np.quantile(d2[~rows], QUANTS))
        d2h = d2[rows]
        for k, tau in enumerate(taus):
            s = _shrink(d2h, tau)
            r2 = [1.0 - float(((pred[m, c] * s[m] - y) ** 2).sum()) / st for m, y, st, c in comps]
            scores[k].append(max(float(np.mean(r2)), -1.0))

    if len(scores[0]) >= 3:
        means = [float(np.mean(s)) for s in scores]
        best = 0
        for k in range(1, len(means)):
            if means[k] > means[best] + 1e-9:
                best = k
        if best == 0:
            return None
        q = QUANTS[best - 1]
    else:
        q = DEFAULT_Q
    Hi = _hinv(S["G"].sum(0), S["n"].sum(), j)
    if Hi is None:
        return None
    tau = float(np.quantile(_d2(P, Q, j, Hi), q))
    if not np.isfinite(tau) or tau <= 0:
        return None
    return Hi, tau


# ------------------------------------------------------------ varying-coefficient network

def _invariants(P, Q):
    """N_INV rotation-invariant, location-free scalars per row from the stored regressors.
    Fixed scalings (no data statistics), clipped to [-3, 3]."""
    P = np.asarray(P, dtype=np.float32)
    Q = np.asarray(Q, dtype=np.float32)

    def mag(k):
        return np.hypot(P[:, k], Q[:, k])

    def angle(a, b):
        # cos and sin of the angle from regressor a to regressor b: conj(z_a) z_b / (|z_a||z_b|)
        den = mag(a) * mag(b) + 1e-6
        return ((P[:, a] * P[:, b] + Q[:, a] * Q[:, b]) / den,
                (P[:, a] * Q[:, b] - Q[:, a] * P[:, b]) / den)

    def ratio(k, ref):
        # real scalar s with z_k = s z_ref
        return (P[:, k] * P[:, ref] + Q[:, k] * Q[:, ref]) / (P[:, ref] ** 2 + Q[:, ref] ** 2 + 1e-9)

    z9 = mag(0)
    cw, sw = angle(0, 4)
    ca, sa = angle(0, 8)
    A = np.column_stack([
        z9 / 0.3, mag(2) / 0.3, mag(4) * 10.0, mag(8) / 0.3, mag(10) / 0.3,
        np.clip(mag(16) / (z9 + 1e-6), 0.0, 1.0), np.clip(mag(18) / (z9 + 1e-6), 0.0, 1.0),
        cw, sw, ca, sa, ratio(13, 1), ratio(14, 1),
    ])
    return np.clip(_clean(A), -3.0, 3.0).astype(np.float32)


def _make_net(nj):
    net = nn.Sequential(nn.Linear(N_INV, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
                        nn.Linear(HIDDEN, 2 * nj))
    nn.init.zeros_(net[-1].weight)       # starts exactly as the ridge
    nn.init.zeros_(net[-1].bias)
    return net


def _delta(net, A, Zp, Zq):
    """sum_k tanh(delta_k(s)) z_k as (du, dv)."""
    o = torch.tanh(net(A))
    k = Zp.shape[1]
    dr, di = o[:, :k], o[:, k:]
    return torch.stack([(dr * Zp - di * Zq).sum(1), (dr * Zq + di * Zp).sum(1)], dim=1)


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1."""
    sc = []
    for h in bands:
        r = g == h
        r2 = []
        for c in range(2):
            m = r & np.isfinite(Y[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[m, c] - y) ** 2).sum()) / st)
        if r2:
            sc.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(sc)) if sc else -np.inf


def _fit_net(sub, theta, j, S, sst, seed, device, max_epochs, deadline):
    """Train the gain-correction network on the ridge residual; returns (net, alpha, device) or
    None when no alpha beats the ridge on the held-out latitude bands by MIN_GAIN."""
    P, Q, Y, g = sub
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 4:
        return None
    val_b = folds[1::3]
    isval = np.isin(g, val_b)
    Y = Y.astype(np.float64)
    fin = np.isfinite(Y)
    base = _predict(P.astype(np.float64), Q.astype(np.float64), theta)
    # Band-tempered sampling weight: 1 / (band variance * sqrt(band rows)), a compromise
    # between pooled (big coasts dominate) and balanced (tiny bands memorised).
    nb = S["n"]
    var = sst / np.maximum(nb, 1.0)
    okb = (nb >= 50) & (var > 0)
    wb = np.where(okb, 1.0 / (np.where(okb, var, 1.0) * np.sqrt(np.maximum(nb, 1.0))), 0.0)
    wrow = (wb[g] * fin).sum(1)
    wrow[isval] = 0.0
    vi = np.nonzero(isval)[0]
    if not (np.isfinite(wrow).all() and wrow.sum() > 0) or len(vi) < 200 or (wrow > 0).sum() < 2000:
        return None

    torch.manual_seed(seed)
    dev = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    tA = torch.from_numpy(_invariants(P, Q)).to(dev)
    tP = torch.from_numpy(np.ascontiguousarray(P[:, j], dtype=np.float32)).to(dev)
    tQ = torch.from_numpy(np.ascontiguousarray(Q[:, j], dtype=np.float32)).to(dev)
    tR = torch.from_numpy(np.where(fin, Y - base, 0.0).astype(np.float32)).to(dev)
    tF = torch.from_numpy(fin.astype(np.float32)).to(dev)
    tw = torch.from_numpy(wrow / wrow.sum()).double()
    tvi = torch.from_numpy(vi).to(dev)
    Yv, Bv, gv = Y[vi], base[vi], g[vi]

    net = _make_net(len(j)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed)

    def val_delta():
        net.eval()
        with torch.no_grad():
            d = _delta(net, tA[tvi], tP[tvi], tQ[tvi]).double().cpu().numpy()
        net.train()
        return _clean(d)

    s0 = _band_score(Bv, Yv, gv, val_b)
    if not np.isfinite(s0):
        return None
    best_sc, best_state, bad = -np.inf, None, 0
    for _ in range(max(1, min(int(max_epochs), NET_EPOCHS))):
        if time.time() > deadline:
            break
        for step in range(STEPS_PER_EPOCH):
            if step % 50 == 0 and time.time() > deadline:
                break
            bi = torch.multinomial(tw, BATCH, replacement=True, generator=gen).to(dev)
            pred = _delta(net, tA[bi], tP[bi], tQ[bi])
            loss = (tF[bi] * (pred - tR[bi]) ** 2).sum() / tF[bi].sum().clamp(min=1.0)
            if not torch.isfinite(loss):
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sc = _band_score(Bv + val_delta(), Yv, gv, val_b)
        if sc > best_sc + 1e-6:
            best_sc, best_state, bad = sc, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is None:
        return None
    net.load_state_dict(best_state)
    D = val_delta()
    alpha, top = 0.0, s0 + MIN_GAIN
    for a in ALPHAS:
        sc = _band_score(Bv + a * D, Yv, gv, val_b)
        if sc >= top:
            alpha, top = a, sc
    if alpha <= 0.0:
        return None
    net.eval()
    return net, alpha, dev


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    stride = max(1, n // SUB_ROWS)
    PA = np.zeros((n, M), dtype=np.float32)
    QA = np.zeros((n, M), dtype=np.float32)
    KA = np.zeros(n, dtype=np.int64)
    GA = np.zeros(n, dtype=np.int64)
    done = []
    xs = ys = None
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.55 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        if xs is None:
            P, Q = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q = _features(Xc, xs, ys)
        else:
            P, Q = _features(Xc, xs, ys)
        j1 = i + len(Xc)
        PA[i:j1, :M0] = P
        QA[i:j1, :M0] = Q
        KA[i:j1] = _gkey(Xc)
        GA[i:j1] = _bands(Xc)
        done.append(i)
    if xs is None:
        xs = ys = 1.0
    rows = sum(min(CHUNK, n - i) for i in done)

    if done:
        try:
            _polar_fill(PA, QA, KA, _polar_table(PA[:, POL_ANOM], QA[:, POL_ANOM], KA, rows))
        except Exception:
            PA[:, M0:] = 0.0
            QA[:, M0:] = 0.0
    sub_idx = []
    for i in done:
        j1 = min(i + CHUNK, n)
        Yc = np.asarray(Y_train[i:j1], dtype=np.float64)
        _accumulate(PA[i:j1].astype(np.float64), QA[i:j1].astype(np.float64), GA[i:j1], Yc, S)
        sub_idx.append(np.arange(i, j1, stride))
    rate = (time.time() - t0) / max(rows, 1)
    deadline = t0 + 0.90 * budget - (1.3 * rate * len(X_test) + 5.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)
    cols, mode, lam = _select(S, sst, deadline)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    j = np.array(list(cols))
    guard = None          # (Hinv, tau)
    netpack = None        # (net, alpha, device)
    sub = None
    try:
        if done and time.time() < deadline:
            idx = np.concatenate(sub_idx)
            sub = (PA[idx], QA[idx], np.asarray(Y_train[idx], dtype=np.float32), GA[idx])
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None
    del PA, QA, KA, GA, sub_idx
    try:
        if sub is not None and time.time() < deadline:
            net_deadline = min(deadline, time.time() + NET_TIME_FRAC * budget)
            netpack = _fit_net(sub, theta, j, S, sst, seed, str(params.get("device", "cpu")),
                               int(params.get("max_epochs", NET_EPOCHS)), net_deadline)
    except Exception:
        netpack = None                                            # any failure: pure ridge
    del sub

    nt = len(X_test)
    PT = np.zeros((nt, M), dtype=np.float32)
    QT = np.zeros((nt, M), dtype=np.float32)
    keyt = np.zeros(nt, dtype=np.int64)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        PT[i:i + len(Xc), :M0] = P
        QT[i:i + len(Xc), :M0] = Q
        keyt[i:i + len(Xc)] = _gkey(Xc)
    if nt > 0:
        try:
            _polar_fill(PT, QT, keyt, _polar_table(PT[:, POL_ANOM], QT[:, POL_ANOM], keyt, nt))
        except Exception:
            PT[:, M0:] = 0.0
            QT[:, M0:] = 0.0

    for i in range(0, nt, CHUNK):
        P32, Q32 = PT[i:i + CHUNK], QT[i:i + CHUNK]
        P = P32.astype(np.float64)
        Q = Q32.astype(np.float64)
        pred = _predict(P, Q, theta)
        if netpack is not None:
            try:
                net, alpha, dev = netpack
                with torch.no_grad():
                    d = _delta(net, torch.from_numpy(_invariants(P32, Q32)).to(dev),
                               torch.from_numpy(np.ascontiguousarray(P32[:, j])).to(dev),
                               torch.from_numpy(np.ascontiguousarray(Q32[:, j])).to(dev))
                d = d.double().cpu().numpy()
                if np.all(np.isfinite(d)):
                    pred = pred + alpha * d
            except Exception:
                pass
        if guard is not None:
            s = _shrink(_d2(P, Q, j, guard[0]), guard[1])
            if np.all(np.isfinite(s)):
                pred = pred * s[:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    del PT, QT

    # Test-support shrink (ungated): thinly sampled patches of coast are pulled toward zero.
    if nt > 0:
        try:
            s = _support_scale(keyt)
            if np.all(np.isfinite(s)):
                out *= s[:, None].astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
