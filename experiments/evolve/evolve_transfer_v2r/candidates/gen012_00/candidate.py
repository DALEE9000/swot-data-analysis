"""SWOTxAI evolve candidate: equivariant varying-coefficient complex ridge (hypernetwork gains) (2026-12-03).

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

PLUMBING KEPT FROM THE PARENT (gen010_01). A complex ridge (closed form, leave-one-latitude-
band-out choice of regressors, weighting mode and ridge)

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

over ROTATION-EQUIVARIANT moments of the stencil image:

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)        [group "grad"]
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z), z the 5x5 mean velocity    [group "tensor"]
    16-18 : q9 z9, q5 z5, c9 z9 (Wiener coherence q, coverage c)                  [group "coh"]
    19-21 : d^2 conj(z9), d^2 conj(z3), d^2 conj(W), d the mean-current direction [group "aniso"]

plus the row-level extrapolation guard s = min(1, sqrt(tau / d2)), d2 = z^H H^-1 z.
The parent's two-channel group shrink is dropped (it was tuned to ridge-only predictions).

NEW PREDICTIVE CORE: VARYING-COEFFICIENT GAINS. A small MLP reads NS = 20 ROTATION-INVARIANT
scalars s of the row (window speeds, wind speed, 9x9 coherence and coverage, vort/f, div/f,
strain/f, cos/sin of the angles wind-flow, anomaly-flow, ssha-gradient-flow) and outputs a
complex correction to every selected ridge gain:

    u + i v = sum_k (a_k + alpha * delta_k(s)) z_k

The output stays rotation-equivariant by construction; the gate sees no mdt, no latitude and
no absolute direction, so it cannot key on location. The last layer starts at zero (training
starts exactly at the ridge). Loss: masked MSE on the ridge residual, rows weighted by the
inverse target variance of their latitude band (R2 is variance-normalised). Every third
latitude band is held out: it picks the epoch and the blend alpha in {0.25, 0.5, 0.75, 1} by
the mean floored band R2, and the correction is admitted only if it gains MIN_GAIN over the
ridge (alpha = 0) there.
"""
import time

import torch  # before any numpy BLAS use (conda DLL order)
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

M = 22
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
)
MIN_GAIN = 0.002

BIN = 0.05
NG = 32
N_MIN = 2000
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 800_000          # strided row subsample: tunes the guard and trains the gain network
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)
DEFAULT_Q = 0.99
MAHA_EPS = 1e-2

# Gain network
NS = 20                     # number of rotation-invariant gate inputs
HIDDEN = 48
NET_EPOCHS = 12
BATCH = 4096
LR = 2e-3
WEIGHT_DECAY = 1e-4
ALPHAS = (0.25, 0.5, 0.75, 1.0)
INV_EPS = 1e-3              # m/s floor in the invariant ratios
STAT_CLIP = 5.0             # clip on the standardised gate inputs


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
    """Capped window means of a vector field, widest first; also the zero-filled field and mask."""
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
    """Least-squares plane slope (per grid cell) of the zero-filled field v over the valid cells
    of window w. Exact for a full window; mean-corrected when cells are missing."""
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
    """Wiener factor q = |mean|^2 / (|mean|^2 + within-window vector variance) and the valid-
    cell count of window w. q = 0 when fewer than 3 cells are valid."""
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
    """Return (P, Q): real / imaginary parts of the M complex regressors. xs, ys = +-1 are the
    orientation of the stencil axes (dx eastward, dy northward when +1)."""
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


def _accumulate(P, Q, g, Y, S):
    """Add one chunk to the per-band, per-component sufficient statistics S."""
    for h in np.unique(g):
        r = g == h
        Ph, Qh, Yh = P[r], Q[r], Y[r]
        # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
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
    """Ridge solve on the regressor subset `cols`; returns a full-size theta (zeros elsewhere)."""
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
    """Leave-one-band-out score of a regressor subset: best (score, mode, ridge)."""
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
    """Reference subsets first, then greedy admission of the steerable groups."""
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
    """Inverse of the Hermitian second moment H = E[z z^H] over regressors j, from the Gram
    blocks G2 = (G_u, G_v) summed over bands: G_u = [P,-Q]^T[P,-Q], G_v = [Q,P]^T[Q,P]."""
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
    """Rotation-invariant Mahalanobis norm z^H H^-1 z of each row."""
    Z = P[:, j].astype(np.float64) + 1j * Q[:, j].astype(np.float64)
    return np.maximum(np.real(((Z.conj() @ Hi) * Z).sum(1)), 0.0)


def _shrink(d2, tau):
    return np.minimum(1.0, np.sqrt(tau / np.maximum(d2, 1e-12)))


def _fold_setup(S, W, sub, cols, lam, h, j):
    """Model, H^-1 and d2 with band h held out, plus its rows' predictions and targets."""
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
    return rows, d2, pred, comps, theta


def _guard(S, sst, sub, cols, mode, lam, deadline):
    """Row guard: choose the d2 quantile by leave-one-band-out on the subsample; returns
    (Hinv, tau, j, q) or None when no guard is best."""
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
        rows, d2, pred, comps, _ = fs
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
    return Hi, tau, j, q


# ------------------------------------------------------------- varying-coefficient gain network

def _invariants(P, Q):
    """NS rotation-invariant scalars per row, all derived from the complex regressors: window
    speeds, wind speed, coherence, coverage, vort/f, div/f, strain/f, and cos/sin of the angles
    between (wind, anomaly, ssha-gradient velocity) and the 9x9 mean flow."""
    Z = P.astype(np.float64) + 1j * Q.astype(np.float64)
    ab = np.abs(Z)
    z9, z5 = Z[:, 0], Z[:, 1]
    W = Z[:, 4] * 100.0                                   # m/s
    cols = [ab[:, k] for k in (0, 1, 2, 3, 8, 9, 10, 12)]
    cols.append(np.abs(W) * 0.1)
    cols.append(np.clip(ab[:, 16] / (ab[:, 0] + INV_EPS), 0.0, 1.0))      # coherence q9
    cols.append(np.clip(ab[:, 18] / (ab[:, 0] + INV_EPS), 0.0, 1.0))      # coverage c9
    d5 = ab[:, 1] ** 2 + INV_EPS ** 2
    cols.append(np.clip(np.real(Z[:, 13] * z5.conj()) / d5, -RO_CLIP, RO_CLIP))   # vort / f
    cols.append(np.clip(np.real(Z[:, 14] * z5.conj()) / d5, -RO_CLIP, RO_CLIP))   # div / f
    cols.append(np.clip(ab[:, 15] / (ab[:, 1] + INV_EPS), 0.0, RO_CLIP))          # strain / f
    for a in (W, Z[:, 8], Z[:, 10]):
        c = a * z9.conj() / (np.abs(a) * ab[:, 0] + INV_EPS ** 2)
        cols.append(np.real(c))
        cols.append(np.imag(c))
    return _clean(np.column_stack(cols)).astype(np.float32)


def _delta(net, x, m):
    """Equivariant correction sum_k delta_k(s) z_k. x = [s (NS), Re z (m), Im z (m)]."""
    o = net(x[:, :NS])
    dr, di = o[:, :m], o[:, m:]
    zr, zi = x[:, NS:NS + m], x[:, NS + m:NS + 2 * m]
    return torch.stack([(dr * zr - di * zi).sum(1), (dr * zi + di * zr).sum(1)], 1)


def _net_inputs(P, Q, pack):
    j = pack["j"]
    A = np.clip((_invariants(P, Q) - pack["mu"]) / pack["sd"], -STAT_CLIP, STAT_CLIP)
    return np.hstack([A, P[:, j] / pack["scale"], Q[:, j] / pack["scale"]]).astype(np.float32)


def _delta_np(pack, P, Q, device="cpu"):
    x = torch.from_numpy(_net_inputs(P, Q, pack))
    m = len(pack["j"])
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 65536):
            out.append(_delta(pack["net"], x[i:i + 65536].to(device), m).cpu())
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros((0, 2))


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1."""
    scores = []
    for h in bands:
        r = g == h
        r2 = []
        for c in range(2):
            y = Y[r, c]
            m = np.isfinite(y)
            if m.sum() < 50:
                continue
            y = y[m]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[r, c][m] - y) ** 2).sum()) / st)
        if r2:
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if scores else -np.inf


def _fit_net(sub, S, sst, cols, theta, srow, params, deadline):
    """Train the gain network on the ridge residual; held-out latitude bands choose the epoch
    and alpha. Returns the pack (net on CPU, standardisation, alpha) or None if not admitted."""
    P, Q, Y, g = sub
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 4:
        return None
    val_b = folds[1::3]
    isval = np.isin(g, val_b)
    tr = ~isval
    if tr.sum() < 5000 or isval.sum() < 500:
        return None
    seed = int(params.get("seed", 0))
    torch.manual_seed(seed)
    device = params.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    j = np.array(list(cols))
    m = len(j)
    Ptr, Qtr = P[tr], Q[tr]
    A = _invariants(Ptr, Qtr)
    pack = {
        "j": j,
        "mu": A.mean(0),
        "sd": A.std(0) + 1e-6,
        "scale": (np.sqrt((Ptr[:, j].astype(np.float64) ** 2 + Qtr[:, j].astype(np.float64) ** 2).mean(0)) + 1e-6).astype(np.float32),
    }
    del A
    base = _predict(P.astype(np.float64), Q.astype(np.float64), theta)
    Y64 = Y.astype(np.float64)

    # Row weights: inverse target variance of the row's latitude band (R2 is variance-normalised).
    var = sst / np.maximum(S["n"], 1.0)
    good = (S["n"] >= 50) & (var > 0)
    if not good.any():
        return None
    med = float(np.median(var[good]))
    wb = np.where(good, np.clip(med / np.where(good, var, 1.0), 0.25, 4.0), 1.0)
    R = (Y64 - base)[tr]
    w = wb[g[tr]] * np.isfinite(R)
    Xtr = torch.from_numpy(_net_inputs(Ptr, Qtr, pack))
    Rtr = torch.from_numpy(np.nan_to_num(R).astype(np.float32))
    Wtr = torch.from_numpy(w.astype(np.float32))
    del Ptr, Qtr, R, w

    Pv, Qv, Yv, gv, bv, sv = P[isval], Q[isval], Y64[isval], g[isval], base[isval], srow[isval][:, None]
    score0 = _band_score(bv * sv, Yv, gv, val_b)

    net = torch.nn.Sequential(
        torch.nn.Linear(NS, HIDDEN), torch.nn.SiLU(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.SiLU(),
        torch.nn.Linear(HIDDEN, 2 * m),
    )
    torch.nn.init.zeros_(net[-1].weight)       # start exactly at the ridge
    torch.nn.init.zeros_(net[-1].bias)
    net.to(device)
    pack["net"] = net
    epochs = max(1, min(int(params.get("max_epochs", NET_EPOCHS)), NET_EPOCHS))
    steps = epochs * (-(-len(Xtr) // BATCH))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)

    best_score, best_state, best_D = -np.inf, None, None
    stop = False
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(perm), BATCH):
            if time.time() > deadline:
                stop = True
                break
            idx = perm[i:i + BATCH]
            xb, rb, wgt = Xtr[idx].to(device), Rtr[idx].to(device), Wtr[idx].to(device)
            loss = (wgt * (_delta(net, xb, m) - rb) ** 2).sum() / wgt.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        if stop:
            break
        net.eval()
        D = _delta_np(pack, Pv, Qv, device)
        if not np.all(np.isfinite(D)):
            break
        sc = _band_score((bv + D) * sv, Yv, gv, val_b)
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_D = D
    if best_state is None:
        return None
    alpha, top = 0.0, score0 + MIN_GAIN
    for a in ALPHAS:
        sc = _band_score((bv + a * best_D) * sv, Yv, gv, val_b)
        if sc >= top:
            alpha, top = a, sc
    if alpha == 0.0:
        return None
    net.to("cpu")
    net.load_state_dict(best_state)
    net.eval()
    pack["alpha"] = alpha
    return pack


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    np.random.seed(int(params.get("seed", 0)))
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    stride = max(1, n // SUB_ROWS)
    Ps, Qs, Ys, Gs = [], [], [], []
    xs = ys = None
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.55 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        Yc = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        if xs is None:
            # Axis orientation: the 3x3 ssha-gradient velocity must correlate positively with
            # the 3x3 geostrophic anomaly (regressors 12 and 9). Default +1 when undetermined.
            P, Q = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q = _features(Xc, xs, ys)
        else:
            P, Q = _features(Xc, xs, ys)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        Ps.append(P[::stride].astype(np.float32))
        Qs.append(Q[::stride].astype(np.float32))
        Ys.append(Yc[::stride].astype(np.float32))
        Gs.append(g[::stride])
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.90 * budget - (1.5 * rate * len(X_test) + 8.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, deadline)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    j = np.array(list(cols))
    guard = None          # (Hinv, tau, j, q): row-level guard
    pack = None           # gain network
    sub = None
    try:
        if Ps and time.time() < deadline:
            sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs))
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if sub is not None and time.time() < deadline:
            srow = _shrink(_d2(sub[0], sub[1], j, guard[0]), guard[1]) if guard is not None else np.ones(len(sub[0]))
            pack = _fit_net(sub, S, sst, cols, theta, srow, params, deadline)
    except Exception:
        pack = None                                               # any failure: ridge + guard
    del Ps, Qs, Ys, Gs, sub

    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK], xs, ys)
        pred = _predict(P, Q, theta)
        if pack is not None:
            try:
                D = _delta_np(pack, P, Q)
                if np.all(np.isfinite(D)):
                    pred = pred + pack["alpha"] * D
            except Exception:
                pass
        if guard is not None:
            s = _shrink(_d2(P, Q, j, guard[0]), guard[1])
            if np.all(np.isfinite(s)):
                pred = pred * s[:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
