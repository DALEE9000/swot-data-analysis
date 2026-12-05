"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of complex-linear experts (2026-12-03).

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

PLUMBING REUSED FROM gen010_01. The M = 22 rotation-equivariant complex regressors z_k of the
stencil image, the closed-form complex ridge with leave-one-latitude-band-out selection of
regressors / weighting mode / ridge, and the row-level Mahalanobis extrapolation guard.

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)        [group "grad"]
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z), z the 5x5 mean velocity    [group "tensor"]
    16-18 : q9 z9, q5 z5, c9 z9 (coherence and coverage attenuated means)         [group "coh"]
    19-21 : d^2 conj(z9), d^2 conj(z3), d^2 conj(W)                               [group "aniso"]

NEW PREDICTIVE CORE (wildcard): GATED MIXTURE OF EQUIVARIANT EXPERTS, trained in PyTorch.

    u + i v = sum_k a_k(row) z_k,     a_k(row) = sum_e gate_e(inv(row)) a_{e,k}

  * N_EXP experts, each a complex coefficient vector over the selected regressors (a gain and a
    veering angle per regressor), so every expert is rotation equivariant.
  * The gate is a small MLP + softmax over ROTATION-INVARIANT, DYNAMIC flow-regime scalars:
    log |z9|, log |z3|, wind speed, cos and sin of the wind-current angle, 9x9 coherence q9,
    9x9 coverage c9, vort/f and |strain|/f. No mdt, no latitude, no static field: the gate
    cannot key on location.
  * All experts are initialised at the ridge solution, so the untrained model IS the ridge.
  * Loss: masked squared error, each row weighted by 1 / (band variance x sqrt(band rows)), a
    compromise between pooled rows and equal-weight latitude bands (fitness is per region).
  * Phase 1 holds out every third latitude band, starts from a ridge fitted without them and
    picks the number of epochs by the mean floored band R2. Phase 2 retrains on all bands
    from the full ridge for that many epochs. If phase 1 shows less than MIN_GAIN over the
    ridge, the candidate returns the ridge plus the row guard.
  * The parent's two-channel group shrink is removed so the new core is measured on its own.
"""
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
COH_WINDOWS = (9, 5)        # windows of the coherence factor
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)   # g / (grid spacing * 1e-4): metres per cell / f_1e4 -> m/s
INV_DXF = 1.0 / (2000.0 * 1e-4)       # (m/s per cell) / f_1e4 -> gradient / f, dimensionless
RO_CLIP = 3.0               # clip on vort/f, div/f, strain/f
DIR_EPS = 0.02              # m/s: mean currents weaker than this give no reliable direction
CHUNK = 200_000

M = 22                      # size of the regressor superset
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
MIN_GAIN = 0.002            # held-out gain a new group / the mixture must show to be admitted

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 300_000          # rows of the strided subsample used to tune the row guard
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

# Mixture of experts
TRAIN_ROWS = 1_200_000      # rows of the strided subsample the mixture trains on
N_EXP = 4                   # experts
HID = 16                    # gate hidden width
N_INV = 9                   # gate inputs
INV_CLIP = 3.0              # clip on the standardised gate inputs
BATCH = 4096
LR = 1e-3
GATE_WD = 1e-2
MAX_EP = 12
W_ROW_CAP = 20.0            # cap on a row's loss weight (mean weight is 1)
EVAL_BATCH = 65536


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

    # Group "grad": geostrophy re-derived from the ssha plane fit, u + i v = i (g/f)(h_x + i h_y).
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

    # Group "tensor": velocity-gradient tensor over 5x5, scaled by 1/f, times the 5x5 mean flow.
    ux, uy = _grad(gu, okf, 5, xs, ys)
    vx, vy = _grad(gv, okf, 5, xs, ys)
    k = INV_DXF / fs
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    sr = np.clip((ux - vy) * k, -RO_CLIP, RO_CLIP)
    si = np.clip((vx + uy) * k, -RO_CLIP, RO_CLIP)
    zu, zv = P[1], Q[1]
    Pt = [vort * zu, div * zu, sr * zu + si * zv]      # strain * conj(z)
    Qt = [vort * zv, div * zv, si * zu - sr * zv]

    # Group "coh": coherence-attenuated window means and coverage-attenuated 9x9 mean.
    e2 = gu * gu + gv * gv
    q9, cnt9 = _coherence(gu, gv, e2, okf, COH_WINDOWS[0])
    q5, _ = _coherence(gu, gv, e2, okf, COH_WINDOWS[1])
    c9 = cnt9 / float(NC)
    Pc = [q9 * P[0], q5 * P[1], c9 * P[0]]
    Qc = [q9 * Q[0], q5 * Q[1], c9 * Q[0]]

    # Group "aniso": d^2 conj(z), d the unit direction of the 9x9 mean current (total - anomaly).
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


# ------------------------------------------------------------------------ row extrapolation guard

def _hinv(G2, n, j):
    """Inverse of the Hermitian second moment H = E[z z^H] over regressors j, from the Gram
    blocks G2 = (G_u, G_v) summed over bands: G_u = [P,-Q]^T[P,-Q], G_v = [Q,P]^T[Q,P]."""
    Gu, Gv = G2[0], G2[1]
    PP = Gu[:M, :M] + Gv[M:, M:]
    QQ = Gu[M:, M:] + Gv[:M, :M]
    PQ = -Gu[:M, M:] + Gv[M:, :M]                    # P^T Q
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


# ------------------------------------------------------------- gated mixture of equivariant experts

def _invariants(P, Q):
    """Rotation-invariant, dynamic flow-regime scalars of each row, from the regressor matrix:
    log |z9|, log |z3|, wind speed (10 m/s units), cos and sin of the wind-current angle, 9x9
    coherence q9, 9x9 coverage c9, vort/f and |strain|/f over 5x5."""
    def col(k):
        return P[:, k].astype(np.float64), Q[:, k].astype(np.float64)

    p0, q0 = col(0)
    p1, q1 = col(1)
    p2, q2 = col(2)
    p4, q4 = col(4)                                   # wind * 0.01
    p13, q13 = col(13)
    p15, q15 = col(15)
    p16, q16 = col(16)
    p18, q18 = col(18)
    z9 = np.hypot(p0, q0)
    z5 = np.hypot(p1, q1)
    w = np.hypot(p4, q4)
    den = z9 * w + 1e-4
    out = np.column_stack([
        np.log(z9 + 0.01),
        np.log(np.hypot(p2, q2) + 0.01),
        w * 10.0,
        (p0 * p4 + q0 * q4) / den,
        (p0 * q4 - q0 * p4) / den,
        np.minimum(np.hypot(p16, q16) / (z9 + 1e-9), 1.0),
        np.minimum(np.hypot(p18, q18) / (z9 + 1e-9), 1.0),
        np.clip((p13 * p1 + q13 * q1) / (z5 * z5 + 1e-9), -RO_CLIP, RO_CLIP),
        np.clip(np.hypot(p15, q15) / (z5 + 1e-9), 0.0, RO_CLIP),
    ])
    return _clean(out)


class _MoE(torch.nn.Module):
    def __init__(self, ar, ai):
        super().__init__()
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(N_INV, HID), torch.nn.Tanh(), torch.nn.Linear(HID, N_EXP))
        self.ar = torch.nn.Parameter(ar.repeat(N_EXP, 1))   # identical experts: epoch 0 = ridge
        self.ai = torch.nn.Parameter(ai.repeat(N_EXP, 1))

    def forward(self, P, Q, A):
        g = torch.softmax(self.gate(A), dim=1)
        cr, ci = g @ self.ar, g @ self.ai
        return torch.stack([(P * cr - Q * ci).sum(1), (Q * cr + P * ci).sum(1)], dim=1)


def _net_predict(model, P, Q, A, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(P), EVAL_BATCH):
            s = slice(i, i + EVAL_BATCH)
            out.append(model(P[s].to(dev), Q[s].to(dev), A[s].to(dev)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _band_score(pred, Y, g):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1."""
    out = []
    for h in np.unique(g):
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


def _fit(T, rows, theta, j, s, n_epochs, deadline, dev, seed, val=None):
    """Train the mixture from the ridge `theta` on `rows`. With val = (idx, Y, g) returns the
    epoch count with the best held-out band score: (model, best_epoch, best_score, score0)."""
    torch.manual_seed(seed)
    ar = torch.tensor(theta[j] * s, dtype=torch.float32)
    ai = torch.tensor(theta[M + j] * s, dtype=torch.float32)
    model = _MoE(ar, ai).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.gate.parameters(), "weight_decay": GATE_WD},
        {"params": [model.ar, model.ai], "weight_decay": 0.0}], lr=LR)
    gen = torch.Generator().manual_seed(seed)
    rows_t = torch.as_tensor(rows, dtype=torch.long)
    score0 = best = -np.inf
    best_ep = 0
    if val is not None:
        vi = torch.as_tensor(val[0], dtype=torch.long)
        Pv, Qv, Av = T["P"][vi], T["Q"][vi], T["A"][vi]
        score0 = best = _band_score(_net_predict(model, Pv, Qv, Av, dev), val[1], val[2])
    for ep in range(1, n_epochs + 1):
        perm = rows_t[torch.randperm(len(rows_t), generator=gen)]
        model.train()
        stopped = False
        for i in range(0, len(perm), BATCH):
            if time.time() > deadline:
                stopped = True
                break
            b = perm[i:i + BATCH]
            w = T["W"][b].to(dev)
            pred = model(T["P"][b].to(dev), T["Q"][b].to(dev), T["A"][b].to(dev))
            loss = (w * (pred - T["Y"][b].to(dev)) ** 2).sum() / w.sum().clamp_min(1e-9)
            if not torch.isfinite(loss):
                stopped = True
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        if stopped:
            break
        if val is not None:
            sc = _band_score(_net_predict(model, Pv, Qv, Av, dev), val[1], val[2])
            if sc > best + 1e-9:
                best, best_ep = sc, ep
    return model, best_ep, best, score0


def _moe(S, sst, P, Q, Y, g, cols, mode, lam, theta, params, deadline):
    """Two-phase fit of the mixture; returns (model, j, s, mu, sd, dev) or None (ridge only)."""
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 4:
        return None
    val_bands = folds[1::3]
    W2 = _weights(S, sst, mode)
    W2[val_bands] = 0.0
    if W2.sum() <= 0:
        return None
    theta1 = _solve(S, W2, lam, cols)
    if theta1 is None:
        return None
    is_val = np.isin(g, val_bands)
    tr, va = np.nonzero(~is_val)[0], np.nonzero(is_val)[0]
    if len(tr) < 10_000 or len(va) < 1_000:
        return None

    s = np.sqrt((P[:, j].astype(np.float64) ** 2 + Q[:, j].astype(np.float64) ** 2).mean(0))
    s = np.where(s > 1e-9, s, 1.0)
    A = _invariants(P, Q)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    A = np.clip((A - mu) / sd, -INV_CLIP, INV_CLIP)

    # Row weight: 1 / (band variance x sqrt(band rows)), mean 1 over valid targets, capped.
    nb = np.maximum(S["n"], 1.0)
    var = sst / nb
    wb = np.where((S["n"] > 0) & (var > 0), 1.0 / (np.maximum(var, 1e-8) * np.sqrt(nb)), 0.0)
    ok = np.isfinite(Y)
    if not ok.any():
        return None
    Wr = wb[g] * ok
    mean_w = float(Wr[ok].mean())
    if not (mean_w > 0):
        return None
    Wr = np.minimum(Wr / mean_w, W_ROW_CAP)

    T = {
        "P": torch.from_numpy((P[:, j] / s).astype(np.float32)),
        "Q": torch.from_numpy((Q[:, j] / s).astype(np.float32)),
        "A": torch.from_numpy(A.astype(np.float32)),
        "Y": torch.from_numpy(np.where(ok, Y, 0.0).astype(np.float32)),
        "W": torch.from_numpy(Wr.astype(np.float32)),
    }
    dev = str(params.get("device", "cpu"))
    if dev.startswith("cuda") and not torch.cuda.is_available():
        dev = "cpu"
    seed = int(params.get("seed", 0))
    n_ep = max(1, min(int(params.get("max_epochs", MAX_EP)), MAX_EP))

    now = time.time()
    d1 = now + 0.5 * (deadline - now)
    _, best_ep, best, score0 = _fit(T, tr, theta1, j, s, n_ep, d1, dev, seed,
                                    val=(va, Y[va], g[va]))
    if best_ep == 0 or not np.isfinite(score0) or best < score0 + MIN_GAIN:
        return None
    if time.time() > deadline:
        return None
    model, _, _, _ = _fit(T, np.arange(len(g)), theta, j, s, best_ep, deadline, dev, seed)
    return model, j, s, mu, sd, dev


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    stride = max(1, n // TRAIN_ROWS)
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
    now = time.time()
    cols, mode, lam = _select(S, sst, now + 0.3 * max(deadline - now, 0.0))
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    j = np.array(list(cols))
    guard = None          # (Hinv, tau, j, q): row-level guard
    net = None            # (model, j, s, mu, sd, dev): mixture of experts
    Pa = Qa = Ya = Ga = None
    try:
        if Ps and time.time() < deadline:
            Pa, Qa, Ya, Ga = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys),
                              np.concatenate(Gs))
            gs = max(1, len(Pa) // SUB_ROWS)
            now = time.time()
            guard = _guard(S, sst, (Pa[::gs], Qa[::gs], Ya[::gs], Ga[::gs]), cols, mode, lam,
                           now + 0.25 * (deadline - now))
    except Exception:
        guard = None                                              # any failure: unguarded
    del Ps, Qs, Ys, Gs
    try:
        if Pa is not None and time.time() < deadline:
            net = _moe(S, sst, Pa, Qa, Ya, Ga, cols, mode, lam, theta, params, deadline)
    except Exception:
        net = None                                                # any failure: ridge only
    del Pa, Qa, Ya, Ga

    nt = len(X_test)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        pred = _predict(P, Q, theta)
        if net is not None:
            try:
                model, jn, s, mu, sd, dev = net
                A = np.clip((_invariants(P, Q) - mu) / sd, -INV_CLIP, INV_CLIP)
                pn = _net_predict(model,
                                  torch.from_numpy((P[:, jn] / s).astype(np.float32)),
                                  torch.from_numpy((Q[:, jn] / s).astype(np.float32)),
                                  torch.from_numpy(A.astype(np.float32)), dev)
                if pn.shape == pred.shape and np.all(np.isfinite(pn)):
                    pred = pn
            except Exception:
                pass                                              # this chunk: ridge
        if guard is not None:
            sh = _shrink(_d2(P, Q, j, guard[0]), guard[1])
            if np.all(np.isfinite(sh)):
                pred = pred * sh[:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
