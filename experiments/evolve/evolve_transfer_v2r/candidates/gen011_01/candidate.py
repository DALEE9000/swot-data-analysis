"""SWOTxAI evolve candidate: wide-and-deep - parent's steerable ridge + C4-equivariant stencil CNN residual (2026-12-03).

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

WIDE PATH (unchanged from gen010_01). A complex ridge u + i v = sum_k a_k z_k over rotation-
equivariant moments of the stencil (multi-scale geostrophic means, wind and Ekman-scaled wind,
anomaly means, ssha plane-fit gradients, velocity-gradient tensor terms, coherence and
anisotropy groups), chosen by leave-one-latitude-band-out; a row-level Mahalanobis guard; and a
two-channel (mean / fluctuation) group shrink learned on pseudo-regions.

DEEP PATH (NEW, wildcard). A small CNN over the 9x9 stencil IMAGE predicts the residual of the
wide path (ridge + row guard):

  * Channels (8): ssha minus its row mean over valid cells, ugos, vgos, ssha validity mask,
    velocity validity mask, centre wind u and v and f_1e4 as constant channels. All scaled by
    fixed physical constants (no fitted statistics). mdt, ugosa and vgosa are NOT given to the
    network: they are static per cell and act as a location key.
  * The image is flipped to (rows northward, columns eastward) using the axis orientation the
    wide path detects. Every training batch is rotated by a random multiple of 90 degrees with
    the vector channels and the residual targets rotated consistently (valid on an f-plane:
    rotations keep the handedness of Coriolis). Predictions average the four rotations, each
    rotated back: exact C4 equivariance, so the coast orientation of the training regions
    cannot be memorised.
  * Three unpadded 3x3 convolutions (9 -> 7 -> 5 -> 3), a 128-unit layer, a zero-initialised
    2-unit head. Masked Huber loss on the standardised residual, AdamW with cosine decay.
  * Trained on the strided row subsample, with every fourth block of two latitude bands held
    out. On the held-out blocks, a single scale alpha in [0, 1] is fitted in closed form
    (alpha = sum_b r.c/sst_b / sum_b c.c/sst_b) each epoch; the epoch with the best mean
    held-out R2 gain is kept, and the deep path is admitted only when that gain exceeds
    MIN_GAIN. Otherwise the candidate is exactly the wide path.
  * Final prediction = wide path (with its group shrink) + alpha * CNN residual (capped).

TIME. Accumulation stops at 0.50 of the budget, closed-form searches at 0.66, CNN training at
0.88 minus the measured cost of featurising and CNN-predicting the test rows.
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
MIN_GAIN = 0.002            # held-out gain a new group / shrink / the deep path must show

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 300_000          # target size of the strided row subsample (guards and the CNN)
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

# Learned two-channel group shrink
FINE = 0.0125               # f_1e4 width of a location group (about 1 degree of latitude at 60 N)
MDT_BIN = 0.1               # m: mdt width of a location group (mdt is a grouping key ONLY)
GROUP_MIN = 30              # training pseudo-regions need this many subsample rows
GROUP_MAX = 300             # a location's rows are cut into consecutive (chronological) pieces
TEST_GROUP_MIN = 20         # test pieces with fewer rows are left unscaled
W_CAP = 4.0                 # cap on a group's weight in the meta fit (R2 units per unit scale^2)
META_RIDGE = 1e-2           # relative ridge on the meta slopes
STAT_CLIP = 3.0             # clip on the log-ratio statistics

# Deep path (stencil CNN on the ridge residual)
IMG0 = NC                   # first column of the ssha block; ssha, ugos, vgos are contiguous
IMG1 = 4 * NC
H_SCALE = 0.05              # m: scale of the row-demeaned ssha
V_SCALE = 0.3               # m/s: scale of geostrophic velocity
W_SCALE = 10.0              # m/s: scale of the 10 m wind
CNN_BATCH = 4096
CNN_BATCH_INF = 8192
CNN_EPOCHS = 40             # upper bound; params["max_epochs"] and the clock bind first
CNN_LR = 2e-3
CNN_WD = 1e-4
T_CLIP = 8.0                # clip on the standardised residual target
RES_CAP = 0.5               # m/s cap on the CNN correction
VAL_BLOCK = 2               # latitude bands per validation block
VAL_PERIOD = 4              # every fourth block is held out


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


def _gkey(X):
    """Location-group key: fine latitude bin x mean-dynamic-topography bin. mdt is used here as
    a label that tells coasts apart (a grouping key), never as a regressor."""
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    fb = np.clip(f / FINE, 0, 127).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, 63).astype(np.int64)
    return fb * 64 + mb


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


# ------------------------------------------------------------------------ extrapolation guards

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


# ------------------------------------------------------- learned two-channel group shrink

def _mags(P, Q):
    """|z9|, |q9 z9|, |c9 z9| per row (regressors 0, 16, 18)."""
    return np.column_stack([np.hypot(P[:, k], Q[:, k]) for k in (0, 16, 18)]).astype(np.float64)


def _gstats(d2, p, mg, ref_med, ref_rms):
    """Label-free statistics of a group of rows."""
    den = float(mg[:, 0].sum()) + 1e-9
    e = float((p * p).sum())
    a1 = np.log(max(float(np.median(d2)), 1e-12) / ref_med)
    a4 = np.log(max(float(np.sqrt(e / len(p))), 1e-6) / ref_rms)
    a5 = len(p) * float((p.mean(0) ** 2).sum()) / (e + 1e-12)
    return [float(np.clip(a1, -STAT_CLIP, STAT_CLIP)), min(float(mg[:, 1].sum()) / den, 1.0),
            min(float(mg[:, 2].sum()) / den, 1.0), float(np.clip(a4, -STAT_CLIP, STAT_CLIP)),
            min(a5, 1.0)]


def _group_record(p, y):
    """Sufficient statistics of a pseudo-region, split into group mean and fluctuation, then
    the R2-optimal scale and its curvature (the meta-fit weight) for each channel."""
    nm2, nmy, nyy, pp, py = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
    st = np.ones(2)
    ok = np.zeros(2, dtype=bool)
    for c in range(2):
        m = np.isfinite(y[:, c])
        n = int(m.sum())
        if n < 20:
            continue
        yc, pc = y[m, c], p[m, c]
        yb, pb = float(yc.mean()), float(pc.mean())
        s = float(((yc - yb) ** 2).sum())
        if s <= 0:
            continue
        q = pc - pb
        nm2[c], nmy[c], nyy[c] = n * pb * pb, n * pb * yb, n * yb * yb
        pp[c], py[c], st[c], ok[c] = (q * q).sum(), (q * (yc - yb)).sum(), s, True
    if not ok.any():
        return None

    def target(num, den):
        d = float((den[ok] / st[ok]).sum())
        if not np.isfinite(d) or d <= 1e-12:
            return 1.0, 0.0
        return float(np.clip((num[ok] / st[ok]).sum() / d, -1.0, 2.0)), min(d / ok.sum(), W_CAP)

    tm, wm = target(nmy, nm2)
    tf, wf = target(py, pp)
    return (nm2, nmy, nyy, pp, py, st, ok), (tm, wm, tf, wf)


def _gscore(sm, sf, nm2, nmy, nyy, pp, py, st, ok):
    """Mean over pseudo-regions of mean(R2_u, R2_v), each floored at -1."""
    a, b = sm[:, None], sf[:, None]
    sse = a * a * nm2 - 2.0 * a * nmy + nyy + b * b * pp - 2.0 * b * py + st
    r2 = np.where(ok, 1.0 - sse / st, 0.0)
    return float(np.maximum(r2.sum(1) / ok.sum(1), -1.0).mean())


def _meta_fit(A, t, w):
    X = np.column_stack([np.ones(len(A)), A])
    if w.sum() <= 0:
        beta = np.zeros(X.shape[1])
        beta[0] = 1.0                                  # no information: scale 1
        return beta
    G = (X * w[:, None]).T @ X
    lam = np.full(X.shape[1], META_RIDGE * w.sum())
    lam[0] = 1e-9 * w.sum()
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, X.T @ (w * t))


def _meta_apply(beta, A):
    return np.clip(beta[0] + A @ beta[1:], 0.0, 1.0)


def _group_shrink(S, sst, sub, keys, cols, mode, lam, q, deadline):
    """Learn (s_m, s_f) on pseudo-regions cut from held-out latitude bands; admit the best of
    {both, mean only, fluctuation only} only if it raises the cross-fitted score by MIN_GAIN.
    Returns (beta_m or None, beta_f or None) or None."""
    P, Q, Y, g = sub
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    W = _weights(S, sst, mode)
    MG = _mags(P, Q)
    A, TAB, TW, FD = [], [], [], []
    for fi, h in enumerate(folds):
        if time.time() > deadline:
            break
        fs = _fold_setup(S, W, sub, cols, lam, h, j)
        if fs is None:
            continue
        rows, d2, ph, _, theta = fs
        rest = ~rows
        ref_med = float(np.median(d2[rest]))
        ref_rms = float(np.sqrt((_predict(P[rest], Q[rest], theta) ** 2).sum(1).mean()))
        if not (ref_med > 0 and ref_rms > 0):
            continue
        d2h, mgh, yh, kh = d2[rows], MG[rows], Y[rows].astype(np.float64), keys[rows]
        if q is not None:
            ph = ph * _shrink(d2h, float(np.quantile(d2[rest], q)))[:, None]
        order = np.argsort(kh, kind="stable")           # stable: chronological inside a location
        cuts = np.nonzero(np.diff(kh[order]))[0] + 1
        for run in np.split(order, cuts):
            for s0 in range(0, len(run), GROUP_MAX):
                r = run[s0:s0 + GROUP_MAX]
                if len(r) < GROUP_MIN:
                    continue
                rec = _group_record(ph[r], yh[r])
                if rec is None:
                    continue
                A.append(_gstats(d2h[r], ph[r], mgh[r], ref_med, ref_rms))
                TAB.append(rec[0])
                TW.append(rec[1])
                FD.append(fi)
    if len(TW) < 40:
        return None
    A, TW = np.array(A), np.array(TW)
    tab = tuple(np.array([t[k] for t in TAB]) for k in range(7))
    par = np.array(FD) % 2
    if min((par == 0).sum(), (par == 1).sum()) < 10:
        return None
    n = len(TW)
    one = np.ones(n)
    sm, sf = np.ones(n), np.ones(n)
    for a in (0, 1):
        tr, te = par != a, par == a
        sm[te] = _meta_apply(_meta_fit(A[tr], TW[tr, 0], TW[tr, 1]), A[te])
        sf[te] = _meta_apply(_meta_fit(A[tr], TW[tr, 2], TW[tr, 3]), A[te])
    best, use = _gscore(one, one, *tab) + MIN_GAIN, None
    for um, uf in ((True, True), (True, False), (False, True)):
        sc = _gscore(sm if um else one, sf if uf else one, *tab)
        if sc >= best:
            best, use = sc, (um, uf)
    if use is None:
        return None
    beta_m = _meta_fit(A, TW[:, 0], TW[:, 1]) if use[0] else None
    beta_f = _meta_fit(A, TW[:, 2], TW[:, 3]) if use[1] else None
    for b in (beta_m, beta_f):
        if b is not None and not np.all(np.isfinite(b)):
            return None
    return beta_m, beta_f


# ------------------------------------------------------------- deep path: C4 stencil CNN

class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(8, 32, 3), nn.GELU(),
            nn.Conv2d(32, 48, 3), nn.GELU(),
            nn.Conv2d(48, 64, 3), nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 9, 128), nn.GELU(), nn.Dropout(0.1),
        )
        self.head = nn.Linear(128, 2)
        nn.init.zeros_(self.head.weight)       # the deep path starts as "no correction"
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))


def _rot_vec(a, b, k):
    """Vector (a, b) = (east, north) multiplied by (-i)^k: the rotation that goes with
    torch.rot90(img, k, (2, 3)) when rows run northward and columns eastward (clockwise)."""
    k = k % 4
    if k == 0:
        return a, b
    if k == 1:
        return b, -a
    if k == 2:
        return -a, -b
    return -b, a


def _prep(raw, aux, xs, ys):
    """raw (B, 243) = ssha, ugos, vgos blocks with NaN; aux (B, 3) = wind u, wind v, f_1e4.
    Returns the (B, 8, 9, 9) image, rows northward and columns eastward."""
    x = raw.view(-1, 3, K, K)
    h, gu, gv = x[:, 0], x[:, 1], x[:, 2]
    mh = torch.isfinite(h)
    mg = torch.isfinite(gu) & torch.isfinite(gv)
    z = torch.zeros_like(h)
    hz = torch.where(mh, h, z)
    hm = hz.sum((1, 2), keepdim=True) / mh.sum((1, 2), keepdim=True).clamp(min=1)
    hs = torch.where(mh, (hz - hm) / H_SCALE, z).clamp(-6.0, 6.0)
    gu = (torch.where(mg, gu, z) / V_SCALE).clamp(-5.0, 5.0)
    gv = (torch.where(mg, gv, z) / V_SCALE).clamp(-5.0, 5.0)
    aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
    wu = (aux[:, 0] / W_SCALE).clamp(-5.0, 5.0).view(-1, 1, 1).expand(-1, K, K)
    wv = (aux[:, 1] / W_SCALE).clamp(-5.0, 5.0).view(-1, 1, 1).expand(-1, K, K)
    ff = aux[:, 2].clamp(-2.0, 2.0).view(-1, 1, 1).expand(-1, K, K)
    img = torch.stack([hs, gu, gv, mh.float(), mg.float(), wu, wv, ff], 1)
    if xs < 0:
        img = img.flip(3)
    if ys < 0:
        img = img.flip(2)
    return img


def _rotate(img, k):
    if k % 4 == 0:
        return img
    img = torch.rot90(img, k, (2, 3))
    a, b = _rot_vec(img[:, 1], img[:, 2], k)
    c, d = _rot_vec(img[:, 5], img[:, 6], k)
    return torch.stack([img[:, 0], a, b, img[:, 3], img[:, 4], c, d, img[:, 7]], 1)


def _cnn_apply(net, raw, aux, xs, ys, dev, nrot, stop):
    """Rotation-averaged network output (standardised units) for numpy inputs; None when the
    clock passes `stop`."""
    net.eval()
    out = np.zeros((len(raw), 2), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(raw), CNN_BATCH_INF):
            if time.time() > stop:
                return None
            img = _prep(torch.from_numpy(raw[s:s + CNN_BATCH_INF]).to(dev),
                        torch.from_numpy(aux[s:s + CNN_BATCH_INF]).to(dev), xs, ys)
            acc = 0.0
            for k in range(nrot):
                o = net(_rotate(img, k))
                a, b = _rot_vec(o[:, 0], o[:, 1], (4 - k) % 4)
                acc = acc + torch.stack([a, b], 1)
            out[s:s + CNN_BATCH_INF] = (acc / nrot).float().cpu().numpy()
    return out


def _alpha_gain(cn, res, Y, g):
    """Closed-form scale alpha in [0, 1] of the CNN correction on held-out bands and the mean
    over bands of the mean-over-components R2 gain it gives."""
    num = den = 0.0
    parts = {}
    for b in np.unique(g):
        r = g == b
        if r.sum() < 200:
            continue
        for c in range(2):
            m = r & np.isfinite(res[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c].astype(np.float64)
            st = float(((y - y.mean()) ** 2).sum())
            if st <= 0:
                continue
            rc = float((res[m, c] * cn[m, c]).sum()) / st
            cc = float((cn[m, c].astype(np.float64) ** 2).sum()) / st
            parts.setdefault(int(b), []).append((rc, cc))
            num += rc
            den += cc
    if not parts or den <= 1e-12 or not np.isfinite(num / den):
        return 0.0, -np.inf
    alpha = float(np.clip(num / den, 0.0, 1.0))
    gain = np.mean([np.mean([2.0 * alpha * rc - alpha * alpha * cc for rc, cc in v])
                    for v in parts.values()])
    return alpha, float(gain)


def _fit_cnn(I, aux, Y, pr, g, xs, ys, seed, dev, max_epochs, t0, budget, reserve, nt):
    """Train the residual CNN on the subsample with latitude blocks held out. Returns
    (net, sd, alpha, nrot) or None when the deep path is not admitted."""
    torch.manual_seed(seed)
    res = Y.astype(np.float64) - pr                       # NaN where the target is invalid
    blk = (g // VAL_BLOCK) % VAL_PERIOD
    fr = np.array([float(np.mean(blk == o)) for o in range(VAL_PERIOD)])
    o = int(np.argmin(np.abs(fr - 0.25)))
    if not (0.08 <= fr[o] <= 0.5):
        return None
    has = np.isfinite(res).any(1)
    tr = np.nonzero((blk != o) & has)[0]
    va = np.nonzero((blk == o) & has)[0]
    if len(tr) < 5000 or len(va) < 1000:
        return None
    sd = float(np.nanstd(res[tr]))
    if not (np.isfinite(sd) and sd > 1e-6):
        return None
    T = torch.from_numpy(np.clip(res / sd, -T_CLIP, T_CLIP).astype(np.float32))
    It, At = torch.from_numpy(I), torch.from_numpy(aux)
    net = _Net().to(dev)

    # Measure one inference batch to reserve the test-time cost and pick the rotation count.
    nb = min(CNN_BATCH_INF, len(I))
    tb = 0.0
    for _ in range(2):
        t1 = time.time()
        if _cnn_apply(net, I[:nb], aux[:nb], xs, ys, dev, 1, time.time() + 1e9) is None:
            return None
        if dev == "cuda":
            torch.cuda.synchronize()
        tb = time.time() - t1
    est1 = math.ceil(nt / CNN_BATCH_INF) * tb * (CNN_BATCH_INF / nb) * 1.5 + 2.0
    nrot = 4 if 4.0 * est1 <= 0.10 * budget else 1
    train_deadline = t0 + 0.88 * budget - reserve - nrot * est1
    if train_deadline - time.time() < 8.0:
        return None

    opt = torch.optim.AdamW(net.parameters(), lr=CNN_LR, weight_decay=CNN_WD)
    epochs = max(1, min(int(max_epochs), CNN_EPOCHS))
    total = epochs * math.ceil(len(tr) / CNN_BATCH)
    gen = torch.Generator().manual_seed(seed)
    trt = torch.from_numpy(tr)
    Iva, Ava, Rva, Yva, Gva = I[va], aux[va], res[va], Y[va], g[va]
    huber = nn.SmoothL1Loss(reduction="none")
    best_gain, best_state, best_alpha = MIN_GAIN, None, 0.0
    step = 0
    for _ in range(epochs):
        net.train()
        perm = trt[torch.randperm(len(tr), generator=gen)]
        stop = False
        for s in range(0, len(tr), CNN_BATCH):
            if time.time() > train_deadline:
                stop = True
                break
            idx = perm[s:s + CNN_BATCH]
            lr = CNN_LR * 0.5 * (1.0 + math.cos(math.pi * min(step / max(total, 1), 1.0)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            k = int(torch.randint(0, 4, (1,), generator=gen))
            img = _rotate(_prep(It[idx].to(dev), At[idx].to(dev), xs, ys), k)
            t = T[idx].to(dev)
            m = torch.isfinite(t)
            tz = torch.where(m, t, torch.zeros_like(t))
            ta, tb2 = _rot_vec(tz[:, 0], tz[:, 1], k)
            mf = m.float()
            ma, mb = (mf[:, 0], mf[:, 1]) if k % 2 == 0 else (mf[:, 1], mf[:, 0])
            tt, mm = torch.stack([ta, tb2], 1), torch.stack([ma, mb], 1)
            loss = (huber(net(img), tt) * mm).sum() / mm.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
        cn = _cnn_apply(net, Iva, Ava, xs, ys, dev, 1, time.time() + 1e9)
        if cn is not None and np.all(np.isfinite(cn)):
            alpha, gain = _alpha_gain(cn.astype(np.float64) * sd, Rva, Yva, Gva)
            if gain > best_gain:
                best_gain, best_alpha = gain, alpha
                best_state = copy.deepcopy(net.state_dict())
        if stop:
            break
    if best_state is None or best_alpha <= 0.0:
        return None
    net.load_state_dict(best_state)
    return net, sd, best_alpha, nrot


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    dev = "cuda" if (str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    nt = len(X_test)
    stride = max(1, n // SUB_ROWS)
    Ps, Qs, Ys, Gs, Ks, Is, Fs = [], [], [], [], [], [], []
    xs = ys = None
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.50 * budget:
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
        Xs = Xc[::stride]
        Ps.append(P[::stride].astype(np.float32))
        Qs.append(Q[::stride].astype(np.float32))
        Ys.append(Yc[::stride].astype(np.float32))
        Gs.append(g[::stride])
        Ks.append(_gkey(Xs))
        Is.append(np.array(Xs[:, IMG0:IMG1], dtype=np.float32))
        Fs.append(np.array(Xs[:, -1], dtype=np.float32))
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    rate = (time.time() - t0) / max(rows, 1)
    reserve = 1.6 * rate * nt + 5.0            # featurise + image-extract the test rows
    deadline = t0 + 0.66 * budget              # closed-form searches stop here

    out = np.zeros((nt, 2), dtype=np.float32)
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
    meta = None           # (Hinv, training median d2, training prediction rms, beta_m, beta_f)
    cnn = None            # (net, sd, alpha, nrot): deep path
    sub = None
    try:
        if Ps and time.time() < deadline:
            sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs))
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if sub is not None and time.time() < deadline:
            betas = _group_shrink(S, sst, sub, np.concatenate(Ks), cols, mode, lam,
                                  guard[3] if guard else None, deadline)
            if betas is not None:
                Hi = guard[0] if guard is not None else _hinv(S["G"].sum(0), S["n"].sum(), j)
                if Hi is not None:
                    ref_med = float(np.median(_d2(sub[0], sub[1], j, Hi)))
                    ref_rms = float(np.sqrt((_predict(sub[0], sub[1], theta) ** 2).sum(1).mean()))
                    if ref_med > 0 and ref_rms > 0:
                        meta = (Hi, ref_med, ref_rms, betas[0], betas[1])
    except Exception:
        meta = None                                               # any failure: no group shrink
    try:
        if sub is not None:
            Psub, Qsub, Ysub, gsub = sub
            pr = _predict(Psub.astype(np.float64), Qsub.astype(np.float64), theta)
            if guard is not None:
                pr = pr * _shrink(_d2(Psub, Qsub, j, guard[0]), guard[1])[:, None]
            fsub = np.concatenate(Fs)
            fsub = np.where(np.isfinite(fsub), fsub, 1.0)
            aux = np.column_stack([Psub[:, 4] * 100.0, Qsub[:, 4] * 100.0, fsub]).astype(np.float32)
            I = np.concatenate(Is)
            Is = []
            cnn = _fit_cnn(I, aux, Ysub, pr, gsub, xs, ys, seed, dev,
                           int(params.get("max_epochs", CNN_EPOCHS)), t0, budget, reserve, nt)
            del I, aux, pr
    except Exception:
        cnn = None                                                # any failure: wide path only
    del Ps, Qs, Ys, Gs, Ks, Is, Fs, sub

    Hi = guard[0] if guard is not None else (meta[0] if meta is not None else None)
    d2t = np.zeros(nt) if meta is not None else None
    mgt = np.zeros((nt, 3), dtype=np.float32) if meta is not None else None
    keyt = np.zeros(nt, dtype=np.int64) if meta is not None else None
    res = np.zeros((nt, 2), dtype=np.float32)     # deep-path correction, added after the shrink
    hard_stop = t0 + 0.97 * budget
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        pred = _predict(P, Q, theta)
        if Hi is not None:
            d2 = _d2(P, Q, j, Hi)
            if guard is not None:
                s = _shrink(d2, guard[1])
                if np.all(np.isfinite(s)):
                    pred = pred * s[:, None]
            if meta is not None:
                d2t[i:i + CHUNK] = d2
                mgt[i:i + CHUNK] = _mags(P, Q)
                keyt[i:i + CHUNK] = _gkey(Xc)
        out[i:i + CHUNK] = pred.astype(np.float32)
        if cnn is not None:
            try:
                net, sd, alpha, nrot = cnn
                ft = np.asarray(Xc[:, -1], dtype=np.float64)
                ft = np.where(np.isfinite(ft), ft, 1.0)
                aux = np.column_stack([P[:, 4] * 100.0, Q[:, 4] * 100.0, ft]).astype(np.float32)
                c = _cnn_apply(net, np.array(Xc[:, IMG0:IMG1], dtype=np.float32), aux,
                               xs, ys, dev, nrot, hard_stop)
                if c is None:
                    cnn = None                    # out of time: remaining rows keep the wide path
                else:
                    res[i:i + CHUNK] = np.clip(_clean(c.astype(np.float64)) * sd * alpha,
                                               -RES_CAP, RES_CAP).astype(np.float32)
            except Exception:
                cnn = None

    if meta is not None:
        try:
            _, ref_med, ref_rms, beta_m, beta_f = meta
            piece = GROUP_MAX * stride      # original rows spanned by one training pseudo-region
            order = np.argsort(keyt, kind="stable")
            cuts = np.nonzero(np.diff(keyt[order]))[0] + 1
            for run in np.split(order, cuts):
                if len(run) < TEST_GROUP_MIN:
                    continue
                for r in np.array_split(run, max(1, -(-len(run) // piece))):
                    if len(r) < TEST_GROUP_MIN:
                        continue
                    p = out[r].astype(np.float64)
                    a = np.array([_gstats(d2t[r], p, mgt[r].astype(np.float64), ref_med, ref_rms)])
                    sm = float(_meta_apply(beta_m, a)[0]) if beta_m is not None else 1.0
                    sf = float(_meta_apply(beta_f, a)[0]) if beta_f is not None else 1.0
                    if np.isfinite(sm) and np.isfinite(sf) and (sm < 1.0 or sf < 1.0):
                        mb = p.mean(0)
                        out[r] = (sm * mb + sf * (p - mb)).astype(np.float32)
        except Exception:
            pass
    out = out + res
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
