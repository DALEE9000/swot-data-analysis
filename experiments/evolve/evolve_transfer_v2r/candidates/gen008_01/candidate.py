"""SWOTxAI evolve candidate: wide-and-deep, guarded complex ridge + C4-symmetrised stencil CNN on the residual (2026-12-03, wildcard).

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

WIDE PATH (unchanged from gen007_00). A complex ridge (closed form, leave-one-latitude-band-out
choice of regressors, weighting mode and ridge)

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

over rotation-equivariant moments of the stencil image:

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)        [group "grad"]
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z), 5x5                        [group "tensor"]
    16-18 : q9 z9, q5 z5, c9 z9 (Wiener coherence, coverage)                      [group "coh"]
    19-21 : d^2 conj(z9), d^2 conj(z3), d^2 conj(W) (alongshore / cross-shore)    [group "aniso"]

with the row-level Mahalanobis extrapolation guard and the band-level guard of the parent.

NEW IN THIS GENERATION: DEEP PATH. A small CNN reads the stencil as a 4-channel 9x9 image
(capped geostrophic u, v; ssha minus its window mean; validity mask) plus three scalars (centre
wind u, v and f) and predicts the RESIDUAL of the guarded ridge. It never sees mdt or the
anomaly split, so it cannot key on location.

  * Rotation symmetry. Each training batch is rotated by a random multiple of 90 degrees (cells
    permuted, vectors and targets rotated: (u, v) -> (-v, u)); inference averages the four
    rotations, so the correction is exactly equivariant under quarter turns. Reflections are
    NOT used: they flip the sign of f.
  * Axis orientation. The parent's detected stencil orientation (xs, ys) is applied to the image
    so that columns run eastward and rows northward before any rotation.
  * Validation in SPACE. Every third populated latitude band is held out of CNN training. Early
    stopping and the blend weight alpha (prediction = ridge + alpha * CNN) are chosen there with
    the fitness formula (mean over bands of mean(R2_u, R2_v), floored at -1). alpha = 0 (pure
    ridge) is kept unless the CNN gains at least MIN_GAIN.
  * The CNN correction is multiplied by the same row and band guards as the ridge, and capped
    at CORR_CAP m/s.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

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
MIN_GAIN = 0.002            # held-out-band gain a new group, guard or the CNN must show

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 300_000          # target size of the strided row subsample used to tune the guards
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

BAND_CANDS = ((1.0, 0.5), (1.0, 1.0), (2.0, 0.5), (2.0, 1.0))   # (tolerated inflation c, exponent p)
BAND_MIN_ROWS = 30          # test bands with fewer rows are left unscaled (median too noisy)

# ---- deep path
CNN_ROWS = 1_200_000        # strided row subsample kept as images for the CNN (about 1.6 GB)
V_SCALE = 0.2               # m/s, input scale of geostrophic velocity
H_SCALE = 0.05              # m, input scale of demeaned ssha
TSCALE = 10.0               # residual targets are trained in units of 0.1 m/s
BATCH = 2048
INF_BATCH = 8192
LR = 1e-3
PATIENCE = 3
VAL_MIN_ROWS = 500          # subsample rows a band needs to count as populated
VAL_ROWS = 200_000          # cap on validation rows scored each epoch
ALPHAS = (0.25, 0.5, 0.75, 1.0)
CORR_CAP = 0.5              # m/s, isotropic cap on the CNN correction

# Counter-clockwise quarter turn of the stencil (rows northward, columns eastward):
# new[r, c] = old[8 - c, r]; vectors then rotate as (u, v) -> (-v, u).
PERM = np.array([(K - 1 - c) * K + r for r in range(K) for c in range(K)], dtype=np.int64)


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


def _fsafe(X):
    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    return np.where(f < 0, -1.0, 1.0) * np.clip(np.abs(f), F_MIN, 1.5)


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

    fs = _fsafe(X)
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


def _band_factor(r, c, p):
    """Scale for a band whose median d2 is r times the training median."""
    if not np.isfinite(r) or r <= 0:
        return 1.0
    return float(min(1.0, (c / r) ** p))


def _fold_setup(S, W, sub, cols, lam, h, j):
    """Shared by both guards: model, H^-1 and d2 with band h held out, plus its rows' targets."""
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
    pred = np.column_stack([Ph @ theta[:M] - Qh @ theta[M:], Qh @ theta[:M] + Ph @ theta[M:]])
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
    return Hi, tau, j, q


def _band_guard(S, sst, sub, cols, mode, lam, q, deadline):
    """Band guard: choose (c, p) of the band-level scale min(1, (c / r)^p) by leave-one-band-out,
    applied on top of the row guard at quantile q (None = no row guard). Returns (c, p) or None."""
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    W = _weights(S, sst, mode)
    scores = [[] for _ in range(len(BAND_CANDS) + 1)]     # index 0 = no band guard
    for h in folds:
        if time.time() > deadline:
            break
        fs = _fold_setup(S, W, sub, cols, lam, h, j)
        if fs is None:
            continue
        rows, d2, pred, comps = fs
        ref = float(np.median(d2[~rows]))
        if not np.isfinite(ref) or ref <= 0:
            continue
        d2h = d2[rows]
        if q is not None:
            pred = pred * _shrink(d2h, float(np.quantile(d2[~rows], q)))[:, None]
        r = float(np.median(d2h)) / ref
        facs = [1.0] + [_band_factor(r, c, p) for c, p in BAND_CANDS]
        for k, fac in enumerate(facs):
            r2 = [1.0 - float(((pred[m, c] * fac - y) ** 2).sum()) / st for m, y, st, c in comps]
            scores[k].append(max(float(np.mean(r2)), -1.0))
    if len(scores[0]) < 3:
        return None
    means = [float(np.mean(s)) for s in scores]
    best = int(np.argmax(means[1:])) + 1
    if means[best] > means[0] + MIN_GAIN:
        return BAND_CANDS[best - 1]
    return None


# ------------------------------------------------------------------------------- deep path

def _ori(xs, ys):
    """Cell index that puts the stencil in (rows northward, columns eastward) order."""
    r = np.arange(NC) // K
    c = np.arange(NC) % K
    if ys < 0:
        r = K - 1 - r
    if xs < 0:
        c = K - 1 - c
    return (r * K + c).astype(np.int64)


def _images(X, P, Q, ori):
    """CNN inputs: image (n, 4, 81) = capped geostrophic u, v / V_SCALE, demeaned ssha / H_SCALE,
    validity mask; scalars (n, 3) = centre wind u, v / 10 and f_1e4. No static field enters."""
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu, gv = _cap(np.where(ok, gu, 0.0), np.where(ok, gv, 0.0))
    h = _block(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    hm = hz.sum(1) / np.maximum(hok.sum(1), 1)
    hz = np.clip(np.where(hok, hz - hm[:, None], 0.0) / H_SCALE, -10.0, 10.0)
    img = np.stack([gu / V_SCALE, gv / V_SCALE, hz, ok.astype(np.float64)], 1)[:, :, ori]
    # regressor 4 is the centre wind * 0.01
    sc = np.column_stack([P[:, 4] * 10.0, Q[:, 4] * 10.0, _fsafe(X)])
    return _clean(img).astype(np.float32), _clean(sc).astype(np.float32)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(4, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 48, 3, stride=2)          # 9x9 -> 4x4
        self.f1 = nn.Linear(48 * 16 + 3, 128)
        self.f2 = nn.Linear(128, 2)
        nn.init.zeros_(self.f2.weight)                     # start exactly at the ridge
        nn.init.zeros_(self.f2.bias)

    def forward(self, img, sc):
        x = img.reshape(-1, 4, K, K)
        x = F.gelu(self.c1(x))
        x = F.gelu(self.c2(x))
        x = F.gelu(self.c3(x)).flatten(1)
        return self.f2(F.gelu(self.f1(torch.cat([x, sc], 1))))


def _rot_in(img, sc, k, perm):
    """Rotate the inputs counter-clockwise by k quarter turns."""
    for _ in range(k):
        img = img[:, :, perm]
        img = torch.stack([-img[:, 1], img[:, 0], img[:, 2], img[:, 3]], 1)
        sc = torch.stack([-sc[:, 1], sc[:, 0], sc[:, 2]], 1)
    return img, sc


def _rot_vec(y, k):
    for _ in range(k):
        y = torch.stack([-y[:, 1], y[:, 0]], 1)
    return y


def _unrot_vec(y, k):
    for _ in range(k):
        y = torch.stack([y[:, 1], -y[:, 0]], 1)
    return y


def _cnn_predict(net, IMG, SC, dev, perm, stop=None):
    """Average of the four rotated passes, rotated back; m/s. Stops after a full pass past `stop`."""
    n = len(IMG)
    acc = torch.zeros(n, 2)
    cnt = 0
    net.eval()
    with torch.no_grad():
        for k in range(4):
            for i in range(0, n, INF_BATCH):
                xb, sb = _rot_in(IMG[i:i + INF_BATCH].to(dev), SC[i:i + INF_BATCH].to(dev), k, perm)
                acc[i:i + INF_BATCH] += _unrot_vec(net(xb, sb), k).float().cpu()
            cnt += 1
            if stop is not None and time.time() > stop:
                break
    return (acc / max(cnt, 1)).numpy().astype(np.float64) / TSCALE


def _band_score(pred, Y, g, bands):
    """The fitness formula on latitude bands: mean over bands of mean(R2_u, R2_v), floored at -1."""
    scores = []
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
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if scores else -np.inf


def _base(P, Q, theta, guard):
    """Guarded ridge prediction and the row shrink factor."""
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)
    ar, ai = theta[:M], theta[M:]
    pred = np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])
    s = np.ones(len(P))
    if guard is not None:
        s2 = _shrink(_d2(P, Q, guard[2], guard[0]), guard[1])
        if np.all(np.isfinite(s2)):
            s = s2
            pred = pred * s[:, None]
    return pred, s


def _fit_cnn(sub, img, sc, theta, guard, params, t0, budget, test_res, n_test):
    """Train the residual CNN; returns (net, alpha, device, perm) or None when it earns nothing."""
    P, Q, Y, g = sub
    Y64 = Y.astype(np.float64)
    base = np.zeros((len(P), 2))
    for i in range(0, len(P), CHUNK):
        base[i:i + CHUNK] = _base(P[i:i + CHUNK], Q[i:i + CHUNK], theta, guard)[0]

    cnt = np.bincount(g, minlength=NG)
    pop = [h for h in range(NG) if cnt[h] >= VAL_MIN_ROWS]
    if len(pop) < 4:
        return None
    vb = pop[1::3]                                    # held-out latitude bands
    isval = np.isin(g, vb)
    tr = np.where(~isval)[0]
    va = np.where(isval)[0]
    va = va[::max(1, len(va) // VAL_ROWS)]
    if len(tr) < 5000 or len(va) < 500:
        return None

    seed = int(params.get("seed", 0))
    cuda = str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = _Net().to(dev)
    perm = torch.as_tensor(PERM, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)

    IMG = torch.from_numpy(img)
    SC = torch.from_numpy(sc)
    RES = torch.from_numpy(((Y64 - base) * TSCALE).astype(np.float32))
    w = 1.0 / np.sqrt(np.maximum(cnt[g], 1))          # soften the dominance of the big bands
    WT = torch.from_numpy((w / w[tr].mean()).astype(np.float32))
    tr_t = torch.from_numpy(tr)
    va_t = torch.from_numpy(va)
    IMGv, SCv = IMG[va_t], SC[va_t]
    Yv, bv, gv = Y64[va], base[va], g[va]

    s0 = _band_score(bv, Yv, gv, vb)
    if not np.isfinite(s0):
        return None
    best = (s0 + MIN_GAIN, 0.0, None)
    inf_rate = 1e-5 if cuda else 3e-4                 # seconds per row per pass, re-measured below
    bad = 0
    for _ in range(max(1, int(params.get("max_epochs", 20)))):
        stop = t0 + 0.90 * budget - test_res - 4.8 * inf_rate * (n_test + len(va))
        if time.time() > stop:
            break
        net.train()
        order = tr_t[torch.randperm(len(tr_t))]
        for bi, i in enumerate(range(0, len(order), BATCH)):
            if bi % 20 == 0 and time.time() > stop:
                break
            idx = order[i:i + BATCH]
            k = int(rng.randint(4))
            xb, sb = _rot_in(IMG[idx].to(dev), SC[idx].to(dev), k, perm)
            yb = _rot_vec(RES[idx].to(dev), k)
            wb = WT[idx].to(dev)
            m = torch.isfinite(yb)
            out = net(xb, sb)
            l = F.smooth_l1_loss(out, torch.where(m, yb, torch.zeros_like(yb)), reduction="none")
            loss = (l * m * wb[:, None]).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        tv = time.time()
        cv = _cnn_predict(net, IMGv, SCv, dev, perm)
        inf_rate = max((time.time() - tv) / (4.0 * len(va)), 1e-7)
        if not np.all(np.isfinite(cv)):
            break
        improved = False
        for a in ALPHAS:
            s = _band_score(bv + a * cv, Yv, gv, vb)
            if s > best[0] + 1e-9:
                best = (s, a, {k2: v.detach().cpu().clone() for k2, v in net.state_dict().items()})
                improved = True
        bad = 0 if improved else bad + 1
        if bad >= PATIENCE:
            break
    if best[2] is None:
        return None
    # ponytail: the CNN is not refit on the held-out bands after alpha is chosen; refit on all
    # bands for the best epoch count if this direction shows gains.
    net.load_state_dict(best[2])
    return net, best[1], dev, perm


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
    stride = max(1, n // CNN_ROWS)
    Ps, Qs, Ys, Gs, Is, Cs = [], [], [], [], [], []
    xs = ys = None
    ori = None
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.45 * budget:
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
            ori = _ori(xs, ys)
        else:
            P, Q = _features(Xc, xs, ys)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        im, sc = _images(Xc[::stride], P[::stride], Q[::stride], ori)
        Ps.append(P[::stride].astype(np.float32))
        Qs.append(Q[::stride].astype(np.float32))
        Ys.append(Yc[::stride].astype(np.float32))
        Gs.append(g[::stride])
        Is.append(im)
        Cs.append(sc)
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
        ori = _ori(xs, ys)
    rate = (time.time() - t0) / max(rows, 1)
    test_res = 1.5 * rate * len(X_test) + 5.0      # featurising and imaging the test rows
    deadline = min(t0 + 0.90 * budget - test_res, t0 + 0.60 * budget)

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
    band = None           # (Hinv, training median d2, c, p): band-level guard
    sub = gsub = None
    try:
        if Ps:
            sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs))
            gs = max(1, len(sub[0]) // SUB_ROWS)
            gsub = tuple(a[::gs] for a in sub)
            if time.time() < deadline:
                guard = _guard(S, sst, gsub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if gsub is not None and time.time() < deadline:
            cp = _band_guard(S, sst, gsub, cols, mode, lam, guard[3] if guard else None, deadline)
            if cp is not None:
                Hi = guard[0] if guard is not None else _hinv(S["G"].sum(0), S["n"].sum(), j)
                if Hi is not None:
                    ref = float(np.median(_d2(gsub[0], gsub[1], j, Hi)))
                    if np.isfinite(ref) and ref > 0:
                        band = (Hi, ref, cp[0], cp[1])
    except Exception:
        band = None                                               # any failure: no band guard
    del Ps, Qs, Ys, Gs, gsub

    # Deep path: residual CNN, admitted only on a held-out-band gain.
    net, alpha, dev, perm = None, 0.0, None, None
    try:
        if sub is not None and Is and time.time() < t0 + 0.75 * budget:
            img = np.concatenate(Is)
            scal = np.concatenate(Cs)
            Is, Cs = [], []
            res = _fit_cnn(sub, img, scal, theta, guard, params, t0, budget, test_res, len(X_test))
            del img, scal
            if res is not None:
                net, alpha, dev, perm = res
    except Exception:
        net, alpha = None, 0.0                                    # any failure: ridge only
    del Is, Cs, sub
    use = net is not None and alpha > 0

    Hi = guard[0] if guard is not None else (band[0] if band is not None else None)
    d2t = np.zeros(len(X_test)) if band is not None else None
    s_all = np.ones(len(X_test), dtype=np.float32)
    Ti, Tc = [], []
    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        pred = np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])
        if Hi is not None:
            d2 = _d2(P, Q, j, Hi)
            if guard is not None:
                s = _shrink(d2, guard[1])
                if np.all(np.isfinite(s)):
                    pred = pred * s[:, None]
                    s_all[i:i + CHUNK] = s
            if d2t is not None:
                d2t[i:i + CHUNK] = d2
        if use:
            try:
                im, sc = _images(Xc, P, Q, ori)
                Ti.append(im)
                Tc.append(sc)
            except Exception:
                use = False
        out[i:i + CHUNK] = pred.astype(np.float32)

    if use and Ti:
        try:
            cn = _cnn_predict(net, torch.from_numpy(np.concatenate(Ti)), torch.from_numpy(np.concatenate(Tc)),
                              dev, perm, stop=t0 + 0.97 * budget)
            cn = _clean(cn) * alpha
            cn *= np.minimum(1.0, CORR_CAP / np.maximum(np.hypot(cn[:, 0], cn[:, 1]), 1e-9))[:, None]
            out += (cn * s_all[:, None]).astype(np.float32)
        except Exception:
            pass                                                  # any failure: ridge only

    if band is not None:
        _, ref, c, p = band
        gt = _bands(X_test)
        for h in np.unique(gt):
            r = gt == h
            if r.sum() < BAND_MIN_ROWS:
                continue
            fac = _band_factor(float(np.median(d2t[r])) / ref, c, p)
            if fac < 1.0:
                out[r] *= np.float32(fac)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
