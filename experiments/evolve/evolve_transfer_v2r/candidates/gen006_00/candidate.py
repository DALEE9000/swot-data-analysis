"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of gain experts over flow regimes (2026-12-03).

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

PLUMBING (reused from the reference). Rotation-equivariant complex regressors z_k = x_k + i y_k
built from the stencil image:

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)        [group "grad"]
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z), z the 5x5 mean velocity    [group "tensor"]
    16-18 : q9 z9, q5 z5, c9 z9 (coherence / coverage attenuated)                 [group "coh"]

A complex ridge u + i v = sum_k a_k z_k (leave-one-latitude-band-out choice of regressor
subset, weighting mode and ridge) gives the base gains a_k, and a Mahalanobis extrapolation
guard scales the prediction.

NEW PREDICTIVE CORE: GATED MIXTURE OF GAIN EXPERTS. The ridge gives every row the same gains.
Here a gating network reads rotation-INVARIANT scalars s of the row (speeds, wind speed,
wind-to-current and anomaly-to-current angles, coherence, coverage, vort/f, div/f, strain/f,
cross-scale shear; never latitude, f or mdt) and mixes N_EXP experts, each a complex
gain-correction vector D_e:

    u + i v = sum_k ( a_k + sum_e gate_e(s) D_ek ) z_k

The gains depend only on invariants and multiply equivariant regressors, so the output rotates
with the input and cannot key on location. The correction is trained (band-balanced weighted
squared error, AdamW) with every third populated latitude band held out, starting from the
ridge fitted on the same training bands, and it is kept only if it beats that ridge on the
held-out bands by MIN_GAIN. At test time the correction is added to the full-data ridge gains.
If it is rejected, or anything fails, the module returns the reference ridge prediction.
"""
import copy
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
COH_WINDOWS = (9, 5)        # windows of the coherence factor (indices 0, 1 of WINDOWS)
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)   # g / (grid spacing * 1e-4): metres per cell / f_1e4 -> m/s
INV_DXF = 1.0 / (2000.0 * 1e-4)       # (m/s per cell) / f_1e4 -> gradient / f, dimensionless
RO_CLIP = 3.0               # clip on vort/f, div/f, strain/f
CHUNK = 200_000

M = 19                      # size of the regressor superset
SUBSETS = (
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
)
GROUPS = (("grad", (10, 11, 12)), ("tensor", (13, 14, 15)), ("coh", (16, 17, 18)))
MIN_GAIN = 0.002            # held-out-band gain a new group (or the gain network) must show

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 600_000          # target size of the strided row subsample (guard + gain network)
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

# Gain network
N_EXP = 4                   # experts
HIDDEN = 32                 # gate width
NET_EPOCHS = 20
NET_BATCH = 8192
NET_LR = 3e-3
NET_WD = 1e-2
NET_PATIENCE = 4
INV_CLIP = 4.0              # clip on standardised invariants (bounded gate off-distribution)
BAND_MIN = 500              # subsample rows below which a band is down-weighted in the loss
W_CLIP = 20.0               # cap on a row weight relative to the mean weight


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

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc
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


# ------------------------------------------------------------------------- extrapolation guard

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


def _guard(S, sst, sub, cols, mode, lam, deadline):
    """Choose the d2 quantile by leave-one-band-out on the subsample; returns (Hinv, tau, j) or
    None when no guard is best."""
    P, Q, Y, g = sub
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    W = _weights(S, sst, mode)
    scores = [[] for _ in range(len(QUANTS) + 1)]     # index 0 = no guard
    for h in folds:
        if time.time() > deadline:
            break
        rows = g == h
        if rows.sum() < 100 or (~rows).sum() < 1000:
            continue
        W2 = W.copy()
        W2[h] = 0.0
        if W2.sum() <= 0:
            continue
        theta = _solve(S, W2, lam, cols)
        keep = np.ones(NG, dtype=bool)
        keep[h] = False
        Hi = _hinv(S["G"][keep].sum(0), S["n"][keep].sum(), j)
        if theta is None or Hi is None:
            continue
        d2 = _d2(P, Q, j, Hi)
        taus = [np.inf] + list(np.quantile(d2[~rows], QUANTS))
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
            continue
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
    return Hi, tau, j


# ------------------------------------------------------------- gated mixture of gain experts

def _invariants(P, Q):
    """Rotation-invariant scalars of each row, derived from the regressors alone (no latitude,
    f or mdt): the gate's only inputs."""
    z = P.astype(np.float64) + 1j * Q.astype(np.float64)
    a9, a5, a1 = np.abs(z[:, 0]), np.abs(z[:, 1]), np.abs(z[:, 3])
    w = z[:, 4] * 100.0                                   # 10 m wind, m/s
    aw = np.abs(w)
    an = np.abs(z[:, 9])                                  # 3x3 anomaly speed
    cw = z[:, 0] * np.conj(w) / (a9 * aw + 1e-3)          # current relative to the wind
    ca = z[:, 9] * np.conj(z[:, 0]) / (an * a9 + 1e-4)    # anomaly relative to the total
    q9 = np.clip(np.abs(z[:, 16]) / (a9 + 1e-6), 0.0, 1.0)
    q5 = np.clip(np.abs(z[:, 17]) / (a5 + 1e-6), 0.0, 1.0)
    c9 = np.clip(np.abs(z[:, 18]) / (a9 + 1e-6), 0.0, 1.0)
    d5 = a5 * a5 + 1e-8
    vort = np.clip(np.real(z[:, 13] * np.conj(z[:, 1])) / d5, -RO_CLIP, RO_CLIP)
    div = np.clip(np.real(z[:, 14] * np.conj(z[:, 1])) / d5, -RO_CLIP, RO_CLIP)
    strain = np.clip(np.abs(z[:, 15]) / (a5 + 1e-6), 0.0, 1.5 * RO_CLIP)
    shear = np.abs(z[:, 3] - z[:, 0]) / (a9 + a1 + 0.02)
    s = np.column_stack([a9, a1, aw * 0.1, an, cw.real, cw.imag, ca.real, ca.imag,
                         q9, q5, c9, vort, div, strain, shear])
    return _clean(s).astype(np.float32)


class _GainNet(torch.nn.Module):
    def __init__(self, n_in, m):
        super().__init__()
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(n_in, HIDDEN), torch.nn.SiLU(),
            torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.SiLU(),
            torch.nn.Linear(HIDDEN, N_EXP),
        )
        self.D = torch.nn.Parameter(0.02 * torch.randn(N_EXP, m, 2))   # small noise breaks symmetry

    def forward(self, s, P, Q, base):
        g = torch.softmax(self.gate(s), dim=-1)
        a = base.unsqueeze(0) + torch.einsum("ne,emc->nmc", g, self.D)
        ar, ai = a[..., 0], a[..., 1]
        return torch.stack([(P * ar - Q * ai).sum(1), (Q * ar + P * ai).sum(1)], dim=1)


def _base_tensor(theta, j, dev):
    return torch.tensor(np.column_stack([theta[j], theta[j + M]]), dtype=torch.float32, device=dev)


def _net_forward(model, s, P, Q, base, dev, step=100_000):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(s), step):
            out.append(model(s[i:i + step].to(dev), P[i:i + step].to(dev), Q[i:i + step].to(dev), base).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _row_weights(Y, g):
    """Band-balanced weights: each band's weighted squared error sums to its 1 - R2 (small bands
    down-weighted), normalised to mean 1 over the valid targets and capped at W_CLIP."""
    ok = np.isfinite(Y)
    Wr = np.zeros(Y.shape, dtype=np.float64)
    for h in np.unique(g):
        r = g == h
        for c in range(2):
            m = r & ok[:, c]
            n = int(m.sum())
            if n < 20:
                continue
            y = Y[m, c].astype(np.float64)
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                Wr[m, c] = min(1.0, n / BAND_MIN) / st
    pos = Wr > 0
    if not pos.any():
        return ok.astype(np.float32)
    Wr *= pos.sum() / Wr.sum()
    return np.minimum(Wr, W_CLIP).astype(np.float32)


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v) floored at -1: the harness fitness with bands
    standing in for regions."""
    scores = []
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
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if len(scores) >= 2 else -np.inf


def _fit_gain_net(S, sst, sub, cols, mode, lam, params, deadline):
    """Train the gain correction with every third populated band held out. Returns
    (model, mu, sd, j, device) when it beats the same-bands ridge on the held-out bands by
    MIN_GAIN, else None."""
    P, Q, Y, g = sub
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 4:
        return None
    val_bands = folds[1::3]
    W = _weights(S, sst, mode)
    W[val_bands] = 0.0
    if W.sum() <= 0:
        return None
    theta_tr = _solve(S, W, lam, cols)
    if theta_tr is None:
        return None
    is_val = np.isin(g, val_bands)
    if is_val.sum() < 1000 or (~is_val).sum() < 20_000:
        return None

    seed = int(params.get("seed", 0))
    torch.manual_seed(seed)
    want = str(params.get("device", "cpu"))
    dev = torch.device(want if (want.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    j = np.array(list(cols))

    inv = _invariants(P, Q)
    mu = inv[~is_val].mean(0)
    sd = inv[~is_val].std(0) + 1e-6
    s_all = torch.from_numpy(np.clip((inv - mu) / sd, -INV_CLIP, INV_CLIP).astype(np.float32))
    del inv
    P_all = torch.from_numpy(np.ascontiguousarray(P[:, j], dtype=np.float32))
    Q_all = torch.from_numpy(np.ascontiguousarray(Q[:, j], dtype=np.float32))
    tr = torch.from_numpy(np.flatnonzero(~is_val))
    va = torch.from_numpy(np.flatnonzero(is_val))
    Ytr = Y[~is_val]
    w_tr = torch.from_numpy(_row_weights(Ytr, g[~is_val]))
    y_tr = torch.from_numpy(np.nan_to_num(Ytr, nan=0.0).astype(np.float32))
    s_tr, P_tr, Q_tr = s_all[tr], P_all[tr], Q_all[tr]
    s_va, P_va, Q_va = s_all[va], P_all[va], Q_all[va]
    Yva, gva = Y[is_val], g[is_val]
    del s_all, P_all, Q_all

    base = _base_tensor(theta_tr, j, dev)
    Pv, Qv = P_va.numpy().astype(np.float64), Q_va.numpy().astype(np.float64)
    ar, ai = theta_tr[j], theta_tr[j + M]
    ridge_score = _band_score(np.column_stack([Pv @ ar - Qv @ ai, Qv @ ar + Pv @ ai]), Yva, gva, val_bands)
    del Pv, Qv
    if not np.isfinite(ridge_score):
        return None

    model = _GainNet(s_tr.shape[1], len(j)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=NET_LR, weight_decay=NET_WD)
    gen = torch.Generator().manual_seed(seed)
    n_tr = len(s_tr)
    best_score, best_state, bad = ridge_score, None, 0
    for _ in range(max(1, min(int(params.get("max_epochs", NET_EPOCHS)), NET_EPOCHS))):
        if time.time() > deadline:
            break
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        for b in range(0, n_tr, NET_BATCH):
            if (b // NET_BATCH) % 20 == 0 and time.time() > deadline:
                break
            idx = perm[b:b + NET_BATCH]
            pred = model(s_tr[idx].to(dev), P_tr[idx].to(dev), Q_tr[idx].to(dev), base)
            loss = (w_tr[idx].to(dev) * (pred - y_tr[idx].to(dev)) ** 2).mean()
            if not torch.isfinite(loss):
                return None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        score = _band_score(_net_forward(model, s_va, P_va, Q_va, base, dev), Yva, gva, val_bands)
        if np.isfinite(score) and score > best_score + 1e-5:
            best_score, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= NET_PATIENCE:
                break
    if best_state is None or best_score < ridge_score + MIN_GAIN:
        return None
    model.load_state_dict(best_state)
    model.eval()
    return model, mu, sd, j, dev


def _net_predict(net, P, Q, theta):
    """Full-data ridge gains plus the learned regime-dependent correction."""
    model, mu, sd, j, dev = net
    s = torch.from_numpy(np.clip((_invariants(P, Q) - mu) / sd, -INV_CLIP, INV_CLIP).astype(np.float32))
    Pj = torch.from_numpy(np.ascontiguousarray(P[:, j], dtype=np.float32))
    Qj = torch.from_numpy(np.ascontiguousarray(Q[:, j], dtype=np.float32))
    return _net_forward(model, s, Pj, Qj, _base_tensor(theta, j, dev), dev)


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

    guard = None
    net = None
    sub = None
    if Ps:
        sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs))
    del Ps, Qs, Ys, Gs
    try:
        if sub is not None and time.time() < deadline:
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if sub is not None and time.time() < deadline:
            net = _fit_gain_net(S, sst, sub, cols, mode, lam, params, deadline)
    except Exception:
        net = None                                                # any failure: plain ridge
    del sub

    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK], xs, ys)
        pred = np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])
        if net is not None:
            try:
                alt = _net_predict(net, P, Q, theta)
                if alt.shape == pred.shape and np.all(np.isfinite(alt)):
                    pred = alt
            except Exception:
                pass
        if guard is not None:
            Hi, tau, j = guard
            s = _shrink(_d2(P, Q, j, Hi), tau)
            if np.all(np.isfinite(s)):
                pred = pred * s[:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
