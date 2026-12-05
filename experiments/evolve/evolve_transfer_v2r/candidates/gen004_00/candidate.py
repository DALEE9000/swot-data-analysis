"""SWOTxAI evolve candidate: complex ridge with anisotropic (mean-flow-axis) gain regressors (2026-12-03).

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
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4 (used to group
training rows into latitude bands and to scale the wind regressors by 1/sqrt(|f|)).
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE. Same model family as the parent - complex (rotation-equivariant) ridge, no
intercept, latitude-band-balanced objective, leave-one-band-out selection:

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

NEW: anisotropic gain. The parent applies one isotropic complex gain to each vector regressor,
but near a coast the response is polarised along the isobaths (weak cross-shore response). The
stencil-mean TIME-MEAN geostrophic current m = mean(ugos - ugosa) + i mean(vgos - vgosa) gives
the local along-flow axis. With e = m^2 / (|m|^2 + M0^2) (squared unit vector, sign-invariant,
fading to zero where the mean flow is weak), the conjugate-linear regressor e * conj(z) is still
rotation-equivariant, and

    u + i v = a z + b e conj(z)   =>   gain a + b along the mean-flow axis, a - b across it.

The mean current enters only as an orientation multiplying dynamic regressors with global
coefficients, so it cannot encode a location or a constant offset.

The regressor SUPERSET is (index: regressor)
    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-15 : e * conj(z) for z = regressors 0, 2, 4, 5, 6, 7 (anisotropic partners)
One Gram matrix is accumulated for the superset; the cross-validation then chooses, in closed
form, the regressor subset (SUBSETS, parent's four first), balanced-vs-pooled and the ridge.
Unused regressors get a zero coefficient.
"""
import time

import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| in the Ekman scaling (about 8 degrees latitude)
M0 = 0.02                   # m/s, mean-flow speed below which the anisotropy axis fades out
CHUNK = 200_000

ANISO_OF = (0, 2, 4, 5, 6, 7)   # regressors that get an anisotropic partner (indices 10-15)
M = 16                          # size of the regressor superset
SUBSETS = (                     # first four = parent's
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
    ("base+aniso", (0, 1, 2, 3, 4, 5, 10, 11, 12, 13)),
    ("ekman+aniso", (0, 1, 2, 3, 6, 7, 10, 11, 14, 15)),
    ("base+anom+aniso", (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13)),
    ("ekman+anom+aniso", (0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 14, 15)),
)

BIN = 0.05                  # width of a latitude band in f_1e4 units (about 3-4 degrees at mid-latitudes)
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)   # relative to the Gram diagonal; first = parent
MODES = ("pooled", "balanced")                        # first = parent


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _multiscale(gu, gv, windows):
    """Capped window means of a vector field, widest first, each falling back on the wider one."""
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    P, Q = [], []
    prev_u = np.zeros(len(gu))
    prev_v = np.zeros(len(gu))
    for w in windows:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, gu[:, idx].sum(1) / d, prev_u)
        mv = np.where(have, gv[:, idx].sum(1) / d, prev_v)
        prev_u, prev_v = mu, mv
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(mu, mv), 1e-9))
        P.append(mu * s)
        Q.append(mv * s)
    return P, Q


def _absf(X):
    f = np.abs(np.asarray(X[:, -1], dtype=np.float64))
    return np.where(np.isfinite(f), f, 1.0)


def _axis(gu, gv, au, av):
    """Squared unit vector e = m^2 / (|m|^2 + M0^2) of the stencil-mean time-mean current m."""
    du, dv = gu - au, gv - av
    ok = np.isfinite(du) & np.isfinite(dv)
    cnt = np.maximum(ok.sum(1), 1)
    mu = np.where(ok, du, 0.0).sum(1) / cnt       # zero (isotropic) when no valid cell
    mv = np.where(ok, dv, 0.0).sum(1) / cnt
    den = mu * mu + mv * mv + M0 * M0
    return (mu * mu - mv * mv) / den, 2.0 * mu * mv / den


def _features(X):
    """Return (P, Q): real and imaginary parts of the M complex regressors, shape (n, M), finite."""
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    au, av = _block(X, "ugosa_filtered"), _block(X, "vgosa_filtered")
    P, Q = _multiscale(gu, gv, WINDOWS)
    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc      # stencil mean; zero if no wind at all
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)
    e = 1.0 / np.sqrt(np.maximum(_absf(X), F_MIN))   # Ekman scaling, about 1 at 45 degrees
    P += [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001]
    Q += [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001]
    Pa, Qa = _multiscale(au, av, ANOM_WINDOWS)
    P += Pa
    Q += Qa
    # Anisotropic partners: e * conj(z) = (er x + ei y) + i (ei x - er y).
    er, ei = _axis(gu, gv, au, av)
    Pn = [er * P[k] + ei * Q[k] for k in ANISO_OF]
    Qn = [ei * P[k] - er * Q[k] for k in ANISO_OF]
    P = np.column_stack(P + Pn)
    Q = np.column_stack(Q + Qn)
    return np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)


def _bands(X):
    f = np.abs(np.nan_to_num(np.asarray(X[:, -1], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _accumulate(X, Y, S):
    """Add one chunk to the per-band, per-component sufficient statistics S."""
    P, Q = _features(X)
    Y = np.asarray(Y, dtype=np.float64)
    g = _bands(X)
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


def _select(S, sst, deadline):
    """Leave-one-band-out choice of (subset, mode, ridge). Falls back on the parent's configuration."""
    best = (SUBSETS[0][1], MODES[0], RIDGES[0])
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 3:
        return best
    best_score = -np.inf
    for _, cols in SUBSETS:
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
                if len(scores) >= 3 and np.mean(scores) > best_score + 1e-9:
                    best_score = float(np.mean(scores))
                    best = (cols, mode, lam)
    return best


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
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.55 * budget:
            break
        _accumulate(X_train[i:i + CHUNK], Y_train[i:i + CHUNK], S)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, t0 + 0.62 * budget)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:                                             # degenerate weights: parent's fit
        theta = _solve(S, _weights(S, sst, MODES[0]), RIDGES[0], SUBSETS[0][1])
    if theta is None:
        return out
    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK])
        out[i:i + CHUNK, 0] = (P @ ar - Q @ ai).astype(np.float32)
        out[i:i + CHUNK, 1] = (Q @ ar + P @ ai).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
