"""SWOTxAI evolve candidate: band-balanced complex ridge with a separate gain for the standing mean current (2026-12-03).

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
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4 (used here only
to group training rows into latitude bands, never as a regressor).
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE. Complex (rotation-equivariant) ridge, no intercept, no network:

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

    0-3 : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 windows (capped)
    4-5 : 10 m wind W and |W| W
    6-7 : STANDING MEAN CURRENT (ugos - ugosa) averaged over 9x9 and 3x3 (capped)     [new]

NEW IN THIS GENERATION. The parent passes the mean current (the part of ugos that comes from the
mean dynamic topography, least reliable near the coast) with the same gain as the time-varying
anomaly, so an error in it is a constant offset over a whole unseen region (eu_norway v -0.21,
prvi v -0.27). Since a z_total + b z_mean = a z_anom + (a + b) z_mean, regressors 6-7 let the
ridge learn a separate gain and veering for the standing current. They are vectors and enter
through two complex coefficients, so they give little handle on location.

FITTING (unchanged from the parent, plus the subset choice):
  1. Normal equations are accumulated per latitude band (|f_1e4| bins of width BIN) and per
     target component, with the target sums needed for SST.
  2. "Balanced" fit: minimise the sum over bands and components of SSE / SST; bands with fewer
     than N_MIN rows are down-weighted in proportion to their row count.
  3. Leave-one-band-out cross-validation, closed form from the stored Gram matrices, selects the
     regressor subset, the ridge and balanced-vs-pooled. Each held-out band scores
     mean(R2_u, R2_v) floored at -1, as in the harness. The extended subset must beat the
     parent's subset by MIN_GAIN, otherwise the fit is exactly the parent's.
"""
import time

import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
MEAN_WINDOWS = (9, 3)       # windows of the standing mean current
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
CHUNK = 200_000

M = 8                       # size of the regressor superset
BASE = (0, 1, 2, 3, 4, 5)   # the parent's regressors
SUBSETS = (BASE, BASE + (6, 7))
MIN_GAIN = 0.002            # held-out-band gain the extended subset must show to be admitted

BIN = 0.05                  # width of a latitude band in f_1e4 units (about 3-4 degrees at mid-latitudes)
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)   # relative to the Gram diagonal
MODES = ("pooled", "balanced")


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _window_means(a, b, ok, windows):
    """Capped window means of the vector field (a, b) over valid cells, widest first; a window
    with no valid cell falls back on the next wider one (zero if none)."""
    a = np.where(ok, a, 0.0)
    b = np.where(ok, b, 0.0)
    P, Q = [], []
    prev_u = np.zeros(len(a))
    prev_v = np.zeros(len(a))
    for w in windows:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, a[:, idx].sum(1) / d, prev_u)
        mv = np.where(have, b[:, idx].sum(1) / d, prev_v)
        prev_u, prev_v = mu, mv
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(mu, mv), 1e-9))
        P.append(mu * s)
        Q.append(mv * s)
    return P, Q


def _features(X):
    """Return (P, Q): real and imaginary parts of the M complex regressors, shape (n, M), finite."""
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    P, Q = _window_means(gu, gv, ok, WINDOWS)

    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc      # stencil mean; zero if no wind at all
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)
    P += [cu * 0.01, cu * sp * 0.001]             # scaled to roughly current-sized units
    Q += [cv * 0.01, cv * sp * 0.001]

    # Standing mean current: total minus anomaly, on cells where both are valid.
    au, av = _block(X, "ugosa_filtered"), _block(X, "vgosa_filtered")
    ok2 = ok & np.isfinite(au) & np.isfinite(av)
    Pm, Qm = _window_means(gu - au, gv - av, ok2, MEAN_WINDOWS)
    P += Pm
    Q += Qm
    P = np.nan_to_num(np.column_stack(P), nan=0.0, posinf=0.0, neginf=0.0)
    Q = np.nan_to_num(np.column_stack(Q), nan=0.0, posinf=0.0, neginf=0.0)
    return P, Q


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
    """Parent's subset first; the extended subset is admitted only with a MIN_GAIN margin."""
    cols, mode, lam = SUBSETS[0], MODES[0], RIDGES[0]
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 3:
        return cols, mode, lam
    score, mode, lam = _cv(S, sst, cols, folds, deadline)
    if not np.isfinite(score):
        return cols, MODES[0], RIDGES[0]
    for cand in SUBSETS[1:]:
        if time.time() > deadline:
            break
        sc, md, lm = _cv(S, sst, cand, folds, deadline)
        if sc > score + MIN_GAIN:
            score, cols, mode, lam = sc, cand, md, lm
    return cols, mode, lam


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    np.random.seed(int(params.get("seed", 0)))     # the fit is deterministic; seeded per contract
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
        if time.time() - t0 > 0.6 * budget:
            break
        _accumulate(X_train[i:i + CHUNK], Y_train[i:i + CHUNK], S)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, t0 + 0.65 * budget)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:                                             # degenerate: parent's plain fit
        theta = _solve(S, _weights(S, sst, MODES[0]), RIDGES[0], SUBSETS[0])
    if theta is None:
        return out
    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK])
        out[i:i + CHUNK, 0] = (P @ ar - Q @ ai).astype(np.float32)
        out[i:i + CHUNK, 1] = (Q @ ar + P @ ai).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
