"""SWOTxAI evolve candidate: rotation-equivariant multi-scale complex linear model (2026-12-03).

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
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4 (unused here).
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE. Complex (rotation-equivariant) ridge regression with no intercept:

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

Regressors z_k: geostrophic velocity averaged over the centre cell, 3x3, 5x5 and 9x9 windows
(missing windows filled from the next wider one, zero if the whole stencil is empty; magnitude
capped at GEO_CAP), the 10 m wind W, and the quadratic stress proxy |W| W. Because every
coefficient is a complex scalar, the model cannot encode a coast orientation or a regional mean
current, only isotropic gains and rotation angles - the part that should transfer between coasts.
Fitted by stacked real normal equations so rows with a single valid target component still count.
"""
import time

import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
RIDGE = 1e-4                # relative to the diagonal of the Gram matrix
CHUNK = 200_000


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _features(X):
    """Return (P, Q): real and imaginary parts of the complex regressors, shape (n, m), finite."""
    n = len(X)
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    P, Q = [], []
    prev_u = np.zeros(n)
    prev_v = np.zeros(n)
    for w in WINDOWS:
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
    return np.column_stack(P), np.column_stack(Q)


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    m = len(WINDOWS) + 2
    G = np.zeros((2 * m, 2 * m))
    b = np.zeros(2 * m)
    n = len(X_train)
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    order = starts[::2] + starts[1::2]
    for i in order:
        if time.time() - t0 > 0.6 * budget:
            break
        P, Q = _features(X_train[i:i + CHUNK])
        Y = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
        mu = np.isfinite(Y[:, 0])
        mv = np.isfinite(Y[:, 1])
        Du = np.hstack([P[mu], -Q[mu]])
        Dv = np.hstack([Q[mv], P[mv]])
        G += Du.T @ Du + Dv.T @ Dv
        b += Du.T @ Y[mu, 0] + Dv.T @ Y[mv, 1]
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return out
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    ar, ai = theta[:m], theta[m:]
    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK])
        out[i:i + CHUNK, 0] = (P @ ar - Q @ ai).astype(np.float32)
        out[i:i + CHUNK, 1] = (Q @ ar + P @ ai).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
