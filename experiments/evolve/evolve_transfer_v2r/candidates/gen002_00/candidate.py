"""SWOTxAI evolve candidate: rotation-equivariant complex ridge, anomaly / mean-current split of
the geostrophic regressor, conservative leave-one-latitude-band-out selection (2026-12-03).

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

THIS CANDIDATE. Same family as the parent, complex ridge regression with no intercept:

    u + i v = shrink * sum_k a_k z_k,   a_k complex (gain + veering angle)

with the configuration selected by leave-one-latitude-band-out cross-validation on the harness
metric. NEW: the total geostrophic velocity (ugos) is also offered split into its time-varying
anomaly (ugosa) and the fixed mean current (ugos - ugosa, from the mean dynamic topography, which
is unreliable near coasts), each with its own complex gain. The model stays rotation-equivariant
and intercept-free, so the static mean current enters only through one global gain and angle and
cannot be used to key on location. The search keeps the proven default configuration unless a
challenger beats it by MARGIN in cross-validation score (guards against selection noise).

Superset of complex regressors (index):
  0-3   total geostrophic velocity, windows 9/5/3/1, speed capped at 1.5 m/s
  4-7   the same, capped at 0.6 m/s
  8, 9  wind W and |W| W
  10,11 the same, scaled by sqrt(f0 / |f|) (Ekman scaling)
  12-15 anomaly geostrophic velocity, windows 9/5/3/1, capped at 1.5 m/s
  16,17 mean geostrophic current (total - anomaly), windows 9 and 3, capped at 1.5 m/s
"""
import itertools
import time

import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAPS = (1.5, 0.6)       # m/s, isotropic caps on geostrophic speed
CHUNK = 200_000
M = 18                      # complex regressors in the superset

GEO_SETS = (
    (0, 1, 2, 3), (4, 5, 6, 7), (1, 2), (5, 6),          # total geostrophic velocity (parent)
    (12, 13, 14, 15, 16, 17),                             # anomaly, all windows + mean current
    (13, 14, 16, 17),                                     # anomaly 5/3 + mean current
    (13, 14, 16),                                         # anomaly 5/3 + broad mean current only
    (12, 13, 14, 15),                                     # anomaly only (mean current distrusted)
)
WIND_SETS = ((8, 9), (8,), (10, 11), ())
RIDGES = (1e-4, 1e-2, 1e-1, 1.0)            # relative to the diagonal of the Gram matrix
BALANCE = (0.0, 0.5, 1.0)                   # band weight = ((n + N0) / N0) ** -p
N0 = 20_000.0
SHRINKS = np.arange(0.4, 1.0001, 0.1)       # last entry is 1.0
DEFAULT = (GEO_SETS[0], WIND_SETS[0], RIDGES[0], 0.0, 1.0)   # the gen001_00 configuration
MARGIN = 0.01                               # CV gain a challenger needs over DEFAULT

BAND_DEG = 5.0
NG = int(180 / BAND_DEG) + 1                # last group: rows with no finite f
MIN_BAND_ROWS = 2000                        # bands smaller than this are not used as held-out folds
F_SCALE = 1.4584                            # 2 * Omega * 1e4
F0 = 1.0                                    # f_1e4 at about 43 N


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _win_means(u, v, ok):
    """Window means of (u, v) over valid cells for every window in WINDOWS (widest first); an empty
    window falls back on the next wider one, zero if the whole stencil is empty.
    Returns a list of (mu, mv, speed)."""
    n = len(u)
    u = np.where(ok, u, 0.0)
    v = np.where(ok, v, 0.0)
    out = []
    prev_u = np.zeros(n)
    prev_v = np.zeros(n)
    for w in WINDOWS:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, u[:, idx].sum(1) / d, prev_u)
        mv = np.where(have, v[:, idx].sum(1) / d, prev_v)
        prev_u, prev_v = mu, mv
        out.append((mu, mv, np.maximum(np.hypot(mu, mv), 1e-9)))
    return out


def _features(X):
    """Return (P, Q, grp): real/imaginary parts of the complex regressors (n, M), finite, and the
    latitude-band index of every row."""
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    total = _win_means(gu, gv, ok)
    au, av = _block(X, "ugosa_filtered"), _block(X, "vgosa_filtered")
    ok_a = np.isfinite(au) & np.isfinite(av)
    anom = _win_means(au, av, ok_a)
    ok_m = ok & ok_a
    with np.errstate(invalid="ignore"):
        meanc = _win_means(gu - au, gv - av, ok_m)
    del gu, gv, au, av

    P, Q = [], []
    for cap in GEO_CAPS:                                   # 0-7
        for mu, mv, speed in total:
            s = np.minimum(1.0, cap / speed)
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
    f = np.asarray(X[:, -1], dtype=np.float64)
    fin = np.isfinite(f)
    fs = np.where(fin, f, F0)
    r = np.sqrt(F0 / np.clip(np.abs(fs), 0.2, None))   # Ekman scaling, bounded near the equator
    P += [cu * 0.01, cu * sp * 0.001, cu * r * 0.01, cu * sp * r * 0.001]      # 8-11
    Q += [cv * 0.01, cv * sp * 0.001, cv * r * 0.01, cv * sp * r * 0.001]

    cap = GEO_CAPS[0]
    for mu, mv, speed in anom:                             # 12-15
        s = np.minimum(1.0, cap / speed)
        P.append(mu * s)
        Q.append(mv * s)
    for j in (0, 2):                                       # 16, 17: mean current, windows 9 and 3
        mu, mv, speed = meanc[j]
        s = np.minimum(1.0, cap / speed)
        P.append(mu * s)
        Q.append(mv * s)

    lat = np.degrees(np.arcsin(np.clip(fs / F_SCALE, -1.0, 1.0)))
    grp = np.where(fin, np.clip(((lat + 90.0) // BAND_DEG).astype(np.int64), 0, NG - 2), NG - 1)
    P = np.nan_to_num(np.column_stack(P), nan=0.0, posinf=0.0, neginf=0.0)
    Q = np.nan_to_num(np.column_stack(Q), nan=0.0, posinf=0.0, neginf=0.0)
    return P, Q, grp


def _solve(G, b, idx, ridge):
    A = G[np.ix_(idx, idx)].copy()
    dg = np.diag(A).copy()
    if not np.all(np.isfinite(A)) or dg.max() <= 0:
        return None
    A[np.diag_indices_from(A)] += ridge * dg + 1e-12 * dg.max()
    return np.linalg.lstsq(A, b[idx], rcond=None)[0]


def _real_idx(cidx):
    cidx = np.asarray(cidx, dtype=np.int64)
    return np.concatenate([cidx, cidx + M])


def _select(Gc, bc, cnt, sy, syy, t0, budget):
    """Leave-one-band-out search. Gc (NG, 2, 2M, 2M), bc (NG, 2, 2M), cnt/sy/syy (NG, 2).
    Returns (geo, wind, ridge, balance, shrink); DEFAULT unless a challenger wins by MARGIN."""
    n_g = cnt.sum(1)
    sst = syy - sy ** 2 / np.maximum(cnt, 1)
    folds = [g for g in range(NG) if n_g[g] >= MIN_BAND_ROWS and np.any((cnt[g] >= 50) & (sst[g] > 0))]
    if len(folds) < 2:
        return DEFAULT
    Gs = Gc.sum(1)                              # (NG, 2M, 2M): u and v rows stacked
    bs = bc.sum(1)
    best, best_cfg = -np.inf, DEFAULT
    default_score = None
    # BALANCE outermost with p = 0 first, so the DEFAULT configuration is the first one scored.
    for p in BALANCE:
        w = ((n_g + N0) / N0) ** (-p)
        Gtot = np.tensordot(w, Gs, axes=1)
        btot = np.tensordot(w, bs, axes=1)
        timed_out = False
        for geo, wind, ridge in itertools.product(GEO_SETS, WIND_SETS, RIDGES):
            if time.time() - t0 > 0.8 * budget:
                timed_out = True
                break
            idx = _real_idx(geo + wind)
            sub = np.ix_(idx, idx)
            score = np.zeros(len(SHRINKS))
            valid = True
            for g in folds:
                th = _solve(Gtot - w[g] * Gs[g], btot - w[g] * bs[g], idx, ridge)
                if th is None:
                    valid = False
                    break
                r2 = []
                for c in (0, 1):
                    if cnt[g, c] < 50 or sst[g, c] <= 0:
                        continue
                    tb = th @ bc[g, c][idx]
                    tGt = th @ Gc[g, c][sub] @ th
                    sse = syy[g, c] - 2.0 * SHRINKS * tb + SHRINKS ** 2 * tGt
                    r2.append(np.maximum(1.0 - sse / sst[g, c], -1.0))
                score += np.mean(r2, axis=0)
            if not valid:
                continue
            score /= len(folds)
            if p == DEFAULT[3] and geo == DEFAULT[0] and wind == DEFAULT[1] and ridge == DEFAULT[2]:
                default_score = float(score[-1])            # shrink = 1.0
            j = int(np.argmax(score))
            if score[j] > best + 1e-9:
                best, best_cfg = float(score[j]), (geo, wind, ridge, p, float(SHRINKS[j]))
        if timed_out:
            break
    if default_score is not None and best < default_score + MARGIN:
        return DEFAULT
    return best_cfg


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    Gc = np.zeros((NG, 2, 2 * M, 2 * M))
    bc = np.zeros((NG, 2, 2 * M))
    cnt = np.zeros((NG, 2))
    sy = np.zeros((NG, 2))
    syy = np.zeros((NG, 2))
    n = len(X_train)
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.5 * budget:
            break
        P, Q, grp = _features(X_train[i:i + CHUNK])
        Y = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
        D = (np.hstack([P, -Q]), np.hstack([Q, P]))
        for g in np.unique(grp):
            sel = grp == g
            for c in (0, 1):
                mk = sel & np.isfinite(Y[:, c])
                if not mk.any():
                    continue
                d = D[c][mk]
                y = Y[mk, c]
                Gc[g, c] += d.T @ d
                bc[g, c] += d.T @ y
                cnt[g, c] += len(y)
                sy[g, c] += y.sum()
                syy[g, c] += y @ y

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    if cnt.sum() == 0 or not np.all(np.isfinite(Gc)):
        return out
    geo, wind, ridge, p, shrink = _select(Gc, bc, cnt, sy, syy, t0, budget)
    w = ((cnt.sum(1) + N0) / N0) ** (-p)
    Gtot = np.tensordot(w, Gc.sum(1), axes=1)
    btot = np.tensordot(w, bc.sum(1), axes=1)
    idx = _real_idx(geo + wind)
    th = _solve(Gtot, btot, idx, ridge)
    if th is None:
        return out
    theta = np.zeros(2 * M)
    theta[idx] = shrink * th
    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        P, Q, _ = _features(X_test[i:i + CHUNK])
        out[i:i + CHUNK, 0] = (P @ ar - Q @ ai).astype(np.float32)
        out[i:i + CHUNK, 1] = (Q @ ar + P @ ai).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
