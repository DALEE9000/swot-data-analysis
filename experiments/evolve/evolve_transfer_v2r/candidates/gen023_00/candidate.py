"""SWOTxAI evolve candidate: complex ridge with anisotropic gain regressors + row-level extrapolation guard (2026-12-04).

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

MODEL (unchanged from the parent). Complex (rotation-equivariant) ridge, no intercept,
leave-one-latitude-band-out selection of regressor subset, weighting mode and ridge:

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

Regressor superset (index: regressor)
    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-15 : e * conj(z) for z = regressors 0, 2, 4, 5, 6, 7 (anisotropic partners), with
            e = m^2 / (|m|^2 + M0^2) the squared unit vector of the stencil-mean time-mean
            geostrophic current m = mean(ugos - ugosa) + i mean(vgos - vgosa).

NEW IN THIS GENERATION: ROW-LEVEL EXTRAPOLATION GUARD (grafted from gen022_01). With
H = E[z z^H] over the selected regressors, each prediction is multiplied by

    s = min(1, sqrt(tau / d2)),   d2 = z^H H^-1 z   (rotation-invariant Mahalanobis norm)

so a row whose regressors lie outside the training cloud (Gulf Stream speeds seen by a fit
trained on European shelves, trade winds seen by a mid-latitude fit) keeps its direction but
has its amplitude pulled back to the edge of the cloud. tau is a training quantile of d2 chosen
by leave-one-latitude-band-out on a strided row subsample, with "no guard" as a candidate; the
guard is used only when it raises the held-out-band score.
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
SUBSETS = (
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
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)   # relative to the Gram diagonal
MODES = ("pooled", "balanced")

# Row-level extrapolation guard
SUB_ROWS = 300_000          # target size of the strided row subsample used to tune the guard
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)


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


def _select(S, sst, deadline):
    """Leave-one-band-out choice of (subset, mode, ridge). Falls back on the first configuration."""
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
    """Choose the d2 quantile by leave-one-band-out on the subsample. Returns (Hinv, tau) or
    None when no guard is best (or anything is degenerate)."""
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
        Yh = Y[rows].astype(np.float64)
        pred = _predict(P[rows].astype(np.float64), Q[rows].astype(np.float64), theta)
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
        for k, tau in enumerate([np.inf] + list(np.quantile(d2[~rows], QUANTS))):
            s = _shrink(d2h, tau)
            r2 = [1.0 - float(((pred[m, c] * s[m] - y) ** 2).sum()) / st for m, y, st, c in comps]
            scores[k].append(max(float(np.mean(r2)), -1.0))

    if len(scores[0]) >= 3:
        means = [float(np.mean(s)) for s in scores]
        best = int(np.argmax(means))
        if best == 0 or means[best] <= means[0] + 1e-9:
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
    stride = max(1, n // SUB_ROWS)
    subP, subQ, subY, subG = [], [], [], []
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.55 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        P, Q = _features(Xc)
        g = _bands(Xc)
        Y = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        _accumulate(P, Q, g, Y, S)
        subP.append(P[::stride].astype(np.float32))
        subQ.append(Q[::stride].astype(np.float32))
        subY.append(Y[::stride].astype(np.float32))
        subG.append(g[::stride])
        rows += len(Xc)
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.90 * budget - (1.3 * rate * len(X_test) + 5.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, min(deadline, t0 + 0.70 * budget))
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:                                             # degenerate weights: plain fit
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    guard = None
    try:
        if subP and time.time() < deadline:
            sub = (np.concatenate(subP), np.concatenate(subQ), np.concatenate(subY), np.concatenate(subG))
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    del subP, subQ, subY, subG

    j = np.array(list(cols))
    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK])
        pred = _predict(P, Q, theta)
        if guard is not None:
            s = _shrink(_d2(P, Q, j, guard[0]), guard[1])
            if np.all(np.isfinite(s)):
                pred = pred * s[:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _demo():
    """Self-check of the guard: d2 is rotation-invariant, inliers keep scale 1, an outlier is
    scaled to the threshold."""
    rng = np.random.default_rng(0)
    P = rng.normal(size=(5000, M))
    Q = rng.normal(size=(5000, M))
    S = {"G": np.zeros((NG, 2, 2 * M, 2 * M)), "b": np.zeros((NG, 2, 2 * M)), "n": np.zeros((NG, 2)),
         "sy": np.zeros((NG, 2)), "syy": np.zeros((NG, 2))}
    _accumulate(P, Q, np.zeros(5000, dtype=np.int64), rng.normal(size=(5000, 2)), S)
    j = np.arange(6)
    Hi = _hinv(S["G"].sum(0), S["n"].sum(), j)
    d2 = _d2(P, Q, j, Hi)
    assert abs(d2.mean() - len(j)) < 0.5                         # E[z^H H^-1 z] = number of regressors
    c, s = np.cos(0.7), np.sin(0.7)                              # rotate every vector by 0.7 rad
    assert np.allclose(_d2(c * P - s * Q, s * P + c * Q, j, Hi), d2)
    tau = float(np.quantile(d2, 0.99))
    assert (_shrink(d2, tau) == 1.0).mean() > 0.98
    big = _d2(10.0 * P[:1], 10.0 * Q[:1], j, Hi)
    assert np.allclose(_shrink(big, tau) ** 2 * big, tau)


if __name__ == "__main__":
    _demo()
    print("ok")
