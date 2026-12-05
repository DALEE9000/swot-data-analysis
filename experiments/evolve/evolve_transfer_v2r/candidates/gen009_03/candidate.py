"""SWOTxAI evolve candidate: frame-canonicalised boosted trees on a complex-ridge first guess (2026-12-03).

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

THIS CANDIDATE (wildcard). Two stages.

  WIDE PATH (plumbing reused from gen007_00). A complex ridge u + i v = sum_k a_k z_k over
  rotation-equivariant moments z_k of the stencil (multi-scale geostrophic means, wind, Ekman
  wind, anomaly means, ssha plane-fit gradients, velocity-gradient tensor terms, coherence-
  attenuated means, alongshore / cross-shore terms), with leave-one-latitude-band-out choice of
  regressor groups, weighting mode and ridge. It gives a first guess p.

  NEW CORE: FRAME-CANONICALISED BOOSTED TREES. With e = p / |p| the unit direction of the first
  guess, every regressor is rotated into that frame, z_k conj(e), which is rotation INVARIANT;
  so are the scalars vort/f, div/f, |strain|/f, the coherence factors, the coverage, the wind
  speed, the geostrophic speeds and |p|. Two histogram gradient-boosted regressors predict the
  along-guess and cross-guess parts of the residual, (y - p) conj(e), from these invariants;
  the correction is rotated back with e. Any function of invariants times e is rotation
  equivariant, so the nonlinear learner keeps the symmetry that made the ridge transfer, and
  it never sees latitude, mdt or an absolute direction. Trees can express what a fixed complex
  gain cannot: saturation at high speed, gain and veering that depend on flow state.

  The trees are fitted with every third populated latitude band held out; the blend weight
  alpha of the correction is chosen on those unseen bands (alpha = 0, the plain ridge, unless a
  larger alpha gains at least MIN_GAIN).

ROW-LEVEL EXTRAPOLATION GUARD. Kept from the parent at a fixed training quantile (0.99) of the
Mahalanobis norm d2 = z^H H^-1 z: predictions are scaled by min(1, sqrt(tau / d2)). The parent's
cross-validated row and band guards are dropped so that the effect of the new core is isolated.
"""
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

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
MIN_GAIN = 0.002

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
N_MIN = 2000
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

GUARD_Q = 0.99              # fixed training quantile of d2 for the row guard
MAHA_EPS = 1e-2

# Boosted-tree core
TREE_ROWS = 400_000         # strided row subsample the trees are fitted on
VAL_MIN_ROWS = 500          # subsample rows a latitude band needs to count as populated
ALPHAS = (0.25, 0.5, 0.75, 1.0)   # blend weights of the tree correction (0 = ridge only)
TREE_STEP = 40              # boosting iterations added between time checks
TREE_MAX_ITER = 200
TREE_LR = 0.08
TREE_LEAVES = 31
TREE_MIN_LEAF = 200
TREE_L2 = 1.0
CORR_CAP = 1.0              # m/s cap on each component of the tree correction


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
    of window w."""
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
    """Wiener factor q = |mean|^2 / (|mean|^2 + within-window vector variance) and valid count."""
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
    """Return (P, Q, Sc): real / imaginary parts of the M complex regressors and a block of
    rotation-invariant scalars. xs, ys = +-1 are the orientation of the stencil axes."""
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

    # Rotation-invariant scalars for the tree core (no latitude, no mdt, no absolute direction).
    Sc = [vort, div, np.hypot(sr, si), q9, q5, c9, sp * 0.1,
          np.hypot(P[0], Q[0]), np.hypot(P[2], Q[2]), np.hypot(Pa[0], Qa[0]), np.hypot(mcu, mcv)]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q)), _clean(np.column_stack(Sc))


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _accumulate(P, Q, g, Y, S):
    """Add one chunk to the per-band, per-component sufficient statistics S."""
    for h in np.unique(g):
        r = g == h
        Ph, Qh, Yh = P[r], Q[r], Y[r]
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


# -------------------------------------------------------------------------- row guard (fixed q)

def _hinv(G2, n, j):
    """Inverse of the Hermitian second moment H = E[z z^H] over regressors j."""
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
    Z = P[:, j].astype(np.float64) + 1j * Q[:, j].astype(np.float64)
    return np.maximum(np.real(((Z.conj() @ Hi) * Z).sum(1)), 0.0)


# ------------------------------------------------------------------ frame-canonicalised trees

def _frame(P, Q, theta):
    """Ridge first guess (pu, pv) and the invariant tree inputs in the frame of its direction."""
    ar, ai = theta[:M], theta[M:]
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)
    pu = P @ ar - Q @ ai
    pv = Q @ ar + P @ ai
    mag = np.hypot(pu, pv)
    ok = mag > 1e-6
    d = np.maximum(mag, 1e-6)
    er = np.where(ok, pu / d, 1.0)
    ei = np.where(ok, pv / d, 0.0)
    return pu, pv, mag, er, ei


def _invariants(P, Q, Sc, mag, er, ei):
    """z_k conj(e) for every regressor (real, imaginary), the invariant scalars and |p|."""
    A = P * er[:, None] + Q * ei[:, None]
    B = Q * er[:, None] - P * ei[:, None]
    return np.hstack([A, B, Sc, mag[:, None]]).astype(np.float32)


def _correction(models, F, er, ei):
    """Tree prediction of the residual in the guess frame, rotated back to (u, v)."""
    ca = np.clip(models[0].predict(F), -CORR_CAP, CORR_CAP)
    cc = np.clip(models[1].predict(F), -CORR_CAP, CORR_CAP)
    return np.column_stack([ca * er - cc * ei, ca * ei + cc * er])


def _fit_trees(F, ta, tc, seed, deadline):
    """Two boosted regressors (along-guess, cross-guess), grown in steps with a time check."""
    models = [
        HistGradientBoostingRegressor(
            learning_rate=TREE_LR, max_iter=TREE_STEP, max_leaf_nodes=TREE_LEAVES,
            min_samples_leaf=TREE_MIN_LEAF, l2_regularization=TREE_L2,
            early_stopping=False, warm_start=True, random_state=seed + i)
        for i in range(2)
    ]
    done = 0
    while done < TREE_MAX_ITER:
        t1 = time.time()
        for m, t in zip(models, (ta, tc)):
            m.set_params(max_iter=done + TREE_STEP)
            m.fit(F, t)
        done += TREE_STEP
        if time.time() + 1.5 * (time.time() - t1) > deadline:
            break
    return models


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (as the harness floors)."""
    out = []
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
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


def _tree_core(sub, theta, seed, deadline):
    """Fit the trees with every third populated latitude band held out and choose the blend
    weight on those bands. Returns (models, alpha) or None (ridge only)."""
    P, Q, Sc, Y, g = sub
    counts = np.bincount(g, minlength=NG)
    pop = [h for h in range(NG) if counts[h] >= VAL_MIN_ROWS]
    if len(pop) < 3:
        return None
    val_bands = pop[1::3]
    val = np.isin(g, val_bands)
    pu, pv, mag, er, ei = _frame(P, Q, theta)
    F = _invariants(P, Q, Sc, mag, er, ei)
    Y = Y.astype(np.float64)
    fit = ~val & np.isfinite(Y[:, 0]) & np.isfinite(Y[:, 1])
    if fit.sum() < 20_000 or val.sum() < 1000:
        return None
    du = Y[fit, 0] - pu[fit]
    dv = Y[fit, 1] - pv[fit]
    ta = du * er[fit] + dv * ei[fit]          # (y - p) conj(e): along-guess part
    tc = dv * er[fit] - du * ei[fit]          # cross-guess part
    # ponytail: trees are not refitted on all bands after alpha is chosen; refit if budget allows
    models = _fit_trees(F[fit], ta, tc, seed, deadline)
    base = np.column_stack([pu[val], pv[val]])
    corr = _correction(models, F[val], er[val], ei[val])
    Yv, gv = Y[val], g[val]
    best_alpha, best = 0.0, _band_score(base, Yv, gv, val_bands)
    floor = best + MIN_GAIN
    for a in ALPHAS:
        sc = _band_score(base + a * corr, Yv, gv, val_bands)
        if sc > max(best, floor):
            best_alpha, best = a, sc
    if best_alpha <= 0.0:
        return None
    return models, best_alpha


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    stride = max(1, n // TREE_ROWS)
    Ps, Qs, Cs, Ys, Gs = [], [], [], [], []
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
            P, Q, Sc = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q, Sc = _features(Xc, xs, ys)
        else:
            P, Q, Sc = _features(Xc, xs, ys)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        Ps.append(P[::stride].astype(np.float32))
        Qs.append(Q[::stride].astype(np.float32))
        Cs.append(Sc[::stride].astype(np.float32))
        Ys.append(Yc[::stride].astype(np.float32))
        Gs.append(g[::stride])
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise the test rows and run the trees on them before the soft budget.
    deadline = t0 + 0.90 * budget - (1.4 * rate * len(X_test) + 15.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)
    # The ridge selection may use at most half of the time left; the trees get the rest.
    cols, mode, lam = _select(S, sst, min(deadline, time.time() + 0.5 * max(deadline - time.time(), 0.0)))
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    j = np.array(list(cols))
    core = None           # (models, alpha): frame-canonicalised tree correction
    Hi, tau = None, None  # row guard
    try:
        if Ps:
            sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Cs),
                   np.concatenate(Ys), np.concatenate(Gs))
            Hi = _hinv(S["G"].sum(0), S["n"].sum(), j)
            if Hi is not None:
                tau = float(np.quantile(_d2(sub[0], sub[1], j, Hi), GUARD_Q))
                if not np.isfinite(tau) or tau <= 0:
                    Hi = None
            if deadline - time.time() > 0.10 * budget:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    core = _tree_core(sub, theta, seed, deadline)
            del sub
    except Exception:
        core = None                                               # any failure: ridge only
    del Ps, Qs, Cs, Ys, Gs

    for i in range(0, len(X_test), CHUNK):
        P, Q, Sc = _features(X_test[i:i + CHUNK], xs, ys)
        pu, pv, mag, er, ei = _frame(P, Q, theta)
        pred = np.column_stack([pu, pv])
        if core is not None:
            try:
                corr = _correction(core[0], _invariants(P, Q, Sc, mag, er, ei), er, ei)
                if np.all(np.isfinite(corr)):
                    pred = pred + core[1] * corr
            except Exception:
                pass
        if Hi is not None:
            s = np.minimum(1.0, np.sqrt(tau / np.maximum(_d2(P, Q, j, Hi), 1e-12)))
            if np.all(np.isfinite(s)):
                pred = pred * s[:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
