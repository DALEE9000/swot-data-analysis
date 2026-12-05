"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of gain experts on the ridge residual (2026-12-03).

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

PLUMBING (reused from gen007_00, unchanged). A complex ridge u + i v = sum_k a_k z_k over
rotation-equivariant stencil moments z_k (multiscale geostrophic means, wind, Ekman-scaled wind,
anomaly means, ssha plane-fit gradients, velocity-gradient tensor terms, coherence-attenuated
means, alongshore / cross-shore "aniso" terms), with regressor groups, weighting mode and ridge
chosen by leave-one-latitude-band-out, plus the row-level and band-level Mahalanobis
extrapolation guards.

NEW PREDICTIVE CORE (wildcard): GATED MIXTURE OF GAIN EXPERTS, trained by gradient descent on
the ridge residual. The ridge gives every regressor ONE complex gain for all flow regimes. Here
a small network reads ROTATION-INVARIANT, dimensionless regime scalars s (log speeds of the
geostrophic flow and of the wind, window coherence, valid-cell fraction, vort/f, div/f,
strain/f, the angle between wind and current, the angle between current and the mean-flow
direction) and outputs a softmax gate over E experts; each expert is a vector of complex gain
corrections B_e:

    u + i v = sum_k [ a_k + sum_e gate_e(s) B_e,k ] z_k

The gains depend only on invariants and multiply equivariant regressors, so the model stays
rotation equivariant and sees no latitude, mdt or mean-current magnitude (the location keys that
collapse on an unseen coast). B starts at zero, so the model starts exactly at the ridge.

ADMISSION. One third of the latitude bands are held out of both the ridge and the network; the
epoch and the blend alpha in ALPHAS are chosen on those bands (mean over bands of mean R2, each
floored at -1), and the correction is used only when it beats the ridge there by MIN_GAIN.
Otherwise the output is the guarded ridge of gen007_00.
"""
import copy
import time

import torch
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
NS = 12                     # number of invariant regime scalars fed to the gate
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
MIN_GAIN = 0.002            # held-out-band gain a new group, guard or the gate must show

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 600_000          # target size of the strided row subsample (guards and gate network)
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

BAND_CANDS = ((1.0, 0.5), (1.0, 1.0), (2.0, 0.5), (2.0, 1.0))   # (tolerated inflation c, exponent p)
BAND_MIN_ROWS = 30          # test bands with fewer rows are left unscaled (median too noisy)

N_EXPERTS = 4
GATE_HIDDEN = 32
GATE_EPOCHS = 12            # upper bound; params["max_epochs"] and the time budget also apply
GATE_BATCH = 8192
GATE_LR = 3e-3
GATE_WD = 1e-4
ALPHAS = (0.25, 0.5, 0.75, 1.0)   # blend of the gate correction on top of the ridge
S_CLIP = 3.0                # clip on the standardised regime scalars (no extrapolation in s)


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
    """Return (P, Q, Z): real / imaginary parts of the M complex regressors and the NS
    rotation-invariant regime scalars. xs, ys = +-1 are the orientation of the stencil axes
    (dx eastward, dy northward when +1)."""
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
    sg = np.where(f < 0, -1.0, 1.0)
    fs = sg * np.maximum(np.abs(f), F_MIN)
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
    # (dr + i di)(a - i b) = (dr a + di b) + i (di a - dr b)
    mcu = P[0] - Pa[0]
    mcv = Q[0] - Qa[0]
    wgt = 1.0 / (mcu * mcu + mcv * mcv + DIR_EPS * DIR_EPS)
    dr = (mcu * mcu - mcv * mcv) * wgt
    di = 2.0 * mcu * mcv * wgt
    Pn = [dr * P[0] + di * Q[0], dr * P[2] + di * Q[2], (dr * cu + di * cv) * 0.01]
    Qn = [di * P[0] - dr * Q[0], di * P[2] - dr * Q[2], (di * cu - dr * cv) * 0.01]

    # Regime scalars for the gate: all dimensionless or log-speeds, all rotation invariant.
    z9 = np.hypot(P[0], Q[0])
    z1 = np.hypot(P[3], Q[3])
    den = sp * z9 + 1e-6
    Z = [
        np.log(z9 + 0.01), np.log(z1 + 0.01), np.log(sp + 0.5),          # flow and wind speed
        q9, q5, c9,                                                      # coherence, coverage
        vort, div, np.hypot(sr, si),                                     # Rossby-number terms
        (cu * P[0] + cv * Q[0]) / den,                                   # cos(wind, current)
        sg * (cu * Q[0] - cv * P[0]) / den,                              # sin, hemisphere-signed
        (dr * (P[0] ** 2 - Q[0] ** 2) + 2.0 * di * P[0] * Q[0]) / (z9 * z9 + 1e-6),  # along/cross
    ]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q)), _clean(np.column_stack(Z))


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


# ------------------------------------------------- gated mixture of gain experts (new core)

class _GateNet(torch.nn.Module):
    """Softmax gate over N_EXPERTS complex gain-correction vectors. B starts at zero, so the
    correction starts at zero (the model starts exactly at the ridge)."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(NS, GATE_HIDDEN), torch.nn.Tanh(), torch.nn.Linear(GATE_HIDDEN, N_EXPERTS))
        self.B = torch.nn.Parameter(torch.zeros(N_EXPERTS, 2 * m))

    def forward(self, s, p, q):
        D = torch.softmax(self.gate(s), dim=1) @ self.B
        dr, di = D[:, :self.m], D[:, self.m:]
        return torch.stack([(dr * p - di * q).sum(1), (dr * q + di * p).sum(1)], dim=1)


def _delta(gate, P, Q, Z):
    """Gate correction (m/s, already multiplied by the blend alpha) for rows with full-width
    regressors P, Q and regime scalars Z."""
    j = gate["j"]
    s = np.clip((Z - gate["mu"]) / gate["sd"], -S_CLIP, S_CLIP).astype(np.float32)
    p = (P[:, j] / gate["sc"]).astype(np.float32)
    q = (Q[:, j] / gate["sc"]).astype(np.float32)
    dev = gate["dev"]
    with torch.no_grad():
        out = gate["net"](torch.from_numpy(s).to(dev), torch.from_numpy(p).to(dev),
                          torch.from_numpy(q).to(dev)).cpu().numpy()
    return out.astype(np.float64) * gate["scale"]


def _train_gate(S, sst, sub, Z, cols, mode, lam, params, deadline):
    """Train the gate on the residual of a ridge fitted without the validation bands; choose
    epoch and blend alpha on those bands. Returns the gate dict, or None when the correction
    does not beat the ridge there by MIN_GAIN."""
    P, Q, Y, g = sub
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 5:
        return None
    val = folds[1::3]
    W = _weights(S, sst, mode)
    W[val] = 0.0
    if W.sum() <= 0:
        return None
    theta = _solve(S, W, lam, cols)
    if theta is None:
        return None
    j = np.array(list(cols))
    m = len(j)
    Pj = P[:, j].astype(np.float64)
    Qj = Q[:, j].astype(np.float64)
    ar, ai = theta[j], theta[M + j]
    base = np.column_stack([Pj @ ar - Qj @ ai, Qj @ ar + Pj @ ai])
    Y = Y.astype(np.float64)
    fin = np.isfinite(Y)
    w = W[g] * fin                                   # zero on validation bands and NaN targets
    tr = np.flatnonzero((w > 0).any(1))
    if len(tr) < 10_000:
        return None
    w = w / w[w > 0].mean()
    sc = np.sqrt((Pj[tr] ** 2 + Qj[tr] ** 2).mean(0)) + 1e-9
    mu = Z[tr].astype(np.float64).mean(0)
    sd = Z[tr].astype(np.float64).std(0) + 1e-6
    ystd = float(np.sqrt(np.nanmean(Y[tr] ** 2)))
    if not np.isfinite(ystd) or ystd <= 0:
        return None

    # Validation bands: rows, ridge prediction and centred sums of squares per component.
    vparts = []
    for h in val:
        idx = np.flatnonzero(g == h)
        comps = []
        for c in range(2):
            mk = fin[idx, c]
            if mk.sum() < 50:
                continue
            y = Y[idx[mk], c]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                comps.append((mk, y, st, c))
        if comps:
            vparts.append((idx, comps))
    if len(vparts) < 2:
        return None

    def score(deltas, alpha):
        out = []
        for (idx, comps), d in zip(vparts, deltas):
            r2 = [1.0 - float(((base[idx[mk], c] + alpha * d[mk, c] - y) ** 2).sum()) / st
                  for mk, y, st, c in comps]
            out.append(max(float(np.mean(r2)), -1.0))
        return float(np.mean(out))

    zero = [np.zeros((len(idx), 2)) for idx, _ in vparts]
    score0 = score(zero, 0.0)

    seed = int(params.get("seed", 0))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = "cuda" if str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available() else "cpu"
    net = _GateNet(m).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_LR, weight_decay=GATE_WD)
    gate = {"net": net, "j": j, "mu": mu, "sd": sd, "sc": sc, "scale": ystd, "dev": dev}

    # Training tensors stay on the CPU; batches move to the device.
    St = torch.from_numpy(np.clip((Z[tr] - mu) / sd, -S_CLIP, S_CLIP).astype(np.float32))
    Pt = torch.from_numpy((Pj[tr] / sc).astype(np.float32))
    Qt = torch.from_numpy((Qj[tr] / sc).astype(np.float32))
    Rt = torch.from_numpy((np.where(fin[tr], Y[tr] - base[tr], 0.0) / ystd).astype(np.float32))
    Wt = torch.from_numpy(w[tr].astype(np.float32))

    best = (score0 + MIN_GAIN, None, None)           # (score, alpha, state)
    epochs = max(1, min(int(params.get("max_epochs", GATE_EPOCHS)), GATE_EPOCHS))
    stop = False
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), generator=gen)
        for b in range(0, len(perm), GATE_BATCH):
            if time.time() > deadline:
                stop = True
                break
            ix = perm[b:b + GATE_BATCH]
            wb = Wt[ix].to(dev)
            pred = net(St[ix].to(dev), Pt[ix].to(dev), Qt[ix].to(dev))
            loss = (wb * (pred - Rt[ix].to(dev)) ** 2).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        deltas = [_delta(gate, P[idx], Q[idx], Z[idx]) for idx, _ in vparts]
        if all(np.all(np.isfinite(d)) for d in deltas):
            for alpha in ALPHAS:
                sc_a = score(deltas, alpha)
                if sc_a > best[0] + 1e-9:
                    best = (sc_a, alpha, copy.deepcopy(net.state_dict()))
        if stop:
            break
    if best[1] is None:
        return None
    net.load_state_dict(best[2])
    net.eval()
    gate["scale"] = ystd * best[1]
    return gate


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
    Ps, Qs, Ys, Gs, Zs = [], [], [], [], []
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
            P, Q, Z = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q, Z = _features(Xc, xs, ys)
        else:
            P, Q, Z = _features(Xc, xs, ys)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        Ps.append(P[::stride].astype(np.float32))
        Qs.append(Q[::stride].astype(np.float32))
        Zs.append(Z[::stride].astype(np.float32))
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

    j = np.array(list(cols))
    guard = None          # (Hinv, tau, j, q): row-level guard
    band = None           # (Hinv, training median d2, c, p): band-level guard
    gate = None           # gated mixture of gain experts (None = plain guarded ridge)
    sub = None
    Zsub = None
    try:
        if Ps and time.time() < deadline:
            sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs))
            Zsub = np.concatenate(Zs)
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if sub is not None and time.time() < deadline:
            cp = _band_guard(S, sst, sub, cols, mode, lam, guard[3] if guard else None, deadline)
            if cp is not None:
                Hi = guard[0] if guard is not None else _hinv(S["G"].sum(0), S["n"].sum(), j)
                if Hi is not None:
                    ref = float(np.median(_d2(sub[0], sub[1], j, Hi)))
                    if np.isfinite(ref) and ref > 0:
                        band = (Hi, ref, cp[0], cp[1])
    except Exception:
        band = None                                               # any failure: no band guard
    try:
        if sub is not None and Zsub is not None and time.time() < deadline:
            gate = _train_gate(S, sst, sub, Zsub, cols, mode, lam, params, deadline)
    except Exception:
        gate = None                                               # any failure: ridge only
    del Ps, Qs, Ys, Gs, Zs, sub, Zsub

    Hi = guard[0] if guard is not None else (band[0] if band is not None else None)
    d2t = np.zeros(len(X_test)) if band is not None else None
    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        P, Q, Z = _features(X_test[i:i + CHUNK], xs, ys)
        pred = np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])
        if gate is not None:
            try:
                d = _delta(gate, P, Q, Z)
                if np.all(np.isfinite(d)):
                    pred = pred + d
            except Exception:
                gate = None
        if Hi is not None:
            d2 = _d2(P, Q, j, Hi)
            if guard is not None:
                s = _shrink(d2, guard[1])
                if np.all(np.isfinite(s)):
                    pred = pred * s[:, None]
            if d2t is not None:
                d2t[i:i + CHUNK] = d2
        out[i:i + CHUNK] = pred.astype(np.float32)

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
