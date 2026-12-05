"""SWOTxAI evolve candidate: wide-and-deep, guarded complex ridge + C4-equivariant stencil CNN (2026-12-03).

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

THIS CANDIDATE. prediction = WIDE + alpha * DEEP.

WIDE (unchanged plumbing from gen004_03): complex ridge u + i v = sum_k a_k z_k on rotation-
equivariant stencil moments, regressor subset / weighting / ridge chosen by leave-one-latitude-
band-out, with the Mahalanobis extrapolation guard.

DEEP (new core): a small CNN over the 9x9 stencil as a 7-channel image

    0 ssha minus its window mean, times g / (f dx)   (differences between cells are m/s)
    1 ssha validity mask
    2,3 total geostrophic (u, v), zero-filled
    4 velocity validity mask
    5,6 centre 10 m wind / 10, broadcast

trained on the WIDE residual of a strided row subsample. It never sees mdt, the anomaly split,
latitude or raw f. Transfer safeguards:
  * training batches are rotated by a random multiple of 90 degrees (image positions, vector
    channels and targets together), so the orientation of the training coasts cannot be learnt;
  * predictions are averaged over the four rotations (exact C4 equivariance);
  * every third populated latitude band is withheld from CNN training; those bands pick the
    best epoch and the blend weight alpha in {0, .25, .5, .75, 1}. alpha = 0 (pure WIDE) unless
    the withheld bands gain at least MIN_GAIN.
"""
import copy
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
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)   # g / (grid spacing * 1e-4): metres per cell / f_1e4 -> m/s
INV_DXF = 1.0 / (2000.0 * 1e-4)       # (m/s per cell) / f_1e4 -> gradient / f, dimensionless
RO_CLIP = 3.0               # clip on vort/f, div/f, strain/f
CHUNK = 200_000

M = 16                      # size of the regressor superset
SUBSETS = (
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
)
GROUPS = (("grad", (10, 11, 12)), ("tensor", (13, 14, 15)))
MIN_GAIN = 0.002            # held-out-band gain a new group (or the CNN) must show to be admitted

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 300_000          # target size of the strided row subsample (guard tuning + CNN)
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

# deep path
N_CH = 7
IMG_CLIP = 5.0
BATCH = 2048
MAX_EPOCHS = 40
LR = 2e-3
WEIGHT_DECAY = 1e-3
OUT_SCALE = 0.1             # network output unit = 0.1 m/s
RES_CLIP = 0.5              # m/s, cap on the CNN correction
ALPHAS = (0.25, 0.5, 0.75, 1.0)
VAL_BAND_MIN = 300          # subsample rows a band needs to serve as a withheld band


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


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _fsafe(X):
    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    return np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)


def _centre_wind(X):
    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    return np.where(wok[:, c], wu[:, c], mwu), np.where(wok[:, c], wv[:, c], mwv)


def _features(X, xs=1.0, ys=1.0):
    """Return (P, Q): real / imaginary parts of the M complex regressors. xs, ys = +-1 are the
    orientation of the stencil axes (dx eastward, dy northward when +1)."""
    P, Q, gu, gv, okf = _multiscale(X, "ugos_filtered", "vgos_filtered", WINDOWS)

    cu, cv = _centre_wind(X)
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

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt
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


def _linear(P, Q, theta, guard):
    """WIDE path: guarded complex-ridge prediction, float64 (n, 2)."""
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)
    ar, ai = theta[:M], theta[M:]
    pred = np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])
    if guard is not None:
        Hi, tau, j = guard
        s = _shrink(_d2(P, Q, j, Hi), tau)
        if np.all(np.isfinite(s)):
            pred = pred * s[:, None]
    return pred


# ------------------------------------------------------------------------------- deep path

def _image(X, xs, ys):
    """Stencil as a float32 image (n, N_CH, 9, 9), oriented column -> east, row -> north."""
    n = len(X)
    fs = _fsafe(X)
    h = _block(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    mean = hz.sum(1) / np.maximum(hok.sum(1), 1)
    hz = np.where(hok, (hz - mean[:, None]) * (G_OVER_DXF / fs)[:, None], 0.0)
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    cu, cv = _centre_wind(X)
    img = np.empty((n, N_CH, NC), dtype=np.float32)
    img[:, 0] = np.clip(hz, -IMG_CLIP, IMG_CLIP)
    img[:, 1] = hok
    img[:, 2] = np.clip(gu, -2 * GEO_CAP, 2 * GEO_CAP)
    img[:, 3] = np.clip(gv, -2 * GEO_CAP, 2 * GEO_CAP)
    img[:, 4] = ok
    img[:, 5] = np.clip(_clean(cu) * 0.1, -IMG_CLIP, IMG_CLIP)[:, None]
    img[:, 6] = np.clip(_clean(cv) * 0.1, -IMG_CLIP, IMG_CLIP)[:, None]
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).reshape(n, N_CH, K, K)
    if xs < 0:
        img = img[:, :, :, ::-1]
    if ys < 0:
        img = img[:, :, ::-1, :]
    return np.ascontiguousarray(img)


def _rot(x):
    """Rotate the scene 90 degrees counter-clockwise: s'(x, y) = s(y, -x), (u, v)' = (-v, u)."""
    y = x.flip(2).transpose(2, 3)
    return torch.stack([y[:, 0], y[:, 1], -y[:, 3], y[:, 2], y[:, 4], -y[:, 6], y[:, 5]], 1)


def _rot_vec(v):
    return torch.stack([-v[:, 1], v[:, 0]], 1)


def _unrot_vec(v):
    return torch.stack([v[:, 1], -v[:, 0]], 1)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(N_CH, 32, 3), nn.GELU(),      # 9 -> 7
            nn.Conv2d(32, 48, 3), nn.GELU(),        # 7 -> 5
            nn.Conv2d(48, 64, 3), nn.GELU(),        # 5 -> 3
            nn.Conv2d(64, 64, 3), nn.GELU(),        # 3 -> 1
            nn.Flatten(), nn.Dropout(0.1),
        )
        self.head = nn.Linear(64, 2)
        nn.init.zeros_(self.head.weight)            # start exactly at the WIDE prediction
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return OUT_SCALE * self.head(self.body(x))


def _cnn_predict(model, img, dev, bs=8192):
    """C4 group-averaged residual prediction, float32 (n, 2), clipped."""
    out = np.zeros((len(img), 2), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(img), bs):
            x = torch.from_numpy(img[i:i + bs]).to(dev)
            acc = 0.0
            for k in range(4):
                p = model(x)
                for _ in range(k):
                    p = _unrot_vec(p)
                acc = acc + p
                if k < 3:
                    x = _rot(x)
            out[i:i + bs] = (acc / 4.0).clamp(-RES_CLIP, RES_CLIP).float().cpu().numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _band_score(pred, Y, g):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (mirrors the fitness)."""
    scores = []
    for h in np.unique(g):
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
    return float(np.mean(scores)) if scores else -np.inf


def _train_cnn(img, lin, Y, g, params, deadline):
    """Fit the residual CNN on the subsample; returns (model, alpha, device) or None."""
    seed = int(params.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(params.get("device", "cpu") if torch.cuda.is_available() else "cpu")

    counts = np.bincount(g, minlength=NG)
    eligible = [h for h in range(NG) if counts[h] >= VAL_BAND_MIN]
    if len(eligible) >= 3:
        val = np.isin(g, eligible[1::3])
    else:
        val = rng.random(len(g)) < 0.15
    res = (Y.astype(np.float64) - lin).astype(np.float32)
    tr = np.flatnonzero(~val & np.isfinite(res).any(1))
    va = np.flatnonzero(val)
    if len(tr) < 5000 or len(va) < 500:
        return None
    img_va, lin_va, Y_va, g_va = img[va], lin[va], Y[va], g[va]
    base = _band_score(lin_va, Y_va, g_va)
    if not np.isfinite(base):
        return None

    model = _Net().to(dev)
    epochs = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
    steps = epochs * max(1, len(tr) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.15)
    best_score, best_state, bad, step = base, None, 0, 0
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        stop = False
        for i in range(0, len(perm) - BATCH + 1, BATCH):
            if step >= steps or (step % 20 == 0 and time.time() > deadline):
                stop = True
                break
            idx = np.sort(perm[i:i + BATCH])
            xb = torch.from_numpy(img[idx]).to(dev)
            rb = torch.from_numpy(res[idx]).to(dev)
            for _k in range(int(rng.integers(4))):
                xb = _rot(xb)
                rb = _rot_vec(rb)
            m = torch.isfinite(rb)
            err = (model(xb) - torch.where(m, rb, torch.zeros_like(rb))) ** 2
            loss = (err * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
        if time.time() > deadline:
            break
        sc = _band_score(lin_va + _cnn_predict(model, img_va, dev), Y_va, g_va)
        if sc > best_score + 1e-5:
            best_score, best_state, bad = sc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if stop or bad >= 6:
            break
    if best_state is None:
        return None
    model.load_state_dict(best_state)
    r = _cnn_predict(model, img_va, dev)
    alpha, top = 0.0, base + MIN_GAIN
    for a in ALPHAS:
        sc = _band_score(lin_va + a * r, Y_va, g_va)
        if sc > top:
            alpha, top = a, sc
    return (model, alpha, dev) if alpha > 0 else None


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    np.random.seed(int(params.get("seed", 0)))
    torch.manual_seed(int(params.get("seed", 0)))
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    stride = max(1, n // SUB_ROWS)
    Ps, Qs, Ys, Gs, Is = [], [], [], [], []
    xs = ys = None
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
        else:
            P, Q = _features(Xc, xs, ys)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        Ps.append(P[::stride].astype(np.float32))
        Qs.append(Q[::stride].astype(np.float32))
        Ys.append(Yc[::stride].astype(np.float32))
        Gs.append(g[::stride])
        Is.append(_image(Xc[::stride], xs, ys))
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise, image and predict the test rows before the soft budget.
    deadline = t0 + 0.88 * budget - (2.0 * rate * len(X_test) + 10.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    now = time.time()
    cols, mode, lam = _select(S, sst, now + 0.3 * max(deadline - now, 0.0))
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    guard = None
    deep = None
    try:
        if Ps and time.time() < deadline:
            Pn, Qn = np.concatenate(Ps), np.concatenate(Qs)
            Yn, Gn = np.concatenate(Ys), np.concatenate(Gs)
            try:
                now = time.time()
                guard = _guard(S, sst, (Pn, Qn, Yn, Gn), cols, mode, lam, now + 0.3 * max(deadline - now, 0.0))
            except Exception:
                guard = None                                      # any failure: unguarded ridge
            if deadline - time.time() > 20.0:
                img = np.concatenate(Is)
                Is = []
                deep = _train_cnn(img, _linear(Pn, Qn, theta, guard), Yn, Gn, params, deadline)
                del img
    except Exception:
        deep = None                                               # any failure: WIDE only
    del Ps, Qs, Ys, Gs, Is

    for i in range(0, len(X_test), CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        pred = _linear(P, Q, theta, guard)
        if deep is not None:
            try:
                model, alpha, dev = deep
                pred = pred + alpha * _cnn_predict(model, _image(Xc, xs, ys), dev)
            except Exception:
                deep = None
        out[i:i + CHUNK] = pred.astype(np.float32)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
