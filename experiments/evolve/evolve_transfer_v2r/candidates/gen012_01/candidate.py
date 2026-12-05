"""SWOTxAI evolve candidate: C4-equivariant stencil CNN residual on a complex ridge, with a row-level extrapolation guard on both (2026-12-03).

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

THIS CANDIDATE. Stage 1 is the reference complex ridge (closed form, leave-one-band-out choice
of regressor subset, weighting mode and ridge):

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

Stage 2 is a small CNN over the 9x9 stencil IMAGE that predicts the ridge residual.

    channels: ssha (stencil mean removed, scaled by 1/|f|), validity mask, ugos, vgos, wind u, v

The CNN is made equivariant under 90-degree rotations (group C4): every training batch is
rotated by a random multiple of 90 degrees (image rotated spatially, vector channels and
targets rotated to match) and test predictions are averaged over the four rotations. The array
handedness (rows north or south) is detected from the geostrophic relation between ssha
differences and the anomaly velocity; undetectable => no rotation. The CNN never sees mdt,
ugosa/vgosa or latitude. Whole latitude bands are held out to choose the epoch and a shrinkage
blend alpha toward the ridge; alpha = 0 (pure ridge) is kept unless the CNN wins on those bands.

NEW IN THIS GENERATION: ROW-LEVEL EXTRAPOLATION GUARD (grafted from gen010_01). With
H = E[z z^H] over the selected ridge regressors, each row gets the rotation-invariant
Mahalanobis norm d2 = z^H H^-1 z and the scale s = min(1, sqrt(tau / d2)). tau is a training
quantile of d2 chosen (with "no guard" as a candidate) by leave-one-latitude-band-out. The
scale multiplies the ridge prediction AND the CNN residual: a row outside the training input
envelope (Gulf Stream stencils seen by a model fitted on European shelves) gets both terms
attenuated. The CNN is trained on the residual of the guarded ridge and validated with the
guard applied, as at test time.

Regressor superset of the ridge (index: regressor)
    0-3 : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5 : 10 m wind W and |W| W
    6-7 : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9 : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
"""
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GEO_CAP = 1.5               # m/s, cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
CHUNK = 200_000

M = 10                      # size of the regressor superset
SUBSETS = (
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
)

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

# Row-level extrapolation guard
SUB_ROWS = 300_000          # kept rows (strided) used to tune the guard
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

KEEP_TARGET = 1_200_000     # rows whose stencil image is kept for the CNN (about 1.3 kB each)
BAND_FLOOR = 1500           # per chunk, per band: rows kept regardless of the keep fraction
VAL_MAX = 160_000           # validation rows scored per epoch
H_SCALE = 50.0              # ssha (m) -> O(1): 2 cm across the stencil is about 0.1 m/s at mid-latitude
H_CLIP = 5.0
HAND_MIN_CORR = 0.05        # geostrophic correlation needed to trust the detected handedness
BATCH = 2048
STEPS_PER_EPOCH = 300
MAX_EPOCHS = 40
LR = 1e-3
ALPHAS = (0.25, 0.5, 0.75, 1.0)   # blend toward the CNN residual; 0 = pure ridge is the baseline
MIN_GAIN = 0.002                  # held-out-band gain the CNN must show to be used


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _col(name):
    return FEATURES.index(name) * NC


def _block(X, name, dtype=np.float64):
    i = _col(name)
    return np.asarray(X[:, i:i + NC], dtype=dtype)


def _multiscale(X, name_u, name_v, windows):
    """Capped window means of a vector field, widest first."""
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
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(mu, mv), 1e-9))
        P.append(mu * s)
        Q.append(mv * s)
    return P, Q


def _absf(X):
    f = np.abs(np.asarray(X[:, -1], dtype=np.float64))
    return np.where(np.isfinite(f), f, 1.0)


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _features(X):
    """Return (P, Q): real / imaginary parts of the M complex ridge regressors."""
    P, Q = _multiscale(X, "ugos_filtered", "vgos_filtered", WINDOWS)
    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)
    e = 1.0 / np.sqrt(np.maximum(_absf(X), F_MIN))
    Pa, Qa = _multiscale(X, "ugosa_filtered", "vgosa_filtered", ANOM_WINDOWS)
    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q))


def _images(X):
    """Stencil image (n, 4, 9, 9) float32: [ssha' / |f|, validity mask, ugos, vgos]."""
    h = _block(X, "ssha_filtered", np.float32)
    gu = _block(X, "ugos_filtered", np.float32)
    gv = _block(X, "vgos_filtered", np.float32)
    ok = np.isfinite(h) & np.isfinite(gu) & np.isfinite(gv)
    cnt = np.maximum(ok.sum(1), 1).astype(np.float32)
    hm = np.where(ok, h, 0.0).sum(1) / cnt
    sc = (H_SCALE / np.maximum(_absf(X), F_MIN)).astype(np.float32)
    h = np.where(ok, np.clip((h - hm[:, None]) * sc[:, None], -H_CLIP, H_CLIP), 0.0)
    gu = np.where(ok, np.clip(gu, -GEO_CAP, GEO_CAP), 0.0)
    gv = np.where(ok, np.clip(gv, -GEO_CAP, GEO_CAP), 0.0)
    return np.stack([h, ok.astype(np.float32), gu, gv], axis=1).reshape(-1, 4, K, K).astype(np.float32)


def _hand_stats(X):
    """Sums for the geostrophic check: u ~ -dh/d(row), v ~ +dh/d(col) when rows run north, cols east."""
    ih, c = _col("ssha_filtered"), NC // 2
    dr = np.asarray(X[:, ih + c + K], dtype=np.float64) - np.asarray(X[:, ih + c - K], dtype=np.float64)
    dq = np.asarray(X[:, ih + c + 1], dtype=np.float64) - np.asarray(X[:, ih + c - 1], dtype=np.float64)
    u = np.asarray(X[:, _col("ugosa_filtered") + c], dtype=np.float64)
    v = np.asarray(X[:, _col("vgosa_filtered") + c], dtype=np.float64)
    m = np.isfinite(dr) & np.isfinite(dq) & np.isfinite(u) & np.isfinite(v)
    dr, dq, u, v = dr[m], dq[m], u[m], v[m]
    return np.array([(u * dr).sum(), (u * u).sum(), (dr * dr).sum(), (v * dq).sum(), (v * v).sum(), (dq * dq).sum()])


def _handedness(s):
    """+1: (row, col) is a proper rotation of (north, east); -1: mirrored; 0: not detectable."""
    cu = s[0] / np.sqrt(max(s[1] * s[2], 1e-30))
    cv = s[3] / np.sqrt(max(s[4] * s[5], 1e-30))
    if not np.isfinite(cu * cv) or min(abs(cu), abs(cv)) < HAND_MIN_CORR:
        return 0
    return 1 if -cu * cv > 0 else -1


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


def _select(S, sst, deadline):
    """Leave-one-band-out choice of (subset, mode, ridge)."""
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


def _ridge_predict(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _keep(g, Y, frac, rng):
    """Rows of a chunk whose stencil image is kept: a fraction of each band, with a floor."""
    valid = np.isfinite(Y).any(1)
    out = []
    for h in np.unique(g):
        idx = np.flatnonzero((g == h) & valid)
        if len(idx) == 0:
            continue
        m = min(len(idx), max(int(frac * len(idx)) + 1, BAND_FLOOR))
        out.append(rng.choice(idx, m, replace=False) if m < len(idx) else idx)
    return np.sort(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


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
    """Choose the d2 quantile by leave-one-band-out on the kept-row subsample; returns
    (Hinv, tau) or None when no guard is best. ponytail: the subsample is the band-stratified
    kept set (small bands over-represented), not a uniform draw; switch to a uniform strided
    sample if the quantile needs to match the raw training distribution."""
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
        pred = _ridge_predict(P[rows].astype(np.float64), Q[rows].astype(np.float64), theta)
        Yh = Y[rows].astype(np.float64)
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
    return Hi, tau


# ----------------------------------------------------------------------------- C4-equivariant CNN

def _vrot(a, b, k):
    """Rotate the vector (a, b) counterclockwise by k x 90 degrees."""
    k %= 4
    if k == 0:
        return a, b
    if k == 1:
        return -b, a
    if k == 2:
        return -a, -b
    return b, -a


def _rot(x, k, hand):
    """Rotate a batch (B, 6, 9, 9) = [h, mask, gu, gv, wu, wv] counterclockwise by k x 90 degrees.
    With rows north and cols east (hand = +1) that is torch.rot90 with k = -1 on (rows, cols)."""
    if k % 4 == 0 or hand == 0:
        return x
    xs = torch.rot90(x, -hand * k, dims=(2, 3))
    a, b = _vrot(xs[:, 2], xs[:, 3], k)
    c, d = _vrot(xs[:, 4], xs[:, 5], k)
    return torch.stack([xs[:, 0], xs[:, 1], a, b, c, d], dim=1)


def _batch(im, wn, dev):
    im = im.to(dev)
    wn = wn.to(dev)
    return torch.cat([im, wn[:, :, None, None].expand(-1, -1, K, K)], dim=1)


class _Net(torch.nn.Module):
    """9x9 -> 7 -> 5 -> 3 -> 1 valid convolutions, then a zero-initialised linear head."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.body = nn.Sequential(
            nn.Conv2d(6, 32, 3), nn.GELU(), nn.Conv2d(32, 48, 3), nn.GELU(),
            nn.Conv2d(48, 64, 3), nn.GELU(), nn.Conv2d(64, 96, 3), nn.GELU(),
            nn.Flatten(), nn.Linear(96, 64), nn.GELU())
        self.head = nn.Linear(64, 2)
        nn.init.zeros_(self.head.weight)       # residual starts at zero: step 0 == ridge
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))


def _cnn_predict(net, im, wn, dev, hand):
    """Residual prediction averaged over the four rotations (exact C4 equivariance)."""
    net.eval()
    ks = (0, 1, 2, 3) if hand else (0,)
    out = []
    with torch.no_grad():
        for i in range(0, len(im), 16384):
            x = _batch(im[i:i + 16384], wn[i:i + 16384], dev)
            acc = 0.0
            for k in ks:
                o = net(_rot(x, k, hand))
                a, b = _vrot(o[:, 0], o[:, 1], -k)
                acc = acc + torch.stack([a, b], dim=1)
            out.append((acc / len(ks)).cpu())
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros((0, 2))


def _band_sums(g, a):
    return np.stack([np.bincount(g, weights=a[:, c], minlength=NG) for c in range(2)], axis=1)


def _fit_cnn(IM, WN, RID, SK, Y, g, S, sst, mode, hand, params, seed, deadline):
    """Returns (net, alpha, dev), or None when the CNN does not beat the (guarded) ridge on
    held-out latitude bands. RID is the guarded ridge prediction and SK the guard scale of each
    kept row; the validation residual is multiplied by SK, as at test time.
    ponytail: no refit on all bands after the epoch is chosen (the validation bands stay out
    of the CNN fit); add a stage-B refit if the budget allows."""
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 4 or time.time() > deadline or len(g) == 0:
        return None
    val = folds[1::3]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(params.get("device", "cpu") if torch.cuda.is_available() else "cpu")

    # Sampling: band mass as in the ridge weighting, corrected for the per-band keep rate.
    W = _weights(S, sst, mode)
    wb = W.mean(1)
    ratio = W / np.where(wb > 0, wb, 1.0)[:, None]
    kept = np.bincount(g, minlength=NG).astype(np.float64)
    prob = (wb * S["n"].max(1) / np.maximum(kept, 1.0))[g]
    is_val = np.isin(g, val)
    prob[is_val] = 0.0
    cdf = np.cumsum(prob)
    if cdf[-1] <= 0:
        return None

    # Validation rows: an equal share of each held-out band.
    per = max(VAL_MAX // len(val), 1)
    vi = []
    for h in val:
        idx = np.flatnonzero(g == h)
        vi.append(rng.choice(idx, per, replace=False) if len(idx) > per else idx)
    vi = np.sort(np.concatenate(vi))
    if len(vi) == 0:
        return None
    gv = g[vi]
    Yv = Y[vi].astype(np.float64)
    okv = np.isfinite(Yv)
    Yz = np.where(okv, Yv, 0.0)
    nv = _band_sums(gv, okv.astype(np.float64))
    sstv = _band_sums(gv, Yz * Yz) - _band_sums(gv, Yz) ** 2 / np.maximum(nv, 1.0)
    e = np.where(okv, RID[vi].astype(np.float64) - Yz, 0.0)
    A = _band_sums(gv, e * e)
    skv = SK[vi].astype(np.float64)[:, None]

    def score(sse):
        sc = []
        for h in val:
            ok = (nv[h] >= 50) & (sstv[h] > 0)
            if ok.any():
                sc.append(max(float((1.0 - sse[h][ok] / sstv[h][ok]).mean()), -1.0))
        return float(np.mean(sc)) if sc else -np.inf

    IMt, WNt = torch.from_numpy(IM), torch.from_numpy(WN)
    Rt = torch.from_numpy((Y - RID).astype(np.float32))          # guarded-ridge residual, NaN kept
    gt = torch.from_numpy(g)
    vt = torch.from_numpy(vi)
    IMv, WNv = IMt[vt], WNt[vt]
    ratio_t = torch.tensor(ratio, dtype=torch.float32, device=dev)

    net = _Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    best = {"score": score(A) + MIN_GAIN, "alpha": 0.0, "state": None}
    max_ep = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
    for _ in range(max_ep):
        idx = np.minimum(np.searchsorted(cdf, rng.random(STEPS_PER_EPOCH * BATCH) * cdf[-1]), len(cdf) - 1)
        net.train()
        for b in range(STEPS_PER_EPOCH):
            if time.time() > deadline:
                break
            j = torch.from_numpy(idx[b * BATCH:(b + 1) * BATCH])
            k = int(rng.integers(4)) if hand else 0
            x = _rot(_batch(IMt[j], WNt[j], dev), k, hand)
            y = Rt[j].to(dev)
            w = ratio_t[gt[j].to(dev)] * torch.isfinite(y)
            y = torch.nan_to_num(y)
            if k % 2:
                w = w.flip(1)                                    # components swap under 90 degrees
            ya, yb = _vrot(y[:, 0], y[:, 1], k)
            err = net(x) - torch.stack([ya, yb], dim=1)
            loss = (w * err * err).sum() / w.sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if time.time() > deadline:
            break                                                # partial epoch: not scored
        d = np.where(okv, _cnn_predict(net, IMv, WNv, dev, hand) * skv, 0.0)
        if not np.all(np.isfinite(d)):
            break
        B = _band_sums(gv, e * d)
        C = _band_sums(gv, d * d)
        improved = False
        for a in ALPHAS:
            sc = score(A + 2.0 * a * B + a * a * C)
            if sc > best["score"]:
                best.update(score=sc, alpha=a)
                improved = True
        if improved:
            best["state"] = {n: t.detach().clone() for n, t in net.state_dict().items()}
    if best["state"] is None:
        return None
    net.load_state_dict(best["state"])
    return net, best["alpha"], dev


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    frac = min(1.0, KEEP_TARGET / max(n, 1))
    hs = np.zeros(6)
    IMs, Ps, Qs, Ys, Gs = [], [], [], [], []
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for ci, i in enumerate(starts[::2] + starts[1::2]):
        if time.time() - t0 > 0.40 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        Yc = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        P, Q = _features(Xc)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        if ci < 4:
            hs += _hand_stats(Xc)
        keep = _keep(g, Yc, frac, rng)
        if len(keep):
            IMs.append(_images(Xc[keep]))
            Ps.append(P[keep].astype(np.float32))
            Qs.append(Q[keep].astype(np.float32))
            Ys.append(Yc[keep].astype(np.float32))
            Gs.append(g[keep])
        rows += len(Xc)
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise, build images and run four-rotation inference on the test rows.
    deadline = t0 + 0.90 * budget - (2.0 * rate * len(X_test) + 10.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, min(t0 + 0.50 * budget, deadline))
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    j = np.array(list(cols))
    hand = _handedness(hs)
    guard = None          # (Hinv, tau)
    fit = None
    Pk = Qk = Yk = Gk = None
    try:
        if Ps:
            Pk, Qk = np.concatenate(Ps), np.concatenate(Qs)
            Yk, Gk = np.concatenate(Ys), np.concatenate(Gs)
            del Ps, Qs, Ys, Gs
            st = max(1, len(Pk) // SUB_ROWS)
            guard = _guard(S, sst, (Pk[::st], Qk[::st], Yk[::st], Gk[::st]), cols, mode, lam,
                           min(t0 + 0.55 * budget, deadline))
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if Pk is not None and IMs:
            RID = _ridge_predict(Pk.astype(np.float64), Qk.astype(np.float64), theta)
            SK = np.ones(len(Pk))
            if guard is not None:
                s = _shrink(_d2(Pk, Qk, j, guard[0]), guard[1])
                if np.all(np.isfinite(s)):
                    SK = s
                else:
                    guard = None
            RID = (RID * SK[:, None]).astype(np.float32)
            WN = np.column_stack([Pk[:, 4], Qk[:, 4]]) * np.float32(10.0)      # wind / 10 m/s
            del Pk, Qk
            IM = np.concatenate(IMs)
            del IMs
            fit = _fit_cnn(IM, WN, RID, SK, Yk, Gk, S, sst, mode, hand, params, seed, deadline)
            del IM
    except Exception:
        fit = None                                                # any failure: (guarded) ridge

    t_cnn_stop = t0 + 0.98 * budget                               # past this, remaining chunks are pure ridge
    for i in range(0, len(X_test), CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc)
        pred = _ridge_predict(P, Q, theta)
        s = None
        if guard is not None:
            s = _shrink(_d2(P, Q, j, guard[0]), guard[1])
            if np.all(np.isfinite(s)):
                pred = pred * s[:, None]
            else:
                s = None
        if fit is not None and time.time() < t_cnn_stop:
            net, alpha, dev = fit
            try:
                wn = (np.column_stack([P[:, 4], Q[:, 4]]) * 10.0).astype(np.float32)
                res = _cnn_predict(net, torch.from_numpy(_images(Xc)), torch.from_numpy(wn), dev, hand)
                if s is not None:
                    res = res * s[:, None]
                if np.all(np.isfinite(res)):
                    pred = pred + alpha * res
            except Exception:
                pass
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
