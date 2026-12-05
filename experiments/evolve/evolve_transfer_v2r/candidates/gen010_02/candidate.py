"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of complex-ridge experts (2026-12-03, wildcard).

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

PLUMBING REUSED FROM gen010_01. The 22 ROTATION-EQUIVARIANT complex regressors z_k of the
stencil image (multi-scale geostrophic means, wind and Ekman-scaled wind, anomaly means, ssha
plane-fit geostrophy, velocity-gradient tensor terms, coherence- and coverage-attenuated means,
mean-current anisotropy terms), the per-latitude-band sufficient statistics, and the complex
ridge with leave-one-latitude-band-out choice of regressor subset, weighting mode and ridge.

NEW PREDICTIVE CORE: GATED MIXTURE OF EXPERTS, trained end to end in torch.

    u + i v = sum_{e=1..E} g_e(s) * sum_k a_{e,k} z_k          (+ g_0(s) * 0, the null expert)

  * Experts: E complex coefficient vectors over the ridge-selected regressors, initialised at
    the ridge solution (plus small noise to break symmetry) and penalised for leaving it.
  * Gates: softmax of a small MLP over nine bounded, ROTATION-INVARIANT, location-free scalars:
    log speeds of the 9x9 and 3x3 geostrophic means and of the 9x9 anomaly mean, wind speed,
    9x9 coherence, 9x9 coverage, cosine and sine of the wind / current angle, and the clipped
    log ratio of the row's Mahalanobis norm z^H H^-1 z to the training median. Latitude and mdt
    are NOT gate inputs, so the gates cannot key on location.
  * Null expert: one extra gate whose expert outputs zero. It lets the network damp rows that
    are incoherent, poorly covered or far from the training distribution: a learned form of the
    parent's row guard and group shrink.
  * Because gates are invariant scalars and experts are complex-linear in equivariant
    regressors, the whole model stays rotation-equivariant.
  * Loss: squared error weighted by the inverse target variance of the row's latitude band
    (what R2 per region rewards), NaN targets masked.
  * Early stopping / admission: every third populated latitude band is held out (ridge, H and
    all normalisation statistics refitted without them); the epoch with the best mean floored
    held-out-band score is kept. If no epoch beats the ridge there, the candidate returns the
    plain ridge. Otherwise the mixture is refitted on all bands for that number of epochs.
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
MAHA_EPS = 1e-2

# Mixture of experts
SUB_ROWS = 600_000          # strided row subsample the mixture is trained on
N_EXPERTS = 4               # plus one null expert
HIDDEN = 32
N_SCALARS = 9
LR = 1e-3
BATCH = 4096
MAX_EPOCHS = 25
REG = 0.05                  # penalty on the relative departure of the experts from the ridge
INIT_NOISE = 0.05           # relative noise on the expert coefficients (symmetry breaking)
NULL_BIAS = -4.0            # initial logit of the null expert (gate about 0.5 %)
VAR_MIN = 1e-4              # (m/s)^2 floor on a band's target variance in the loss weights
STAT_CLIP = 3.0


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

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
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


def _predict(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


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


def _hinv(G2, n, j):
    """Inverse of the Hermitian second moment H = E[z z^H] over regressors j, from the Gram
    blocks G2 = (G_u, G_v) summed over bands: G_u = [P,-Q]^T[P,-Q], G_v = [Q,P]^T[Q,P]."""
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
    """Rotation-invariant Mahalanobis norm z^H H^-1 z of each row."""
    Z = P[:, j].astype(np.float64) + 1j * Q[:, j].astype(np.float64)
    return np.maximum(np.real(((Z.conj() @ Hi) * Z).sum(1)), 0.0)


# ------------------------------------------------------------------- mixture of experts

def _scalars(P, Q, d2, ref_med):
    """Nine bounded rotation-invariant gate inputs, from the full regressor set (P, Q)."""
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)
    a9 = np.hypot(P[:, 0], Q[:, 0])
    a3 = np.hypot(P[:, 2], Q[:, 2])
    aa = np.hypot(P[:, 8], Q[:, 8])
    w = np.hypot(P[:, 4], Q[:, 4])                       # wind speed * 0.01
    q9 = np.clip(np.hypot(P[:, 16], Q[:, 16]) / (a9 + 1e-9), 0.0, 1.0)
    c9 = np.clip(np.hypot(P[:, 18], Q[:, 18]) / (a9 + 1e-9), 0.0, 1.0)
    den = a9 * w + 1e-9
    cs = (P[:, 0] * P[:, 4] + Q[:, 0] * Q[:, 4]) / den   # cos of the wind / current angle
    sn = (P[:, 0] * Q[:, 4] - Q[:, 0] * P[:, 4]) / den   # sin of it
    ld = np.clip(np.log(np.maximum(d2, 1e-12) / ref_med), -STAT_CLIP, STAT_CLIP)
    return np.column_stack([np.log1p(a9 / 0.1), np.log1p(a3 / 0.1), np.log1p(aa / 0.1),
                            np.minimum(w * 10.0, 3.0), q9, c9, cs, sn, ld])


def _make_prep(P, Q, Y, j, Hi):
    """Normalisation statistics from a set of training rows."""
    d2 = _d2(P, Q, j, Hi)
    ref_med = max(float(np.median(d2)), 1e-12)
    s = _scalars(P, Q, d2, ref_med)
    Pj, Qj = P[:, j].astype(np.float64), Q[:, j].astype(np.float64)
    scale = np.sqrt((Pj * Pj + Qj * Qj).mean(0)) + 1e-9
    y = Y[np.isfinite(Y)].astype(np.float64)
    ysd = float(np.sqrt((y * y).mean())) if len(y) else 1.0
    return {"j": j, "Hi": Hi, "ref_med": ref_med, "smu": s.mean(0), "ssd": s.std(0) + 1e-3,
            "scale": scale, "ys": max(ysd, 1e-3)}


def _apply_prep(P, Q, prep):
    j = prep["j"]
    s = _scalars(P, Q, _d2(P, Q, j, prep["Hi"]), prep["ref_med"])
    s = (s - prep["smu"]) / prep["ssd"]
    return ((P[:, j] / prep["scale"]).astype(np.float32), (Q[:, j] / prep["scale"]).astype(np.float32),
            _clean(s).astype(np.float32))


def _theta_n(theta, prep):
    j = prep["j"]
    k = prep["scale"] / prep["ys"]
    return (theta[j] * k).astype(np.float32), (theta[M + j] * k).astype(np.float32)


class _MoE(torch.nn.Module):
    def __init__(self, base_r, base_i):
        super().__init__()
        m = len(base_r)
        self.net = torch.nn.Sequential(torch.nn.Linear(N_SCALARS, HIDDEN), torch.nn.Tanh(),
                                       torch.nn.Linear(HIDDEN, N_EXPERTS + 1))
        with torch.no_grad():
            self.net[2].weight.mul_(0.1)
            self.net[2].bias.zero_()
            self.net[2].bias[N_EXPERTS] = NULL_BIAS
        self.register_buffer("base_r", torch.as_tensor(base_r))
        self.register_buffer("base_i", torch.as_tensor(base_i))
        self.norm = float((base_r ** 2 + base_i ** 2).sum()) + 1e-8
        amp = INIT_NOISE * (self.norm / m) ** 0.5
        self.dr = torch.nn.Parameter(amp * torch.randn(N_EXPERTS, m))
        self.di = torch.nn.Parameter(amp * torch.randn(N_EXPERTS, m))

    def forward(self, P, Q, s):
        g = torch.softmax(self.net(s), dim=1)[:, :N_EXPERTS]     # the null expert outputs zero
        Ar = (self.base_r + self.dr).t()
        Ai = (self.base_i + self.di).t()
        U = P @ Ar - Q @ Ai
        V = Q @ Ar + P @ Ai
        return torch.stack([(g * U).sum(1), (g * V).sum(1)], dim=1)

    def penalty(self):
        return (self.dr ** 2 + self.di ** 2).sum() / (N_EXPERTS * self.norm)


def _forward(model, Pn, Qn, Sn, ys, device):
    """Predictions in m/s for prepared numpy arrays."""
    out = np.zeros((len(Pn), 2), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(Pn), CHUNK):
            a = [torch.as_tensor(x[i:i + CHUNK]).to(device) for x in (Pn, Qn, Sn)]
            out[i:i + CHUNK] = model(*a).double().cpu().numpy() * ys
    return out


def _band_score(pred, Y, g, hold):
    """Mean over held-out bands of mean(R2_u, R2_v), each floored at -1."""
    scores = []
    for h in hold:
        r = g == h
        if r.sum() < 100:
            continue
        r2 = []
        for c in range(2):
            y, p = Y[r, c], pred[r, c]
            m = np.isfinite(y)
            if m.sum() < 50:
                continue
            y = y[m]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((p[m] - y) ** 2).sum()) / st)
        if r2:
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if scores else -np.inf


def _train(P, Q, Y, g, wb, theta, prep, epochs, device, seed, deadline, evalfn=None):
    """Fit the mixture on rows (P, Q, Y, g). Returns (model, best epoch, best held-out score);
    with evalfn the best-epoch weights are restored."""
    Pn, Qn, Sn = _apply_prep(P, Q, prep)
    ok = np.isfinite(Y)
    Wt = np.where(ok, wb[g], 0.0)
    Wt = (Wt / max(float(Wt[Wt > 0].mean()) if (Wt > 0).any() else 1.0, 1e-12)).astype(np.float32)
    Yn = (np.where(ok, Y, 0.0) / prep["ys"]).astype(np.float32)
    tP, tQ, tS, tY, tW = [torch.as_tensor(x).to(device) for x in (Pn, Qn, Sn, Yn, Wt)]
    torch.manual_seed(seed)
    model = _MoE(*_theta_n(theta, prep)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(seed)
    n = len(Pn)
    best_sc, best_ep, best_state = -np.inf, 0, None
    for ep in range(1, epochs + 1):
        if time.time() > deadline:
            break
        perm = torch.randperm(n, generator=gen).to(device)
        for b in range(0, n, BATCH):
            idx = perm[b:b + BATCH]
            w = tW[idx]
            err = model(tP[idx], tQ[idx], tS[idx]) - tY[idx]
            loss = (w * err * err).sum() / w.sum().clamp_min(1e-6) + REG * model.penalty()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if evalfn is not None:
            sc = evalfn(model)
            if np.isfinite(sc) and sc > best_sc:
                best_sc, best_ep, best_state = sc, ep, copy.deepcopy(model.state_dict())
    if evalfn is not None and best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best_sc


def _fit_moe(S, sst, sub, cols, mode, lam, theta, params, deadline):
    """Early-stopped mixture of experts; returns (model, prep, device) or None (use the ridge)."""
    P, Q, Y, g = sub
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 3:
        return None
    hold = folds[1::3]
    W2 = _weights(S, sst, mode)
    W2[hold] = 0.0
    if W2.sum() <= 0:
        return None
    theta_v = _solve(S, W2, lam, cols)
    keep = np.ones(NG, dtype=bool)
    keep[hold] = False
    Hi_v = _hinv(S["G"][keep].sum(0), S["n"][keep].sum(), j)
    if theta_v is None or Hi_v is None:
        return None
    vr = np.isin(g, hold)
    tr = ~vr
    if vr.sum() < 1000 or tr.sum() < 5000:
        return None

    device = str(params.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    seed = int(params.get("seed", 0))
    epochs = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
    var = sst / np.maximum(S["n"], 1.0)
    wb = np.where((S["n"] > 0) & (var > 0), 1.0 / np.maximum(var, VAR_MIN), 0.0)

    Yv, gv = Y[vr].astype(np.float64), g[vr]
    score0 = _band_score(_predict(P[vr].astype(np.float64), Q[vr].astype(np.float64), theta_v), Yv, gv, hold)
    if not np.isfinite(score0):
        return None
    prep = _make_prep(P[tr], Q[tr], Y[tr], j, Hi_v)
    Pv, Qv, Sv = _apply_prep(P[vr], Q[vr], prep)

    def evalfn(model):
        return _band_score(_forward(model, Pv, Qv, Sv, prep["ys"], device), Yv, gv, hold)

    model, best_ep, best_sc = _train(P[tr], Q[tr], Y[tr], g[tr], wb, theta_v, prep, epochs,
                                     device, seed, deadline, evalfn)
    if best_ep == 0 or best_sc <= score0:
        return None                                   # the mixture never beat the ridge
    Hi = _hinv(S["G"].sum(0), S["n"].sum(), j)
    if Hi is None or time.time() > deadline:
        return model, prep, device                    # no time to refit: held-out-band model
    prep_f = _make_prep(P, Q, Y, j, Hi)
    model_f, _, _ = _train(P, Q, Y, g, wb, theta, prep_f, best_ep, device, seed, deadline)
    return model_f, prep_f, device


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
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
    deadline = t0 + 0.90 * budget - (1.4 * rate * len(X_test) + 8.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, deadline)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    moe = None
    try:
        if Ps and time.time() < deadline:
            sub = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs))
            moe = _fit_moe(S, sst, sub, cols, mode, lam, theta, params, deadline)
            del sub
    except Exception:
        moe = None                                               # any failure: plain ridge
    del Ps, Qs, Ys, Gs

    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK], xs, ys)
        pred = None
        if moe is not None:
            try:
                model, prep, device = moe
                pred = _forward(model, *_apply_prep(P, Q, prep), prep["ys"], device)
                if not np.all(np.isfinite(pred)):
                    pred = None
            except Exception:
                pred = None
        if pred is None:
            pred = _predict(P, Q, theta)
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
