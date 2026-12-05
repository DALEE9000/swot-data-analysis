"""SWOTxAI evolve candidate.

CONTRACT — the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d) feature matrix; may contain NaN (stencil
            padding at swath edges).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid
            component (train on the valid entries only).
  X_test  : float32 (n_test, d).
  params  : dict with keys:
              seed          - int, seed all RNGs with this
              device        - "cuda" or "cpu"
              max_epochs    - int, do not train longer than this many epochs
              time_budget_s - float, soft wall-clock budget for training

  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports:
numpy, torch, math, random, time, copy, typing, dataclasses, collections,
itertools, functools, warnings, sklearn, scipy. No file, network, or OS access.


INPUT LAYOUT (transfer run, 2026-12-02). Columns are FEATURES x (9 x 9)
stencil cells, feature-major, cells row-major (dy outer, dx inner, centre at
index 40), followed by ONE extra column, f_1e4 (Coriolis parameter x 1e4).

WIND-FRAME BOOSTED TREES (this generation, wildcard). The predictor is

    (u, v) = linear(V) + alpha * gate * R(e)^T trees(invariants)

  * linear(V): unchanged from gen010_01: the closed-form complex-gain model
    on four row vectors (9x9 mean geostrophic velocity, wind, wind * |wind|,
    mean current), half-adversarial band-robust gains (gen003_01), latitude
    attenuation (gen004_00), per-vector CV shrinkage (gen005_00), sparse-
    stencil support gate (gen008_03).
  * frame: every row is rotated so the ERA5 wind direction e is the first
    axis. The residual target (y - linear) becomes (along-wind, cross-wind).
  * invariants (13 scalars, none changes under a rotation of the scene):
    wind speed; the 9x9 and 3x3 mean geostrophic vectors in the wind frame;
    9x9 geostrophic speed; in-window velocity spread; in-window ssha spread;
    centre ssha anomaly; vorticity, divergence and strain magnitude from a
    masked plane fit over the stencil; valid-cell fraction.
  * trees: two sklearn HistGradientBoostingRegressor ensembles (along,
    cross), shallow and heavily regularised, grown in warm-start rounds of
    TREE_STEP iterations; each keeps the round with the lowest weighted
    error on the held-out latitude block (none = zero correction).
  * The correction is rotated back with R(e)^T: the predictor is exactly
    equivariant under ANY rotation, with no augmentation or test-time
    averaging. Piecewise-constant trees cannot extrapolate amplitude on an
    unseen coast.

No latitude, f, mdt or mean current enters the trees. ugosa / vgosa are
used only for the grid axis signs and the linear-only mean-current vector.

Reused plumbing: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00), mean-current linear-only vector (gen002_02),
band-robust gains and matching entry weights (gen003_01), latitude
attenuation (gen004_00), per-vector CV shrinkage (gen005_00), alpha
shrinkage of the correction on the held-out latitude block, sparse-stencil
gate (gen008_03), 9x9-mean geostrophic vector (gen010_01).

MEMORY: the linear model uses every training row; the trees train on a
uniform subsample of N_SUB rows with both targets valid, 13 floats per row.
"""
import copy
import math
import time
import warnings

import numpy as np
import torch  # imported before sklearn: OpenMP runtime load order on Windows
from sklearn.ensemble import HistGradientBoostingRegressor


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
KF = 9                     # stencil window stored in data.npz
NC = KF * KF
CI = NC // 2
_OFF = (KF - 3) // 2
I3 = [(_OFF + dy) * KF + (_OFF + dx) for dy in range(3) for dx in range(3)]
iH, iU, iV, iUA, iVA, iWU, iWV = (FEATURES.index(f) * NC for f in (
    "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered",
    "vgosa_filtered", "era5_u", "era5_v"))
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_LIN = 4                  # row vectors of the linear model: g9, wind, wind|wind|, mean current
RES_BOUND = 3.0            # max |tree residual| per component (unit-RMS target)
N_SUB = 800_000            # training rows of the trees
N_VAL = 200_000            # validation rows of the trees
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights
LAM_REL = 0.1              # ridge of the closed-form gains, relative to trace(G)/dim
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
W_DRO_CLIP = (0.01, 50.0)  # clip on the mean-1 robust entry weights
# Candidate half-attenuation Coriolis values (f_1e4 units): none, 15, 25, 40 deg.
F0_GRID = (0.0,) + tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                         for lat in (15.0, 25.0, 40.0))
F0_TOL = 0.002             # prefer the smallest f0 within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
GATE_Q = 0.01              # training quantile of the valid-cell fraction = edge of support
GATE_LO = 0.75             # gate reaches zero at this fraction of the support edge
GATE_MAX = 0.5             # never gate a row with more than this valid-cell fraction
GATE_MIN_ROWS = 1000       # fewer centre-valid training rows: gate off
TREE_STEP = 25             # boosting iterations per warm-start round
TREE_ROUNDS = 16           # at most TREE_STEP * TREE_ROUNDS iterations
TREE_PATIENCE = 3          # rounds without held-out improvement before stopping
TREE_MIN_ROWS = 2000       # fewer both-valid training rows: linear model only


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _fw(f_col, f0):
    """Latitude attenuation of geostrophic vectors, w = f^2 / (f^2 + f0^2),
    float32 (n,). f0 <= 0 or a non-finite f gives 1 (no attenuation)."""
    f = np.asarray(f_col, dtype=np.float64)
    if f0 <= 0:
        return np.ones(len(f), dtype=np.float32)
    f2 = f * f
    w = f2 / (f2 + f0 * f0)
    return np.where(np.isfinite(w), w, 1.0).astype(np.float32)


def _axis_signs(X):
    """(sx, sy): +1 if the stencil index dx points east / dy points north,
    -1 if reversed. Detected from geostrophy on the raw matrix (ugosa =
    -(g/f) d(ssha)/dy, vgosa = (g/f) d(ssha)/dx). Defaults to +1."""
    step = max(1, len(X) // 200_000)
    S = X[::step]
    ua = S[:, iUA + CI].astype(np.float64)
    va = S[:, iVA + CI].astype(np.float64)
    dy = (S[:, iH + CI + KF] - S[:, iH + CI - KF]).astype(np.float64)
    dx = (S[:, iH + CI + 1] - S[:, iH + CI - 1]).astype(np.float64)
    sf = np.sign(np.nan_to_num(S[:, -1].astype(np.float64), nan=1.0))
    sf[sf == 0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cy = np.nanmean(sf * ua * dy)
        cx = np.nanmean(sf * va * dx)
    sy = -1.0 if (np.isfinite(cy) and cy > 0) else 1.0
    sx = -1.0 if (np.isfinite(cx) and cx < 0) else 1.0
    return sx, sy


def _spatial_split(f_col, seed):
    """Blocked latitude split from the Coriolis column: occupied 2-degree
    bands are cut into contiguous blocks, one whole block validates.
    Returns (train_idx, val_idx, band_rank, band_counts)."""
    n = len(f_col)
    s = np.clip(np.nan_to_num(f_col.astype(np.float64), nan=0.0) / TWO_OMEGA_1E4,
                -1.0, 1.0)
    band = np.floor(np.degrees(np.arcsin(s)) / BAND_DEG).astype(np.int64)
    uniq, inv, counts = np.unique(band, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    nb = len(uniq)
    if nb >= 4:
        G = min(N_BLOCKS, nb)
        row_block = ((np.arange(nb) * G) // nb)[inv]
        frac = np.bincount(row_block, minlength=G) / max(n, 1)
        best = None
        for g in range(G):
            if 0.01 <= frac[g] <= 0.60:
                pref = 0 if 0.03 <= frac[g] <= 0.40 else 1
                key = (pref, abs(frac[g] - 0.15), (g - seed) % G)
                if best is None or key < best[0]:
                    best = (key, g)
        if best is not None:
            is_val = row_block == best[1]
            return np.flatnonzero(~is_val), np.flatnonzero(is_val), inv, counts
    n_val = max(1, int(n * 0.1))
    return np.arange(0, n - n_val), np.arange(n - n_val, n), inv, counts


def _group_r2_weights(Ys, mask, band_rank, n_bands):
    """Per-entry weights (n, 2), zero where the target is invalid, such that
    sum(w * err^2) / sum(w) is (up to clipping) the mean over latitude bands
    and components of MSE / band variance = 1 - R^2."""
    W = np.zeros(mask.shape, dtype=np.float64)
    valid_all = mask > 0
    gv = []
    for c in range(2):
        yc = Ys[valid_all[:, c], c].astype(np.float64)
        gv.append(float(yc.var()) if len(yc) > 1 else 1.0)
    gvar = float(np.mean(gv))
    gvar = gvar if np.isfinite(gvar) and gvar > 1e-12 else 1.0
    for c in range(2):
        valid = valid_all[:, c]
        br = band_rank[valid]
        yc = Ys[valid, c].astype(np.float64)
        cnt = np.bincount(br, minlength=n_bands).astype(np.float64)
        s1 = np.bincount(br, weights=yc, minlength=n_bands)
        s2 = np.bincount(br, weights=yc * yc, minlength=n_bands)
        safe = np.maximum(cnt, 1.0)
        var = np.maximum(s2 / safe - (s1 / safe) ** 2, VAR_FLOOR * gvar)
        wb = 1.0 / ((cnt + N0_BAND) * var)
        W[valid, c] = wb[br]
    tot = valid_all.sum()
    if tot > 0 and W.sum() > 0:
        W /= W.sum() / tot
        W = np.where(valid_all, np.clip(W, W_CLIP[0], W_CLIP[1]), 0.0)
        W /= W.sum() / tot
    else:
        W = valid_all.astype(np.float64)
    return _nz(W).astype(np.float32)


def _gate(q, q_hi):
    """Sparse-stencil support gate (gen008_03), float32 (n,): 0 at
    q <= GATE_LO * q_hi, 1 at q >= q_hi, linear between. q_hi <= 0 or a
    non-finite q gives 1 (gate off)."""
    if not (q_hi > 0):
        return np.ones(len(q), dtype=np.float32)
    lo = GATE_LO * q_hi
    s = np.clip((np.asarray(q, dtype=np.float64) - lo) / max(q_hi - lo, 1e-6), 0.0, 1.0)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units: 9x9 mean geostrophic velocity over the valid cells (NOT yet
    latitude attenuated or gated), wind, wind*|wind|, mean current (ugos -
    ugosa over the inner 3x3, static per cell, linear-only). q (n,) float32:
    fraction of the 81 stencil cells with finite ugos, vgos and ssha.
    cen (n,) bool: the centre ssha is finite."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_LIN, 2), dtype=np.float32)
    q = np.zeros(n, dtype=np.float32)
    cen = np.zeros(n, dtype=bool)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U, Vv = X[i:j, iU:iU + NC], X[i:j, iV:iV + NC]
        Hh = np.isfinite(X[i:j, iH:iH + NC])
        q[i:j] = (np.isfinite(U) & np.isfinite(Vv) & Hh).mean(axis=1)
        cen[i:j] = Hh[:, CI]
        U3, V3 = U[:, I3], Vv[:, I3]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u9, v9 = np.nanmean(U, axis=1), np.nanmean(Vv, axis=1)
            wu = np.nanmean(X[i:j, iWU:iWU + NC][:, I3], axis=1)
            wv = np.nanmean(X[i:j, iWV:iWV + NC][:, I3], axis=1)
            mu = np.nanmean(U3 - X[i:j, iUA:iUA + NC][:, I3], axis=1)
            mv = np.nanmean(V3 - X[i:j, iVA:iVA + NC][:, I3], axis=1)
        u9, v9 = _nz(u9), _nz(v9)
        wu, wv, mu, mv = _nz(wu), _nz(wv), _nz(mu), _nz(mv)
        spw = np.sqrt(wu * wu + wv * wv)
        out[i:j] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
        ], axis=1)).astype(np.float32)
    return out, q, cen


def _cells(X, idx=None, f0=0.0, sx=1.0, sy=1.0):
    """Per-cell fields: C (n, 3, 81) = (ugos, vgos, ssha) with invalid cells
    zeroed and the velocities latitude-attenuated by w(f; f0), M (n, 81)
    validity (all three finite). Both are flipped to the canonical
    orientation: row index increases northward, column index eastward."""
    def sl(k):
        return X[:, k:k + NC] if idx is None else X[idx, k:k + NC]
    U, Vv, H = sl(iU), sl(iV), sl(iH)
    M = np.isfinite(U) & np.isfinite(Vv) & np.isfinite(H)
    C = np.stack([np.where(M, U, 0.0), np.where(M, Vv, 0.0), np.where(M, H, 0.0)],
                 axis=1).astype(np.float32)
    if f0 > 0:
        w = _fw(X[:, -1] if idx is None else X[idx, -1], f0)[:, None]
        C[:, 0] *= w
        C[:, 1] *= w
    M = M.astype(np.float32)
    if sx < 0 or sy < 0:
        n = len(C)
        C = C.reshape(n, 3, KF, KF)
        M = M.reshape(n, KF, KF)
        if sy < 0:
            C, M = C[:, :, ::-1, :], M[:, ::-1, :]
        if sx < 0:
            C, M = C[:, :, :, ::-1], M[:, :, ::-1]
        C = np.ascontiguousarray(C).reshape(n, 3, NC)
        M = np.ascontiguousarray(M).reshape(n, NC)
    return C, M


def _combine(a, b, V):
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x); a, b broadcast
    against (n, K)."""
    vx, vy = V[..., 0], V[..., 1]
    pu = (a * vx - b * vy).sum(-1)
    pv = (a * vy + b * vx).sum(-1)
    return pu, pv


def _gram(V, Y, WM, idx, chunk=500_000):
    """Weighted normal-equation statistics of the complex-gain regression on
    rows idx: (G, rhs, sum w y^2, sum w)."""
    d = 2 * V.shape[1]
    G = np.zeros((d, d), dtype=np.float64)
    r = np.zeros(d, dtype=np.float64)
    yy, sw = 0.0, 0.0
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        Vc = V[ii].astype(np.float64)
        vx, vy = Vc[:, :, 0], Vc[:, :, 1]
        Au = np.concatenate([vx, -vy], axis=1)
        Av = np.concatenate([vy, vx], axis=1)
        wu = WM[ii, 0].astype(np.float64)
        wv = WM[ii, 1].astype(np.float64)
        yu = Y[ii, 0].astype(np.float64)
        yv = Y[ii, 1].astype(np.float64)
        G += Au.T @ (Au * wu[:, None]) + Av.T @ (Av * wv[:, None])
        r += Au.T @ (wu * yu) + Av.T @ (wv * yv)
        yy += float((wu * yu * yu).sum() + (wv * yv * yv).sum())
        sw += float(wu.sum() + wv.sum())
    return G, r, yy, sw


def _solve(G, r, lam_rel):
    d = G.shape[0]
    lam = lam_rel * np.trace(G) / d + 1e-12
    try:
        c = np.linalg.solve(G + lam * np.eye(d), r)
    except np.linalg.LinAlgError:
        c = np.zeros(d)
    return _nz(c)


def _lat_blocks(band_stats, nb):
    """Band normal equations summed into contiguous latitude blocks."""
    n_blocks = min(N_BLOCKS, nb)
    per_block = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        per_block[g] = st if g not in per_block else tuple(
            x + y for x, y in zip(per_block[g], st))
    return list(per_block.values())


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model on the extended basis. Returns 0 (no
    attenuation) whenever the blocks are too few or a non-zero f0 does not
    win by more than F0_TOL."""
    if nb < 4 or not band_stats:
        return 0
    blocks = _lat_blocks(band_stats, nb)
    if len(blocks) < 3:
        return 0
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    scores = []
    for j in range(n_cand):
        ix = _coef_index(j, n_cand, kx)
        sel = np.ix_(ix, ix)
        err, den = 0.0, 0.0
        for G, r, yy, sw in blocks:
            c = _solve((Gt - G)[sel], (rt - r)[ix], LAM_REL)
            err += float(c @ G[sel] @ c - 2.0 * (c @ r[ix]) + yy)
            den += sw
        scores.append(err / max(den, 1e-12))
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        return 0
    return int(np.flatnonzero(scores <= scores.min() + F0_TOL).min())


def _cv_shrink(band_stats, nb):
    """Cross-validated per-vector shrinkage (gen005_00): multipliers s in
    [0, 1]^K_LIN minimising the summed held-out weighted error of the
    leave-one-block-out ridge gains, by projected coordinate descent.
    Returns ones when the blocks are too few."""
    K = K_LIN
    ones = np.ones(K, dtype=np.float64)
    if nb < 4 or not band_stats:
        return ones
    blocks = _lat_blocks(band_stats, nb)
    if len(blocks) < 3:
        return ones
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    A = np.zeros((K, K), dtype=np.float64)
    bv = np.zeros(K, dtype=np.float64)
    for G, r, _, _ in blocks:
        c = _solve(Gt - G, rt - r, LAM_REL)
        E = np.zeros((K, 2 * K), dtype=np.float64)   # row k: gains of vector k
        for k in range(K):
            E[k, k] = c[k]
            E[k, K + k] = c[K + k]
        A += E @ G @ E.T
        bv += E @ r
    if not (np.isfinite(A).all() and np.isfinite(bv).all()):
        return ones
    s = ones.copy()
    tiny = 1e-12 * max(float(np.trace(A)), 1e-30)
    for _ in range(SHRINK_SWEEPS):
        for k in range(K):
            if A[k, k] <= tiny:
                continue                              # vector unused: leave at 1
            rest = float(A[k] @ s) - A[k, k] * s[k]
            s[k] = min(1.0, max(0.0, (bv[k] - rest) / A[k, k]))
    return s if np.isfinite(s).all() else ones


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j: its g9 copy + the rest."""
    return [j, n_cand, n_cand + 1, n_cand + 2]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _dro_gains(band_stats, band_rows, lam_rel, c_fallback):
    """Half-adversarial band-robust gains (gen003_01): maximise
    (1 - RHO) * mean_g f_g + RHO * min_g f_g, f_g the explained fraction of
    latitude band g, by exponentiated gradient on the adversary's band
    distribution. Returns (c, {band: w_g / yy_g}) or (c_fallback, None)."""
    keys = sorted(band_stats)
    B = len(keys)
    if B < 3:
        return c_fallback, None
    Gs = np.stack([band_stats[b][0] / band_stats[b][2] for b in keys])
    rs = np.stack([band_stats[b][1] / band_stats[b][2] for b in keys])
    adv = np.array([band_rows[b] >= MIN_BAND_ROWS for b in keys])
    if adv.sum() < 3:
        return c_fallback, None
    u = np.full(B, 1.0 / B)
    q = adv / adv.sum()
    q_avg = np.zeros(B)

    def solve_w(w):
        return _solve(np.tensordot(w, Gs, axes=1), w @ rs, lam_rel)

    for _ in range(DRO_ITERS):
        q_avg += q
        c = solve_w((1.0 - RHO) * u + RHO * q)
        f = 2.0 * (rs @ c) - np.einsum("i,gij,j->g", c, Gs, c)
        if not np.isfinite(f).all():
            return c_fallback, None
        q = np.where(adv, q * np.exp(-DRO_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    w = (1.0 - RHO) * u + RHO * q_avg / DRO_ITERS
    c = solve_w(w)
    if not np.isfinite(c).all():
        return c_fallback, None
    return c, {b: w[i] / band_stats[b][2] for i, b in enumerate(keys)}


# ---- wind frame and rotation-invariant tree features ------------------------
# Canonical cell order: index = row * KF + col, row north, col east.
_XS = np.tile(np.arange(KF, dtype=np.float32) - KF // 2, KF)      # east offset
_YS = np.repeat(np.arange(KF, dtype=np.float32) - KF // 2, KF)    # north offset


def _to_frame(P, E):
    """Original (x, y) components -> (along e, cross e)."""
    return np.stack([P[:, 0] * E[:, 0] + P[:, 1] * E[:, 1],
                     -P[:, 0] * E[:, 1] + P[:, 1] * E[:, 0]], axis=1)


def _from_frame(P, E):
    """(along e, cross e) -> original (x, y) components."""
    return np.stack([P[:, 0] * E[:, 0] - P[:, 1] * E[:, 1],
                     P[:, 0] * E[:, 1] + P[:, 1] * E[:, 0]], axis=1)


def _tree_feats(C, M, Vl):
    """Canonical cells C (n, 3, 81), mask M (n, 81), scaled row vectors
    Vl (n, K_LIN, 2) -> (F (n, 13) rotation-invariant scalars, E (n, 2) unit
    wind direction; (1, 0) where the wind vanishes)."""
    U, Vv, H = C[:, 0], C[:, 1], C[:, 2]
    cnt = np.maximum(M.sum(1), 1.0)
    um, vm, hm = U.sum(1) / cnt, Vv.sum(1) / cnt, H.sum(1) / cnt
    dU = (U - um[:, None]) * M
    dV = (Vv - vm[:, None]) * M
    dH = (H - hm[:, None]) * M
    vel_std = np.sqrt((dU * dU + dV * dV).sum(1) / cnt)
    h_std = np.sqrt((dH * dH).sum(1) / cnt)
    h_c = dH[:, CI]
    # ponytail: per-axis masked slopes, ignoring x-y covariance of the mask;
    # full 2D plane fit if the gradient features prove important.
    xa = (_XS[None, :] - ((M * _XS).sum(1) / cnt)[:, None]) * M
    ya = (_YS[None, :] - ((M * _YS).sum(1) / cnt)[:, None]) * M
    sxx = np.maximum((xa * xa).sum(1), 1.0)
    syy = np.maximum((ya * ya).sum(1), 1.0)
    dudx, dvdx = (xa * dU).sum(1) / sxx, (xa * dV).sum(1) / sxx
    dudy, dvdy = (ya * dU).sum(1) / syy, (ya * dV).sum(1) / syy
    vort = dvdx - dudy
    div = dudx + dvdy
    strain = np.hypot(dudx - dvdy, dvdx + dudy)
    m3 = np.maximum(M[:, I3].sum(1), 1.0)
    u3, v3 = U[:, I3].sum(1) / m3, Vv[:, I3].sum(1) / m3

    wx, wy = Vl[:, 1, 0], Vl[:, 1, 1]
    wspd = np.hypot(wx, wy)
    ok = wspd > 1e-6
    safe = np.maximum(wspd, 1e-6)
    E = np.stack([np.where(ok, wx / safe, 1.0), np.where(ok, wy / safe, 0.0)],
                 axis=1).astype(np.float32)
    g = _to_frame(Vl[:, 0], E)
    g3 = _to_frame(np.stack([u3, v3], axis=1), E)
    F = np.stack([wspd, g[:, 0], g[:, 1], np.hypot(g[:, 0], g[:, 1]),
                  g3[:, 0], g3[:, 1], vel_std, h_std, h_c,
                  vort, div, strain, cnt / NC], axis=1)
    return _nz(F).astype(np.float32), E


def _feats_rows(X, idx, V, f0, sx, sy, chunk=200_000):
    """_tree_feats for rows idx of the raw matrix (V indexed the same way)."""
    Fs, Es = [], []
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        C, M = _cells(X, ii, f0, sx, sy)
        F, E = _tree_feats(C, M, V[ii])
        Fs.append(F)
        Es.append(E)
    if not Fs:
        return np.zeros((0, 13), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(Fs), np.concatenate(Es)


def _tree_predict(models, F):
    """Stack the (along, cross) predictions; a missing model predicts 0."""
    P = np.zeros((len(F), 2), dtype=np.float64)
    for c, m in enumerate(models):
        if m is not None and len(F) > 0:
            P[:, c] = m.predict(F)
    return np.clip(_nz(P), -RES_BOUND, RES_BOUND)


def _fit_trees(F_t, T_t, w_t, F_v, T_v, w_v, seed, max_rounds, deadline):
    """Two boosted ensembles (along, cross) grown in warm-start rounds; each
    keeps the round with the lowest weighted error on the held-out block.
    Returns [model_or_None, model_or_None]."""
    best = [None, None]
    den = max(float(w_v.sum()), 1e-12)
    for c in range(2):
        if time.time() > deadline:
            break
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.08, max_iter=TREE_STEP,
            max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=1.0,
            early_stopping=False, warm_start=True, random_state=seed + c)
        tv = T_v[:, c].astype(np.float64)
        best_err = float((w_v * tv * tv).sum() / den)     # zero correction
        best_round = 0
        for r in range(1, max_rounds + 1):
            model.set_params(max_iter=TREE_STEP * r)
            model.fit(F_t, T_t[:, c].astype(np.float64), sample_weight=w_t)
            p = np.clip(model.predict(F_v), -RES_BOUND, RES_BOUND)
            err = float((w_v * (p - tv) ** 2).sum() / den)
            if np.isfinite(err) and err < best_err - 1e-7:
                best_err, best_round = err, r
                best[c] = copy.deepcopy(model)
            if r - best_round >= TREE_PATIENCE or time.time() > deadline:
                break
    return best


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    max_epochs = int(params["max_epochs"])
    time_budget_s = float(params["time_budget_s"])
    t0 = time.time()

    sx, sy = _axis_signs(X_train)
    f_col = X_train[:, -1].copy()
    train_idx, val_idx, band_rank, band_counts = _spatial_split(f_col, seed)
    nb = len(band_counts)

    # ---- linear model on every training row (unchanged from gen010_01) -----
    V4, q_tr, cen_tr = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    V4[:, 0] *= s_tr[:, None]
    V4[:, 3] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr
    n_cand = len(F0_GRID)
    V = np.concatenate(
        [np.stack([V4[:, 0] * _fw(f_col, f0)[:, None] for f0 in F0_GRID], axis=1),
         V4[:, 1:]], axis=1)
    del V4, f_col
    kx = V.shape[1]
    # One global scale per vector (per-component scaling would break equivariance).
    vscale = np.sqrt((V[train_idx].astype(np.float64) ** 2).mean(axis=(0, 2)))
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    Y = np.asarray(Y_train, dtype=np.float32)
    mask = np.isfinite(Y).astype(np.float32)
    both = mask.sum(axis=1) > 1.5                      # both targets valid
    Ys = np.nan_to_num(Y, nan=0.0)
    ystd = float(np.sqrt((Ys[train_idx] ** 2 * mask[train_idx]).sum()
                         / max(mask[train_idx].sum(), 1.0)))
    ystd = ystd if np.isfinite(ystd) and ystd > 1e-6 else 1.0
    Ys = (Ys / ystd).astype(np.float32)
    WM = _group_r2_weights(Ys, mask, band_rank, nb)
    del mask

    tb = band_rank[train_idx]
    rows_sorted = train_idx[np.argsort(tb, kind="stable")]
    band_rows = np.bincount(tb, minlength=nb)
    bounds = np.concatenate([[0], np.cumsum(band_rows)])
    band_stats = {}
    for b in range(nb):
        if band_rows[b] == 0:
            continue
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            band_stats[b] = st
    del rows_sorted

    j_best = _pick_f0(band_stats, nb, n_cand, kx)
    f0 = float(F0_GRID[j_best])
    vec = _vec_index(j_best, n_cand)
    ix = _coef_index(j_best, n_cand, kx)
    sel = np.ix_(ix, ix)
    band_stats = {b: (st[0][sel], st[1][ix], st[2], st[3])
                  for b, st in band_stats.items()}
    V = np.ascontiguousarray(V[:, vec])
    vscale = vscale[vec]

    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(V, Ys, WM, train_idx)
    c_ridge = _solve(Gt, rt, LAM_REL)
    c, band_fac = _dro_gains(band_stats, band_rows, LAM_REL, c_ridge)
    shrink = _cv_shrink(band_stats, nb)
    c = np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink])
    c = _nz(c).astype(np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    del band_stats

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # ---- wind-frame boosted trees on the linear residual ---------------------
    models = [None, None]
    alpha = 0.0
    deadline = t0 + 0.8 * time_budget_s
    cand = train_idx[both[train_idx]]
    try:
        if len(cand) >= TREE_MIN_ROWS and len(val_idx) > 0 and time.time() < deadline:
            sub = cand if len(cand) <= N_SUB else np.sort(
                rng.choice(cand, size=N_SUB, replace=False))
            vsub = val_idx if len(val_idx) <= N_VAL else np.sort(
                rng.choice(val_idx, size=N_VAL, replace=False))

            W_sub = WM[sub].astype(np.float64)
            if band_fac is not None:
                # Train under the same band mixture the robust gains were fitted with.
                fac = np.full(nb, float(np.mean(list(band_fac.values()))), dtype=np.float64)
                for b, v in band_fac.items():
                    fac[b] = v
                valid = W_sub > 0
                Wd = W_sub * fac[band_rank[sub]][:, None]
                tot = float(valid.sum())
                if tot > 0 and Wd.sum() > 0:
                    Wd /= Wd.sum() / tot
                    Wd = np.where(valid, np.clip(Wd, W_DRO_CLIP[0], W_DRO_CLIP[1]), 0.0)
                    Wd /= Wd.sum() / tot
                    W_sub = _nz(Wd)
            w_t = np.maximum(W_sub.mean(axis=1), 1e-6)

            F_t, E_t = _feats_rows(X_train, sub, V, f0, sx, sy)
            T_t = _to_frame(Ys[sub] - _linear(V[sub]), E_t)
            F_v, E_v = _feats_rows(X_train, vsub, V, f0, sx, sy)
            lin_v = _linear(V[vsub])
            res_v = (Ys[vsub] - lin_v).astype(np.float64)
            T_v = _to_frame(res_v, E_v)
            Wv = WM[vsub].astype(np.float64)
            # Stage selection in the rotated frame needs both components.
            w_v = Wv.mean(axis=1) * both[vsub]

            if w_v.sum() > 0:
                models = _fit_trees(F_t, T_t, w_t, F_v, T_v, w_v, seed,
                                    max(1, min(TREE_ROUNDS, max_epochs)), deadline)
            if any(m is not None for m in models):
                # One shared alpha on the held-out latitude block, original frame,
                # per-entry weights (zero on invalid targets).
                r = _from_frame(_tree_predict(models, F_v), E_v.astype(np.float64))
                num = float((r * res_v * Wv).sum())
                den = float((r * r * Wv).sum())
                a = num / den if den > 1e-12 else 0.0
                alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
            del F_t, E_t, T_t, F_v, E_v, T_v
    except (MemoryError, ValueError, RuntimeError):
        models, alpha = [None, None], 0.0              # fall back to the linear model
    del V, WM, Ys

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        Vl[:, 0] *= s_c[:, None]
        Vl[:, 3] *= s_c[:, None]
        if f0 > 0:
            Vl[:, 0] *= _fw(Xc[:, -1], f0)[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if alpha > 0.0:
            Cc, Mc = _cells(Xc, None, f0, sx, sy)
            F, E = _tree_feats(Cc, Mc, Vl)
            # The tree correction is SWOT-derived too: gate it.
            corr = _from_frame(_tree_predict(models, F), E.astype(np.float64))
            pred = pred + (alpha * s_c[:, None] * corr).astype(np.float32)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
