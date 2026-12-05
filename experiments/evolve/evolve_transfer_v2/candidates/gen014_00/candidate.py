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

FLOW-ALIGNED CELL-KERNEL SET NETWORK (gen003_03). The predictor is

    (u, v) = linear(V) + (CELL_GAIN / n_valid) * sum_i m_i [a_i g_i + b_i J g_i]
             + sum_{k in wind} [da_k W_k + db_k J W_k],     J (x, y) = (-y, x)

  * linear(V): the closed-form complex-gain model on four row vectors (9x9
    mean geostrophic velocity, wind, wind * |wind|, mean current), fitted
    with the half-adversarial band-robust objective of gen003_01.
  * g_i: the geostrophic velocity of stencil cell i (81 cells), m_i its
    validity. (a_i, b_i) is a bounded complex gain produced by a set network
    (DeepSets: per-cell token MLP, masked-mean pooling, per-cell head) from
    rotation-INVARIANT tokens: cell radius, cell speed, cell velocity along /
    across the local mean flow, cell displacement along / across the mean
    flow and along / across the wind, ssha anomaly against the window mean,
    validity; plus row context (mean speed, wind speed, flow-wind angle,
    valid fraction, velocity spread).
  * The wind gain corrections (da, db) come from the pooled embedding.

No location, absolute orientation or intercept enters; a joint rotation of
grid and vectors leaves the gains unchanged. Final layers are
zero-initialised so training starts exactly at the linear model. mdt is not
used; ugosa / vgosa only for the grid axis signs and the linear-only
mean-current vector. Northern-hemisphere data only (pseudo-scalars would
need a sign(f) factor in the south).

LINEAR STAGE OF gen012_02 (this generation's one change). The set network is
unchanged; the linear base under it is replaced by the one the leaderboard
lineage converged on:
  * 9x9-mean geostrophic vector (gen010_01): the geostrophic row vector is
    the mean over all valid cells of the 9x9 stencil (18 km), not the inner
    3x3. The radar target is a 25-hour mean; single 2 km SWOT velocities are
    noisy. The set network still sees every cell.
  * Sparse-stencil support gate (gen008_03): every SWOT-derived term is
    multiplied by a per-row gate

        s(q) = clip((q - GATE_LO * q_hi) / (q_hi - GATE_LO * q_hi), 0, 1),

    q the fraction of stencil cells with valid ugos, vgos and ssha, q_hi the
    GATE_Q quantile of q over the centre-valid training rows (capped at
    GATE_MAX). The gate multiplies the geostrophic and mean-current vectors
    (train and test, before the gains are fitted) and the set-network
    correction (test). The wind terms are untouched: below the training
    support the predictor falls back to its wind-only part.
  * Latitude attenuation as a prior (gen011_03): w(f) = f^2 / (f^2 + f0^2)
    with candidates 25, 40, 15 degrees, none, in that order of preference;
    25 degrees is kept unless another value beats it by more than F0_TOL on
    leave-one-latitude-block-out error, and it is the fallback when the
    blocks are too few to search.
  * Mean current shares the attenuation (gen012_02): the mean-current vector
    (ugos - ugosa, the (g/f) MDT gradient) has the same 1/f noise
    amplification as the geostrophic vector, so every f0 candidate carries
    its own attenuated copy of BOTH vectors.
The cell velocities seen by the set network are attenuated by the chosen f0,
as before.

Reused plumbing: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00), mean-current linear-only vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
latitude attenuation chosen by leave-one-latitude-block-out (gen004_00),
per-vector CV shrinkage (gen005_00), alpha shrinkage of the correction on
the held-out latitude block.

MEMORY: the linear model uses every training row (the extended candidate
basis is 10 vectors x 2 float32 = 80 bytes per row); the set network trains
on a uniform subsample of N_SUB rows, stored as (3 fields x 81 cells) =
about 1 kB per row.
"""
import copy
import math
import time
import warnings

import numpy as np
import torch
import torch.nn as nn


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
CELL_GAIN = 4.0            # max |total gain| of the cell kernel (unit-RMS cells, unit-RMS target)
ROW_BOUND = 1.5            # max |wind gain correction|
FEAT_CLIP = 5.0            # clip on normalised invariants (out-of-range coasts)
N_SUB = 500_000            # training rows of the set network
N_VAL = 150_000            # validation rows of the set network
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights
LAM_REL = 0.1              # ridge of the closed-form gains, relative to trace(G)/dim
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
W_DRO_CLIP = (0.01, 50.0)  # clip on the mean-1 robust entry weights
# Candidate half-attenuation Coriolis values (f_1e4 units), in order of
# preference: 25 deg is the prior and comes first, then 40 deg, 15 deg, and
# no attenuation (0.0) last. Each applies to the geostrophic AND the
# mean-current vector.
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004             # keep the earliest candidate within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
GATE_Q = 0.01              # training quantile of the valid-cell fraction = edge of support
GATE_LO = 0.75             # gate reaches zero at this fraction of the support edge
GATE_MAX = 0.5             # never gate a row with more than this valid-cell fraction
GATE_MIN_ROWS = 1000       # fewer centre-valid training rows: gate off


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
    latitude attenuated or gated), wind, wind*|wind|, mean current
    (ugos - ugosa over the inner 3x3, static per cell, linear-only, NOT yet
    latitude attenuated or gated).
    q (n,) float32: fraction of the 81 stencil cells with finite ugos, vgos
    and ssha. cen (n,) bool: the centre ssha is finite."""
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


def _cells(X, idx=None, f0=0.0):
    """Per-cell fields for the set network: C (n, 3, 81) = (ugos, vgos, ssha)
    with invalid cells zeroed and the velocities latitude-attenuated by
    w(f; f0), M (n, 81) validity (all three finite)."""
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
    return C, M.astype(np.float32)


def _combine(a, b, V):
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x). Works for torch
    tensors and numpy arrays; a, b broadcast against (n, K)."""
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


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j: its g9 copy, wind,
    wind|wind|, and its mean-current copy."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model. band_stats holds the normal equations of the
    EXTENDED basis (n_cand attenuated copies of g9, then wind, wind|wind|,
    then n_cand attenuated copies of the mean current; kx vectors in all).
    Returns the earliest candidate within F0_TOL of the best, so the prior
    F0_GRID[0] (25 deg) is kept unless another value beats it by more than
    F0_TOL; also returns 0 (the prior) whenever the blocks are too few to
    search."""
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
    """Cross-validated per-vector shrinkage. For each latitude block g the
    ridge gains c_g are fitted on the other blocks; the multipliers s in
    [0, 1]^K_LIN (s_k scales both gains of vector k) minimise
    sum_g (s*c_g)' G_g (s*c_g) - 2 (s*c_g)' r_g, the held-out weighted error.
    Convex box-constrained quadratic, solved by projected coordinate descent.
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


class CellKernelNet(nn.Module):
    """Set network over the 81 stencil cells. Each valid cell gets a bounded
    complex gain from rotation-invariant tokens; the output is the linear
    model plus the masked mean of gain_i * g_i plus a wind-gain correction.
    Final layers are zero-initialised (start = linear model)."""

    N_TOK = 10
    N_CTX = 6

    def __init__(self, c_a, c_b, gs, hs, sx, sy, hidden=64, dropout=0.05):
        super().__init__()
        d_in = self.N_TOK + self.N_CTX
        self.phi = nn.Sequential(
            nn.Linear(d_in, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout))
        self.cell_head = nn.Linear(hidden, 2)
        self.row_body = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())
        self.row_head = nn.Linear(hidden, 4)
        for head in (self.cell_head, self.row_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        cell = torch.arange(NC)
        dx = sx * ((cell % KF).float() - KF // 2) / (KF // 2)
        dy = sy * (torch.div(cell, KF, rounding_mode="floor").float() - KF // 2) / (KF // 2)
        self.register_buffer("DX", dx.view(1, NC))
        self.register_buffer("DY", dy.view(1, NC))
        self.register_buffer("R", torch.sqrt(dx * dx + dy * dy).view(1, NC))
        self.register_buffer("i3", torch.tensor(I3, dtype=torch.long))
        self.register_buffer("c_a", torch.as_tensor(c_a, dtype=torch.float32).view(1, K_LIN))
        self.register_buffer("c_b", torch.as_tensor(c_b, dtype=torch.float32).view(1, K_LIN))
        self.gs = float(gs)
        self.hs = float(hs)

    def forward(self, C, M, Vl):
        eps = 1e-6
        U, V, H = C[:, 0] / self.gs, C[:, 1] / self.gs, C[:, 2] / self.hs
        n = M.sum(1, keepdim=True)
        n1 = n.clamp(min=1.0)
        m3 = M[:, self.i3]
        n3 = m3.sum(1, keepdim=True)

        def mean9(A):
            return (A * M).sum(1, keepdim=True) / n1

        def mean3(A, a9):
            a3 = (A[:, self.i3] * m3).sum(1, keepdim=True) / n3.clamp(min=1.0)
            return torch.where(n3 > 0, a3, a9)

        u9, v9, h9 = mean9(U), mean9(V), mean9(H)
        ru, rv = mean3(U, u9), mean3(V, v9)            # local mean flow
        rs = torch.sqrt(ru * ru + rv * rv + eps)
        eu, ev = ru / rs, rv / rs                      # its direction (0 when calm)
        wx, wy = Vl[:, 1, 0:1], Vl[:, 1, 1:2]          # wind, unit RMS
        wn = torch.sqrt(wx * wx + wy * wy + eps)
        ex, ey = wx / wn, wy / wn

        sp = torch.sqrt(U * U + V * V + eps)
        tok = torch.stack([
            self.R.expand_as(U),
            sp.clamp(max=FEAT_CLIP),
            (U * eu + V * ev).clamp(-FEAT_CLIP, FEAT_CLIP),   # along the mean flow
            (eu * V - ev * U).clamp(-FEAT_CLIP, FEAT_CLIP),   # across it
            self.DX * eu + self.DY * ev,                      # downstream offset
            eu * self.DY - ev * self.DX,                      # cross-stream offset
            self.DX * ex + self.DY * ey,                      # downwind offset
            ex * self.DY - ey * self.DX,                      # cross-wind offset
            (H - h9).clamp(-FEAT_CLIP, FEAT_CLIP),
            M,
        ], dim=2)
        spread = torch.sqrt((((U - u9) ** 2 + (V - v9) ** 2) * M).sum(1, keepdim=True)
                            / n1 + eps)
        ctx = torch.cat([
            rs.clamp(max=FEAT_CLIP), wn.clamp(max=FEAT_CLIP),
            eu * ex + ev * ey, eu * ey - ev * ex,
            n / NC, spread.clamp(max=FEAT_CLIP),
        ], dim=1)

        h = self.phi(torch.cat([tok, ctx[:, None, :].expand(-1, NC, -1)], dim=2))
        pooled = (h * M[:, :, None]).sum(1) / n1
        g = self.rho(torch.cat([h, pooled[:, None, :].expand(-1, NC, -1)], dim=2))
        gain = torch.tanh(self.cell_head(g))
        a, b = gain[:, :, 0], gain[:, :, 1]
        scale = CELL_GAIN / n1[:, 0]
        cu = ((a * U - b * V) * M).sum(1) * scale
        cv = ((a * V + b * U) * M).sum(1) * scale

        row = ROW_BOUND * torch.tanh(self.row_head(self.row_body(pooled)))
        wu_c, wv_c = _combine(row[:, :2], row[:, 2:], Vl[:, 1:3])
        lu, lv = _combine(self.c_a, self.c_b, Vl)
        return torch.stack([lu + cu + wu_c, lv + cv + wv_c], dim=1)


def _val_mse(net, data_v, device, bs=8192):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    C_v, M_v, L_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(C_v), bs):
            p = net(C_v[i:i + bs].to(device), M_v[i:i + bs].to(device),
                    L_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, make_net, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    C_t, M_t, L_t, Y_t, W_t = data_t
    net = make_net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 4096, 6
    n_train = len(C_t)
    best_val = _val_mse(net, data_v, device)          # the linear model
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(C_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            pred = net(C_t[idx].to(device), M_t[idx].to(device), L_t[idx].to(device))
            w = W_t[idx].to(device)
            loss = ((pred - Y_t[idx].to(device)).pow(2) * w).sum() / w.sum().clamp(min=1e-8)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if bi % 20 == 0 and time.time() > deadline:
                out_of_time = True
                break
        val = _val_mse(net, data_v, device)
        sched.step(val)
        if np.isfinite(val) and val < best_val - 1e-7:
            best_val = val
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
        if epoch - best_epoch >= patience or out_of_time or time.time() > deadline:
            break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_val


def _predict_nets(nets, C, M, Vl, device, bs=8192):
    """Mean member prediction (normalised target units), numpy (n, 2)."""
    out = np.zeros((len(C), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(C), bs):
            c = torch.as_tensor(C[i:i + bs]).to(device)
            m = torch.as_tensor(M[i:i + bs]).to(device)
            v = torch.as_tensor(Vl[i:i + bs]).to(device)
            acc = torch.zeros((len(c), 2), device=device)
            for net in nets:
                acc += net(c, m, v)
            out[i:i + bs] = (acc / len(nets)).cpu().numpy()
    return out


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(params["device"])
    max_epochs = int(params["max_epochs"])
    time_budget_s = float(params["time_budget_s"])
    t0 = time.time()

    sx, sy = _axis_signs(X_train)
    f_col = X_train[:, -1].copy()
    train_idx, val_idx, band_rank, band_counts = _spatial_split(f_col, seed)
    nb = len(band_counts)

    # ---- linear model on every training row --------------------------------
    # Extended basis for the f0 search: one latitude-attenuated copy of the
    # 9x9-mean geostrophic vector per F0_GRID entry, then wind, wind|wind|,
    # then one latitude-attenuated copy of the mean current per F0_GRID entry.
    V4, q_tr, cen_tr = _lin_vectors(X_train)
    # Edge of the training support in valid-cell fraction, and the gate on
    # the SWOT-derived vectors (geostrophy, mean current).
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    V4[:, 0] *= s_tr[:, None]
    V4[:, 3] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([V4[:, 0] * w for w in fws], axis=1),
         V4[:, 1:3],
         np.stack([V4[:, 3] * w for w in fws], axis=1)], axis=1)
    del V4, f_col, fws
    kx = V.shape[1]
    # One global scale per vector (per-component scaling would break equivariance).
    vscale = np.sqrt((V[train_idx].astype(np.float64) ** 2).mean(axis=(0, 2)))
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    Y = np.asarray(Y_train, dtype=np.float32)
    mask = np.isfinite(Y).astype(np.float32)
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
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]], chunk=200_000)
        if st[3] > 0 and st[2] > 0:
            band_stats[b] = st
    del rows_sorted

    # Latitude attenuation of the geostrophic and mean-current vectors: the
    # 25-degree prior unless leave-one-latitude-block-out rejects it, then
    # reduce everything to the chosen four-vector basis.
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
    # Per-vector shrinkage measured on held-out latitude blocks, applied to
    # both gains (a_k, b_k) of each row vector.
    shrink = _cv_shrink(band_stats, nb)
    c = np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink])
    c = _nz(c).astype(np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    del band_stats

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # ---- subsample for the set network -------------------------------------
    sub = train_idx if len(train_idx) <= N_SUB else np.sort(
        rng.choice(train_idx, size=N_SUB, replace=False))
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
    W_sub = W_sub.astype(np.float32)

    C_s, M_s = _cells(X_train, sub, f0)
    C_v, M_v = _cells(X_train, vsub, f0)
    msum = max(float(M_s.sum()), 1.0)
    gs = float(np.sqrt((C_s[:, 0].astype(np.float64) ** 2
                        + C_s[:, 1].astype(np.float64) ** 2).sum() / msum))
    gs = gs if np.isfinite(gs) and gs > 1e-6 else 1.0
    hmean = float(C_s[:, 2].astype(np.float64).sum() / msum)
    hs = float(np.sqrt((((C_s[:, 2].astype(np.float64) - hmean) ** 2) * M_s).sum() / msum))
    hs = hs if np.isfinite(hs) and hs > 1e-6 else 1.0

    data_t = [torch.from_numpy(a) for a in (C_s, M_s, V[sub], Ys[sub], W_sub)]
    data_v = [torch.from_numpy(a) for a in (C_v, M_v, V[vsub], Ys[vsub], WM[vsub])]
    del C_s, M_s, C_v, M_v, V, WM, W_sub, Ys

    if device.type == "cuda":
        try:
            data_t = [a.to(device) for a in data_t]
            data_v = [a.to(device) for a in data_v]
        except RuntimeError:
            data_t = [a.cpu() for a in data_t]
            data_v = [a.cpu() for a in data_v]
            torch.cuda.empty_cache()

    def make_net():
        return CellKernelNet(c_a, c_b, gs, hs, sx, sy)

    # Two seeds, equal wall-clock slices.
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.88 * (m + 1) / M_ens
        if time.time() > deadline:
            break
        try:
            members.append(_train_member(seed + 101 * m, deadline, device, max_epochs,
                                         make_net, data_t, data_v))
        except RuntimeError:
            # Out of memory or similar: fall back to whatever is already trained.
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    keep = []
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]

    # Shrink the cell-kernel correction toward the linear model on the
    # held-out latitude block (one shared alpha keeps equivariance).
    alpha = 0.0
    C_v, M_v, L_v, Y_v, W_v = data_v
    if keep and len(C_v) > 0:
        lin_v = _linear(L_v.cpu().numpy())
        r = (_predict_nets(keep, C_v, M_v, L_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del data_t, data_v, C_v, M_v, L_v, Y_v, W_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        Vl[:, 0] *= s_c[:, None]
        Vl[:, 3] *= s_c[:, None]
        if f0 > 0:
            # Same attenuation on the geostrophic and the mean-current vector.
            w_c = _fw(Xc[:, -1], f0)[:, None]
            Vl[:, 0] *= w_c
            Vl[:, 3] *= w_c
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            Cc, Mc = _cells(Xc, None, f0)
            # The set-network correction is SWOT-derived too: gate it.
            pred = pred + alpha * s_c[:, None] * (
                _predict_nets(keep, Cc, Mc, Vl, device) - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
