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

WILDCARD: FLOW-FRAME BOOSTED TREES (this generation). The stencil CNN is
replaced by gradient-boosted trees in a flow-aligned frame:

    (u, v) = p + a_par * T_par(F) * e + a_perp * T_perp(F) * J e

  * p: the closed-form complex-gain linear model on seven row vectors,
    inherited unchanged (see below).
  * e = p / |p|, J e = e rotated +90 degrees: the frame of the linear
    prediction. The residual y - p is decomposed into an along-flow part
    (an amplitude error of the linear model) and a cross-flow part (a
    turning error).
  * T_par, T_perp: two HistGradientBoostingRegressor models on N_FEAT = 19
    rotation-invariant scalars F:
      |p|;
      for each of g9, wind, mean current, centre correction: its length
      and its components along and across e (12);
      valid-cell fraction of the stencil;
      vorticity, divergence and strain magnitude of the masked plane fit
      to the geostrophic velocity over the stencil (per cell, canonical
      east / north orientation);
      spread of the geostrophic velocity and of ssha over the valid cells.
    Every feature is unchanged by a joint rotation of the scene and the
    frame rotates with it, so the predictor is exactly rotation-equivariant
    with no augmentation. Vorticity and the cross components change sign
    under a mirror flip, as they should (Coriolis turning is not mirror
    symmetric). No location, latitude or absolute orientation enters the
    trees.
  * Trees are piecewise constant: on a coast outside the training range
    they saturate at the nearest leaf value and do not extrapolate.
  * The number of boosting stages (0 allowed) and the shrink factors a_par,
    a_perp in [0, 1] are chosen on the held-out latitude block, separately
    per frame component.
  * Trained on rows with both target components valid (the frame
    decomposition needs both), a uniform subsample of N_TREE rows, weighted
    by the band-R^2 weights under the band mixture of the robust gains.

INHERITED LINEAR MODEL (unchanged from gen021_01):
  * K_LIN = 7 row vectors: g9 (9x9 valid-cell mean geostrophic velocity),
    wind, wind|wind|, mean current (ugos - ugosa, inner 3x3), c(g9),
    c(mean current) with c(x) = x (|x|^2 + COMP_E^2)^(-1/4), and the
    centre-referencing correction d = -(J c) of g9 at swath edges
    (gen019_03).
  * Sparse-stencil support gate on every SWOT-derived vector (gen008_03).
  * Latitude attenuation w(f) = f^2 / (f^2 + f0^2) on every SWOT-derived
    vector, f0 from leave-one-latitude-block-out with a 25-degree prior
    (gen004_00, gen011_03, gen012_02).
  * Half-adversarial band-robust complex gains (gen003_01).
  * Half-adversarial cross-validated per-vector shrinkage (gen005_00,
    gen021_01).

MEMORY: the linear model uses every training row (extended candidate basis
22 vectors x 2 float32 = 176 bytes per row); the trees use 19 float32 per
subsampled row. The GPU is not used.
"""
import itertools
import math
import time
import warnings

import numpy as np
import torch  # imported before sklearn: keeps the harness's OpenMP load order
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
# Cell offsets from the centre in stencil index units (dx inner, dy outer).
_XS = (np.arange(NC) % KF - KF // 2).astype(np.float32)
_YS = (np.arange(NC) // KF - KF // 2).astype(np.float32)
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_LIN = 7
SWOT_VECS = [0, 3, 4, 5, 6]  # SWOT-derived vectors: gated and latitude attenuated
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
PLANE_RIDGE = 2.0          # cells^2: diagonal ridge of the masked plane fit (full stencil: 540)
CORR_CLIP = 0.5            # m/s: clip on each component of the centre-referencing correction
RES_BOUND = 3.0            # clip on residual targets and tree corrections (unit-RMS target)
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights
LAM_REL = 0.1              # ridge of the closed-form gains, relative to trace(G)/dim
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
W_DRO_CLIP = (0.01, 50.0)  # clip on the mean-1 robust row weights
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004             # keep the earliest candidate within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
RHO_S = 0.5                # share of the shrinkage objective given to the worst held-out block
SHRINK_DRO_ITERS = 200     # exponentiated-gradient steps on the block mixture
SHRINK_INNER = 20          # warm-started coordinate-descent sweeps per step
ADV_MIN_SHARE = 0.05       # blocks below this share of the weight cannot be the adversary
GATE_Q = 0.01              # training quantile of the valid-cell fraction = edge of support
GATE_LO = 0.75             # gate reaches zero at this fraction of the support edge
GATE_MAX = 0.5             # never gate a row with more than this valid-cell fraction
GATE_MIN_ROWS = 1000       # fewer centre-valid training rows: gate off
# Flow-frame boosted trees (this generation).
TREE_VECS = (0, 1, 3, 6)   # g9, wind, mean current, centre correction
N_FEAT = 1 + 3 * len(TREE_VECS) + 6
N_TREE = 1_500_000         # training rows of the trees
N_VAL = 300_000            # validation rows (held-out latitude block)
TREE_STAGE = 50            # boosting iterations between wall-clock checks
TREE_MAX_ITER = 300
TREE_LR = 0.08
TREE_LEAVES = 31
TREE_MIN_LEAF = 2000       # large leaves: a leaf is a regime, not a place
TREE_L2 = 1.0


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


def _compress(x, y):
    """Direction-preserving square-root compression of a vector field:
    (x, y) * (x^2 + y^2 + COMP_E^2)^(-1/4)."""
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _plane_grad(U, Vv):
    """Masked plane fit of each velocity component over the cells where both
    are finite (ridge PLANE_RIDGE on the 2x2 normal equations), in stencil
    index units. Returns (cx, cy, (dU/dx, dU/dy), (dV/dx, dV/dy), Mg): the
    centroid offset of the valid cells from the centre cell, the fitted
    gradients and the validity mask."""
    Mg = np.isfinite(U) & np.isfinite(Vv)
    Mf = Mg.astype(np.float32)
    cnt = np.maximum(Mf.sum(1), 1.0)
    cx = (Mf @ _XS) / cnt
    cy = (Mf @ _YS) / cnt
    X0 = (_XS[None, :] - cx[:, None]) * Mf
    Y0 = (_YS[None, :] - cy[:, None]) * Mf
    sxx = np.einsum("ij,ij->i", X0, X0) + PLANE_RIDGE
    syy = np.einsum("ij,ij->i", Y0, Y0) + PLANE_RIDGE
    sxy = np.einsum("ij,ij->i", X0, Y0)
    det = sxx * syy - sxy * sxy            # >= PLANE_RIDGE^2 by Cauchy-Schwarz
    grads = []
    for F in (U, Vv):
        Fz = np.where(Mg, F, np.float32(0.0))
        # X0 and Y0 sum to zero over the valid cells, so the mean of F drops out.
        bx = np.einsum("ij,ij->i", X0, Fz)
        by = np.einsum("ij,ij->i", Y0, Fz)
        grads.append(((syy * bx - sxy * by) / det, (sxx * by - sxy * bx) / det))
    return cx, cy, grads[0], grads[1], Mg


def _centre_correction(U, Vv):
    """Centre-referencing correction of the valid-cell mean velocity
    (gen019_03), (du, dv): the plane fit evaluated at the centre cell minus
    the valid-cell mean, -(gradient . centroid offset). Exactly zero on a
    full stencil."""
    cx, cy, gu, gv, _ = _plane_grad(U, Vv)
    return tuple(np.clip(_nz(-(gx * cx + gy * cy)), -CORR_CLIP, CORR_CLIP)
                 for gx, gy in (gu, gv))


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units, NOT yet latitude attenuated or gated:
      0 9x9 mean geostrophic velocity over the valid cells,
      1 wind, 2 wind*|wind|,
      3 mean current (ugos - ugosa over the inner 3x3, linear-only),
      4 compressed vector 0, 5 compressed vector 3,
      6 centre-referencing correction of vector 0.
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
            du, dv = _centre_correction(U, Vv)
        u9, v9 = _nz(u9).astype(np.float64), _nz(v9).astype(np.float64)
        mu, mv = _nz(mu).astype(np.float64), _nz(mv).astype(np.float64)
        wu, wv = _nz(wu).astype(np.float64), _nz(wv).astype(np.float64)
        du, dv = du.astype(np.float64), dv.astype(np.float64)
        spw = np.sqrt(wu * wu + wv * wv)
        gcu, gcv = _compress(u9, v9)
        mcu, mcv = _compress(mu, mv)
        out[i:j] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
            np.stack([gcu, gcv], axis=1),
            np.stack([mcu, mcv], axis=1),
            np.stack([du, dv], axis=1),
        ], axis=1)).astype(np.float32)
    return out, q, cen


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


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j, in the K_LIN order. The
    extended basis is [g9 x n_cand, wind, wind|wind|, mean x n_cand,
    c(g9) x n_cand, c(mean) x n_cand, d x n_cand]."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j,
            2 * n_cand + 2 + j, 3 * n_cand + 2 + j, 4 * n_cand + 2 + j]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model on the extended basis: the earliest candidate
    within F0_TOL of the best, and 0 when the blocks are too few."""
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


def _box_cd(A, bv, s, sweeps):
    """Projected coordinate descent on  min_s s' A s - 2 bv' s,  s in
    [0, 1]^K, warm-started at s."""
    s = s.copy()
    K = len(s)
    tiny = 1e-12 * max(float(np.trace(A)), 1e-30)
    for _ in range(sweeps):
        for k in range(K):
            if A[k, k] <= tiny:
                continue                              # vector unused: leave as is
            rest = float(A[k] @ s) - A[k, k] * s[k]
            s[k] = min(1.0, max(0.0, (bv[k] - rest) / A[k, k]))
    return s


def _cv_shrink(band_stats, nb):
    """Cross-validated per-vector shrinkage (gen005_00), half-adversarial
    over held-out latitude blocks (gen021_01). Returns ones when the blocks
    are too few, and the summed-error solution when the adversarial one
    cannot be formed."""
    K = K_LIN
    ones = np.ones(K, dtype=np.float64)
    if nb < 4 or not band_stats:
        return ones
    blocks = [st for st in _lat_blocks(band_stats, nb) if st[2] > 0]
    if len(blocks) < 3:
        return ones
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    As, bs = [], []
    for G, r, yy, _ in blocks:
        c = _solve(Gt - G, rt - r, LAM_REL)
        E = np.zeros((K, 2 * K), dtype=np.float64)   # row k: gains of vector k
        for k in range(K):
            E[k, k] = c[k]
            E[k, K + k] = c[K + k]
        As.append(E @ G @ E.T / yy)
        bs.append(E @ r / yy)
    As, bs = np.stack(As), np.stack(bs)
    if not (np.isfinite(As).all() and np.isfinite(bs).all()):
        return ones
    yys = np.array([st[2] for st in blocks], dtype=np.float64)
    sws = np.array([st[3] for st in blocks], dtype=np.float64)
    u = yys / yys.sum()

    def solve_w(w, s0, sweeps):
        return _box_cd(np.tensordot(w, As, axes=1), w @ bs, s0, sweeps)

    s_mean = solve_w(u, ones, SHRINK_SWEEPS)
    if not np.isfinite(s_mean).all():
        return ones
    adv = sws >= ADV_MIN_SHARE * sws.sum()
    if RHO_S <= 0 or adv.sum() < 2:
        return s_mean
    q = adv / adv.sum()
    q_avg = np.zeros(len(blocks))
    s = s_mean
    for _ in range(SHRINK_DRO_ITERS):
        q_avg += q
        s = solve_w((1.0 - RHO_S) * u + RHO_S * q, s, SHRINK_INNER)
        f = 2.0 * (bs @ s) - np.einsum("i,gij,j->g", s, As, s)
        if not np.isfinite(f).all():
            return s_mean
        q = np.where(adv, q * np.exp(-DRO_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    s = solve_w((1.0 - RHO_S) * u + RHO_S * q_avg / SHRINK_DRO_ITERS, s, SHRINK_SWEEPS)
    return s if np.isfinite(s).all() else s_mean


def _dro_gains(band_stats, band_rows, lam_rel, c_fallback):
    """Half-adversarial band-robust gains (gen003_01). Returns
    (c, {band: w_g / yy_g}) or (c_fallback, None)."""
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


# ---- flow-frame boosted trees ------------------------------------------------

def _frame(p):
    """Unit vector e along the linear prediction p (n, 2) and its length:
    (ex, ey, |p|), float64. A vanishing p gets e = (1, 0); the trees see |p|
    and can learn that the frame carries no information there."""
    px, py = p[:, 0].astype(np.float64), p[:, 1].astype(np.float64)
    n = np.sqrt(px * px + py * py)
    ok = n > 1e-6
    safe = np.maximum(n, 1e-6)
    return np.where(ok, px / safe, 1.0), np.where(ok, py / safe, 0.0), n


def _tree_features(X, idx, Vn, p, sx, sy, chunk=100_000):
    """Rotation-invariant scalars for the trees, float32 (n, N_FEAT). X is
    the raw matrix, idx the rows (None = all, in order), Vn (n, K_LIN, 2)
    the gated / attenuated / scaled row vectors of those rows and p (n, 2)
    their linear prediction."""
    n = len(Vn)
    F = np.zeros((n, N_FEAT), dtype=np.float32)
    ex, ey, pn = _frame(p)
    F[:, 0] = pn
    col = 1
    for k in TREE_VECS:
        vx, vy = Vn[:, k, 0].astype(np.float64), Vn[:, k, 1].astype(np.float64)
        F[:, col] = np.sqrt(vx * vx + vy * vy)
        F[:, col + 1] = vx * ex + vy * ey       # along the predicted flow
        F[:, col + 2] = ex * vy - ey * vx       # to its left
        col += 3
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        rows = slice(i, j) if idx is None else idx[i:j]
        U, Vv, H = X[rows, iU:iU + NC], X[rows, iV:iV + NC], X[rows, iH:iH + NC]
        _, _, (gxu, gyu), (gxv, gyv), Mg = _plane_grad(U, Vv)
        # Index gradients -> east / north gradients.
        ux, uy, vx_, vy_ = sx * gxu, sy * gyu, sx * gxv, sy * gyv
        Mh = np.isfinite(H)
        cnt = np.maximum(Mg.sum(1), 1).astype(np.float64)
        var = 0.0
        for A in (U, Vv):
            Az = np.where(Mg, A, 0.0).astype(np.float64)
            var = var + (Az * Az).sum(1) / cnt - (Az.sum(1) / cnt) ** 2
        hc = np.maximum(Mh.sum(1), 1).astype(np.float64)
        Hz = np.where(Mh, H, 0.0).astype(np.float64)
        hvar = (Hz * Hz).sum(1) / hc - (Hz.sum(1) / hc) ** 2
        F[i:j, col] = (Mg & Mh).mean(1)
        F[i:j, col + 1] = _nz(vx_ - uy)                              # vorticity
        F[i:j, col + 2] = _nz(ux + vy_)                              # divergence
        F[i:j, col + 3] = _nz(np.sqrt((ux - vy_) ** 2 + (vx_ + uy) ** 2))  # strain
        F[i:j, col + 4] = np.sqrt(np.maximum(_nz(var), 0.0))
        F[i:j, col + 5] = np.sqrt(np.maximum(_nz(hvar), 0.0))
    return _nz(F)


def _fit_trees(F, t, w, Fv, tv, wv, seed, deadline, max_iter):
    """Boosted trees on one frame component. Fitted in warm-started stages
    of TREE_STAGE iterations with a wall-clock check between them; the
    number of stages used (0 = none) and the shrink factor in [0, 1] are
    chosen on the held-out block. Returns (model, n_stages, alpha)."""
    # ponytail: the clock is only checked every TREE_STAGE iterations; shrink
    # TREE_STAGE if a single stage ever overshoots the budget.
    model = HistGradientBoostingRegressor(
        learning_rate=TREE_LR, max_iter=min(TREE_STAGE, max_iter),
        max_leaf_nodes=TREE_LEAVES, min_samples_leaf=TREE_MIN_LEAF,
        l2_regularization=TREE_L2, early_stopping=False, warm_start=True,
        random_state=seed)
    while True:
        model.fit(F, t, sample_weight=w)
        if model.max_iter >= max_iter or time.time() > deadline:
            break
        model.set_params(max_iter=min(max_iter, model.max_iter + TREE_STAGE))
    best_n, best_e, best_p = 0, float((wv * tv * tv).sum()), None
    for n, pv in enumerate(model.staged_predict(Fv), 1):
        e = float((wv * (tv - pv) ** 2).sum())
        if np.isfinite(e) and e < best_e:
            best_n, best_e, best_p = n, e, pv.copy()
    if best_n == 0:
        return model, 0, 0.0
    den = float((wv * best_p * best_p).sum())
    a = float((wv * best_p * tv).sum()) / den if den > 1e-12 else 0.0
    return model, best_n, float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))


def _predict_stage(model, F, n):
    """Prediction of the first n boosting stages."""
    return next(itertools.islice(model.staged_predict(F), n - 1, None))


def _to_frame(r, ex, ey):
    """(along, left) components of vectors r (n, 2) in the frame e."""
    rx, ry = r[:, 0].astype(np.float64), r[:, 1].astype(np.float64)
    return rx * ex + ry * ey, ex * ry - ey * rx


def _from_frame(par, perp, ex, ey):
    """Inverse of _to_frame: par * e + perp * J e, (n, 2)."""
    return np.stack([par * ex - perp * ey, par * ey + perp * ex], axis=1)


def _self_check():
    """Frame round trip, and invariance of the tree features under a joint
    90-degree rotation of the row vectors and the prediction."""
    rng = np.random.default_rng(0)
    p = rng.normal(size=(50, 2))
    r = rng.normal(size=(50, 2))
    ex, ey, _ = _frame(p)
    assert np.allclose(_from_frame(*_to_frame(r, ex, ey), ex, ey), r)
    rot = lambda a: np.stack([-a[..., 1], a[..., 0]], axis=-1)
    ex2, ey2, _ = _frame(rot(p))
    for a, b in zip(_to_frame(r, ex, ey), _to_frame(rot(r), ex2, ey2)):
        assert np.allclose(a, b)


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

    # ---- linear model on every training row (inherited) --------------------
    Vr, q_tr, cen_tr = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    for k in SWOT_VECS:
        Vr[:, k] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([Vr[:, 0] * w for w in fws], axis=1),
         Vr[:, 1:3],
         np.stack([Vr[:, 3] * w for w in fws], axis=1),
         np.stack([Vr[:, 4] * w for w in fws], axis=1),
         np.stack([Vr[:, 5] * w for w in fws], axis=1),
         np.stack([Vr[:, 6] * w for w in fws], axis=1)], axis=1)
    del Vr, f_col, fws
    kx = V.shape[1]
    vscale = np.zeros(kx, dtype=np.float64)
    for k in range(kx):
        vscale[k] = np.sqrt((V[train_idx, k].astype(np.float64) ** 2).mean())
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    Y = np.asarray(Y_train, dtype=np.float32)
    both = np.isfinite(Y).all(axis=1)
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

    # ---- flow-frame boosted trees on the residual --------------------------
    def _rows(pool, n_max):
        pool = pool[both[pool]]
        return pool if len(pool) <= n_max else np.sort(
            rng.choice(pool, size=n_max, replace=False))

    def _design(rows):
        Vn = V[rows]
        p = _linear(Vn)
        ex, ey, _ = _frame(p)
        par, perp = _to_frame(Ys[rows] - p, ex, ey)
        return (_tree_features(X_train, rows, Vn, p, sx, sy),
                np.clip(par, -RES_BOUND, RES_BOUND),
                np.clip(perp, -RES_BOUND, RES_BOUND))

    max_iter = min(TREE_MAX_ITER, 10 * max_epochs)
    fitted = []                # (model, n_stages, alpha) for (along, left)
    sub, vsub = _rows(train_idx, N_TREE), _rows(val_idx, N_VAL)
    t_lin = time.time()
    if (max_iter > 0 and len(sub) >= 10 * TREE_MIN_LEAF and len(vsub) > 0
            and t_lin - t0 < 0.7 * time_budget_s):
        w = WM[sub].astype(np.float64).mean(axis=1)
        if band_fac is not None:
            # Train under the band mixture the robust gains were fitted with.
            fac = np.full(nb, float(np.mean(list(band_fac.values()))), dtype=np.float64)
            for b, v in band_fac.items():
                fac[b] = v
            w = w * fac[band_rank[sub]]
        w = w / max(w.mean(), 1e-12)
        w = np.clip(_nz(w), W_DRO_CLIP[0], W_DRO_CLIP[1])
        wv = WM[vsub].astype(np.float64).mean(axis=1)
        F, t_par, t_perp = _design(sub)
        Fv, v_par, v_perp = _design(vsub)
        left = t0 + 0.85 * time_budget_s - time.time()
        for m, (t, tv) in enumerate(((t_par, v_par), (t_perp, v_perp))):
            deadline = time.time() + left / 2
            try:
                fitted.append(_fit_trees(F, t, w, Fv, tv, wv, seed + 101 * m,
                                         deadline, max_iter))
            except (MemoryError, ValueError):
                fitted.append((None, 0, 0.0))
        del F, Fv
    del V, WM, Ys
    use = [(mdl, n, a) for mdl, n, a in fitted]
    active = any(n > 0 and a > 0.0 for _, n, a in use)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        w_c = _gate(q_c, q_hi) * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vl[:, k] *= w_c[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if active:
            Fc = _tree_features(Xc, None, Vl, pred, sx, sy)
            ex, ey, _ = _frame(pred)
            comp = []
            for mdl, n, a in use:
                if n > 0 and a > 0.0:
                    comp.append(a * np.clip(_predict_stage(mdl, Fc, n),
                                            -RES_BOUND, RES_BOUND))
                else:
                    comp.append(np.zeros(len(Xc), dtype=np.float64))
            pred = pred + _from_frame(comp[0], comp[1], ex, ey).astype(np.float32)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    _self_check()
