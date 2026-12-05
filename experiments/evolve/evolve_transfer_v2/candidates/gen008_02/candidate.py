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

C4-EQUIVARIANT STENCIL CNN (gen004_02). The predictor is

    raw    = linear(V) + alpha * RES_BOUND * tanh(CNN(image))
    (u, v) = beta_anom * (raw - cellmean(raw)) + beta_mean * cellmean(raw)

  * linear(V): the closed-form complex-gain model on six row vectors (3x3
    mean geostrophic velocity, wind, wind * |wind|, mean current, per-cell
    mean wind, per-cell mean wind * |wind|), fitted with the half-adversarial
    band-robust objective of gen003_01, the latitude attenuation of gen004_00
    and the cross-validated per-vector shrinkage of gen005_00.
  * image: the 9x9 stencil flipped to a canonical orientation (row index
    north, column index east), 8 channels: geostrophic u, v (attenuated,
    unit RMS), ssha anomaly against the window mean, validity mask, and
    wind / wind|wind| broadcast as constant channels.
  * CNN: three 3x3 convolutions, masked global mean + centre 3x3 mean, a
    small neck, and a zero-initialised bias-free head (training starts
    exactly at the linear model).
  * Rotation handling: random joint 90-degree rotation (image, row vectors,
    targets, weights) per training batch; validation and test average the
    network over all four rotations with outputs rotated back (exactly
    C4-equivariant). No mirror flips: Coriolis turning is not
    mirror-symmetric.

SIGNAL-TO-NOISE ATTENUATION OF GEOSTROPHY (this generation's one change).
SWOT geostrophic velocity carries roughly constant noise, so on a
weak-current coast the input is mostly noise and the optimal (Wiener) gain
is small; one gain for all coasts over-predicts amplitude there and drives
that region's R^2 negative. The geostrophic vector is multiplied by

    w_snr = s2 / (s2 + n0^2),

s2 the per-cell time variance of the 3x3 geostrophic velocity (about the
cell mean; cells from the gen005_02 grouping, found separately in the
training and in the test matrix; small cells shrunk toward the training
median). n0^2 is chosen JOINTLY with the latitude attenuation f0 by the
leave-one-latitude-block-out search of gen004_00, over the product grid
F0_GRID x N0_MULT (n0^2 = multiple of the training median of s2, an absolute
value in physical units that is carried to the test rows). n0 = 0 is the
parent and wins ties. The combined per-row weight w(f) * w_snr also
multiplies the CNN's velocity channels. It is a scalar per row, so rotation
equivariance holds.

MEAN / ANOMALY OUTPUT SHRINKAGE (gen007_00). The prediction is split into
its per-cell time-mean and its anomaly, and each part gets one multiplier in
[0, 1], fitted on out-of-block predictions of the linear model.

MEAN / ANOMALY SPLIT OF THE WIND (gen005_02). Two linear-only vectors: the
per-cell time-mean of wind and of wind|wind|. Cells are found separately
within the training matrix and within the test matrix by grouping rows on
the Coriolis value and the 2 cm-quantised centre mdt; mdt serves only as a
grouping key, never as a feature. Means of tiny groups are shrunk toward
zero.

No location or absolute orientation enters the network. ugosa / vgosa are
used only for the grid axis signs and the linear-only mean-current vector.

Reused plumbing: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00), mean-current linear-only vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
latitude attenuation w(f) = f^2 / (f^2 + f0^2) chosen by leave-one-latitude-
block-out (gen004_00), per-vector CV shrinkage (gen005_00), alpha shrinkage
of the correction on the held-out latitude block.

MEMORY: the linear model uses every training row (extended basis: 21
vectors x 2 x 4 bytes = 170 B per row); the CNN trains on a uniform
subsample of N_SUB rows, stored as (3 fields x 81 cells) = about 1 kB per
row.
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
iM, iH, iU, iV, iUA, iVA, iWU, iWV = (FEATURES.index(f) * NC for f in (
    "mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered",
    "vgosa_filtered", "era5_u", "era5_v"))
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_RAW = 4                  # vectors from _lin_vectors: g3, wind, wind|wind|, mean current
K_LIN = 6                  # + per-cell mean wind, per-cell mean wind|wind|
MDT_Q = 0.02               # mdt quantum (m) of the cell grouping key
N0_CELL = 4.0              # count offset: tiny groups get a mean shrunk toward zero
N0_VAR = 8.0               # count offset: tiny groups get a variance shrunk to the median
RES_BOUND = 3.0            # max |CNN residual| per component (unit-RMS target)
FEAT_CLIP = 5.0            # clip on normalised inputs (out-of-range coasts)
N_SUB = 500_000            # training rows of the CNN
N_VAL = 150_000            # validation rows of the CNN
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
# Candidate noise variances n0^2 of the signal-to-noise attenuation, as
# multiples of the training median of the per-cell geostrophic variance.
N0_MULT = (0.0, 0.3, 1.0, 3.0)
F0_TOL = 0.002             # prefer the simplest candidate within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the box-constrained shrinkages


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


def _snr_w(var_rows, n02):
    """Signal-to-noise attenuation of geostrophic vectors (this generation),
    w = s2 / (s2 + n0^2), float32 (n,). n0^2 <= 0 gives 1 (no attenuation)."""
    if not (n02 > 0):
        return np.ones(len(var_rows), dtype=np.float32)
    v = np.asarray(var_rows, dtype=np.float64)
    w = v / (v + n02)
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


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (n, K_RAW, 2) row vectors in physical units: 3x3 mean
    geostrophic velocity (9x9 mean when the 3x3 is empty; NOT yet
    attenuated), wind, wind*|wind|, mean current (ugos - ugosa, static per
    cell, linear-only)."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_RAW, 2), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U, Vv = X[i:j, iU:iU + NC], X[i:j, iV:iV + NC]
        U3, V3 = U[:, I3], Vv[:, I3]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u9, v9 = np.nanmean(U, axis=1), np.nanmean(Vv, axis=1)
            u3, v3 = np.nanmean(U3, axis=1), np.nanmean(V3, axis=1)
            wu = np.nanmean(X[i:j, iWU:iWU + NC][:, I3], axis=1)
            wv = np.nanmean(X[i:j, iWV:iWV + NC][:, I3], axis=1)
            mu = np.nanmean(U3 - X[i:j, iUA:iUA + NC][:, I3], axis=1)
            mv = np.nanmean(V3 - X[i:j, iVA:iVA + NC][:, I3], axis=1)
        u3 = _nz(np.where(np.isfinite(u3), u3, u9))
        v3 = _nz(np.where(np.isfinite(v3), v3, v9))
        wu, wv, mu, mv = _nz(wu), _nz(wv), _nz(mu), _nz(mv)
        spw = np.sqrt(wu * wu + wv * wv)
        out[i:j] = _nz(np.stack([
            np.stack([u3, v3], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
        ], axis=1)).astype(np.float32)
    return out


def _cell_groups(X):
    """Radar-cell grouping of the rows of X: (inv, cnt). Rows are grouped by
    the Coriolis value (latitude row) and the centre mdt quantised to MDT_Q
    (mdt is a fixed map, used here ONLY as a grouping key). A cell lies in
    one latitude band, hence in one latitude block."""
    f = _nz(X[:, -1].astype(np.float64))
    m = X[:, iM + CI].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mq = np.where(np.isfinite(m), np.clip(np.round(m / MDT_Q), -2047, 2047), -2048.0)
    key = np.round(f * 1e5).astype(np.int64) * 4096 + (mq.astype(np.int64) + 2048)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return inv.reshape(-1), cnt


def _group_mean(A, inv, cnt):
    """Per-row group mean of the columns of A (n, C), float32, shrunk toward
    zero by N0_CELL so a one-row group does not reproduce its own value."""
    den = cnt.astype(np.float64) + N0_CELL
    out = np.empty(A.shape, dtype=np.float32)
    for c in range(A.shape[1]):
        s = np.bincount(inv, weights=A[:, c].astype(np.float64), minlength=len(cnt))
        out[:, c] = (s / den)[inv]
    return _nz(out)


def _cell_mean_wind(V4, inv, cnt):
    """Per-cell time-mean of the wind and wind|wind| row vectors (gen005_02),
    (n, 2, 2) float32."""
    n = len(V4)
    return _group_mean(V4[:, 1:3].reshape(n, 4), inv, cnt).reshape(n, 2, 2)


def _cell_var(g, inv, cnt, med=None):
    """Per-row value of the per-cell time variance of the vector g (n, 2)
    about its cell mean (both components summed), physical units, float64
    (n,). Variances of small cells are shrunk toward med; when med is None
    it is the row-weighted median of the raw cell variances (training call)
    and is returned for reuse on the test matrix. Returns (var_rows, med)."""
    ng = len(cnt)
    c = np.maximum(cnt.astype(np.float64), 1.0)
    gx = g[:, 0].astype(np.float64)
    gy = g[:, 1].astype(np.float64)
    mx = np.bincount(inv, weights=gx, minlength=ng) / c
    my = np.bincount(inv, weights=gy, minlength=ng) / c
    s2 = np.bincount(inv, weights=gx * gx + gy * gy, minlength=ng) / c
    var = _nz(np.maximum(s2 - mx * mx - my * my, 0.0))
    if med is None:
        med = float(np.median(var[inv])) if len(inv) else 0.0
        if not np.isfinite(med) or med <= 1e-12:
            med = 0.0                                 # degenerate: attenuation off
    var = (c * var + N0_VAR * med) / (c + N0_VAR)
    return _nz(var[inv]), med


def _cells(X, idx=None, w=None, sx=1.0, sy=1.0):
    """Per-cell fields for the CNN: C (n, 3, 81) = (ugos, vgos, ssha) with
    invalid cells zeroed and the velocities multiplied by the per-row
    attenuation w (n,) (latitude x signal-to-noise; None = 1), M (n, 81)
    validity (all three finite). Both are flipped to the canonical
    orientation: row index increases northward, column index eastward."""
    def sl(k):
        return X[:, k:k + NC] if idx is None else X[idx, k:k + NC]
    U, Vv, H = sl(iU), sl(iV), sl(iH)
    M = np.isfinite(U) & np.isfinite(Vv) & np.isfinite(H)
    C = np.stack([np.where(M, U, 0.0), np.where(M, Vv, 0.0), np.where(M, H, 0.0)],
                 axis=1).astype(np.float32)
    if w is not None:
        wc = np.asarray(w, dtype=np.float32)[:, None]
        C[:, 0] *= wc
        C[:, 1] *= wc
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


def _lat_block_dict(band_stats, nb):
    """Band normal equations summed into contiguous latitude blocks,
    {block index: stats}."""
    n_blocks = min(N_BLOCKS, nb)
    per_block = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        per_block[g] = st if g not in per_block else tuple(
            x + y for x, y in zip(per_block[g], st))
    return per_block


def _lat_blocks(band_stats, nb):
    return list(_lat_block_dict(band_stats, nb).values())


def _pick_cand(band_stats, nb, n_cand, kx):
    """Index of the geostrophy-attenuation candidate chosen by exact
    leave-one-latitude-block-out error of the ridge linear model. band_stats
    holds the normal equations of the EXTENDED basis (n_cand attenuated
    copies of g3, then the K_LIN - 1 other vectors; kx vectors in all).
    Candidates are ordered simplest first (index 0 = no attenuation); the
    smallest index within F0_TOL of the best wins. Returns 0 whenever the
    blocks are too few."""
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


def _box_qp(A, bv):
    """argmin over s in [0, 1]^K of s' A s - 2 bv' s (A positive
    semi-definite), by projected coordinate descent from s = 1."""
    K = len(bv)
    ones = np.ones(K, dtype=np.float64)
    if not (np.isfinite(A).all() and np.isfinite(bv).all()):
        return ones
    s = ones.copy()
    tiny = 1e-12 * max(float(np.trace(A)), 1e-30)
    for _ in range(SHRINK_SWEEPS):
        for k in range(K):
            if A[k, k] <= tiny:
                continue                              # unused direction: leave at 1
            rest = float(A[k] @ s) - A[k, k] * s[k]
            s[k] = min(1.0, max(0.0, (bv[k] - rest) / A[k, k]))
    return s if np.isfinite(s).all() else ones


def _cv_shrink(band_stats, nb):
    """Cross-validated per-vector shrinkage (gen005_00). For each latitude
    block g the ridge gains c_g are fitted on the other blocks; the
    multipliers s in [0, 1]^K_LIN (s_k scales both gains of vector k)
    minimise  sum_g (s*c_g)' G_g (s*c_g) - 2 (s*c_g)' r_g, the held-out
    weighted error. Returns ones when the blocks are too few."""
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
    return _box_qp(A, bv)


def _mean_anom_shrink(V, Ys, WM, band_rank, nb, band_stats, c_final, shrink,
                      inv, cnt, chunk=500_000):
    """Mean / anomaly output shrinkage (gen007_00): (beta_mean, beta_anom)
    in [0, 1]^2. Every row gets an out-of-block linear prediction: rows of a
    training latitude block use ridge gains fitted on the other blocks
    (times the per-vector shrinkage); all other rows (the validation block)
    use the final gains, which were fitted without them. The prediction is
    split into its per-cell mean m and anomaly a, and
    y ~ beta_mean * m + beta_anom * a is fitted under the band-R^2 weights.
    Returns ones when the blocks are too few."""
    ones = np.ones(2, dtype=np.float64)
    if nb < 4 or not band_stats:
        return ones
    per_block = _lat_block_dict(band_stats, nb)
    if len(per_block) < 3:
        return ones
    n_blocks = min(N_BLOCKS, nb)
    K = K_LIN
    Gt = sum(st[0] for st in per_block.values())
    rt = sum(st[1] for st in per_block.values())
    s2 = np.concatenate([shrink, shrink])
    gains = np.tile(np.asarray(c_final, dtype=np.float64), (n_blocks, 1))
    for g, (G, r, _, _) in per_block.items():
        gains[g] = _solve(Gt - G, rt - r, LAM_REL) * s2
    row_block = (band_rank * n_blocks) // nb
    n = len(V)
    P = np.zeros((n, 2), dtype=np.float32)
    for i in range(0, n, chunk):
        cg = gains[row_block[i:i + chunk]]
        pu, pv = _combine(cg[:, :K], cg[:, K:], V[i:i + chunk])
        P[i:i + chunk, 0] = pu
        P[i:i + chunk, 1] = pv
    P = _nz(P)
    Mn = _group_mean(P, inv, cnt)
    A = np.zeros((2, 2), dtype=np.float64)
    bv = np.zeros(2, dtype=np.float64)
    for i in range(0, n, chunk):
        m = Mn[i:i + chunk].astype(np.float64)
        a = P[i:i + chunk].astype(np.float64) - m
        w = WM[i:i + chunk].astype(np.float64)
        y = Ys[i:i + chunk].astype(np.float64)
        A[0, 0] += float((w * m * m).sum())
        A[0, 1] += float((w * m * a).sum())
        A[1, 1] += float((w * a * a).sum())
        bv[0] += float((w * m * y).sum())
        bv[1] += float((w * a * y).sum())
    A[1, 0] = A[0, 1]
    return _box_qp(A, bv)


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j: its g3 copy + the rest."""
    return [j] + list(range(n_cand, n_cand + K_LIN - 1))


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


# ---- 90-degree rotation of the whole scene (grid + vectors) -----------------
# Canonical image A[row = north index, col = east index]. A counter-clockwise
# physical rotation maps a scalar image to rot90(A, -1) over (row, col) and a
# vector (x, y) to (-y, x).

def _rot_vec(p):
    """Rotate (..., 2) vectors by +90 degrees: (x, y) -> (-y, x)."""
    return torch.stack([-p[..., 1], p[..., 0]], dim=-1)


def _unrot_vec(p):
    """Rotate (..., 2) vectors by -90 degrees: (x, y) -> (y, -x)."""
    return torch.stack([p[..., 1], -p[..., 0]], dim=-1)


def _rot_scene(C, M, Vl):
    """Rotate cell fields C (n, 3, 81), mask M (n, 81) and row vectors
    Vl (n, K, 2) jointly by +90 degrees."""
    n = C.shape[0]
    r = torch.rot90(C.reshape(n, 3, KF, KF), -1, (2, 3))
    C2 = torch.stack([-r[:, 1], r[:, 0], r[:, 2]], dim=1).reshape(n, 3, NC)
    M2 = torch.rot90(M.reshape(n, KF, KF), -1, (1, 2)).reshape(n, NC)
    return C2, M2, _rot_vec(Vl)


class StencilCNN(nn.Module):
    """Small CNN over the 9x9 stencil image predicting a bounded residual
    vector on top of the linear model. The head is zero-initialised and has
    no bias (start = linear model)."""

    N_CH = 8

    def __init__(self, c_a, c_b, gs, hs, width=48, dropout=0.05):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(self.N_CH, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.neck = nn.Sequential(
            nn.Linear(2 * width, 64), nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Linear(64, 2, bias=False)
        nn.init.zeros_(self.head.weight)
        self.register_buffer("c_a", torch.as_tensor(c_a, dtype=torch.float32).view(1, K_LIN))
        self.register_buffer("c_b", torch.as_tensor(c_b, dtype=torch.float32).view(1, K_LIN))
        self.gs = float(gs)
        self.hs = float(hs)

    def forward(self, C, M, Vl):
        n = C.shape[0]
        Mi = M.reshape(n, 1, KF, KF)
        cnt = M.sum(1).clamp(min=1.0).view(n, 1, 1, 1)
        U = (C[:, 0].reshape(n, 1, KF, KF) / self.gs).clamp(-FEAT_CLIP, FEAT_CLIP)
        V = (C[:, 1].reshape(n, 1, KF, KF) / self.gs).clamp(-FEAT_CLIP, FEAT_CLIP)
        H = C[:, 2].reshape(n, 1, KF, KF) / self.hs
        h9 = (H * Mi).sum((2, 3), keepdim=True) / cnt
        Ha = ((H - h9) * Mi).clamp(-FEAT_CLIP, FEAT_CLIP)
        # Instantaneous wind and wind|wind| only (vectors 1, 2).
        wind = Vl[:, 1:3].reshape(n, 4).clamp(-FEAT_CLIP, FEAT_CLIP)
        wimg = wind.view(n, 4, 1, 1).expand(-1, -1, KF, KF)
        h = self.body(torch.cat([U, V, Ha, Mi, wimg], dim=1))
        pooled = (h * Mi).sum((2, 3)) / cnt.view(n, 1)
        centre = h[:, :, _OFF:_OFF + 3, _OFF:_OFF + 3].mean((2, 3))
        res = RES_BOUND * torch.tanh(self.head(self.neck(torch.cat([pooled, centre], dim=1))))
        lu, lv = _combine(self.c_a, self.c_b, Vl)
        return torch.stack([lu, lv], dim=1) + res


def _sym_forward(nets, c, m, v):
    """Mean over nets and over the four 90-degree rotations, with outputs
    rotated back: an exactly C4-equivariant predictor."""
    acc = torch.zeros((len(c), 2), device=c.device)
    for k in range(4):
        for net in nets:
            p = net(c, m, v)
            for _ in range(k):
                p = _unrot_vec(p)
            acc = acc + p
        if k < 3:
            c, m, v = _rot_scene(c, m, v)
    return acc / (4 * len(nets))


def _val_mse(net, data_v, device, bs=8192):
    """Weighted MSE on the held-out block = mean band (1 - R^2), for the
    rotation-symmetrised predictor."""
    C_v, M_v, L_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(C_v), bs):
            p = _sym_forward([net], C_v[i:i + bs].to(device), M_v[i:i + bs].to(device),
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
            c, m, v = C_t[idx].to(device), M_t[idx].to(device), L_t[idx].to(device)
            y, w = Y_t[idx].to(device), W_t[idx].to(device)
            # Random joint rotation of the scene, the targets and their weights.
            for _ in range(int(rng.integers(4))):
                c, m, v = _rot_scene(c, m, v)
                y = _rot_vec(y)
                w = w.flip(-1)
            pred = net(c, m, v)
            loss = ((pred - y).pow(2) * w).sum() / w.sum().clamp(min=1e-8)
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
    """Mean member prediction, rotation-symmetrised (normalised target
    units), numpy (n, 2)."""
    out = np.zeros((len(C), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(C), bs):
            c = torch.as_tensor(C[i:i + bs]).to(device)
            m = torch.as_tensor(M[i:i + bs]).to(device)
            v = torch.as_tensor(Vl[i:i + bs]).to(device)
            out[i:i + bs] = _sym_forward(nets, c, m, v).cpu().numpy()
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
    # Extended basis for the attenuation search: one attenuated copy of the
    # 3x3-mean geostrophic vector per (n0^2, f0) candidate, then wind,
    # wind|wind|, mean current, per-cell mean wind, per-cell mean wind|wind|.
    V4 = _lin_vectors(X_train)
    inv_c, cnt_c = _cell_groups(X_train)
    Mw = _cell_mean_wind(V4, inv_c, cnt_c)
    # This generation: per-cell variance of the raw geostrophic vector and
    # the candidate noise variances (absolute, physical units).
    var_c, var_med = _cell_var(V4[:, 0], inv_c, cnt_c)
    # Simplest first: n0 outer, f0 inner, so index 0 is "no attenuation".
    cands = [(float(f0), float(mult * var_med)) for mult in N0_MULT for f0 in F0_GRID]
    n_cand = len(cands)
    n_all = len(V4)
    V = np.empty((n_all, n_cand + K_LIN - 1, 2), dtype=np.float32)
    for j, (f0_j, n02_j) in enumerate(cands):
        V[:, j] = V4[:, 0] * (_fw(f_col, f0_j) * _snr_w(var_c, n02_j))[:, None]
    V[:, n_cand:n_cand + K_RAW - 1] = V4[:, 1:]
    V[:, n_cand + K_RAW - 1:] = Mw
    del V4, Mw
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
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            band_stats[b] = st
    del rows_sorted

    # Latitude (gen004_00) and signal-to-noise (this generation) attenuation
    # by leave-one-latitude-block-out, then reduce everything to the chosen
    # K_LIN-vector basis.
    j_best = _pick_cand(band_stats, nb, n_cand, kx)
    f0, n02 = cands[j_best]
    # Combined per-row attenuation of geostrophy, also applied to the CNN image.
    w_g = (_fw(f_col, f0) * _snr_w(var_c, n02)).astype(np.float32)
    del f_col, var_c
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
    # Per-vector shrinkage measured on held-out latitude blocks (gen005_00),
    # applied to both gains (a_k, b_k) of each row vector.
    shrink = _cv_shrink(band_stats, nb)
    c = np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink])
    c = _nz(c).astype(np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    # Multipliers of the per-cell mean and of the anomaly of the prediction,
    # measured on out-of-block linear predictions (gen007_00).
    try:
        beta = _mean_anom_shrink(V, Ys, WM, band_rank, nb, band_stats, c, shrink,
                                 inv_c, cnt_c)
    except (MemoryError, ValueError, FloatingPointError):
        beta = np.ones(2, dtype=np.float64)
    beta_mean, beta_anom = float(beta[0]), float(beta[1])
    del band_stats, inv_c, cnt_c

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # ---- subsample for the CNN ----------------------------------------------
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

    C_s, M_s = _cells(X_train, sub, w_g[sub], sx, sy)
    C_v, M_v = _cells(X_train, vsub, w_g[vsub], sx, sy)
    del w_g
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
        return StencilCNN(c_a, c_b, gs, hs)

    # Two seeds, equal wall-clock slices.
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.85 * (m + 1) / M_ens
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

    # Shrink the CNN correction toward the linear model on the held-out
    # latitude block (one shared alpha keeps equivariance).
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

    # ---- test: row vectors for the whole matrix first, because the per-cell
    # means and variances are group statistics over all test rows (about 50 MB).
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    if len(X_test) == 0:
        return out
    inv_t, cnt_t = _cell_groups(X_test)
    Vt = _lin_vectors(X_test)
    # Per-cell geostrophic variance of the TEST cells, shrunk toward the
    # training median; n0^2 is the absolute value chosen on the training set.
    var_t, _ = _cell_var(Vt[:, 0], inv_t, cnt_t, var_med)
    w_t = (_fw(X_test[:, -1], f0) * _snr_w(var_t, n02)).astype(np.float32)
    del var_t
    Vt = np.concatenate([Vt, _cell_mean_wind(Vt, inv_t, cnt_t)], axis=1)
    Vt[:, 0] *= w_t[:, None]
    Vt /= vscale[None, :, None]
    step = 100_000
    for i in range(0, len(X_test), step):
        Vl = Vt[i:i + step]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            Cc, Mc = _cells(X_test[i:i + step], None, w_t[i:i + step], sx, sy)
            pred = pred + alpha * (_predict_nets(keep, Cc, Mc, Vl, device) - pred)
        out[i:i + step] = pred
    # Mean / anomaly output shrinkage (gen007_00).
    out = _nz(out)
    Mt = _group_mean(out, inv_t, cnt_t)
    out = (beta_anom * (out - Mt) + beta_mean * Mt) * ystd
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
