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

STATE-DEPENDENT COMPLEX-GAIN NETWORK (wildcard, this generation). The
predictor is

    (u, v) = linear(V) + alpha * sum_k (da_k(z) + i db_k(z)) Q_k

  * linear(V): the parent's closed-form complex-gain model on four row
    vectors (3x3 mean geostrophic velocity, wind, wind * |wind|, mean
    current) with band-robust gains, latitude attenuation and cross-validated
    per-vector shrinkage. Unchanged.
  * Q: five equivariant vectors, unit RMS, norm-clipped: geostrophic 3x3
    mean, wind, wind|wind|, the shear vector (9x9 mean minus 3x3 mean
    geostrophic velocity), and the cyclogeostrophic advection vector
    (u . grad u) * f / (f^2 + fmin^2) from central differences at the stencil
    centre. The static mean current stays linear-only.
  * z: 24 rotation-invariant scalars (speeds, wind-current dot/cross and
    angle, shear angle, vorticity, divergence, strain at two scales, Rossby
    number, radial speed profile, ssha roughness, validity fractions),
    asinh-compressed with median scales.
  * (da, db) = GAIN_BOUND * tanh(head(MLP(z))), head zero-initialised and
    bias-free: training starts exactly at the linear model.

The network can only rescale and rotate physical vectors, so it has no
additive offset and is exactly equivariant to 90-degree rotations of the
scene by construction (no augmentation, no rotation averaging). No location,
no absolute orientation, no static field enters z.

Reused plumbing: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00), mean-current linear-only vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
latitude attenuation chosen by leave-one-latitude-block-out (gen004_00),
canonical stencil orientation (gen004_02), per-vector shrinkage (gen005_00),
alpha shrinkage of the correction on the held-out latitude block.

MEMORY: the linear model uses every training row; the gain network trains on
up to N_SUB rows stored as a (24 + 10 + 6)-float table (about 160 B per row),
built from the raw matrix in 100 000-row chunks.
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
K_LIN = 4                  # row vectors of the linear model: g3, wind, wind|wind|, mean current
K_Q = 5                    # vectors modulated by the gain network
N_Z = 24                   # rotation-invariant scalars fed to the gain network
GAIN_BOUND = 1.0           # max |gain change| per vector (unit-RMS vectors and target)
FEAT_CLIP = 5.0            # norm clip on unit-RMS vectors
Z_CLIP = 6.0               # clip on asinh-compressed invariants
N_SUB = 2_000_000          # training rows of the gain network
N_VAL = 300_000            # validation rows of the gain network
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
F_MIN = TWO_OMEGA_1E4 * math.sin(math.radians(15.0))   # regulariser of 1/f
CELL_F = 0.2               # grid step (2000 m) x 1e-4: converts per-cell shear / f_1e4 to Rossby number

_yy, _xx = np.mgrid[0:KF, 0:KF]
_RAD = np.maximum(np.abs(_yy - KF // 2), np.abs(_xx - KF // 2))
RINGS = np.stack([_RAD <= 1, _RAD == 2, _RAD >= 3]).astype(np.float32)   # (3, KF, KF)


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


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (n, K_LIN, 2) row vectors in physical units: 3x3 mean
    geostrophic velocity (9x9 mean when the 3x3 is empty; NOT yet latitude
    attenuated), wind, wind*|wind|, mean current (ugos - ugosa, static per
    cell, linear-only)."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_LIN, 2), dtype=np.float32)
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


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model. band_stats holds the normal equations of the
    EXTENDED basis (n_cand attenuated copies of g3, then wind, wind|wind|,
    mean current; kx vectors in all). Returns 0 (no attenuation) whenever the
    blocks are too few or a non-zero f0 does not win by more than F0_TOL."""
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
    """Cross-validated per-vector shrinkage (gen005_00). For each latitude
    block g the ridge gains c_g are fitted on the other blocks; the
    multipliers s in [0, 1]^K_LIN (s_k scales both gains of vector k)
    minimise  sum_g (s*c_g)' G_g (s*c_g) - 2 (s*c_g)' r_g, the held-out
    weighted error. Convex box-constrained quadratic, solved by projected
    coordinate descent. Returns ones when the blocks are too few."""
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
    """Extended-basis vector indices of candidate j: its g3 copy + the rest."""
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


# ---- rotation-invariant scalars and equivariant vectors ----------------------

def _raw_features(C, M, Vn, f):
    """One chunk. C (n, 3, 81), M (n, 81) in canonical orientation (row =
    north, column = east), Vn (n, K_LIN, 2) normalised linear vectors, f (n,)
    Coriolis x 1e4. Returns R (n, N_Z) raw invariants and E (n, 2, 2) raw
    extra vectors (shear vector, cyclogeostrophic advection vector)."""
    n = len(C)
    c = KF // 2
    U = C[:, 0].reshape(n, KF, KF)
    V = C[:, 1].reshape(n, KF, KF)
    H = C[:, 2].reshape(n, KF, KF)
    Mg = M.reshape(n, KF, KF)
    cnt_raw = M.sum(1)
    cnt = np.maximum(cnt_raw, 1.0)
    cnt3_raw = Mg[:, c - 1:c + 2, c - 1:c + 2].sum((1, 2))
    cnt3 = np.maximum(cnt3_raw, 1.0)
    has3 = (cnt3_raw > 0).astype(np.float32)
    u3 = U[:, c - 1:c + 2, c - 1:c + 2].sum((1, 2)) / cnt3
    v3 = V[:, c - 1:c + 2, c - 1:c + 2].sum((1, 2)) / cnt3
    u9 = C[:, 0].sum(1) / cnt
    v9 = C[:, 1].sum(1) / cnt
    dx_, dy_ = (u9 - u3) * has3, (v9 - v3) * has3          # shear vector

    def grad(F, r):
        ok = Mg[:, c, c + r] * Mg[:, c, c - r] * Mg[:, c + r, c] * Mg[:, c - r, c]
        fx = (F[:, c, c + r] - F[:, c, c - r]) / (2.0 * r) * ok
        fy = (F[:, c + r, c] - F[:, c - r, c]) / (2.0 * r) * ok
        return fx, fy, ok

    ux, uy, ok1 = grad(U, 1)
    vx, vy, _ = grad(V, 1)
    ux3, uy3, ok3 = grad(U, 3)
    vx3, vy3, _ = grad(V, 3)
    zeta1 = vx - uy
    div1 = ux + vy
    strain1 = np.sqrt((ux - vy) ** 2 + (vx + uy) ** 2)
    zeta3 = vx3 - uy3
    strain3 = np.sqrt((ux3 - vy3) ** 2 + (vx3 + uy3) ** 2)

    ff = np.nan_to_num(np.asarray(f, dtype=np.float32), nan=1.0, posinf=1.0, neginf=1.0)
    finv = ff / (ff * ff + np.float32(F_MIN * F_MIN))       # regularised 1 / f
    ax = (u3 * ux + v3 * uy) * finv                         # (u . grad u) / f
    ay = (u3 * vx + v3 * vy) * finv
    rossby = zeta1 * finv / np.float32(CELL_F)

    S = np.sqrt(U * U + V * V) * Mg
    ring = np.einsum("nij,rij->nr", S, RINGS) / np.maximum(
        np.einsum("nij,rij->nr", Mg, RINGS), 1.0)
    hm = (C[:, 2].sum(1) / cnt)[:, None, None]
    hstd = np.sqrt((((H - hm) ** 2) * Mg).sum((1, 2)) / cnt)

    gx, gy = Vn[:, 0, 0], Vn[:, 0, 1]
    wx, wy = Vn[:, 1, 0], Vn[:, 1, 1]
    sg = np.sqrt(gx * gx + gy * gy)
    sw = np.sqrt(wx * wx + wy * wy)
    dot_gw = gx * wx + gy * wy
    crs_gw = gx * wy - gy * wx
    den_gw = sg * sw + 1e-6
    sd = np.sqrt(dx_ * dx_ + dy_ * dy_)
    den_gd = np.sqrt(u3 * u3 + v3 * v3) * sd + 1e-9
    cos_gd = (u3 * dx_ + v3 * dy_) / den_gd
    sin_gd = (u3 * dy_ - v3 * dx_) / den_gd
    sa = np.sqrt(ax * ax + ay * ay)

    R = np.stack([
        sg, sw, sd, sa, dot_gw, crs_gw, dot_gw / den_gw, crs_gw / den_gw,
        cos_gd, sin_gd, zeta1, div1, strain1, zeta3, strain3, rossby,
        ring[:, 0], ring[:, 1], ring[:, 2], hstd,
        cnt_raw / float(NC), cnt3_raw / 9.0, ok1, ok3], axis=1)
    E = np.stack([np.stack([dx_, dy_], axis=1), np.stack([ax, ay], axis=1)], axis=1)
    return _nz(R).astype(np.float32), _nz(E).astype(np.float32)


def _build(X, idx, Vn, f0, sx, sy, chunk=100_000):
    """Raw invariants and extra vectors for rows idx of X (all rows when idx
    is None), chunked so the per-cell arrays stay small."""
    n = len(Vn)
    R = np.zeros((n, N_Z), dtype=np.float32)
    E = np.zeros((n, 2, 2), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        if idx is None:
            Xc = X[i:j]
            C, M = _cells(Xc, None, f0, sx, sy)
            f = Xc[:, -1]
        else:
            ii = idx[i:j]
            C, M = _cells(X, ii, f0, sx, sy)
            f = X[ii, -1]
        R[i:j], E[i:j] = _raw_features(C, M, Vn[i:j], f)
    return R, E


def _z_scale(R):
    """Median absolute value per invariant (mean when the median is ~0)."""
    A = np.abs(R[::max(1, len(R) // 300_000)].astype(np.float64))
    med, mean = np.median(A, axis=0), A.mean(axis=0)
    s = np.where(med > 1e-3 * mean, med, mean)
    return np.where(np.isfinite(s) & (s > 1e-12), s, 1.0).astype(np.float32)


def _e_scale(E):
    """RMS norm per extra vector, winsorised at the 99.5th percentile."""
    nrm = np.sqrt((E.astype(np.float64) ** 2).sum(-1))
    cap = np.percentile(nrm, 99.5, axis=0)
    s = np.sqrt((np.minimum(nrm, cap[None, :]) ** 2).mean(axis=0))
    return np.where(np.isfinite(s) & (s > 1e-12), s, 1.0).astype(np.float32)


def _finish(R, E, Vn, zs, es):
    """Network inputs: Z (n, N_Z) asinh-compressed invariants, Q (n, K_Q, 2)
    unit-RMS vectors, norm-clipped (a norm clip keeps equivariance)."""
    Z = np.clip(np.arcsinh(R / zs[None, :]), -Z_CLIP, Z_CLIP).astype(np.float32)
    Q = np.concatenate([Vn[:, :3], E / es[None, :, None]], axis=1)
    nrm = np.sqrt((Q ** 2).sum(-1, keepdims=True))
    Q = Q * np.minimum(1.0, FEAT_CLIP / np.maximum(nrm, 1e-12))
    return _nz(Z), _nz(Q).astype(np.float32)


class GainNet(nn.Module):
    """MLP on rotation-invariant scalars -> bounded complex-gain changes for
    K_Q equivariant vectors, added to the linear prediction. The head is
    zero-initialised and bias-free (start = linear model)."""

    def __init__(self, width=128, dropout=0.05):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(N_Z, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 64), nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Linear(64, 2 * K_Q, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, Z, Q, base):
        g = GAIN_BOUND * torch.tanh(self.head(self.body(Z)))
        pu, pv = _combine(g[:, :K_Q], g[:, K_Q:], Q)
        return base + torch.stack([pu, pv], dim=1)


def _val_mse(net, data_v, device, bs=65536):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    Z_v, Q_v, B_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(Z_v), bs):
            p = net(Z_v[i:i + bs].to(device), Q_v[i:i + bs].to(device),
                    B_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    Z_t, Q_t, B_t, Y_t, W_t = data_t
    net = GainNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 8192, 6
    n_train = len(Z_t)
    best_val = _val_mse(net, data_v, device)          # the linear model
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(Z_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            y, w = Y_t[idx].to(device), W_t[idx].to(device)
            pred = net(Z_t[idx].to(device), Q_t[idx].to(device), B_t[idx].to(device))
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


def _predict_nets(nets, Z, Q, B, device, bs=65536):
    """Mean member prediction (normalised target units), numpy (n, 2)."""
    out = np.zeros((len(Z), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            z = torch.as_tensor(Z[i:i + bs]).to(device)
            q = torch.as_tensor(Q[i:i + bs]).to(device)
            b = torch.as_tensor(B[i:i + bs]).to(device)
            acc = torch.zeros((len(z), 2), device=device)
            for net in nets:
                acc = acc + net(z, q, b)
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

    # ---- linear model on every training row (parent, unchanged) -------------
    V4 = _lin_vectors(X_train)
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

    # ---- feature table for the gain network ----------------------------------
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

    V_s, V_v = V[sub], V[vsub]
    Y_s, Y_vn, W_vn = Ys[sub], Ys[vsub], WM[vsub]
    del V, Ys, WM
    R_s, E_s = _build(X_train, sub, V_s, f0, sx, sy)
    R_v, E_v = _build(X_train, vsub, V_v, f0, sx, sy)
    zs, es = _z_scale(R_s), _e_scale(E_s)
    Z_s, Q_s = _finish(R_s, E_s, V_s, zs, es)
    Z_v, Q_v = _finish(R_v, E_v, V_v, zs, es)
    del R_s, E_s, R_v, E_v

    data_t = [torch.from_numpy(np.ascontiguousarray(a))
              for a in (Z_s, Q_s, _linear(V_s), Y_s, W_sub)]
    data_v = [torch.from_numpy(np.ascontiguousarray(a))
              for a in (Z_v, Q_v, _linear(V_v), Y_vn, W_vn)]
    del Z_s, Q_s, Z_v, Q_v, V_s, V_v, Y_s, Y_vn, W_vn, W_sub

    if device.type == "cuda":
        try:
            data_t = [a.to(device) for a in data_t]
            data_v = [a.to(device) for a in data_v]
        except RuntimeError:
            data_t = [a.cpu() for a in data_t]
            data_v = [a.cpu() for a in data_v]
            torch.cuda.empty_cache()

    # Three seeds, equal slices of the wall clock that is left.
    M_ens = 3
    t1 = time.time()
    t_end = t0 + time_budget_s * 0.85
    members = []
    for m in range(M_ens):
        deadline = t1 + (t_end - t1) * (m + 1) / M_ens
        if time.time() > deadline:
            break
        try:
            members.append(_train_member(seed + 101 * m, deadline, device, max_epochs,
                                         data_t, data_v))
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

    # Shrink the gain correction toward the linear model on the held-out
    # latitude block (one shared alpha keeps equivariance).
    alpha = 0.0
    Z_v, Q_v, B_v, Y_v, W_v = data_v
    if keep and len(Z_v) > 0:
        lin_v = B_v.cpu().numpy()
        r = (_predict_nets(keep, Z_v, Q_v, B_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del data_t, data_v, Z_v, Q_v, B_v, Y_v, W_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl = _lin_vectors(Xc)
        if f0 > 0:
            Vl[:, 0] *= _fw(Xc[:, -1], f0)[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            R, E = _build(Xc, None, Vl, f0, sx, sy)
            Z, Q = _finish(R, E, Vl, zs, es)
            pred = pred + alpha * (_predict_nets(keep, Z, Q, pred, device) - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
