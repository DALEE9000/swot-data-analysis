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

GATED MIXTURE OF LINEAR EXPERTS ON ROTATION INVARIANTS (wildcard). The
predictor is

    (u, v) = linear(V) + alpha * sum_k [da_k(z) + db_k(z) J] Vn_k

  * linear(V): the parent's closed-form complex-gain model on four row
    vectors (3x3 mean geostrophic velocity, wind, wind * |wind|, mean
    current): band-robust gains (gen003_01), latitude attenuation
    (gen004_00), cross-validated per-vector shrinkage (gen005_00).
  * Vn: the network's vectors: geostrophic 3x3, wind, wind|wind|, and
    D = (9x9 mean - 3x3 mean) geostrophic velocity. The mean current keeps
    its fixed linear gain and never enters the network.
  * z: NZ rotation-invariant flow-regime scalars from the 9x9 stencil:
    geostrophic speed, wind speed, cos / sin of the angle between them,
    in-window velocity scatter, in-window ssha scatter, vorticity,
    divergence, strain, valid-cell fraction, |D|. No latitude, no location,
    no absolute direction.
  * (da, db)(z) = GAIN_BOUND * tanh(softmax(gate(z)) @ table): N_EXP experts,
    each a table of complex gains; a small MLP gates them. The table is
    zero-initialised, so training starts exactly at the linear model.

The output is always a regime-dependent scaling and turning of observed
vectors, so the model is exactly equivariant under any rotation (no
augmentation, no rotation averaging) and cannot add a location-keyed offset.

Reused plumbing: group-R^2 entry weights, blocked latitude validation,
half-adversarial band-robust gains with matching entry weights, f0 choice by
leave-one-latitude-block-out, per-vector shrinkage, alpha shrinkage of the
correction on the held-out latitude block.

MEMORY: the linear model uses every training row; the mixture trains on a
uniform subsample of N_SUB rows stored as about 100 bytes per row.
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
K_NET = 4                  # vectors the mixture modulates: g3, wind, wind|wind|, D
NZ = 11                    # rotation-invariant gate inputs
N_EXP = 8                  # experts
GAIN_BOUND = 2.0           # max |gain correction| (unit-RMS vectors and target)
FEAT_CLIP = 5.0            # clip on normalised inputs (out-of-range coasts)
N_SUB = 2_000_000          # training rows of the mixture
N_VAL = 300_000            # validation rows of the mixture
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


def _features(X, idx, Vn, f0, sx, sy, vs0, chunk=100_000):
    """Rotation-invariant gate inputs and the wide-minus-narrow vector.

    X raw matrix, idx row indices (None = all rows, in order), Vn the
    normalised row vectors (n, K_LIN, 2) of those rows, vs0 the scale of the
    geostrophic vector. Returns Z (n, NZ) raw invariants and D (n, 2) =
    (9x9 mean - 3x3 mean) latitude-attenuated geostrophic velocity in the
    units of Vn[:, 0]. Gradients are least-squares slopes over the valid
    cells, in normalised velocity per half-window."""
    n = len(Vn)
    Z = np.zeros((n, NZ), dtype=np.float32)
    D = np.zeros((n, 2), dtype=np.float32)
    lo, hi = min(iH, iU, iV), max(iH, iU, iV) + NC
    half = KF // 2
    xc = (sx * (np.arange(NC) % KF - half)).astype(np.float32)
    yc = (sy * (np.arange(NC) // KF - half)).astype(np.float32)
    for p in range(0, n, chunk):
        q = min(n, p + chunk)
        if idx is None:
            S, fc = X[p:q, lo:hi], X[p:q, -1]
        else:
            ii = idx[p:q]
            S, fc = X[ii, lo:hi], X[ii, -1]
        S = np.asarray(S, dtype=np.float32)
        U, Vv, H = (S[:, k - lo:k - lo + NC] for k in (iU, iV, iH))
        M = np.isfinite(U) & np.isfinite(Vv) & np.isfinite(H)
        Mf = M.astype(np.float32)
        cnt = Mf.sum(1)
        cs = np.maximum(cnt, 1.0)
        w = (_fw(fc, f0) / vs0)[:, None]
        Uz, Vz, Hz = np.where(M, U, 0.0) * w, np.where(M, Vv, 0.0) * w, np.where(M, H, 0.0)
        um, vm, hm = Uz.sum(1) / cs, Vz.sum(1) / cs, Hz.sum(1) / cs
        ua, va, ha = ((A - m[:, None]) * Mf for A, m in ((Uz, um), (Vz, vm), (Hz, hm)))
        std_g = np.sqrt((ua * ua + va * va).sum(1) / cs)
        std_h = np.sqrt((ha * ha).sum(1) / cs)
        sxx = np.maximum((Mf * xc * xc).sum(1), 1.0) / half
        syy = np.maximum((Mf * yc * yc).sum(1), 1.0) / half
        ux, uy = (ua * xc).sum(1) / sxx, (ua * yc).sum(1) / syy
        vx, vy = (va * xc).sum(1) / sxx, (va * yc).sum(1) / syy
        g, wd = Vn[p:q, 0], Vn[p:q, 1]
        gn, wn = np.hypot(g[:, 0], g[:, 1]), np.hypot(wd[:, 0], wd[:, 1])
        den = gn * wn + 1e-6
        d = np.stack([um, vm], axis=1) - g
        d[cnt == 0] = 0.0
        Z[p:q] = _nz(np.stack([
            np.log1p(gn),
            np.log1p(wn),
            (g[:, 0] * wd[:, 0] + g[:, 1] * wd[:, 1]) / den,
            (g[:, 0] * wd[:, 1] - g[:, 1] * wd[:, 0]) / den,
            np.log1p(std_g),
            np.log(std_h + 1e-3),
            np.arcsinh(vx - uy),
            np.arcsinh(ux + vy),
            np.log1p(np.hypot(ux - vy, vx + uy)),
            cnt / NC,
            np.log1p(np.hypot(d[:, 0], d[:, 1])),
        ], axis=1))
        D[p:q] = _nz(d)
    return Z, D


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
    of the ridge linear model. Returns 0 (no attenuation) whenever the blocks
    are too few or a non-zero f0 does not win by more than F0_TOL."""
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
    [0, 1]^K_LIN minimising the held-out weighted error of leave-one-
    latitude-block-out ridge gains, by projected coordinate descent."""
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


class GainMoE(nn.Module):
    """Gated mixture of linear experts. Each expert is a table of complex
    gains (a, b) on the K_NET network vectors; a small MLP on the rotation
    invariants z mixes them. Zero-initialised table: start = linear model."""

    def __init__(self, c_a, c_b, hidden=64, dropout=0.05):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(NZ, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, N_EXP))
        self.table = nn.Parameter(torch.zeros(N_EXP, K_NET, 2))
        self.register_buffer("c_a", torch.as_tensor(c_a, dtype=torch.float32).view(1, K_LIN))
        self.register_buffer("c_b", torch.as_tensor(c_b, dtype=torch.float32).view(1, K_LIN))

    def forward(self, Z, Vl, D):
        g = torch.softmax(self.gate(Z), dim=-1)
        gains = GAIN_BOUND * torch.tanh(torch.einsum("ne,ekc->nkc", g, self.table))
        Vn = torch.cat([Vl[:, :3], D[:, None, :]], dim=1)
        # Norm clip (a per-component clip would break rotation equivariance).
        Vn = Vn * (FEAT_CLIP / Vn.norm(dim=-1, keepdim=True).clamp(min=FEAT_CLIP))
        du, dv = _combine(gains[..., 0], gains[..., 1], Vn)
        lu, lv = _combine(self.c_a, self.c_b, Vl)
        return torch.stack([lu + du, lv + dv], dim=1)


def _val_mse(net, data_v, device, bs=65536):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    Z_v, L_v, D_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(Z_v), bs):
            p = net(Z_v[i:i + bs].to(device), L_v[i:i + bs].to(device),
                    D_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, make_net, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    Z_t, L_t, D_t, Y_t, W_t = data_t
    net = make_net().to(device)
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
            pred = net(Z_t[idx].to(device), L_t[idx].to(device), D_t[idx].to(device))
            y, w = Y_t[idx].to(device), W_t[idx].to(device)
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


def _predict_nets(nets, Z, Vl, D, device, bs=65536):
    """Mean member prediction (normalised target units), numpy (n, 2)."""
    out = np.zeros((len(Z), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            z = torch.as_tensor(Z[i:i + bs]).to(device)
            v = torch.as_tensor(Vl[i:i + bs]).to(device)
            d = torch.as_tensor(D[i:i + bs]).to(device)
            acc = torch.zeros((len(z), 2), device=device)
            for net in nets:
                acc = acc + net(z, v, d)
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
    vs0 = float(vscale[0])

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

    # ---- subsample for the mixture -------------------------------------------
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
    Z_s, D_s = _features(X_train, sub, V_s, f0, sx, sy, vs0)
    Z_v, D_v = _features(X_train, vsub, V_v, f0, sx, sy, vs0)
    zmu = Z_s.mean(axis=0, dtype=np.float64)
    zsd = Z_s.std(axis=0, dtype=np.float64)
    zsd = np.where(np.isfinite(zsd) & (zsd > 1e-6), zsd, 1.0)

    def _zn(Z):
        return np.clip((Z - zmu) / zsd, -FEAT_CLIP, FEAT_CLIP).astype(np.float32)

    data_t = [torch.from_numpy(a) for a in (_zn(Z_s), V_s, D_s, Ys[sub], W_sub)]
    data_v = [torch.from_numpy(a) for a in (_zn(Z_v), V_v, D_v, Ys[vsub], WM[vsub])]
    del Z_s, D_s, Z_v, D_v, V_s, V_v, V, WM, W_sub, Ys

    if device.type == "cuda":
        try:
            data_t = [a.to(device) for a in data_t]
            data_v = [a.to(device) for a in data_v]
        except RuntimeError:
            data_t = [a.cpu() for a in data_t]
            data_v = [a.cpu() for a in data_v]
            torch.cuda.empty_cache()

    def make_net():
        return GainMoE(c_a, c_b)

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

    # Shrink the gain correction toward the linear model on the held-out
    # latitude block (one shared alpha keeps equivariance).
    alpha = 0.0
    Zt_v, L_v, Dt_v, Y_v, W_v = data_v
    if keep and len(Zt_v) > 0:
        lin_v = _linear(L_v.cpu().numpy())
        r = (_predict_nets(keep, Zt_v, L_v, Dt_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del data_t, data_v, Zt_v, L_v, Dt_v, Y_v, W_v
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
            Zc, Dc = _features(Xc, None, Vl, f0, sx, sy, vs0)
            pred = pred + alpha * (_predict_nets(keep, _zn(Zc), Vl, Dc, device) - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
