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

WILDCARD (this generation): HETEROSCEDASTIC INVARIANT GAIN NETWORK replaces
the stencil CNN. The predictor is

    (u, v) = gamma_b * ( linear(V) + alpha_b * s * sum_k (a_k + b_k J) E_k )

  * linear(V): unchanged closed-form complex-gain model of gen014_03 (six
    row vectors, band-robust fit, latitude attenuation prior, support gate,
    cross-validated per-vector shrinkage, concave companions).
  * E_k: five equivariant row vectors: 9x9-mean geostrophy, 3x3-mean
    geostrophy, centre-cell geostrophy (all gated and latitude attenuated),
    wind, wind|wind|.
  * (a_k, b_k) = GAIN_BOUND * tanh(head(MLP(S))): per-row complex gains from
    a multilayer perceptron that sees ONLY rotation-invariant scalars S:
    speeds |g9|, |g3|, |g3 - g9|, |wind|; cosine and sine of the angle
    between g9 and the wind; Rossby number (vorticity / f), divergence / f
    and strain / f from a masked least-squares velocity gradient over the
    stencil; ssha and velocity roughness inside the window; valid-cell
    fraction. Invariant scalars times equivariant vectors: the predictor is
    exactly rotation-equivariant with no augmentation and no test-time
    rotation averaging. The gain head is zero-initialised and bias-free
    (training starts exactly at the linear model).
  * Heteroscedastic head: the same trunk outputs one log-variance per row;
    the loss is the beta-weighted Gaussian negative log-likelihood
    (beta = 0.5), so rows the inputs cannot explain (tidal, radar noise)
    stop pulling on the gains.
  * Variance-binned shrinkage: on the held-out latitude block the rows are
    cut into quartiles of predicted log-variance; each bin b gets
    alpha_b in [0, 1] (multiplier of the network correction) and gamma_b in
    [0, 1] (multiplier of the whole prediction), both the least-squares
    optimum on that block. Test rows are binned by their own predicted
    log-variance with the same edges; rows flagged as unpredictable are
    pulled toward zero.
  * s: the sparse-stencil support gate of gen008_03 on the correction.

No location or absolute orientation enters the network (f enters only as
the divisor of the velocity-gradient invariants). The mean current stays
linear-only.

MEMORY: the linear model uses every training row (extended candidate basis
18 vectors x 2 float32 = 144 bytes per row); the network trains on N_SUB
rows of about 100 bytes each, extracted from X in 100k-row chunks.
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
_XG = (np.arange(NC) % KF - KF // 2).astype(np.float32)    # column offset (dx)
_YG = (np.arange(NC) // KF - KF // 2).astype(np.float32)   # row offset (dy)
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_LIN = 6                  # g9, wind, wind|wind|, mean current, c(g9), c(mean current)
SWOT_VECS = [0, 3, 4, 5]   # SWOT-derived vectors: gated and latitude attenuated
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
K_E = 5                    # equivariant vectors of the gain network
N_S = 12                   # invariant scalars of the gain network
GAIN_BOUND = 2.0           # max |gain| per vector (unit-RMS vectors and targets)
LV_MIN, LV_MAX = -6.0, 4.0  # clamp on the predicted log-variance
NLL_BETA = 0.5             # beta-NLL exponent (0 = plain NLL, 1 = MSE-like gradients)
F_FLOOR = 0.3              # floor on |f_1e4| in the gradient invariants (about 12 deg)
GRAD_TO_RO = 5.0           # (m/s per 2 km cell) / f_1e4 -> Rossby number
FEAT_CLIP = 5.0            # clip on normalised inputs (out-of-range coasts)
N_SUB = 1_200_000          # training rows of the network
N_VAL = 200_000            # validation rows of the network
N_BINS = 4                 # log-variance bins of the shrinkage
MIN_BIN_ROWS = 2000        # smaller bins fall back to the global multipliers
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights
LAM_REL = 0.1              # ridge of the closed-form gains, relative to trace(G)/dim
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
W_DRO_CLIP = (0.01, 50.0)  # clip on the mean-1 robust entry weights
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


def _compress(x, y):
    """Direction-preserving square-root compression of a vector field:
    (x, y) * (x^2 + y^2 + COMP_E^2)^(-1/4)."""
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units, NOT yet latitude attenuated or gated:
      0 9x9 mean geostrophic velocity over the valid cells,
      1 wind, 2 wind*|wind|,
      3 mean current (ugos - ugosa over the inner 3x3, linear-only),
      4 compressed vector 0, 5 compressed vector 3.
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
        u9, v9 = _nz(u9).astype(np.float64), _nz(v9).astype(np.float64)
        mu, mv = _nz(mu).astype(np.float64), _nz(mv).astype(np.float64)
        wu, wv = _nz(wu).astype(np.float64), _nz(wv).astype(np.float64)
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
        ], axis=1)).astype(np.float32)
    return out, q, cen


def _deep_feats(Xc, Vl, w_c, vs0, sx, sy):
    """Inputs of the gain network for one chunk of raw rows.
    Xc (m, d) raw; Vl (m, K_LIN, 2) the linear row vectors, already gated,
    latitude attenuated and scaled; w_c (m,) gate x latitude attenuation;
    vs0 the scale of the g9 vector.
    Returns E (m, K_E, 2) equivariant vectors [g9, g3, centre, wind,
    wind|wind|] and S (m, N_S) rotation-invariant scalars (unstandardised)."""
    U, Vv, H = Xc[:, iU:iU + NC], Xc[:, iV:iV + NC], Xc[:, iH:iH + NC]
    M = np.isfinite(U) & np.isfinite(Vv) & np.isfinite(H)
    Mf = M.astype(np.float32)
    nval = Mf.sum(1)
    cnt = np.maximum(nval, 1.0)
    U0 = np.where(M, U, 0.0).astype(np.float32)
    V0 = np.where(M, Vv, 0.0).astype(np.float32)
    H0 = np.where(M, H, 0.0).astype(np.float32)
    um, vm, hm = U0.sum(1) / cnt, V0.sum(1) / cnt, H0.sum(1) / cnt
    n3 = Mf[:, I3].sum(1)
    c3 = np.maximum(n3, 1.0)
    u3 = np.where(n3 > 0, U0[:, I3].sum(1) / c3, um)
    v3 = np.where(n3 > 0, V0[:, I3].sum(1) / c3, vm)
    uc = np.where(M[:, CI], U0[:, CI], u3)
    vc = np.where(M[:, CI], V0[:, CI], v3)
    # Masked anomalies and centred cell coordinates for the velocity gradient.
    Ua = (U0 - um[:, None]) * Mf
    Va = (V0 - vm[:, None]) * Mf
    Ha = (H0 - hm[:, None]) * Mf
    xc = (_XG[None, :] - ((Mf * _XG[None, :]).sum(1) / cnt)[:, None]) * Mf
    yc = (_YG[None, :] - ((Mf * _YG[None, :]).sum(1) / cnt)[:, None]) * Mf
    sxx = np.maximum((xc * xc).sum(1), 1e-3)
    syy = np.maximum((yc * yc).sum(1), 1e-3)
    # ponytail: separable slopes ignore the x-y cross term of a lopsided
    # mask; switch to a full plane fit if the edge-stencil bin stays weak.
    ux = sx * (Ua * xc).sum(1) / sxx
    uy = sy * (Ua * yc).sum(1) / syy
    vx = sx * (Va * xc).sum(1) / sxx
    vy = sy * (Va * yc).sum(1) / syy
    f = np.nan_to_num(Xc[:, -1].astype(np.float32), nan=1.0)
    k = GRAD_TO_RO / np.maximum(np.abs(f), F_FLOOR)
    ro = np.where(f < 0, -1.0, 1.0) * (vx - uy) * k
    div = (ux + vy) * k
    strain = np.sqrt((ux - vy) ** 2 + (vx + uy) ** 2) * k
    hstd = np.sqrt((Ha * Ha).sum(1) / cnt)
    vstd = np.sqrt((Ua * Ua + Va * Va).sum(1) / cnt)

    g9 = Vl[:, 0]
    wind = Vl[:, 1]
    sc = (w_c / vs0).astype(np.float32)
    g3 = np.stack([u3 * sc, v3 * sc], axis=1)
    gc = np.stack([uc * sc, vc * sc], axis=1)
    sp9 = np.sqrt((g9 * g9).sum(1))
    sp3 = np.sqrt((g3 * g3).sum(1))
    spd = np.sqrt(((g3 - g9) ** 2).sum(1))
    spw = np.sqrt((wind * wind).sum(1))
    den = sp9 * spw + 1e-3
    cosa = (g9[:, 0] * wind[:, 0] + g9[:, 1] * wind[:, 1]) / den
    sina = (g9[:, 0] * wind[:, 1] - g9[:, 1] * wind[:, 0]) / den
    E = np.stack([g9, g3, gc, wind, Vl[:, 2]], axis=1)
    S = np.stack([sp9, sp3, spd, spw, cosa, sina, ro, div, strain, hstd, vstd,
                  nval / NC], axis=1)
    return _nz(E).astype(np.float32), _nz(S).astype(np.float32)


def _deep_rows(X, idx, V, w_all, vs0, sx, sy, chunk=100_000):
    """_deep_feats on rows idx of the raw matrix, in chunks."""
    if len(idx) == 0:
        return (np.zeros((0, K_E, 2), dtype=np.float32),
                np.zeros((0, N_S), dtype=np.float32))
    Es, Ss = [], []
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        E, S = _deep_feats(X[ii], V[ii], w_all[ii], vs0, sx, sy)
        Es.append(E)
        Ss.append(S)
    return np.concatenate(Es), np.concatenate(Ss)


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
    """Extended-basis vector indices of candidate j, in the K_LIN order. The
    extended basis is [g9 x n_cand, wind, wind|wind|, mean x n_cand,
    c(g9) x n_cand, c(mean) x n_cand]."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j,
            2 * n_cand + 2 + j, 3 * n_cand + 2 + j]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model on the extended basis. Returns the earliest
    candidate within F0_TOL of the best (the 25-degree prior first), and 0
    whenever the blocks are too few to search."""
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
    [0, 1]^K_LIN minimising the held-out weighted error of the
    leave-one-latitude-block-out ridge gains, by projected coordinate
    descent. Returns ones when the blocks are too few."""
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


class GainNet(nn.Module):
    """Invariant scalars -> bounded complex gains on the equivariant vectors
    (the correction to the linear model) and one log-variance per row. The
    gain head is zero-initialised and bias-free (start = linear model)."""

    def __init__(self, width=128, dropout=0.05):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(N_S, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 64), nn.SiLU(), nn.Dropout(dropout))
        self.gain = nn.Linear(64, 2 * K_E, bias=False)
        nn.init.zeros_(self.gain.weight)
        self.lv = nn.Linear(64, 1)
        nn.init.zeros_(self.lv.weight)
        nn.init.zeros_(self.lv.bias)

    def forward(self, S, E):
        h = self.body(S)
        g = GAIN_BOUND * torch.tanh(self.gain(h))
        ru, rv = _combine(g[:, :K_E], g[:, K_E:], E)
        return torch.stack([ru, rv], dim=1), self.lv(h).clamp(LV_MIN, LV_MAX)


def _predict_nets(nets, S, E, device, bs=65536):
    """Member-mean (correction (n, 2), log-variance (n,)), numpy."""
    n = len(S)
    r = np.zeros((n, 2), dtype=np.float32)
    lv = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, bs):
            s = torch.as_tensor(S[i:i + bs]).to(device)
            e = torch.as_tensor(E[i:i + bs]).to(device)
            ra, la = 0.0, 0.0
            for net in nets:
                rr, ll = net(s, e)
                ra, la = ra + rr, la + ll[:, 0]
            r[i:i + bs] = (ra / len(nets)).cpu().numpy()
            lv[i:i + bs] = (la / len(nets)).cpu().numpy()
    return r, lv


def _val_mse(net, data_v, device, bs=65536):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    S_v, E_v, L_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(S_v), bs):
            r, _ = net(S_v[i:i + bs].to(device), E_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            err = L_v[i:i + bs].to(device) + r - Y_v[i:i + bs].to(device)
            num += float((err.pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    S_t, E_t, L_t, Y_t, W_t = data_t
    net = GainNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 8192, 6
    n_train = len(S_t)
    best_val = _val_mse(net, data_v, device)          # the linear model
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(S_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            r, lv = net(S_t[idx].to(device), E_t[idx].to(device))
            err2 = (L_t[idx].to(device) + r - Y_t[idx].to(device)).pow(2)
            w = W_t[idx].to(device)
            # Beta-weighted Gaussian negative log-likelihood, one isotropic
            # variance per row.
            var = lv.exp()
            per = 0.5 * (lv + err2 / var) * var.detach().pow(NLL_BETA)
            loss = (per * w).sum() / w.sum().clamp(min=1e-8)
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


def _unit_ratio(num, den, default):
    """num / den clipped to [0, 1]; default when degenerate."""
    if not (den > 1e-12) or not np.isfinite(num):
        return default
    return float(np.clip(num / den, 0.0, 1.0))


def _bin_shrink(lin, r, lv, y, w):
    """Variance-binned shrinkage on the held-out block. Returns
    (edges, alpha, gamma): rows are binned by np.searchsorted(edges, lv);
    alpha[b] in [0, 1] multiplies the correction, gamma[b] in [0, 1] the
    whole prediction, each the weighted least-squares optimum of its bin
    (global values for bins that are too small)."""
    lin, r, y, w = (a.astype(np.float64) for a in (lin, r, y, w))

    def fit(sel, a_def, g_def):
        t = y[sel] - lin[sel]
        a = _unit_ratio(float((r[sel] * t * w[sel]).sum()),
                        float((r[sel] ** 2 * w[sel]).sum()), a_def)
        p = lin[sel] + a * r[sel]
        g = _unit_ratio(float((p * y[sel] * w[sel]).sum()),
                        float((p * p * w[sel]).sum()), g_def)
        return a, g

    a_g, g_g = fit(slice(None), 0.0, 1.0)
    if len(lv) < N_BINS * MIN_BIN_ROWS:
        return np.zeros(0, dtype=np.float32), np.array([a_g]), np.array([g_g])
    edges = np.quantile(lv, np.arange(1, N_BINS) / N_BINS).astype(np.float32)
    bins = np.searchsorted(edges, lv)
    alpha = np.full(N_BINS, a_g)
    gamma = np.full(N_BINS, g_g)
    for b in range(N_BINS):
        sel = bins == b
        if int(sel.sum()) >= MIN_BIN_ROWS:
            alpha[b], gamma[b] = fit(sel, a_g, g_g)
    return edges, alpha, gamma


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

    # ---- linear model on every training row (gen014_03, unchanged) ---------
    V6, q_tr, cen_tr = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    for k in SWOT_VECS:
        V6[:, k] *= s_tr[:, None]
    del q_tr, cen_tr
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([V6[:, 0] * w for w in fws], axis=1),
         V6[:, 1:3],
         np.stack([V6[:, 3] * w for w in fws], axis=1),
         np.stack([V6[:, 4] * w for w in fws], axis=1),
         np.stack([V6[:, 5] * w for w in fws], axis=1)], axis=1)
    del V6, fws
    kx = V.shape[1]
    vscale = np.zeros(kx, dtype=np.float64)
    for k in range(kx):
        vscale[k] = np.sqrt((V[train_idx, k].astype(np.float64) ** 2).mean())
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

    # ---- subsample for the gain network -------------------------------------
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

    # Gate x latitude attenuation of every training row, as applied to V.
    w_all = (s_tr * _fw(f_col, f0)).astype(np.float32)
    del s_tr, f_col
    E_s, S_s = _deep_rows(X_train, sub, V, w_all, vs0, sx, sy)
    E_v, S_v = _deep_rows(X_train, vsub, V, w_all, vs0, sx, sy)
    del w_all
    s_mu = S_s.mean(0, dtype=np.float64).astype(np.float32)
    s_sd = S_s.std(0, dtype=np.float64).astype(np.float32)
    s_sd = np.where(np.isfinite(s_sd) & (s_sd > 1e-6), s_sd, 1.0).astype(np.float32)

    def _std(S):
        return np.clip((S - s_mu[None, :]) / s_sd[None, :],
                       -FEAT_CLIP, FEAT_CLIP).astype(np.float32)

    data_t = [torch.from_numpy(a) for a in
              (_std(S_s), E_s, _linear(V[sub]), Ys[sub], W_sub)]
    data_v = [torch.from_numpy(a) for a in
              (_std(S_v), E_v, _linear(V[vsub]), Ys[vsub], WM[vsub])]
    del E_s, S_s, E_v, S_v, V, WM, W_sub, Ys

    if device.type == "cuda":
        try:
            data_t = [a.to(device) for a in data_t]
            data_v = [a.to(device) for a in data_v]
        except RuntimeError:
            data_t = [a.cpu() for a in data_t]
            data_v = [a.cpu() for a in data_v]
            torch.cuda.empty_cache()

    # Two seeds, equal wall-clock slices.
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.85 * (m + 1) / M_ens
        if time.time() > deadline:
            break
        try:
            members.append(_train_member(seed + 101 * m, deadline, device, max_epochs,
                                         data_t, data_v))
        except RuntimeError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    keep = []
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]

    # Variance-binned shrinkage measured on the held-out latitude block.
    edges = np.zeros(0, dtype=np.float32)
    alpha = np.zeros(1)
    gamma = np.ones(1)
    S_v, E_v, L_v, Y_v, W_v = data_v
    if keep and len(S_v) > 0:
        r_v, lv_v = _predict_nets(keep, S_v, E_v, device)
        edges, alpha, gamma = _bin_shrink(
            L_v.cpu().numpy(), r_v, lv_v, Y_v.cpu().numpy(), W_v.cpu().numpy())
    alpha = alpha.astype(np.float32)
    gamma = gamma.astype(np.float32)
    del data_t, data_v, S_v, E_v, L_v, Y_v, W_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        w_c = (s_c * _fw(Xc[:, -1], f0)).astype(np.float32)
        for k in SWOT_VECS:
            Vl[:, k] *= w_c[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if keep:
            E_c, S_c = _deep_feats(Xc, Vl, w_c, vs0, sx, sy)
            r_c, lv_c = _predict_nets(keep, _std(S_c), E_c, device)
            b = np.searchsorted(edges, lv_c)
            # The correction is SWOT-derived too: gate it.
            pred = gamma[b][:, None] * (pred + (alpha[b] * s_c)[:, None] * r_c)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
