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

GATED MIXTURE OF LINEAR EXPERTS OVER FLOW REGIMES (this generation, wildcard:
replaces the stencil CNN of gen004_02). The predictor is

    (u, v) = sum_k (a_k(z) + i b_k(z)) V_k,
    (a, b)(z) = sum_e pi_e(z) C_e,     pi = softmax(gate(z)),

V_k the seven row vectors of the linear model (below), C_e N_EXP learned
complex-gain sets (initialised at the robust linear gains plus small noise
to break the symmetry) and one frozen all-zero NULL expert. Consequences:

  * exact rotation equivariance without augmentation: z holds only
    rotation-invariant scalars and the gains multiply vectors;
  * bounded extrapolation: the per-row gains lie in the convex hull of the
    experts and zero, so an unseen coast cannot get a gain larger than any
    training regime earned;
  * amplitude shrinkage by local signal: weight on the null expert shrinks
    the prediction toward zero where the regime scalars say the training
    gains do not apply (the Gulf of Alaska steer).

Gate inputs z (N_INV = 11), all rotation invariant, none a location key
(no latitude, no mean current, no mdt):
    |g9|, |wind|, |d|                       (unit-RMS row vectors 0, 1, 6)
    cos and sin of the angle g9 -> wind      (regularised by ANG_EPS)
    vorticity, divergence, strain magnitude  (masked plane fit of the
                                              geostrophic velocity, per cell,
                                              axis signs applied)
    in-window velocity spread, ssha spread
    valid-cell fraction q
The SWOT-derived scalars are gated and latitude attenuated like the SWOT
vectors and divided by their training RMS; everything is clipped at
FEAT_CLIP. The final prediction is linear + alpha * gate_s * (mixture -
linear), alpha fitted on the held-out latitude block as before.

LINEAR MODEL (unchanged from gen021_01). K_LIN = 7 row vectors: g9 (mean
geostrophic velocity over the valid cells of the 9x9 window), wind,
wind|wind|, mean current (ugos - ugosa, inner 3x3), the square-root
compressed companions c(g9), c(mean current) with
c(x) = x (|x|^2 + COMP_E^2)^(-1/4), and the centre-referencing correction
d = -(J c) of g9 at swath edges (plane-fit gradient times centroid offset).
Every SWOT-derived vector carries the sparse-stencil support gate
(gen008_03) and the latitude attenuation w(f) = f^2 / (f^2 + f0^2), f0
chosen by leave-one-latitude-block-out with a 25-degree prior (gen011_03,
gen012_02). Gains are the half-adversarial band-robust ridge solution
(gen003_01), multiplied by the half-adversarial cross-validated per-vector
shrinkage (gen005_00, gen021_01).

MEMORY: the linear model uses every training row (22 vectors x 2 float32 per
row in the f0 search); the mixture trains on N_SUB rows of about 100 bytes.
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
# Cell offsets from the centre in stencil index units (dx inner, dy outer).
_XS = (np.arange(NC) % KF - KF // 2).astype(np.float32)
_YS = (np.arange(NC) // KF - KF // 2).astype(np.float32)
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_LIN = 7                  # g9, wind, wind|wind|, mean, c(g9), c(mean), d
SWOT_VECS = [0, 3, 4, 5, 6]  # SWOT-derived vectors: gated and latitude attenuated
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
PLANE_RIDGE = 2.0          # cells^2: diagonal ridge of the masked plane fit (full stencil: 540)
CORR_CLIP = 0.5            # m/s: clip on each component of the centre-referencing correction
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
# Mixture of experts (this generation).
N_EXP = 8                  # learned gain sets (plus one frozen null expert)
N_SCAL = 5                 # stencil scalars: vorticity, divergence, strain, speed spread, ssha spread
N_INV = 3 + 2 + N_SCAL + 1  # gate inputs
ANG_EPS = 0.05             # regulariser of the g9-wind angle (unit-RMS vectors)
NULL_LOGIT = -2.0          # initial gate bias of the null expert
INIT_NOISE = 0.2           # expert init noise, relative to the RMS linear gain
M_ENS = 3                  # mixture members (seeds)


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


def _plane_fit(U, Vv):
    """Masked plane fit of each velocity component over the valid cells
    (ridge PLANE_RIDGE on the 2x2 normal equations). U, Vv (n, 81) with NaN
    at invalid cells. Returns (du, dv, grads): (du, dv) the centre-
    referencing correction of the valid-cell mean, -(gradient . centroid
    offset), clipped at CORR_CLIP and exactly zero on a full stencil; grads
    = [du/dix, du/diy, dv/dix, dv/diy] per stencil index step."""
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
    corr, grads = [], []
    for F in (U, Vv):
        Fz = np.where(Mg, F, np.float32(0.0))
        # X0 and Y0 sum to zero over the valid cells, so the mean of F drops out.
        bx = np.einsum("ij,ij->i", X0, Fz)
        by = np.einsum("ij,ij->i", Y0, Fz)
        gx = _nz((syy * bx - sxy * by) / det)
        gy = _nz((sxx * by - sxy * bx) / det)
        grads += [gx, gy]
        corr.append(np.clip(_nz(-(gx * cx + gy * cy)), -CORR_CLIP, CORR_CLIP))
    return corr[0], corr[1], grads


def _lin_vectors(X, sx=1.0, sy=1.0, chunk=200_000):
    """Raw matrix -> (V, q, cen, S). V (n, K_LIN, 2): row vectors in physical
    units, NOT yet latitude attenuated or gated:
      0 9x9 mean geostrophic velocity over the valid cells,
      1 wind, 2 wind*|wind|,
      3 mean current (ugos - ugosa over the inner 3x3, linear-only),
      4 compressed vector 0, 5 compressed vector 3,
      6 centre-referencing correction of vector 0.
    q (n,) float32: fraction of the 81 stencil cells with finite ugos, vgos
    and ssha. cen (n,) bool: the centre ssha is finite. S (n, N_SCAL)
    float32, rotation-invariant stencil scalars, NOT yet gated, attenuated
    or scaled: vorticity, divergence, strain magnitude (plane fit, per
    cell, physical axis signs), velocity spread in the window, ssha spread
    in the window."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_LIN, 2), dtype=np.float32)
    q = np.zeros(n, dtype=np.float32)
    cen = np.zeros(n, dtype=bool)
    S = np.zeros((n, N_SCAL), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U, Vv, H = X[i:j, iU:iU + NC], X[i:j, iV:iV + NC], X[i:j, iH:iH + NC]
        Hh = np.isfinite(H)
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
            du, dv, (gux, guy, gvx, gvy) = _plane_fit(U, Vv)
            sstd = np.sqrt(np.maximum(_nz(np.nanvar(U, axis=1) + np.nanvar(Vv, axis=1)), 0.0))
            hstd = _nz(np.nanstd(H, axis=1))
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
        # Physical derivatives: d/dx_east = sx d/dix, d/dy_north = sy d/diy.
        vort = sx * gvx - sy * guy
        div = sx * gux + sy * gvy
        strain = np.sqrt((sx * gux - sy * gvy) ** 2 + (sx * gvx + sy * guy) ** 2)
        S[i:j] = _nz(np.stack([vort, div, strain, sstd, hstd], axis=1)).astype(np.float32)
    return out, q, cen, S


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
    c(g9) x n_cand, c(mean) x n_cand, d x n_cand]."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j,
            2 * n_cand + 2 + j, 3 * n_cand + 2 + j, 4 * n_cand + 2 + j]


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
    over held-out latitude blocks (gen021_01). Returns multipliers in
    [0, 1]^K_LIN; ones when the blocks are too few."""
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


# ---- gated mixture of linear experts ---------------------------------------

def _invariants(Vl, Z):
    """Rotation-invariant gate inputs (n, N_INV) from the scaled row vectors
    Vl (n, K_LIN, 2) and the scaled stencil scalars Z (n, N_SCAL + 1)."""
    g, w, d = Vl[:, 0], Vl[:, 1], Vl[:, 6]
    mg = torch.sqrt((g * g).sum(-1) + 1e-8)
    mw = torch.sqrt((w * w).sum(-1) + 1e-8)
    md = torch.sqrt((d * d).sum(-1) + 1e-8)
    den = mg * mw + ANG_EPS
    dot = (g[:, 0] * w[:, 0] + g[:, 1] * w[:, 1]) / den
    crs = (g[:, 0] * w[:, 1] - g[:, 1] * w[:, 0]) / den
    inv = torch.cat([torch.stack([mg, mw, md, dot, crs], dim=1), Z], dim=1)
    return inv.clamp(-FEAT_CLIP, FEAT_CLIP)


class GainMixture(nn.Module):
    """Per-row complex gains = softmax mixture of N_EXP learned gain sets
    and one frozen zero (null) expert; the gate sees rotation invariants
    only. Build after torch.manual_seed (expert init noise)."""

    def __init__(self, c, hidden=64, dropout=0.05):
        super().__init__()
        c = torch.as_tensor(c, dtype=torch.float32).view(1, 2 * K_LIN)
        noise = INIT_NOISE * float(c.pow(2).mean().sqrt()) + 0.01
        self.experts = nn.Parameter(c + noise * torch.randn(N_EXP, 2 * K_LIN))
        self.body = nn.Sequential(
            nn.Linear(N_INV, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout))
        self.out = nn.Linear(hidden, N_EXP + 1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias[N_EXP] = NULL_LOGIT

    def forward(self, Vl, Z):
        pi = torch.softmax(self.out(self.body(_invariants(Vl, Z))), dim=1)
        gains = pi[:, :N_EXP] @ self.experts          # null expert contributes zero
        pu, pv = _combine(gains[:, :K_LIN], gains[:, K_LIN:], Vl)
        return torch.stack([pu, pv], dim=1)


def _val_mse(net, data_v, device, bs=65536):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    L_v, Z_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(L_v), bs):
            p = net(L_v[i:i + bs].to(device), Z_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, c, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    L_t, Z_t, Y_t, W_t = data_t
    net = GainMixture(c).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 8192, 6
    n_train = len(L_t)
    best_val = _val_mse(net, data_v, device)
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(L_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            pred = net(L_t[idx].to(device), Z_t[idx].to(device))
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


def _predict_nets(nets, Vl, Z, device, bs=65536):
    """Mean member prediction (normalised target units), numpy (n, 2)."""
    out = np.zeros((len(Vl), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Vl), bs):
            v = torch.as_tensor(Vl[i:i + bs]).to(device)
            z = torch.as_tensor(Z[i:i + bs]).to(device)
            acc = torch.zeros((len(v), 2), device=device)
            for net in nets:
                acc = acc + net(v, z)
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
    Vr, q_tr, cen_tr, S_tr = _lin_vectors(X_train, sx, sy)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    for k in SWOT_VECS:
        Vr[:, k] *= s_tr[:, None]
    S_tr *= s_tr[:, None]
    del cen_tr, s_tr
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([Vr[:, 0] * w for w in fws], axis=1),
         Vr[:, 1:3],
         np.stack([Vr[:, 3] * w for w in fws], axis=1),
         np.stack([Vr[:, 4] * w for w in fws], axis=1),
         np.stack([Vr[:, 5] * w for w in fws], axis=1),
         np.stack([Vr[:, 6] * w for w in fws], axis=1)], axis=1)
    del Vr, fws
    kx = V.shape[1]
    # One global scale per vector (per-component scaling would break
    # equivariance).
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

    # ---- stencil scalars of the gate: attenuate, scale, append q -----------
    # Velocity-derived scalars (first four) share the latitude attenuation
    # of the SWOT vectors; the ssha spread is gated only.
    S_tr[:, :4] *= _fw(f_col, f0)[:, None]
    del f_col
    sscale = np.sqrt((S_tr[train_idx].astype(np.float64) ** 2).mean(axis=0))
    sscale = np.where(np.isfinite(sscale) & (sscale > 1e-10), sscale, 1.0).astype(np.float32)
    S_tr /= sscale[None, :]

    # ---- subsample for the mixture -----------------------------------------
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

    def _z(rows):
        return np.concatenate([S_tr[rows], q_tr[rows, None]], axis=1).astype(np.float32)

    data_t = [torch.from_numpy(np.ascontiguousarray(a))
              for a in (V[sub], _z(sub), Ys[sub], W_sub)]
    data_v = [torch.from_numpy(np.ascontiguousarray(a))
              for a in (V[vsub], _z(vsub), Ys[vsub], WM[vsub])]
    del V, WM, W_sub, Ys, S_tr, q_tr

    if device.type == "cuda":
        try:
            data_t = [a.to(device) for a in data_t]
            data_v = [a.to(device) for a in data_v]
        except RuntimeError:
            data_t = [a.cpu() for a in data_t]
            data_v = [a.cpu() for a in data_v]
            torch.cuda.empty_cache()

    # Seeds in equal wall-clock slices.
    members = []
    for m in range(M_ENS):
        deadline = t0 + time_budget_s * 0.85 * (m + 1) / M_ENS
        if time.time() > deadline:
            break
        try:
            members.append(_train_member(seed + 101 * m, deadline, device, max_epochs,
                                         c, data_t, data_v))
        except RuntimeError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    keep = []
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]

    # Shrink the mixture toward the linear model on the held-out latitude
    # block (one shared alpha keeps equivariance).
    alpha = 0.0
    L_v, Z_v, Y_v, W_v = data_v
    if keep and len(L_v) > 0:
        lin_v = _linear(L_v.cpu().numpy())
        r = (_predict_nets(keep, L_v, Z_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del data_t, data_v, L_v, Z_v, Y_v, W_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _, S_c = _lin_vectors(Xc, sx, sy)
        s_c = _gate(q_c, q_hi)
        fw_c = _fw(Xc[:, -1], f0)
        w_c = s_c * fw_c
        for k in SWOT_VECS:
            Vl[:, k] *= w_c[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            S_c *= s_c[:, None]
            S_c[:, :4] *= fw_c[:, None]
            S_c /= sscale[None, :]
            Zc = np.concatenate([S_c, q_c[:, None]], axis=1).astype(np.float32)
            # Outside the stencil support the gate inputs are off-distribution:
            # fall back to the linear model there (same gate as the vectors).
            pred = pred + alpha * s_c[:, None] * (
                _predict_nets(keep, Vl, Zc, device) - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
