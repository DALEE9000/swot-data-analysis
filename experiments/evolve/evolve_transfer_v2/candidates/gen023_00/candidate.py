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

ALONG-AXIS WIND RESPONSE (this generation's one change). The linear model's
wind response is isotropic: one complex gain maps any wind to current by
the same factor and turning angle. Near a coast it is not: alongshore wind
drives an alongshore current and the coast blocks the cross-shore part, and
the coast orientation differs on every held-out coast (the u / v asymmetry
between held-out regions and the standing regional mean offset). Two new
row vectors carry the wind and the per-cell mean wind projected onto the
local mean-current axis,

    P w = m (m . w) / (|m|^2 + AXIS_E^2),      AXIS_E = 0.03 m/s,

m the raw MDT mean current (ugos - ugosa over the inner 3x3), used only as
an unoriented axis (P is even in m) that fades out where the mean current
is weak. The axis is computed from each row's own inputs, so it adapts to
an unseen coast; no location enters. Both vectors are rotation-equivariant,
have their own complex gains and their own cross-validated shrinkage
multipliers (which can switch them off), are linear-only, and are neither
gated nor latitude attenuated (they are wind-driven; a row with no valid
mean current gets exactly zero).

PER-CELL MEAN WIND (gen021_02). A row vector carries the wind averaged over
all rows of the table that share the radar cell (identical Coriolis value
and identical centre MDT; MDT is used only as a grouping key and never as a
value). It is computed from inputs alone, on the training table and on the
test table. Rows whose centre MDT is missing keep their own wind. Not
SWOT-derived: no gate, no latitude attenuation.

HALF-ADVERSARIAL HELD-OUT SHRINKAGE (gen021_01). The multipliers s of the
per-vector shrinkage minimise

    (1 - RHO_S) * mean_g e_g(s) + RHO_S * max_g e_g(s),

e_g(s) = ((s*c_g)' G_g (s*c_g) - 2 (s*c_g)' r_g) / yy_g, the held-out
weighted error of block g relative to predicting zero, c_g the ridge gains
fitted without block g. Every e_g is zero at s = 0, so the worst-block term
says: do not be worse than zero on a coast that was not fitted. Solved by
exponentiated gradient on the adversary's block distribution with projected
coordinate descent inside; blocks holding less than ADV_MIN_SHARE of the
weight count in the mean but cannot be the adversary.

CENTRE-REFERENCED GEOSTROPHIC VECTOR AT SWATH EDGES (gen019_03). The
geostrophic row vector g9 is the mean over the valid cells of the 9x9
window; at a swath edge the valid cells lie to one side. A row vector
carries the first-order correction d = -(J c), J the velocity gradient of a
masked plane fit over the valid cells, c the centroid offset of the valid
cells from the centre cell. d is exactly zero on a full stencil and is
rotation-equivariant. Each component is clipped at CORR_CLIP.

CONCAVE AMPLITUDE RESPONSE OF THE SWOT VECTORS (gen014_03). Each of g9 and
the mean current has a companion

    c(x) = x * (|x|^2 + COMP_E^2)^(-1/4),      COMP_E = 0.1 m/s.

The linear model has K_LIN = 10 row vectors: g9, wind, wind|wind|, mean
current, c(g9), c(mean current), d, per-cell mean wind, along-axis wind,
along-axis per-cell mean wind.

C4-EQUIVARIANT STENCIL CNN (gen004_02). The predictor is

    (u, v) = linear(V) + alpha * RES_BOUND * tanh(CNN(image))

  * linear(V): the closed-form complex-gain model on the ten row vectors,
    fitted with the half-adversarial band-robust objective of gen003_01 and
    the latitude attenuation of gen004_00 / gen012_02.
  * image: the 9x9 stencil flipped to a canonical orientation (row index
    north, column index east), 8 channels: geostrophic u, v (latitude
    attenuated, unit RMS), ssha anomaly against the window mean, validity
    mask, and wind / wind|wind| broadcast as constant channels.
  * CNN: three 3x3 convolutions, masked global mean + centre 3x3 mean, a
    small neck, and a zero-initialised bias-free head (training starts
    exactly at the linear model).
  * Rotation handling: random joint 90-degree rotation (image, row vectors,
    targets, weights) per training batch; validation and test average the
    network over all four rotations with outputs rotated back. No mirror
    flips: Coriolis turning is not mirror-symmetric.

LATITUDE ATTENUATION (gen011_03 / gen012_02). Every SWOT-derived vector is
multiplied by w(f) = f^2 / (f^2 + f0^2); f0 = 25 degrees is kept unless
another candidate (40, 15 degrees, none) beats it by more than F0_TOL on
leave-one-latitude-block-out error.

SPARSE-STENCIL SUPPORT GATE (gen008_03). Every SWOT-derived term is
multiplied by a per-row gate

    s(q) = clip((q - GATE_LO * q_hi) / (q_hi - GATE_LO * q_hi), 0, 1),

q the fraction of stencil cells with valid ugos, vgos and ssha, q_hi the
GATE_Q quantile of q over the centre-valid training rows (capped at
GATE_MAX). The wind terms (ERA5, always valid) are untouched.

No location or absolute orientation enters the network. ugosa / vgosa are
used only for the grid axis signs, the linear-only mean-current vectors and
the linear-only wind projection axis.

MEMORY: the linear model uses every training row (the extended candidate
basis is 25 vectors x 2 float32 = 200 bytes per row); the CNN trains on a
uniform subsample of N_SUB rows, stored as (3 fields x 81 cells) = about
1 kB per row.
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
# Cell offsets from the centre in stencil index units (dx inner, dy outer).
_XS = (np.arange(NC) % KF - KF // 2).astype(np.float32)
_YS = (np.arange(NC) // KF - KF // 2).astype(np.float32)
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
# Row vectors of the linear model: g9, wind, wind|wind|, mean current,
# compressed g9, compressed mean current, centre-referencing correction of
# g9, per-cell mean wind, along-axis wind, along-axis per-cell mean wind
# (this generation: the last two).
K_LIN = 10
I_WIND, I_MEAN, I_MWIND, I_AWIND, I_AMWIND = 1, 3, 7, 8, 9
SWOT_VECS = [0, 3, 4, 5, 6]  # SWOT-derived vectors: gated and latitude attenuated
AXIS_E = 0.03              # m/s: mean currents weaker than this define no axis
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
PLANE_RIDGE = 2.0          # cells^2: diagonal ridge of the masked plane fit (full stencil: 540)
CORR_CLIP = 0.5            # m/s: clip on each component of the centre-referencing correction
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
# Candidate half-attenuation Coriolis values (f_1e4 units), in order of
# preference: 25 deg is the prior and comes first, then 40 deg, 15 deg, and
# no attenuation (0.0) last. Each applies to every SWOT-derived vector.
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004             # keep the earliest candidate within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
# Half-adversarial held-out shrinkage (gen021_01).
RHO_S = 0.5                # share of the shrinkage objective given to the worst held-out block
SHRINK_DRO_ITERS = 200     # exponentiated-gradient steps on the block mixture
SHRINK_INNER = 20          # warm-started coordinate-descent sweeps per step
ADV_MIN_SHARE = 0.05       # blocks below this share of the weight cannot be the adversary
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
    (x, y) * (x^2 + y^2 + COMP_E^2)^(-1/4). Linear below COMP_E, square-root
    above it; rotation-equivariant."""
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _centre_correction(U, Vv):
    """Centre-referencing correction of the valid-cell mean velocity,
    (du, dv) float32 (n,). U, Vv (n, 81) with NaN at invalid cells. A plane
    is fitted to each component over the cells where both are finite (ridge
    PLANE_RIDGE on the 2x2 normal equations); the correction is the fitted
    value at the centre cell minus the valid-cell mean, -(gradient . centroid
    offset). Exactly zero when the valid cells are centred on the centre
    cell (a full stencil)."""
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
    out = []
    for F in (U, Vv):
        Fz = np.where(Mg, F, np.float32(0.0))
        # X0 and Y0 sum to zero over the valid cells, so the mean of F drops out.
        bx = np.einsum("ij,ij->i", X0, Fz)
        by = np.einsum("ij,ij->i", Y0, Fz)
        gx = (syy * bx - sxy * by) / det
        gy = (sxx * by - sxy * bx) / det
        out.append(np.clip(_nz(-(gx * cx + gy * cy)), -CORR_CLIP, CORR_CLIP))
    return out[0], out[1]


def _cell_mean_wind(X, wind):
    """Per-cell mean wind (n, 2) float32: the mean of `wind` over all rows of
    X that share the radar cell, identified by the exact bit patterns of the
    Coriolis column and the centre MDT (both static per cell; MDT is a
    grouping key only). Rows with a missing centre MDT or Coriolis value keep
    their own wind."""
    out = np.array(wind, dtype=np.float32, copy=True)
    f = np.ascontiguousarray(X[:, -1], dtype=np.float32)
    m = np.ascontiguousarray(X[:, iM + CI], dtype=np.float32)
    ok = np.isfinite(f) & np.isfinite(m)
    if int(ok.sum()) < 2:
        return out
    key = ((f[ok].view(np.uint32).astype(np.uint64) << np.uint64(32))
           | m[ok].view(np.uint32).astype(np.uint64))
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    for c in range(2):
        s = np.bincount(inv, weights=out[ok, c].astype(np.float64), minlength=len(cnt))
        out[ok, c] = (s / cnt)[inv].astype(np.float32)
    return _nz(out)


def _axis_project(m, w):
    """Projection of the vectors w (n, 2) onto the axis of m (n, 2):
    m (m . w) / (|m|^2 + AXIS_E^2), float32 (n, 2). Even in m (an unoriented
    axis), rotation-equivariant, and zero where m is zero."""
    m = np.asarray(m, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    k = (m * w).sum(axis=1) / ((m * m).sum(axis=1) + AXIS_E * AXIS_E)
    return _nz(m * k[:, None]).astype(np.float32)


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units, NOT yet latitude attenuated or gated:
      0 9x9 mean geostrophic velocity over the valid cells,
      1 wind, 2 wind*|wind|,
      3 mean current (ugos - ugosa over the inner 3x3, static per cell,
        linear-only),
      4 compressed vector 0, 5 compressed vector 3,
      6 centre-referencing correction of vector 0,
      7 per-cell mean wind (the mean of vector 1 over the rows of X sharing
        the radar cell; depends on the whole table X),
      8 vector 1 projected onto the axis of vector 3,
      9 vector 7 projected onto the axis of vector 3.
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
        out[i:j, :I_MWIND] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
            np.stack([gcu, gcv], axis=1),
            np.stack([mcu, mcv], axis=1),
            np.stack([du, dv], axis=1),
        ], axis=1)).astype(np.float32)
    out[:, I_MWIND] = _cell_mean_wind(X, out[:, I_WIND])
    # Along-axis wind response: the raw (ungated, unattenuated) mean current
    # supplies the axis only.
    out[:, I_AWIND] = _axis_project(out[:, I_MEAN], out[:, I_WIND])
    out[:, I_AMWIND] = _axis_project(out[:, I_MEAN], out[:, I_MWIND])
    return out, q, cen


def _cells(X, idx=None, f0=0.0, sx=1.0, sy=1.0):
    """Per-cell fields for the CNN: C (n, 3, 81) = (ugos, vgos, ssha) with
    invalid cells zeroed and the velocities latitude-attenuated by w(f; f0),
    M (n, 81) validity (all three finite). Both are flipped to the canonical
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


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j, in the K_LIN order:
    its g9 copy, wind, wind|wind|, its mean-current copy, its compressed-g9
    copy, its compressed-mean-current copy, its centre-correction copy, the
    per-cell mean wind, the along-axis wind, the along-axis mean wind. The
    extended basis is [g9 x n_cand, wind, wind|wind|, mean x n_cand,
    c(g9) x n_cand, c(mean) x n_cand, d x n_cand, mean wind, along-axis
    wind, along-axis mean wind]."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j,
            2 * n_cand + 2 + j, 3 * n_cand + 2 + j, 4 * n_cand + 2 + j,
            5 * n_cand + 2, 5 * n_cand + 3, 5 * n_cand + 4]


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
    [0, 1]^K, warm-started at s. Coordinates with a vanishing diagonal are
    left where they are."""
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
    over held-out blocks (gen021_01). For each latitude block g the ridge
    gains c_g are fitted on the other blocks; with
    e_g(s) = ((s*c_g)' G_g (s*c_g) - 2 (s*c_g)' r_g) / yy_g  (held-out
    weighted error relative to predicting zero), the multipliers
    s in [0, 1]^K_LIN (s_k scales both gains of vector k) minimise
    (1 - RHO_S) * sum_g u_g e_g + RHO_S * max_g e_g,  u_g = yy_g / sum yy.
    Exponentiated gradient on the adversary's block distribution, projected
    coordinate descent inside. Returns ones when the blocks are too few, and
    the summed-error solution when the adversarial one cannot be formed."""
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

    # Summed held-out error (the gen005_00 objective): the fallback.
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
        # Explained fraction of each held-out block (= -e_g).
        f = 2.0 * (bs @ s) - np.einsum("i,gij,j->g", s, As, s)
        if not np.isfinite(f).all():
            return s_mean
        q = np.where(adv, q * np.exp(-DRO_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    s = solve_w((1.0 - RHO_S) * u + RHO_S * q_avg / SHRINK_DRO_ITERS, s, SHRINK_SWEEPS)
    return s if np.isfinite(s).all() else s_mean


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
        # Row vectors 1 and 2 are wind and wind|wind|.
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
    # Extended basis for the f0 search: per F0_GRID entry one latitude-
    # attenuated copy of each SWOT vector (g9, mean current, their compressed
    # companions and the centre-referencing correction), plus wind,
    # wind|wind|, the per-cell mean wind and the two along-axis wind vectors
    # once.
    Vr, q_tr, cen_tr = _lin_vectors(X_train)
    # Edge of the training support in valid-cell fraction, and the gate on
    # the SWOT-derived vectors (gen008_03). Companions are compressed first,
    # then gated and attenuated. The along-axis wind vectors were built from
    # the raw mean current inside _lin_vectors and are not gated.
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
         np.stack([Vr[:, 6] * w for w in fws], axis=1),
         Vr[:, I_MWIND:]], axis=1)
    del Vr, f_col, fws
    kx = V.shape[1]
    # One global scale per vector (per-component scaling would break
    # equivariance). Per-vector loop keeps the float64 temporaries small.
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

    # Latitude attenuation of every SWOT-derived vector: the 25-degree prior
    # unless leave-one-latitude-block-out rejects it, then reduce everything
    # to the chosen ten-vector basis.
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
    # Per-vector shrinkage measured on held-out latitude blocks (gen005_00,
    # half-adversarial over blocks, gen021_01), applied to both gains
    # (a_k, b_k) of each row vector; this is what can switch off a vector
    # (the mean wind and the along-axis wind vectors included) whose gain
    # does not carry to a coast it was not fitted on.
    shrink = _cv_shrink(band_stats, nb)
    c = np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink])
    c = _nz(c).astype(np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    del band_stats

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

    C_s, M_s = _cells(X_train, sub, f0, sx, sy)
    C_v, M_v = _cells(X_train, vsub, f0, sx, sy)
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

    # Row vectors of the whole test table at once (about 80 bytes per row):
    # the per-cell mean wind needs every test row of a cell, not one chunk.
    V_te, q_te, _ = _lin_vectors(X_test)
    s_te = _gate(q_te, q_hi)
    # Gate and latitude attenuation on every SWOT-derived vector, companions
    # and centre correction included (same order as in training).
    w_te = s_te * _fw(X_test[:, -1], f0)
    for k in SWOT_VECS:
        V_te[:, k] *= w_te[:, None]
    V_te /= vscale[None, :, None]
    del q_te, w_te

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Vl = V_te[i:i + step]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            Cc, Mc = _cells(X_test[i:i + step], None, f0, sx, sy)
            # The CNN correction is SWOT-derived too: gate it.
            pred = pred + alpha * s_te[i:i + step, None] * (
                _predict_nets(keep, Cc, Mc, Vl, device) - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
