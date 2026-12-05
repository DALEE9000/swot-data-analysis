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

GATED MIXTURE OF LINEAR EXPERTS OVER FLOW REGIMES (gen009_00):

    (u, v) = mc + sum_k (a_k(z) + b_k(z) J) D_k,
    a(z) = pi(z) @ A,  b(z) = pi(z) @ B,  pi = softmax(MLP(z)),

  * D (K_DYN = 6 row vectors): 3x3 mean geostrophic velocity, wind,
    wind * |wind|, the 9x9 mean geostrophic velocity (large-scale flow), and
    (THIS GENERATION) the geostrophic velocity and the wind projected onto
    the mean-current axis. J rotates by +90 degrees, so (a, b) is a complex
    gain: scale + turning.
  * A, B (N_EXP x K_DYN): one complex-gain set per expert, all initialised at
    the robust linear gains (zero on g9 and on the projected vectors), so
    training starts exactly at the linear model whatever the gate says.
  * z: rotation-INVARIANT regime scalars only: |g3|, |wind|, |g9|, |g3 - g9|,
    cos / sin of the angle between g3 and wind and between g3 and g9,
    vorticity (signed by f: cyclonic positive), divergence and strain rate
    from half-window differences of the geostrophic field, ssha roughness
    (std over the window), valid-cell fraction. No latitude, no location, no
    absolute direction.
  * mc: the mean-current term of the linear model, fixed gains (static per
    cell, so it stays linear-only as in gen002_02).

MEAN-CURRENT-AXIS PROJECTED VECTORS (this generation's one change). On the
held-out coasts the component along the coast scores well and the component
across it does not (uswc u 0.07 / v 0.40, eu_norway u 0.35 / v 0.02): an
isotropic complex gain cannot treat the two differently. The mean current m
(ugos - ugosa, 3x3 mean, static per cell) follows the isobaths, so

    P(a) = (a . m) m / (|m|^2 + POL_M0^2)

is the part of a along the local shelf axis. P(g3) and P(wind) join the
bank: the experts can give alongshore geostrophy and alongshore wind their
own gain and turning (a coastal jet answers alongshore wind without Ekman
turning). P is invariant to the sign of m, rotation-equivariant (a and m
turn together), fades to zero where the mean current is weak, and uses the
static field as an axis only: its amplitude never enters, so there is
nothing to key location on. A crude ridge check on the eu_to_us data raised
mean-region R^2 from -0.118 to -0.105 (EU -> US) and pooled R^2 from
0.199 / 0.166 to 0.209 / 0.194 (US -> EU).

Measured and left alone: the Gulf of Alaska rows of mid_to_edge are 108 rows
at one site (54.2 N) whose radar mean (-0.066, +0.151 m/s) exceeds its
standard deviation and opposes the mean-current input; the bias alone costs
about 1.1 R^2 per component, so about -1 is the ceiling for any amplitude
gate.

Properties: exactly equivariant under ANY rotation by construction (no
augmentation, no four-rotation averaging); cheap enough to train on every
training row rather than a subsample.

Reused plumbing, unchanged: group-R^2 entry weights (gen001_03), blocked
latitude validation (gen002_00), mean-current linear-only vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
latitude attenuation w(f) = f^2 / (f^2 + f0^2) chosen by leave-one-latitude-
block-out (gen004_00), per-vector CV shrinkage (gen005_00), sparse-stencil
support gate on every SWOT-derived term (gen008_03), alpha shrinkage of the
correction toward the linear model on the held-out latitude block.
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
K_DYN = 6                  # mixture bank: g3, wind, wind|wind|, g9, P(g3), P(wind)
POL_M0 = 0.3               # mean-current speed (unit-RMS scaled) below which the axis fades
N_EXP = 4                  # experts
N_Z = 13                   # invariant regime scalars
FEAT_CLIP = 5.0            # clip on standardised gate inputs (out-of-range coasts)
N_VAL = 1_000_000          # validation rows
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
    """Raw matrix -> (V, q, cen, G9, S).
    V (n, K_LIN, 2): row vectors in physical units: 3x3 mean geostrophic
    velocity (9x9 mean when the 3x3 is empty; NOT yet latitude attenuated or
    gated), wind, wind*|wind|, mean current (ugos - ugosa, static per cell,
    linear-only).
    q (n,) float32: fraction of the 81 stencil cells with finite ugos, vgos
    and ssha. cen (n,) bool: the centre ssha is finite.
    G9 (n, 2): 9x9 mean geostrophic velocity.
    S (n, 5): half-window differences in raw index directions
    (dU/dx, dU/dy, dV/dx, dV/dy: mean of the high-index four rows / columns
    minus the low-index four), and the ssha std over the window."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_LIN, 2), dtype=np.float32)
    q = np.zeros(n, dtype=np.float32)
    cen = np.zeros(n, dtype=bool)
    G9 = np.zeros((n, 2), dtype=np.float32)
    S = np.zeros((n, 5), dtype=np.float32)
    lo, hi = slice(0, KF // 2), slice(KF // 2 + 1, KF)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        m = j - i
        U, Vv = X[i:j, iU:iU + NC], X[i:j, iV:iV + NC]
        H = X[i:j, iH:iH + NC]
        Hh = np.isfinite(H)
        q[i:j] = (np.isfinite(U) & np.isfinite(Vv) & Hh).mean(axis=1)
        cen[i:j] = Hh[:, CI]
        U3, V3 = U[:, I3], Vv[:, I3]
        Ur, Vr = U.reshape(m, KF, KF), Vv.reshape(m, KF, KF)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u9, v9 = np.nanmean(U, axis=1), np.nanmean(Vv, axis=1)
            u3, v3 = np.nanmean(U3, axis=1), np.nanmean(V3, axis=1)
            wu = np.nanmean(X[i:j, iWU:iWU + NC][:, I3], axis=1)
            wv = np.nanmean(X[i:j, iWV:iWV + NC][:, I3], axis=1)
            mu = np.nanmean(U3 - X[i:j, iUA:iUA + NC][:, I3], axis=1)
            mv = np.nanmean(V3 - X[i:j, iVA:iVA + NC][:, I3], axis=1)
            S[i:j, 0] = _nz(np.nanmean(Ur[:, :, hi], axis=(1, 2))
                            - np.nanmean(Ur[:, :, lo], axis=(1, 2)))
            S[i:j, 1] = _nz(np.nanmean(Ur[:, hi, :], axis=(1, 2))
                            - np.nanmean(Ur[:, lo, :], axis=(1, 2)))
            S[i:j, 2] = _nz(np.nanmean(Vr[:, :, hi], axis=(1, 2))
                            - np.nanmean(Vr[:, :, lo], axis=(1, 2)))
            S[i:j, 3] = _nz(np.nanmean(Vr[:, hi, :], axis=(1, 2))
                            - np.nanmean(Vr[:, lo, :], axis=(1, 2)))
            S[i:j, 4] = _nz(np.nanstd(H, axis=1))
        G9[i:j, 0], G9[i:j, 1] = _nz(u9), _nz(v9)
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
    return out, q, cen, G9, S


def _invariants(V, G9, S, q, f_col, sx, sy):
    """Rotation-invariant regime scalars (n, N_Z) float32 from the scaled,
    gated, attenuated row vectors V (n, K_LIN, 2), the 9x9 mean geostrophic
    vector G9 (n, 2) and the half-window differences S (n, 5)."""
    eps = 1e-3
    g, w = V[:, 0].astype(np.float32), V[:, 1].astype(np.float32)
    sg = np.hypot(g[:, 0], g[:, 1])
    sw = np.hypot(w[:, 0], w[:, 1])
    s9 = np.hypot(G9[:, 0], G9[:, 1])
    d = g - G9
    sd = np.hypot(d[:, 0], d[:, 1])
    ngw = sg * sw + eps
    ng9 = sg * s9 + eps
    sgnf = np.sign(_nz(np.asarray(f_col, dtype=np.float32)))
    sgnf[sgnf == 0] = 1.0
    dux, duy = sx * S[:, 0], sy * S[:, 1]
    dvx, dvy = sx * S[:, 2], sy * S[:, 3]
    Z = np.stack([
        sg, sw, s9, sd,
        (g[:, 0] * w[:, 0] + g[:, 1] * w[:, 1]) / ngw,
        (g[:, 0] * w[:, 1] - g[:, 1] * w[:, 0]) / ngw,
        (g[:, 0] * G9[:, 0] + g[:, 1] * G9[:, 1]) / ng9,
        (g[:, 0] * G9[:, 1] - g[:, 1] * G9[:, 0]) / ng9,
        (dvx - duy) * sgnf,                       # vorticity, cyclonic positive
        dux + dvy,                                # divergence
        np.hypot(dux - dvy, dvx + duy),           # strain rate
        S[:, 4],                                  # ssha roughness
        np.asarray(q, dtype=np.float32),          # valid-cell fraction
    ], axis=1)
    return _nz(Z).astype(np.float32)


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


def _axis_project(a, m):
    """Part of the vectors a (n, 2) along the mean-current axis m (n, 2):
    (a . m) m / (|m|^2 + POL_M0^2). Sign-free in m, rotation-equivariant,
    zero where the mean current is weak."""
    den = (m * m).sum(axis=1, keepdims=True) + POL_M0 * POL_M0
    return (a * m).sum(axis=1, keepdims=True) * m / den


class GainMixture(nn.Module):
    """Gated mixture of complex-gain experts. The gate sees invariant regime
    scalars only; every expert starts at the linear gains (a0, b0), so the
    initial predictor is the linear model for any gate output."""

    def __init__(self, a0, b0, hidden=32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(N_Z, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, N_EXP))
        a0 = torch.as_tensor(a0, dtype=torch.float32).view(1, K_DYN)
        b0 = torch.as_tensor(b0, dtype=torch.float32).view(1, K_DYN)
        self.A = nn.Parameter(a0.repeat(N_EXP, 1))
        self.B = nn.Parameter(b0.repeat(N_EXP, 1))

    def forward(self, Z, D):
        pi = torch.softmax(self.gate(Z), dim=1)
        pu, pv = _combine(pi @ self.A, pi @ self.B, D)
        return torch.stack([pu, pv], dim=1)


def _forward_mean(nets, z, d):
    acc = nets[0](z, d)
    for net in nets[1:]:
        acc = acc + net(z, d)
    return acc / len(nets)


def _val_mse(net, data_v, device, bs=65536):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    Z_v, D_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(Z_v), bs):
            p = net(Z_v[i:i + bs].to(device), D_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, make_net, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    Z_t, D_t, Y_t, W_t = data_t
    net = make_net().to(device)
    opt = torch.optim.AdamW([
        {"params": net.gate.parameters(), "weight_decay": 1e-4},
        {"params": [net.A, net.B], "weight_decay": 0.0}], lr=2e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 16384, 6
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
            pred = net(Z_t[idx].to(device), D_t[idx].to(device))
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


def _predict_nets(nets, Z, D, device, bs=65536):
    """Mean member prediction (normalised target units, without the
    mean-current term), numpy (n, 2)."""
    out = np.zeros((len(Z), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            z = torch.as_tensor(Z[i:i + bs]).to(device)
            d = torch.as_tensor(D[i:i + bs]).to(device)
            out[i:i + bs] = _forward_mean(nets, z, d).cpu().numpy()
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

    # ---- linear model on every training row (parent plumbing) --------------
    V4, q_tr, cen_tr, G9, S = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    # Every SWOT-derived quantity is gated below the training support.
    V4[:, 0] *= s_tr[:, None]
    V4[:, 3] *= s_tr[:, None]
    G9 *= s_tr[:, None]
    S[:, :4] *= s_tr[:, None]
    del cen_tr, s_tr
    n_cand = len(F0_GRID)
    V = np.concatenate(
        [np.stack([V4[:, 0] * _fw(f_col, f0)[:, None] for f0 in F0_GRID], axis=1),
         V4[:, 1:]], axis=1)
    del V4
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

    # Initial expert gains on the bank (g3, wind, wind|wind|, g9, P(g3),
    # P(wind)): the linear gains, zero on g9 and on the projected vectors.
    a0 = np.zeros(K_DYN, dtype=np.float32)
    b0 = np.zeros(K_DYN, dtype=np.float32)
    a0[:3], b0[:3] = c_a[:3], c_b[:3]

    def _mc(Vn):
        """Fixed mean-current term of the linear model, (n, 2)."""
        pu, pv = _combine(c_a[None, 3:4], c_b[None, 3:4], Vn[:, 3:4])
        return np.stack([pu, pv], axis=1).astype(np.float32)

    def _dyn(Vn, G9n):
        """Dynamic vector bank (n, K_DYN, 2). This generation: the last two
        vectors are g3 and wind projected onto the mean-current axis."""
        m = Vn[:, 3]
        return _nz(np.concatenate([
            Vn[:, :3], G9n[:, None, :],
            _axis_project(Vn[:, 0], m)[:, None, :],
            _axis_project(Vn[:, 1], m)[:, None, :]], axis=1)).astype(np.float32)

    def _lin_dyn(D):
        pu, pv = _combine(a0[None, :], b0[None, :], D)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    def _prep_extra(G9x, Sx, f_x):
        """Latitude attenuation and scaling of the extra SWOT quantities
        (already gated), in place."""
        if f0 > 0:
            w = _fw(f_x, f0)[:, None]
            G9x *= w
            Sx[:, :4] *= w
        G9x /= vscale[0]
        Sx[:, :4] /= vscale[0]

    # ---- regime invariants and mixture training data (every row) -----------
    _prep_extra(G9, S, f_col)
    Z = _invariants(V, G9, S, q_tr, f_col, sx, sy)
    del S, q_tr, f_col
    zmu = Z[train_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    zsd = Z[train_idx].std(axis=0, dtype=np.float64).astype(np.float32)
    zsd = np.where(np.isfinite(zsd) & (zsd > 1e-6), zsd, 1.0).astype(np.float32)
    zmu = _nz(zmu).astype(np.float32)
    Z -= zmu[None, :]
    Z /= zsd[None, :]
    np.clip(Z, -FEAT_CLIP, FEAT_CLIP, out=Z)

    D = _dyn(V, G9)
    Yr = Ys - _mc(V)                                   # mixture target
    del V, G9, Ys

    vsub = val_idx if len(val_idx) <= N_VAL else np.sort(
        rng.choice(val_idx, size=N_VAL, replace=False))

    W_t = WM[train_idx].astype(np.float64)
    if band_fac is not None:
        # Train under the same band mixture the robust gains were fitted with.
        fac = np.full(nb, float(np.mean(list(band_fac.values()))), dtype=np.float64)
        for b, v in band_fac.items():
            fac[b] = v
        valid = W_t > 0
        Wd = W_t * fac[band_rank[train_idx]][:, None]
        tot = float(valid.sum())
        if tot > 0 and Wd.sum() > 0:
            Wd /= Wd.sum() / tot
            Wd = np.where(valid, np.clip(Wd, W_DRO_CLIP[0], W_DRO_CLIP[1]), 0.0)
            Wd /= Wd.sum() / tot
            W_t = _nz(Wd)
    W_t = W_t.astype(np.float32)

    data_t = [torch.from_numpy(a) for a in (Z[train_idx], D[train_idx], Yr[train_idx], W_t)]
    data_v = [torch.from_numpy(a) for a in (Z[vsub], D[vsub], Yr[vsub], WM[vsub])]
    del Z, D, Yr, WM, W_t

    if device.type == "cuda":
        try:
            data_t = [a.to(device) for a in data_t]
            data_v = [a.to(device) for a in data_v]
        except RuntimeError:
            data_t = [a.cpu() for a in data_t]
            data_v = [a.cpu() for a in data_v]
            torch.cuda.empty_cache()

    def make_net():
        return GainMixture(a0, b0)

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

    # Shrink the mixture's departure from the linear model on the held-out
    # latitude block (one shared alpha keeps equivariance).
    alpha = 0.0
    Z_v, D_v, Y_v, W_v = data_v
    if keep and len(Z_v) > 0:
        lin_v = _lin_dyn(D_v.cpu().numpy())
        r = (_predict_nets(keep, Z_v, D_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del data_t, data_v, Z_v, D_v, Y_v, W_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        f_c = Xc[:, -1]
        Vl, q_c, _, G9c, Sc = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        Vl[:, 0] *= s_c[:, None]
        Vl[:, 3] *= s_c[:, None]
        G9c *= s_c[:, None]
        Sc[:, :4] *= s_c[:, None]
        if f0 > 0:
            Vl[:, 0] *= _fw(f_c, f0)[:, None]
        Vl /= vscale[None, :, None]
        _prep_extra(G9c, Sc, f_c)
        Dc = _dyn(Vl, G9c)
        lin = _lin_dyn(Dc)
        pred = _mc(Vl) + lin
        if keep and alpha > 0.0:
            Zc = _invariants(Vl, G9c, Sc, q_c, f_c, sx, sy)
            Zc = np.clip((Zc - zmu[None, :]) / zsd[None, :], -FEAT_CLIP, FEAT_CLIP)
            # The mixture's departure from the linear model is SWOT-conditioned: gate it.
            pred = pred + alpha * s_c[:, None] * (
                _predict_nets(keep, Zc.astype(np.float32), Dc, device) - lin)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
