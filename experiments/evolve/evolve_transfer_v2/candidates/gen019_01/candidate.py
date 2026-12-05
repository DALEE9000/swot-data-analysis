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

CONDITIONING OF THE SWOT-DERIVED VECTORS (this generation's one change,
grafted from the gen008_03 / gen011_03 / gen012_02 lineage). The mixture
below is unchanged; what changes is how the two SWOT-derived linear vectors
(3x3 geostrophy and mean current) are prepared before any gain is fitted:

  * Sparse-stencil support gate (gen008_03). Both vectors are multiplied by

        s(q) = clip((q - GATE_LO * q_hi) / (q_hi - GATE_LO * q_hi), 0, 1),

    q the fraction of the 81 stencil cells with valid ugos, vgos and ssha,
    q_hi the GATE_Q quantile of q over the centre-valid training rows
    (capped at GATE_MAX so a row with half its stencil is never gated). At
    test time the same gate multiplies the mixture's gain modulation. The
    wind terms (ERA5, always valid) are untouched.
  * The mean current shares the latitude attenuation (gen012_02): every f0
    candidate carries its own attenuated copy of BOTH vectors,
    w(f) = f^2 / (f^2 + f0^2).
  * Attenuation as a prior (gen011_03): the candidate order is 25, 40, 15
    degrees, none, and F0_TOL is 0.004, so f0 = 25 degrees is kept unless
    another value beats it by more than the tolerance on
    leave-one-latitude-block-out error; it is also the fallback when the
    blocks are too few to search.

GAIN-SCHEDULED MIXTURE OF EXPERTS (gen006_00). The predictor has no additive
residual and no image network. It is

    (u, v) = sum_k (a_k(s) + b_k(s) J) V_k ,     J (x, y) = (-y, x)

  * V_k: equivariant physical vectors. Four from the linear model (3x3 mean
    geostrophic velocity, wind, wind * |wind|, mean current) and three from
    the 9x9 stencil in canonical orientation: 9x9 mean geostrophic velocity,
    ssha gradient and kinetic-energy gradient (masked least-squares plane
    fits).
  * s: rotation-invariant scalars only: valid fraction, vorticity,
    divergence, strain, ssha roughness, |grad ssha|, 9x9 speed, velocity
    spread in the window, 3x3 speed, wind speed, cos/sin of the wind-to-flow
    angle, cos/sin of the ssha-gradient-to-flow angle. No location, no
    Coriolis parameter, no static field.
  * gains: (a, b)(s) = c_linear + sum_m pi_m(s) * GAIN_BOUND * tanh(D_m),
    pi = softmax(gate MLP(s)) over N_EXP flow-regime experts, D_m a learnable
    gain table per expert, zero-initialised (training starts exactly at the
    linear model). The mean-current gain is not modulated (static vector).

  The output is a bounded scaling and turning of physical vectors, so the
  model cannot learn a free offset and is exactly rotation-equivariant by
  construction (no augmentation, no rotation averaging).

Reused plumbing, unchanged: group-R^2 entry weights (gen001_03), blocked
latitude validation (gen002_00), mean-current vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
cross-validated per-vector shrinkage (gen005_00), alpha shrinkage of the
non-linear part on the held-out latitude block.

MEMORY: the linear model uses every training row (the extended candidate
basis is 10 vectors x 2 float32 = 80 bytes per row); the mixture trains on a
uniform subsample of N_SUB rows stored as about 30 floats per row (the
stencil is reduced to scalars and vectors in chunks of 100 000 rows).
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
SWOT_VECS = [0, 3]         # SWOT-derived linear vectors: gated and latitude attenuated
N_EXTRA = 3                # extra gated vectors: 9x9 mean flow, grad ssha, grad KE
K_ALL = K_LIN + N_EXTRA
N_S = 14                   # rotation-invariant gate scalars
N_EXP = 6                  # flow-regime experts
GAIN_BOUND = 1.0           # max |gain change| per expert (unit-RMS vectors and target)
FEAT_CLIP = 5.0            # clip on normalised inputs (out-of-range coasts)
N_SUB = 1_500_000          # training rows of the mixture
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
# Candidate half-attenuation Coriolis values (f_1e4 units), in order of
# preference: 25 deg is the prior and comes first, then 40 deg, 15 deg, and
# no attenuation (0.0) last. Each applies to every SWOT-derived vector.
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004             # keep the earliest candidate within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
GATE_Q = 0.01              # training quantile of the valid-cell fraction = edge of support
GATE_LO = 0.75             # gate reaches zero at this fraction of the support edge
GATE_MAX = 0.5             # never gate a row with more than this valid-cell fraction
GATE_MIN_ROWS = 1000       # fewer centre-valid training rows: gate off

# Canonical cell coordinates (grid units): row index = north, column = east.
_GY, _GX = np.divmod(np.arange(NC), KF)
_GX = (_GX - KF // 2).astype(np.float32)
_GY = (_GY - KF // 2).astype(np.float32)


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


def _gate(q, q_hi):
    """Sparse-stencil support gate (gen008_03), float32 (n,): 0 at
    q <= GATE_LO * q_hi, 1 at q >= q_hi, linear between. q_hi <= 0 or a
    non-finite q gives 1 (gate off)."""
    if not (q_hi > 0):
        return np.ones(len(q), dtype=np.float32)
    lo = GATE_LO * q_hi
    s = np.clip((np.asarray(q, dtype=np.float64) - lo) / max(q_hi - lo, 1e-6), 0.0, 1.0)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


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
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units, NOT yet latitude attenuated or gated: 3x3 mean geostrophic
    velocity (9x9 mean when the 3x3 is empty), wind, wind*|wind|, mean
    current (ugos - ugosa, static per cell).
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


def _unit(a):
    """Unit vectors of (n, 2); a zero vector stays zero."""
    return a / np.maximum(np.sqrt((a * a).sum(-1, keepdims=True)), 1e-12)


def _stencil_feats(C, M, Vn):
    """Canonical cells -> (S raw scalars (n, N_S), E raw extra vectors
    (n, N_EXTRA, 2)). Gradients are masked least-squares plane fits over the
    valid cells (x east, y north, grid units); they are zero when fewer than
    six cells are valid or the valid cells are collinear. Vn holds the
    normalised linear vectors of the same rows (3x3 flow and wind)."""
    U, Vv, H = C[:, 0], C[:, 1], C[:, 2]
    cnt_raw = M.sum(1)
    cnt = np.maximum(cnt_raw, 1.0)
    dx = (_GX[None, :] - ((M @ _GX) / cnt)[:, None]) * M
    dy = (_GY[None, :] - ((M @ _GY) / cnt)[:, None]) * M
    sxx, sxy, syy = (dx * dx).sum(1), (dx * dy).sum(1), (dy * dy).sum(1)
    det = sxx * syy - sxy * sxy
    ok = (cnt_raw >= 6) & (det > 1.0)
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)

    def grad(Q):
        # sum(dx) = 0 over the valid cells, so the field mean drops out.
        sxq, syq = (dx * Q).sum(1), (dy * Q).sum(1)
        return (syy * sxq - sxy * syq) * inv, (sxx * syq - sxy * sxq) * inv

    ux, uy = grad(U)
    vx, vy = grad(Vv)
    hx, hy = grad(H)
    kx, ky = grad(0.5 * (U * U + Vv * Vv))
    um, vm, hm = U.sum(1) / cnt, Vv.sum(1) / cnt, H.sum(1) / cnt
    hstd = np.sqrt(np.maximum((H * H).sum(1) / cnt - hm * hm, 0.0))
    vstd = np.sqrt(np.maximum((U * U + Vv * Vv).sum(1) / cnt - um * um - vm * vm, 0.0))
    gh = np.stack([hx, hy], axis=1)
    g3, wind = Vn[:, 0], Vn[:, 1]
    e3, ew, eh = _unit(g3), _unit(wind), _unit(gh)
    S = np.stack([
        cnt_raw / NC,
        vx - uy,                                           # vorticity
        ux + vy,                                           # divergence
        np.sqrt((ux - vy) ** 2 + (vx + uy) ** 2),          # strain
        hstd,
        np.sqrt(hx * hx + hy * hy),
        np.sqrt(um * um + vm * vm),
        vstd,
        np.sqrt((g3 * g3).sum(-1)),
        np.sqrt((wind * wind).sum(-1)),
        (ew * e3).sum(-1),                                 # cos(wind, flow)
        ew[:, 0] * e3[:, 1] - ew[:, 1] * e3[:, 0],         # sin(wind, flow)
        (eh * e3).sum(-1),                                 # cos(grad ssha, flow)
        eh[:, 0] * e3[:, 1] - eh[:, 1] * e3[:, 0],         # sin(grad ssha, flow)
    ], axis=1)
    E = np.stack([np.stack([um, vm], axis=1), gh, np.stack([kx, ky], axis=1)], axis=1)
    return _nz(S).astype(np.float32), _nz(E).astype(np.float32)


def _moe_inputs(X, idx, Vn, f0, sx, sy, chunk=100_000):
    """Raw scalars and extra vectors for rows idx of X (all rows if None);
    Vn are the normalised linear vectors of those rows, in the same order."""
    n = len(X) if idx is None else len(idx)
    S = np.zeros((n, N_S), dtype=np.float32)
    E = np.zeros((n, N_EXTRA, 2), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        if idx is None:
            C, M = _cells(X[i:j], None, f0, sx, sy)
        else:
            C, M = _cells(X, idx[i:j], f0, sx, sy)
        S[i:j], E[i:j] = _stencil_feats(C, M, Vn[i:j])
    return S, E


def _norm_inputs(S, E, mu, sd, es):
    """Standardise and clip the scalars; scale the extra vectors to unit RMS
    norm and clip their norm radially (keeps rotation equivariance)."""
    S = np.clip((S - mu[None, :]) / sd[None, :], -FEAT_CLIP, FEAT_CLIP)
    E = E / es[None, :, None]
    nrm = np.sqrt((E * E).sum(-1, keepdims=True))
    E = E * np.minimum(1.0, FEAT_CLIP / np.maximum(nrm, 1e-12))
    return _nz(S).astype(np.float32), _nz(E).astype(np.float32)


def _combine(a, b, V):
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x). Works for torch
    tensors and numpy arrays; a, b broadcast against (n, K)."""
    vx, vy = V[..., 0], V[..., 1]
    pu = (a * vx - b * vy).sum(-1)
    pv = (a * vy + b * vx).sum(-1)
    return pu, pv


def _gram(V, Y, WM, idx, chunk=200_000):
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
    its g3 copy, wind, wind|wind|, its mean-current copy. The extended basis
    is [g3 x n_cand, wind, wind|wind|, mean x n_cand]."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model on the extended basis. Returns the earliest
    candidate within F0_TOL of the best (the 25-degree prior first), and 0
    (the prior) whenever the blocks are too few to search."""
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


class GainMoE(nn.Module):
    """Gated mixture of gain tables. Output = sum_k (a_k + b_k J) V_k with
    (a, b) = linear gains + sum_m pi_m(s) * GAIN_BOUND * tanh(D_m). D is
    zero-initialised (start = linear model); the mean-current gain (index 3)
    is never modulated."""

    def __init__(self, c_a, c_b, hidden=64, dropout=0.05):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(N_S, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, N_EXP))
        self.D = nn.Parameter(torch.zeros(N_EXP, 2 * K_ALL))
        base_a = torch.zeros(1, K_ALL)
        base_b = torch.zeros(1, K_ALL)
        base_a[0, :K_LIN] = torch.as_tensor(c_a, dtype=torch.float32)
        base_b[0, :K_LIN] = torch.as_tensor(c_b, dtype=torch.float32)
        mod = torch.ones(1, K_ALL)
        mod[0, 3] = 0.0
        self.register_buffer("base_a", base_a)
        self.register_buffer("base_b", base_b)
        self.register_buffer("mod", mod)

    def forward(self, S, V):
        pi = torch.softmax(self.gate(S), dim=-1)
        d = pi @ (GAIN_BOUND * torch.tanh(self.D))
        a = self.base_a + d[:, :K_ALL] * self.mod
        b = self.base_b + d[:, K_ALL:] * self.mod
        pu, pv = _combine(a, b, V)
        return torch.stack([pu, pv], dim=1)


def _val_mse(net, data_v, device, bs=65536):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    S_v, V_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(S_v), bs):
            p = net(S_v[i:i + bs].to(device), V_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, make_net, data_t, data_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    S_t, V_t, Y_t, W_t = data_t
    net = make_net().to(device)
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
            y, w = Y_t[idx].to(device), W_t[idx].to(device)
            pred = net(S_t[idx].to(device), V_t[idx].to(device))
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


def _predict_nets(nets, S, V, device, bs=65536):
    """Mean member prediction (normalised target units), numpy (n, 2)."""
    out = np.zeros((len(S), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(S), bs):
            s = torch.as_tensor(S[i:i + bs]).to(device)
            v = torch.as_tensor(V[i:i + bs]).to(device)
            acc = torch.zeros((len(s), 2), device=device)
            for net in nets:
                acc = acc + net(s, v)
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
    V4, q_tr, cen_tr = _lin_vectors(X_train)
    # Edge of the training support in valid-cell fraction, and the gate on
    # the SWOT-derived vectors (gen008_03).
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    for k in SWOT_VECS:
        V4[:, k] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr
    # Extended basis for the f0 search: per F0_GRID entry one latitude-
    # attenuated copy of the 3x3 geostrophic vector and of the mean current
    # (gen012_02), plus wind and wind|wind| once.
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([V4[:, 0] * w for w in fws], axis=1),
         V4[:, 1:3],
         np.stack([V4[:, 3] * w for w in fws], axis=1)], axis=1)
    del V4, f_col, fws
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
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            band_stats[b] = st
    del rows_sorted

    # Latitude attenuation of both SWOT-derived vectors: the 25-degree prior
    # unless leave-one-latitude-block-out rejects it (gen011_03), then reduce
    # everything to the chosen four-vector basis.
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
    # Per-vector shrinkage measured on held-out latitude blocks (gen005_00).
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
    S_s, E_s = _moe_inputs(X_train, sub, V_s, f0, sx, sy)
    S_v, E_v = _moe_inputs(X_train, vsub, V_v, f0, sx, sy)
    mu = S_s.mean(axis=0, dtype=np.float64)
    sd = S_s.std(axis=0, dtype=np.float64)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
    sd = sd.astype(np.float32)
    es = np.sqrt((E_s.astype(np.float64) ** 2).sum(-1).mean(axis=0))
    es = np.where(np.isfinite(es) & (es > 1e-12), es, 1.0).astype(np.float32)
    S_s, E_s = _norm_inputs(S_s, E_s, mu, sd, es)
    S_v, E_v = _norm_inputs(S_v, E_v, mu, sd, es)

    data_t = [torch.from_numpy(a) for a in (
        S_s, np.concatenate([V_s, E_s], axis=1), Ys[sub], W_sub)]
    data_v = [torch.from_numpy(a) for a in (
        S_v, np.concatenate([V_v, E_v], axis=1), Ys[vsub], WM[vsub])]
    del S_s, E_s, S_v, E_v, V_s, V_v, V, WM, W_sub, Ys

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

    # Three seeds, equal slices of the wall clock that is left.
    M_ens = 3
    t_start = time.time()
    t_end = t0 + time_budget_s * 0.85
    members = []
    for m in range(M_ens):
        deadline = t_start + (t_end - t_start) * (m + 1) / M_ens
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

    # Shrink the gain modulation toward the linear model on the held-out
    # latitude block (one shared alpha keeps equivariance).
    alpha = 0.0
    S_v, A_v, Y_v, W_v = data_v
    if keep and len(S_v) > 0:
        lin_v = _linear(A_v[:, :K_LIN].cpu().numpy())
        r = (_predict_nets(keep, S_v, A_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del data_t, data_v, S_v, A_v, Y_v, W_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        # Gate and latitude attenuation on both SWOT-derived vectors (same
        # order as in training).
        w_c = s_c * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vl[:, k] *= w_c[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            Sc, Ec = _moe_inputs(Xc, None, Vl, f0, sx, sy)
            Sc, Ec = _norm_inputs(Sc, Ec, mu, sd, es)
            net_p = _predict_nets(keep, Sc, np.concatenate([Vl, Ec], axis=1), device)
            # The gain modulation is SWOT-derived too: gate it.
            pred = pred + alpha * s_c[:, None] * (net_p - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
