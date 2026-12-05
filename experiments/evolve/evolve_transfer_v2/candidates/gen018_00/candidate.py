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

WILDCARD (this generation): NO NETWORK. The stencil CNN of the gen004_02
lineage is replaced by a closed-form predictor with two new parts.

1. STEERABLE-MOMENT DICTIONARY. The complex-gain linear model (each row
   vector gets a gain a and a 90-degree-rotated gain b) is kept, but its
   basis grows from six to K_LIN = 11 rotation-equivariant row vectors. The
   new five are products of a vector with a rotation-invariant scalar, or
   of a spin-2 quantity with a conjugated vector, all from a least-squares
   plane fit of the geostrophic field over the valid cells of the 9x9
   stencil (velocity gradient tensor ux, uy, vx, vy per 2 km cell):

     6  tanh(Ro / RO_S) * g9        Ro = (vx - uy) / f, the Rossby number:
                                    cyclogeostrophic correction, the gain
                                    of geostrophy depends on the sign and
                                    size of the curvature (fast regime)
     7  B * conj(g9)                B the bounded complex strain
                                    ((ux - vy) + i (vx + uy)) / |f|
     8  g3 - g9                     centre 3x3 minus window mean geostrophy
     9  tanh(Ro / RO_S) * wind      Ekman response under effective
                                    f + zeta / 2
    10  wind|wind| / sqrt(|f|)      Ekman surface speed ~ tau / sqrt(f)

   Vectors 0-5 are the parent's (g9, wind, wind|wind|, mean current and the
   two square-root-compressed companions). All eleven go through the
   band-robust fit (gen003_01) and the cross-validated per-vector shrinkage
   (gen005_00), which can switch any of them off.

2. JACKKNIFE COMMITTEE WITH DISAGREEMENT SHRINKAGE. For every latitude
   block g a ridge fit c_{-g} is made without that block. Per row, the
   jackknife variance of the committee predictions,

       var = (G - 1) / G * sum_g |p_{-g} - mean_g p_{-g}|^2,

   measures how much the prediction depends on which coasts were trained
   on. The final prediction is

       p * |p|^2 / (|p|^2 + GAMMA * var),

   a scalar factor per row (rotation-equivariant), which shrinks the
   amplitude where the training-coast gains do not agree. GAMMA is chosen
   from GAMMAS by nested leave-one-latitude-block-out error (centre fit and
   committee both without the held-out block) and stays 0 unless shrinking
   beats no shrinking by GAMMA_TOL.

Kept from the lineage: axis-sign detection, sparse-stencil support gate
(gen008_03), latitude attenuation w(f) = f^2 / (f^2 + f0^2) of the
SWOT-derived vectors, here FIXED at the 25-degree prior (no search),
band-normalised (1 - R^2) weights. No validation split is needed, so every
training row enters the fit. No location or absolute orientation enters.

MEMORY: 11 vectors x 2 float32 = 88 bytes per training row.
"""
import math
import warnings

import numpy as np
import torch


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
KF = 9                     # stencil window stored in data.npz
NC = KF * KF
CI = NC // 2
_OFF = (KF - 3) // 2
I3 = [(_OFF + dy) * KF + (_OFF + dx) for dy in range(3) for dx in range(3)]
_DYC, _DXC = np.divmod(np.arange(NC), KF)
_DXC = (_DXC - KF // 2).astype(np.float32)   # column offset from the centre
_DYC = (_DYC - KF // 2).astype(np.float32)   # row offset from the centre
iH, iU, iV, iUA, iVA, iWU, iWV = (FEATURES.index(f) * NC for f in (
    "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered",
    "vgosa_filtered", "era5_u", "era5_v"))
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_LIN = 11
ATTEN_VECS = [0, 3, 4, 5, 6, 7, 8]   # SWOT-derived: gated and latitude attenuated
GATE_VECS = [9]                      # wind times a SWOT scalar: gated only
F0 = TWO_OMEGA_1E4 * math.sin(math.radians(25.0))   # half-attenuation f (prior)
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
RO_S = 0.1                 # Rossby-number scale of the tanh / strain squashing
F_MIN = 0.3                # floor on |f_1e4| in 1/f factors (about 12 degrees)
GRID_F = 0.2               # 2000 m cell x 1e-4: (m/s per cell) / (GRID_F f_1e4) = Ro
SXX_MIN = 30.0             # floor on the plane-fit normaliser (full stencil: 540)
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights
LAM_REL = 0.1              # ridge of the closed-form gains, relative to trace(G)/dim
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
GATE_Q = 0.01              # training quantile of the valid-cell fraction = edge of support
GATE_LO = 0.75             # gate reaches zero at this fraction of the support edge
GATE_MAX = 0.5             # never gate a row with more than this valid-cell fraction
GATE_MIN_ROWS = 1000       # fewer centre-valid training rows: gate off
GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
GAMMA_TOL = 0.002          # relative CV gain a nonzero GAMMA must show


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _fw(f_col, f0):
    """Latitude attenuation w = f^2 / (f^2 + f0^2), float32 (n,). A
    non-finite f gives 1 (no attenuation)."""
    f = np.asarray(f_col, dtype=np.float64)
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


def _bands(f_col):
    """(band_rank per row, row count per band): 2-degree latitude bands from
    the Coriolis column, ranked south to north."""
    s = np.clip(np.nan_to_num(np.asarray(f_col, dtype=np.float64), nan=0.0)
                / TWO_OMEGA_1E4, -1.0, 1.0)
    band = np.floor(np.degrees(np.arcsin(s)) / BAND_DEG).astype(np.int64)
    _, inv, counts = np.unique(band, return_inverse=True, return_counts=True)
    return inv.reshape(-1), counts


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
    (x, y) * (x^2 + y^2 + COMP_E^2)^(-1/4). Rotation-equivariant."""
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _vectors(X, sx, sy, chunk=100_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): the eleven row vectors of
    the module docstring in physical units, NOT yet latitude attenuated or
    gated. q (n,) float32: fraction of the 81 stencil cells with finite
    ugos, vgos and ssha. cen (n,) bool: the centre ssha is finite."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_LIN, 2), dtype=np.float32)
    q = np.zeros(n, dtype=np.float32)
    cen = np.zeros(n, dtype=bool)
    ex = (sx * _DXC).astype(np.float32)      # east offset of each cell
    ey = (sy * _DYC).astype(np.float32)      # north offset of each cell
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U, Vv = X[i:j, iU:iU + NC], X[i:j, iV:iV + NC]
        Hh = np.isfinite(X[i:j, iH:iH + NC])
        M = np.isfinite(U) & np.isfinite(Vv)
        q[i:j] = (M & Hh).mean(axis=1)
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
        u9, v9 = _nz(u9).astype(np.float64), _nz(v9).astype(np.float64)
        mu, mv = _nz(mu).astype(np.float64), _nz(mv).astype(np.float64)
        wu, wv = _nz(wu).astype(np.float64), _nz(wv).astype(np.float64)
        # centre minus window; zero where the centre 3x3 is empty
        du = np.where(np.isfinite(u3), u3 - u9, 0.0)
        dv = np.where(np.isfinite(v3), v3 - v9, 0.0)

        # Plane fit of the geostrophic field over the valid cells.
        with np.errstate(invalid="ignore", over="ignore"):
            Ua = np.where(M, U - u9.astype(np.float32)[:, None], 0.0).astype(np.float32)
            Va = np.where(M, Vv - v9.astype(np.float32)[:, None], 0.0).astype(np.float32)
        Ua, Va = _nz(Ua), _nz(Va)
        Mf = M.astype(np.float32)
        sxx = np.maximum(Mf @ (ex * ex), SXX_MIN).astype(np.float64)
        syy = np.maximum(Mf @ (ey * ey), SXX_MIN).astype(np.float64)
        ux, uy = (Ua @ ex) / sxx, (Ua @ ey) / syy
        vx, vy = (Va @ ex) / sxx, (Va @ ey) / syy

        f = _nz(X[i:j, -1].astype(np.float64))
        sgn = np.where(f < 0, -1.0, 1.0)
        fa = np.maximum(np.abs(f), F_MIN)
        tr = np.tanh((vx - uy) / (GRID_F * sgn * fa) / RO_S)     # tanh(Ro / RO_S)
        tx = (ux - vy) / (GRID_F * fa) / RO_S                    # normal strain
        ty = (vx + uy) / (GRID_F * fa) / RO_S                    # shear strain
        bn = 1.0 / np.sqrt(1.0 + tx * tx + ty * ty)
        bx, by = tx * bn, ty * bn

        spw = np.sqrt(wu * wu + wv * wv)
        gcu, gcv = _compress(u9, v9)
        mcu, mcv = _compress(mu, mv)
        ek = spw / np.sqrt(fa)
        out[i:j] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
            np.stack([gcu, gcv], axis=1),
            np.stack([mcu, mcv], axis=1),
            np.stack([tr * u9, tr * v9], axis=1),
            # (bx + i by) * conj(u9 + i v9)
            np.stack([bx * u9 + by * v9, by * u9 - bx * v9], axis=1),
            np.stack([du, dv], axis=1),
            np.stack([tr * wu, tr * wv], axis=1),
            np.stack([wu * ek, wv * ek], axis=1),
        ], axis=1)).astype(np.float32)
    return out, q, cen


def _design(Vc):
    """(Au, Av): design matrices (m, 2K) of the complex-gain model, such that
    u = Au @ c and v = Av @ c with c = [a, b]."""
    vx, vy = Vc[:, :, 0], Vc[:, :, 1]
    return np.concatenate([vx, -vy], axis=1), np.concatenate([vy, vx], axis=1)


def _gram(V, Y, WM, idx, chunk=200_000):
    """Weighted normal-equation statistics of the complex-gain regression on
    rows idx: (G, rhs, sum w y^2, sum w)."""
    d = 2 * V.shape[1]
    G = np.zeros((d, d), dtype=np.float64)
    r = np.zeros(d, dtype=np.float64)
    yy, sw = 0.0, 0.0
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        Au, Av = _design(V[ii].astype(np.float64))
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


def _cv_shrink(blocks, K):
    """Cross-validated per-vector shrinkage (gen005_00). For each latitude
    block g the ridge gains c_g are fitted on the other blocks; the
    multipliers s in [0, 1]^K (s_k scales both gains of vector k) minimise
    the summed held-out weighted error. Convex box-constrained quadratic,
    projected coordinate descent. Ones when the blocks are too few."""
    ones = np.ones(K, dtype=np.float64)
    if len(blocks) < 3:
        return ones
    Gt = sum(st[0] for st in blocks.values())
    rt = sum(st[1] for st in blocks.values())
    A = np.zeros((K, K), dtype=np.float64)
    bv = np.zeros(K, dtype=np.float64)
    for G, r, _, _ in blocks.values():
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
    distribution. Returns c, or c_fallback when the bands are too few."""
    keys = sorted(band_stats)
    B = len(keys)
    if B < 3:
        return c_fallback
    Gs = np.stack([band_stats[b][0] / band_stats[b][2] for b in keys])
    rs = np.stack([band_stats[b][1] / band_stats[b][2] for b in keys])
    adv = np.array([band_rows[b] >= MIN_BAND_ROWS for b in keys])
    if adv.sum() < 3:
        return c_fallback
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
            return c_fallback
        q = np.where(adv, q * np.exp(-DRO_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    c = solve_w((1.0 - RHO) * u + RHO * q_avg / DRO_ITERS)
    return c if np.isfinite(c).all() else c_fallback


def _jack_var(pu, pv):
    """Jackknife variance per row of committee predictions (m, G)."""
    G = pu.shape[1]
    du = pu - pu.mean(axis=1, keepdims=True)
    dv = pv - pv.mean(axis=1, keepdims=True)
    return (G - 1.0) / G * (du * du + dv * dv).sum(axis=1)


def _pick_gamma(V, Ys, WM, blk, blocks, shrink2, chunk=200_000):
    """Disagreement-shrinkage strength by nested leave-one-latitude-block-out
    error: for each held-out block h, the centre fit and its jackknife
    committee are made without h and scored on the rows of h for every
    candidate GAMMA. Returns 0 unless a nonzero value wins by GAMMA_TOL."""
    keys = sorted(blocks)
    if len(keys) < 4:
        return 0.0
    Gt = sum(blocks[g][0] for g in keys)
    rt = sum(blocks[g][1] for g in keys)
    gam = np.asarray(GAMMAS, dtype=np.float64)
    err = np.zeros(len(gam), dtype=np.float64)
    for h in keys:
        Gh, rh = Gt - blocks[h][0], rt - blocks[h][1]
        cols = [_solve(Gh, rh, LAM_REL)] + [
            _solve(Gh - blocks[g][0], rh - blocks[g][1], LAM_REL)
            for g in keys if g != h]
        C = np.stack(cols, axis=1) * shrink2[:, None]
        rows = np.flatnonzero(blk == h)
        for i in range(0, len(rows), chunk):
            ii = rows[i:i + chunk]
            Au, Av = _design(V[ii].astype(np.float64))
            pu, pv = Au @ C, Av @ C
            p0u, p0v = pu[:, 0], pv[:, 0]
            var = _jack_var(pu[:, 1:], pv[:, 1:])
            p2 = p0u * p0u + p0v * p0v
            wu = WM[ii, 0].astype(np.float64)
            wv = WM[ii, 1].astype(np.float64)
            yu = Ys[ii, 0].astype(np.float64)
            yv = Ys[ii, 1].astype(np.float64)
            for k, g in enumerate(gam):
                fac = p2 / (p2 + g * var + 1e-12)
                err[k] += float((wu * (fac * p0u - yu) ** 2).sum()
                                + (wv * (fac * p0v - yv) ** 2).sum())
    if not np.isfinite(err).all():
        return 0.0
    best = int(np.argmin(err))
    return float(gam[best]) if err[best] < err[0] * (1.0 - GAMMA_TOL) else 0.0


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)          # the fit is deterministic; seeded for the contract
    n = len(X_train)
    K = K_LIN

    sx, sy = _axis_signs(X_train)
    f_col = X_train[:, -1].copy()
    band_rank, band_counts = _bands(f_col)
    nb = len(band_counts)
    n_blocks = max(1, min(N_BLOCKS, nb))
    blk = (band_rank * n_blocks) // nb

    # ---- row vectors: gate, latitude attenuation, one scale per vector ------
    V, q_tr, cen_tr = _vectors(X_train, sx, sy)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    w_tr = s_tr * _fw(f_col, F0)
    for k in ATTEN_VECS:
        V[:, k] *= w_tr[:, None]
    for k in GATE_VECS:
        V[:, k] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr, w_tr, f_col
    # One global scale per vector (per-component scaling would break
    # equivariance).
    vscale = np.zeros(K, dtype=np.float64)
    for k in range(K):
        vscale[k] = np.sqrt((V[:, k].astype(np.float64) ** 2).mean()) if n else 1.0
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    Y = np.asarray(Y_train, dtype=np.float32)
    mask = np.isfinite(Y).astype(np.float32)
    Ys = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    ystd = float(np.sqrt((Ys.astype(np.float64) ** 2 * mask).sum() / max(mask.sum(), 1.0)))
    ystd = ystd if np.isfinite(ystd) and ystd > 1e-6 else 1.0
    Ys = (Ys / ystd).astype(np.float32)
    WM = _group_r2_weights(Ys, mask, band_rank, nb)
    del mask

    # ---- normal equations per latitude band, summed into blocks -------------
    rows_sorted = np.argsort(band_rank, kind="stable")
    band_rows = np.bincount(band_rank, minlength=nb)
    bounds = np.concatenate([[0], np.cumsum(band_rows)])
    band_stats = {}
    for b in range(nb):
        if band_rows[b] == 0:
            continue
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            band_stats[b] = st
    del rows_sorted
    blocks = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        blocks[g] = st if g not in blocks else tuple(x + y for x, y in zip(blocks[g], st))

    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(V, Ys, WM, np.arange(n))
    c_ridge = _solve(Gt, rt, LAM_REL)
    c = _dro_gains(band_stats, band_rows, LAM_REL, c_ridge)
    shrink = _cv_shrink(blocks, K) if nb >= 4 else np.ones(K)
    shrink2 = np.concatenate([shrink, shrink])
    c = _nz(np.asarray(c, dtype=np.float64) * shrink2)

    # ---- jackknife committee and its shrinkage strength ---------------------
    gamma = _pick_gamma(V, Ys, WM, blk, blocks, shrink2) if nb >= 4 else 0.0
    del V, Ys, WM
    C_all = c[:, None]
    if gamma > 0.0:
        jack = [_solve(Gt - blocks[g][0], rt - blocks[g][1], LAM_REL) * shrink2
                for g in sorted(blocks)]
        C_all = np.concatenate([C_all, np.stack(jack, axis=1)], axis=1)

    # ---- predict -------------------------------------------------------------
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _vectors(Xc, sx, sy)
        s_c = _gate(q_c, q_hi)
        w_c = s_c * _fw(Xc[:, -1], F0)
        for k in ATTEN_VECS:
            Vl[:, k] *= w_c[:, None]
        for k in GATE_VECS:
            Vl[:, k] *= s_c[:, None]
        Vl /= vscale[None, :, None]
        Au, Av = _design(Vl.astype(np.float64))
        pu, pv = Au @ C_all, Av @ C_all
        p0u, p0v = pu[:, 0], pv[:, 0]
        if gamma > 0.0:
            p2 = p0u * p0u + p0v * p0v
            fac = p2 / (p2 + gamma * _jack_var(pu[:, 1:], pv[:, 1:]) + 1e-12)
            p0u, p0v = fac * p0u, fac * p0v
        out[i:i + step] = np.stack([p0u, p0v], axis=1) * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
