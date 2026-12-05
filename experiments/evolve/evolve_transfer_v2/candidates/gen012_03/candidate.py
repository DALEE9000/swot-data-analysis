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

WILDCARD: WIND-FRAME GRADIENT-BOOSTED TREES (replaces the stencil CNN).
The predictor is

    (u, v) = linear(V) + alpha * gate * R(e_wind) * trees(invariants)

  * linear(V): unchanged from gen012_02 -- the closed-form complex-gain
    model on four row vectors (9x9-mean geostrophic velocity, wind,
    wind * |wind|, mean current) with band-robust gains, latitude
    attenuation of both SWOT vectors, support gate and CV shrinkage.
  * frame: the unit vector e of the row's ERA5 wind (always valid). The
    residual target is rotated into (along-wind, cross-wind) components;
    every vector feature is expressed in the same frame, so the predictor
    is equivariant to ANY rotation (the CNN was only C4-equivariant) and
    sees no absolute orientation. No mirror symmetry is imposed (Coriolis
    turning is not mirror-symmetric): cross-wind keeps its sign.
  * invariants (16): wind speed; 9x9-mean geostrophic velocity (along,
    cross); centre-3x3 minus 9x9-mean velocity (along, cross); ssha
    gradient (along, cross); vorticity; divergence; strain rotated into
    the frame (normal, shear); stencil speed variability; ssha variability;
    valid-cell fraction; |9x9-mean velocity|; strain magnitude.
    No f, no latitude, no mdt, no mean current: nothing static per cell
    enters the trees.
  * trees: two sklearn HistGradientBoostingRegressor models (along, cross),
    grown in warm-start stages; one stage counts as one epoch. Training
    stops when the held-out latitude block stops improving or the time
    budget is reached. Tree outputs are piecewise constant, so the
    correction cannot extrapolate beyond its training range on an unseen
    coast.
  * alpha: the parent's shrinkage of the correction toward the linear model
    on the held-out latitude block; gate: the parent's sparse-stencil gate.

Reused plumbing: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00), mean-current linear-only vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
latitude attenuation w(f) = f^2 / (f^2 + f0^2) chosen by leave-one-latitude-
block-out (gen004_00), per-vector CV shrinkage (gen005_00), alpha shrinkage,
sparse-stencil gate (gen008_03), 9x9-mean geostrophic vector (gen010_01),
attenuation prior (gen011_03), attenuated mean current (gen012_02).

The trees run on CPU (params["device"] is not needed). MEMORY: the linear
model uses every training row; the trees train on a uniform subsample of
N_SUB rows whose stencils are reduced chunk by chunk to 16 float32 features.
"""
import math
import time
import warnings

import numpy as np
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
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_LIN = 4                  # row vectors of the linear model: g9, wind, wind|wind|, mean current
RES_BOUND = 3.0            # max |tree residual| per component (unit-RMS target)
N_SUB = 1_500_000          # training rows of the trees
N_VAL = 150_000            # validation rows of the trees
MIN_TREE_ROWS = 5000       # fewer both-valid training rows: linear model only
STAGE_ITERS = 40           # boosting iterations per stage (one stage = one epoch)
MAX_STAGES = 10
STAGE_PATIENCE = 2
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
# no attenuation (0.0) last. Each applies to the geostrophic AND the
# mean-current vector.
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


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units: 9x9 mean geostrophic velocity over the valid cells (NOT yet
    latitude attenuated or gated), wind, wind*|wind|, mean current
    (ugos - ugosa over the inner 3x3, static per cell, linear-only, NOT yet
    latitude attenuated or gated).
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
        u9, v9 = _nz(u9), _nz(v9)
        wu, wv, mu, mv = _nz(wu), _nz(wv), _nz(mu), _nz(mv)
        spw = np.sqrt(wu * wu + wv * wv)
        out[i:j] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
        ], axis=1)).astype(np.float32)
    return out, q, cen


def _cells(X, idx=None, f0=0.0):
    """Per-cell fields: C (n, 3, 81) = (ugos, vgos, ssha) with invalid cells
    zeroed and the velocities latitude-attenuated by w(f; f0), M (n, 81)
    float32 validity (all three finite). Stored orientation (not flipped):
    the axis signs are applied to the cell coordinates in _tree_features."""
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
    return C, M.astype(np.float32)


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
    """Extended-basis vector indices of candidate j: its g9 copy, wind,
    wind|wind|, and its mean-current copy."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j]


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


# ---- wind-frame invariants for the trees ------------------------------------

def _to_frame(p, E):
    """(n, 2) east/north vectors -> (along, cross) in the frame E = (ex, ey)."""
    ex, ey = E[:, 0], E[:, 1]
    return np.stack([p[:, 0] * ex + p[:, 1] * ey,
                     p[:, 1] * ex - p[:, 0] * ey], axis=1)


def _from_frame(p, E):
    """(along, cross) -> east/north."""
    ex, ey = E[:, 0], E[:, 1]
    return np.stack([p[:, 0] * ex - p[:, 1] * ey,
                     p[:, 0] * ey + p[:, 1] * ex], axis=1)


def _tree_features(C, M, wind, sx, sy):
    """Rotation-invariant features (n, 16) float32 and the wind frame
    E (n, 2) float32. C (n, 3, 81) cell fields (zeros where invalid),
    M (n, 81) validity, wind (n, 2) the normalised wind row vector."""
    U, Vv, H = C[:, 0], C[:, 1], C[:, 2]
    cnt = np.maximum(M.sum(1), 1.0)
    cell = np.arange(NC)
    xs = (sx * (cell % KF - KF // 2)).astype(np.float32)    # east offset, cells
    ys = (sy * (cell // KF - KF // 2)).astype(np.float32)   # north offset, cells
    X0 = (xs[None, :] - ((M * xs).sum(1) / cnt)[:, None]) * M
    Y0 = (ys[None, :] - ((M * ys).sum(1) / cnt)[:, None]) * M
    sxx, syy = (X0 * X0).sum(1), (Y0 * Y0).sum(1)
    um, vm, hm = U.sum(1) / cnt, Vv.sum(1) / cnt, H.sum(1) / cnt
    Ua = (U - um[:, None]) * M
    Va = (Vv - vm[:, None]) * M
    Ha = (H - hm[:, None]) * M

    # ponytail: separate x and y slopes ignore the x-y covariance of a ragged
    # mask; a 2x2 masked plane fit is the upgrade if edge rows matter more.
    def slope(D0, sdd, Fa):
        return np.where(sdd > 0.5, (D0 * Fa).sum(1) / np.maximum(sdd, 0.5), 0.0)

    Ux, Uy = slope(X0, sxx, Ua), slope(Y0, syy, Ua)
    Vx, Vy = slope(X0, sxx, Va), slope(Y0, syy, Va)
    Hx, Hy = slope(X0, sxx, Ha), slope(Y0, syy, Ha)
    M3 = M[:, I3]
    c3 = M3.sum(1)
    has3 = c3 > 0
    c3 = np.maximum(c3, 1.0)
    du = np.where(has3, U[:, I3].sum(1) / c3 - um, 0.0)
    dv = np.where(has3, Vv[:, I3].sum(1) / c3 - vm, 0.0)

    wx = wind[:, 0].astype(np.float32)
    wy = wind[:, 1].astype(np.float32)
    wspd = np.sqrt(wx * wx + wy * wy)
    ok = wspd > 1e-6
    ex = np.where(ok, wx / np.maximum(wspd, 1e-6), 1.0).astype(np.float32)
    ey = np.where(ok, wy / np.maximum(wspd, 1e-6), 0.0).astype(np.float32)
    c2, s2 = ex * ex - ey * ey, 2.0 * ex * ey
    sn, ss = Ux - Vy, Vx + Uy

    def al(ax, ay):
        return ax * ex + ay * ey

    def cr(ax, ay):
        return ay * ex - ax * ey

    F = np.stack([
        wspd,
        al(um, vm), cr(um, vm),
        al(du, dv), cr(du, dv),
        al(Hx, Hy), cr(Hx, Hy),
        Vx - Uy,                                  # vorticity
        Ux + Vy,                                  # divergence
        sn * c2 + ss * s2, ss * c2 - sn * s2,     # strain in the frame (spin 2)
        np.sqrt((Ua * Ua + Va * Va).sum(1) / cnt),
        np.sqrt((Ha * Ha).sum(1) / cnt),
        M.mean(1),
        np.sqrt(um * um + vm * vm),
        np.sqrt(sn * sn + ss * ss),
    ], axis=1)
    return _nz(F).astype(np.float32), np.stack([ex, ey], axis=1)


def _features_for(X, idx, Vn, f0, sx, sy, chunk=200_000):
    """Tree features and frames for rows idx of the raw matrix (idx None =
    all rows), chunked so the cell arrays stay transient. Vn: the rows'
    normalised linear vectors (wind at index 1)."""
    n = len(Vn)
    F = np.zeros((n, 16), dtype=np.float32)
    E = np.zeros((n, 2), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        C, M = _cells(X[i:j] if idx is None else X, None if idx is None else idx[i:j], f0)
        F[i:j], E[i:j] = _tree_features(C, M, Vn[i:j, 1], sx, sy)
    return F, E


def _tree_res(models, F, E):
    """Tree correction in east/north (normalised target units), (n, 2)."""
    p = np.stack([m.predict(F) for m in models], axis=1)
    p = np.clip(_nz(p), -RES_BOUND, RES_BOUND)
    return _from_frame(p, E).astype(np.float32)


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    max_epochs = int(params["max_epochs"])
    time_budget_s = float(params["time_budget_s"])
    t0 = time.time()
    deadline = t0 + 0.85 * time_budget_s

    sx, sy = _axis_signs(X_train)
    f_col = X_train[:, -1].copy()
    train_idx, val_idx, band_rank, band_counts = _spatial_split(f_col, seed)
    nb = len(band_counts)

    # ---- linear model on every training row (unchanged from gen012_02) ------
    V4, q_tr, cen_tr = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    V4[:, 0] *= s_tr[:, None]
    V4[:, 3] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([V4[:, 0] * w for w in fws], axis=1),
         V4[:, 1:3],
         np.stack([V4[:, 3] * w for w in fws], axis=1)], axis=1)
    del V4, f_col, fws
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

    # ---- wind-frame trees on the residual -----------------------------------
    sub = train_idx if len(train_idx) <= N_SUB else np.sort(
        rng.choice(train_idx, size=N_SUB, replace=False))
    # ponytail: the frame rotation mixes u and v, so the trees train only on
    # rows with both targets valid; a per-component masked loss is the upgrade
    # if one-component rows turn out to be a large share.
    sub = sub[(WM[sub] > 0).all(axis=1)]
    vsub = val_idx if len(val_idx) <= N_VAL else np.sort(
        rng.choice(val_idx, size=N_VAL, replace=False))

    models, alpha = None, 0.0
    if len(sub) >= MIN_TREE_ROWS and len(vsub) > 0 and time.time() < deadline:
        W_sub = WM[sub].astype(np.float64)
        if band_fac is not None:
            # Train under the same band mixture the robust gains were fitted with.
            fac = np.full(nb, float(np.mean(list(band_fac.values()))), dtype=np.float64)
            for b, v in band_fac.items():
                fac[b] = v
            Wd = W_sub * fac[band_rank[sub]][:, None]
            if Wd.sum() > 0:
                Wd /= Wd.mean()
                Wd = np.clip(Wd, W_DRO_CLIP[0], W_DRO_CLIP[1])
                W_sub = _nz(Wd / Wd.mean())
        w_row = W_sub.mean(axis=1)
        try:
            F_s, E_s = _features_for(X_train, sub, V[sub], f0, sx, sy)
            T = _to_frame(Ys[sub] - _linear(V[sub]), E_s)
            F_v, E_v = _features_for(X_train, vsub, V[vsub], f0, sx, sy)
            lin_v = _linear(V[vsub]).astype(np.float64)
            Y_v = Ys[vsub].astype(np.float64)
            W_v = WM[vsub].astype(np.float64)
            w_den = max(float(W_v.sum()), 1e-8)

            def val_err(res):
                return float((((lin_v + res - Y_v) ** 2) * W_v).sum() / w_den)

            hg = [HistGradientBoostingRegressor(
                loss="squared_error", learning_rate=0.06, max_iter=STAGE_ITERS,
                max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                early_stopping=False, warm_start=True, random_state=seed + k)
                for k in range(2)]
            best, bad, res_v = val_err(0.0), 0, None
            # ponytail: no rollback to the best stage (warm start only grows);
            # the alpha projection below absorbs a late overfit stage.
            for stage in range(1, max(1, min(max_epochs, MAX_STAGES)) + 1):
                if time.time() > deadline:
                    break
                ts = time.time()
                for k in range(2):
                    hg[k].set_params(max_iter=stage * STAGE_ITERS)
                    hg[k].fit(F_s, T[:, k], sample_weight=w_row)
                models = hg
                res_v = _tree_res(hg, F_v, E_v).astype(np.float64)
                v = val_err(res_v)
                if np.isfinite(v) and v < best - 1e-6:
                    best, bad = v, 0
                else:
                    bad += 1
                if bad >= STAGE_PATIENCE or time.time() + 1.5 * (time.time() - ts) > deadline:
                    break
            if models is not None and res_v is not None:
                # Shrink the correction toward the linear model on the held-out
                # latitude block (one shared alpha keeps equivariance).
                t = Y_v - lin_v
                num = float((res_v * t * W_v).sum())
                den = float((res_v * res_v * W_v).sum())
                a = num / den if den > 1e-12 else 0.0
                alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
            del F_s, E_s, T, F_v, E_v
        except (ValueError, MemoryError, RuntimeError):
            models, alpha = None, 0.0     # fall back to the linear model
    del V, WM, Ys

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        Vl[:, 0] *= s_c[:, None]
        Vl[:, 3] *= s_c[:, None]
        if f0 > 0:
            w_c = _fw(Xc[:, -1], f0)[:, None]
            Vl[:, 0] *= w_c
            Vl[:, 3] *= w_c
        Vl /= vscale[None, :, None]
        pred = _linear(Vl)
        if models is not None and alpha > 0.0:
            F_c, E_c = _features_for(Xc, None, Vl, f0, sx, sy)
            # The tree correction is SWOT-derived too: gate it.
            pred = pred + alpha * s_c[:, None] * _tree_res(models, F_c, E_c)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
