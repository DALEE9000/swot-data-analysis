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

FLOW-ALIGNED CELL-KERNEL SET NETWORK (gen003_03). The predictor is

    (u, v) = linear(V) + (CELL_GAIN / n_valid) * sum_i m_i [a_i g_i + b_i J g_i]
             + sum_{k in wind} [da_k W_k + db_k J W_k],     J (x, y) = (-y, x)

  * linear(V): the closed-form complex-gain model on four row vectors (3x3
    mean geostrophic velocity, wind, wind * |wind|, mean current), fitted
    with the half-adversarial band-robust objective of gen003_01.
  * g_i: the geostrophic velocity of stencil cell i (81 cells), m_i its
    validity. (a_i, b_i) is a bounded complex gain produced by a set network
    (DeepSets: per-cell token MLP, masked-mean pooling, per-cell head) from
    rotation-INVARIANT tokens: cell radius, cell speed, cell velocity along /
    across the local mean flow, cell displacement along / across the mean
    flow and along / across the wind, ssha anomaly against the window mean,
    validity; plus row context (mean speed, wind speed, flow-wind angle,
    valid fraction, velocity spread).
  * The wind gain corrections (da, db) come from the pooled embedding.

No location, absolute orientation or intercept enters the network; a joint
rotation of grid and vectors leaves the gains unchanged. Final layers are
zero-initialised so training starts exactly at the linear model. ugosa /
vgosa are used only for the grid axis signs and the linear-only mean-current
vector. Northern-hemisphere data only (pseudo-scalars would need a sign(f)
factor in the south).

LATITUDE ATTENUATION OF GEOSTROPHY (gen004_00). Every geostrophic vector is
multiplied by w(f) = f^2 / (f^2 + f0^2); f0 is chosen from F0_GRID (0 = no
attenuation) by exact leave-one-latitude-block-out error of the ridge linear
model; the smallest f0 within F0_TOL of the best wins.

LOCAL-ENERGY WIENER GATE (gen004_01). Every geostrophic vector is further
multiplied by s = clip(1 - N / E, 0, 1), E the local mean energy |g3|^2 of
the radar cell's neighbourhood (rows grouped by quantised f and quantised
centre mdt, shrunk toward the global mean), N an absolute noise power chosen
from NU_GRID times the median training E by the same leave-one-latitude-
block-out error. E uses inputs only, so it is recomputed on the test rows.
mdt is used only as a grouping key, never as a model input.

VELOCITY-GRADIENT TOKENS (this generation's one change). The set network
saw each cell only through its own value and a pooled summary, so it could
not see neighbour relations (shear, convergence, front sharpness), which is
what the convolutional gen004_02 gained from. Each cell now also carries four
rotation-invariant scalars from masked central differences on the 9x9 grid:

    vorticity  dv/dx - du/dy          divergence  du/dx + dv/dy
    strain     sqrt((du/dx - dv/dy)^2 + (dv/dx + du/dy)^2)
    ssha Laplacian

plus a flag that all four neighbours are valid (the scalars are zero where
they are not). Each scalar is divided by one global RMS and clipped. They
are invariant under a joint rotation of grid and vectors, so the network's
invariance is kept by construction. Vorticity is a pseudo-scalar: its sign
uses the detected grid axis signs, and northern-hemisphere data is assumed.

Reused plumbing: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00), mean-current linear-only vector (gen002_02),
half-adversarial band-robust gains and matching entry weights (gen003_01),
alpha shrinkage of the correction on the held-out latitude block.

MEMORY: the linear model uses every training row (seven candidate vectors
per row during each of the two searches, four afterwards); the set network
trains on a uniform subsample of N_SUB rows, stored as (3 fields x 81 cells)
= about 1 kB per row. Gradient tokens are computed per batch on the device.
"""
import copy
import math
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
K_LIN = 4                  # row vectors of the linear model: g3, wind, wind|wind|, mean current
CELL_GAIN = 4.0            # max |total gain| of the cell kernel (unit-RMS cells, unit-RMS target)
ROW_BOUND = 1.5            # max |wind gain correction|
FEAT_CLIP = 5.0            # clip on normalised invariants (out-of-range coasts)
N_DERIV = 4                # vorticity, divergence, strain, ssha Laplacian
N_SUB = 500_000            # training rows of the set network
N_VAL = 150_000            # validation rows of the set network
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
# Local-energy Wiener gate: noise power candidates, as multiples of the
# median local energy of the training rows (0 = no gate).
NU_GRID = (0.0, 0.25, 0.5, 1.0)
NU_TOL = 0.002             # prefer the smallest noise within this of the best CV
K0_GROUP = 3.0             # pseudo-rows shrinking a group's energy toward the global mean
F_QUANT = 2000.0           # f_1e4 quantum 5e-4 (about 3 km of latitude at 45 N)
MDT_QUANT = 0.02           # mdt quantum (m) of the grouping key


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


def _local_energy(f_col, mdt_c, e):
    """Per-row local mean of the row energies e (n,), float64. Rows are
    grouped by (quantised f, quantised centre mdt), both static per radar
    cell; the group mean over rows with e > 0 is shrunk toward the global
    mean by K0_GROUP pseudo-rows. Inputs only: usable on unlabeled rows."""
    n = len(e)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    kf = np.rint(_nz(np.asarray(f_col, dtype=np.float64)) * F_QUANT).astype(np.int64)
    m = np.nan_to_num(np.asarray(mdt_c, dtype=np.float64), nan=-80.0,
                      posinf=-80.0, neginf=-80.0)
    km = np.rint(np.clip(m / MDT_QUANT, -4000.0, 4000.0)).astype(np.int64) + 5000
    _, inv = np.unique(kf * 10_000 + km, return_inverse=True)
    inv = inv.reshape(-1)
    ng = int(inv.max()) + 1
    e = np.asarray(e, dtype=np.float64)
    ok = np.isfinite(e) & (e > 0)
    cnt = np.bincount(inv[ok], minlength=ng).astype(np.float64)
    se = np.bincount(inv[ok], weights=e[ok], minlength=ng)
    eg = se.sum() / max(cnt.sum(), 1.0)
    return ((se + K0_GROUP * eg) / (cnt + K0_GROUP))[inv]


def _snr(E, noise):
    """Wiener gate s = clip(1 - noise / E, 0, 1), float32 (n,)."""
    if noise <= 0:
        return np.ones(len(E), dtype=np.float32)
    s = 1.0 - noise / np.maximum(E, 1e-12)
    return np.clip(np.where(np.isfinite(s), s, 0.0), 0.0, 1.0).astype(np.float32)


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
    geostrophic velocity (9x9 mean when the 3x3 is empty; NOT yet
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


def _cells(X, idx=None, gw=None):
    """Per-cell fields for the set network: C (n, 3, 81) = (ugos, vgos, ssha)
    with invalid cells zeroed and the velocities multiplied by the per-row
    geostrophic weight gw (latitude attenuation x local-energy gate),
    M (n, 81) validity (all three finite)."""
    def sl(k):
        return X[:, k:k + NC] if idx is None else X[idx, k:k + NC]
    U, Vv, H = sl(iU), sl(iV), sl(iH)
    M = np.isfinite(U) & np.isfinite(Vv) & np.isfinite(H)
    C = np.stack([np.where(M, U, 0.0), np.where(M, Vv, 0.0), np.where(M, H, 0.0)],
                 axis=1).astype(np.float32)
    if gw is not None:
        w = np.asarray(gw, dtype=np.float32)[:, None]
        C[:, 0] *= w
        C[:, 1] *= w
    return C, M.astype(np.float32)


def _combine(a, b, V):
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x). Works for torch
    tensors and numpy arrays; a, b broadcast against (n, K)."""
    vx, vy = V[..., 0], V[..., 1]
    pu = (a * vx - b * vy).sum(-1)
    pv = (a * vy + b * vx).sum(-1)
    return pu, pv


def _deriv_tokens(U, V, H, M, sx, sy):
    """Rotation-invariant velocity-gradient scalars per cell from masked
    central differences on the stencil grid.

    U, V, H, M : torch (n, 81), normalised fields with invalid cells zeroed
                 and the validity mask.
    Returns D (n, 81, N_DERIV) = (vorticity, divergence, strain magnitude,
    ssha Laplacian) per grid step, zero where any of the four neighbours or
    the cell itself is invalid, and dm (n, 81), that validity."""
    n = U.shape[0]
    U2, V2, H2, M2 = (A.reshape(n, KF, KF) for A in (U, V, H, M))

    def ddx(A):        # along the column index (dx)
        return F.pad((A[:, :, 2:] - A[:, :, :-2]) * 0.5, (1, 1))

    def ddy(A):        # along the row index (dy)
        return F.pad((A[:, 2:, :] - A[:, :-2, :]) * 0.5, (0, 0, 1, 1))

    mx = F.pad(M2[:, :, 2:] * M2[:, :, :-2], (1, 1))
    my = F.pad(M2[:, 2:, :] * M2[:, :-2, :], (0, 0, 1, 1))
    dm = M2 * mx * my
    ux, uy = sx * ddx(U2), sy * ddy(U2)
    vx, vy = sx * ddx(V2), sy * ddy(V2)
    vort = vx - uy
    div = ux + vy
    strain = torch.sqrt((ux - vy) ** 2 + (vx + uy) ** 2 + 1e-12)
    lap = F.pad(H2[:, 1:-1, 2:] + H2[:, 1:-1, :-2] + H2[:, 2:, 1:-1]
                + H2[:, :-2, 1:-1] - 4.0 * H2[:, 1:-1, 1:-1], (1, 1, 1, 1))
    D = torch.stack([vort, div, strain, lap], dim=-1) * dm[..., None]
    return D.reshape(n, NC, N_DERIV), dm.reshape(n, NC)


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


def _band_stats(V, Ys, WM, rows_sorted, bounds, band_rows):
    """{band: normal-equation statistics} over the training rows of each
    latitude band (rows_sorted is train_idx sorted by band)."""
    out = {}
    for b in range(len(band_rows)):
        if band_rows[b] == 0:
            continue
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            out[b] = st
    return out


def _solve(G, r, lam_rel):
    d = G.shape[0]
    lam = lam_rel * np.trace(G) / d + 1e-12
    try:
        c = np.linalg.solve(G + lam * np.eye(d), r)
    except np.linalg.LinAlgError:
        c = np.zeros(d)
    return _nz(c)


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j: its g3 copy + the rest."""
    return [j, n_cand, n_cand + 1, n_cand + 2]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_cand(band_stats, nb, n_cand, kx, tol):
    """Index of the candidate g3 copy chosen by exact leave-one-latitude-
    block-out error of the ridge linear model. band_stats holds the normal
    equations of the EXTENDED basis (n_cand candidate copies of g3, then
    wind, wind|wind|, mean current; kx vectors in all). Returns 0 (the
    unmodified vector) whenever the blocks are too few or no later candidate
    wins by more than tol."""
    if nb < 4 or not band_stats:
        return 0
    n_blocks = min(N_BLOCKS, nb)
    per_block = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        per_block[g] = st if g not in per_block else tuple(
            x + y for x, y in zip(per_block[g], st))
    blocks = list(per_block.values())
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
    return int(np.flatnonzero(scores <= scores.min() + tol).min())


def _reduce_stats(band_stats, j, n_cand, kx):
    ix = _coef_index(j, n_cand, kx)
    sel = np.ix_(ix, ix)
    return {b: (st[0][sel], st[1][ix], st[2], st[3]) for b, st in band_stats.items()}


def _rms_scale(V, idx):
    """One global scale per vector (per-component scaling would break
    equivariance): RMS over rows idx and both components, float32 (K,)."""
    sc = np.sqrt((V[idx].astype(np.float64) ** 2).mean(axis=(0, 2)))
    return np.where(np.isfinite(sc) & (sc > 1e-8), sc, 1.0).astype(np.float32)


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


class CellKernelNet(nn.Module):
    """Set network over the 81 stencil cells. Each valid cell gets a bounded
    complex gain from rotation-invariant tokens (now including the local
    velocity-gradient scalars); the output is the linear model plus the
    masked mean of gain_i * g_i plus a wind-gain correction. Final layers are
    zero-initialised (start = linear model)."""

    N_TOK = 10 + N_DERIV + 1
    N_CTX = 6

    def __init__(self, c_a, c_b, gs, hs, sx, sy, dsc, hidden=64, dropout=0.05):
        super().__init__()
        d_in = self.N_TOK + self.N_CTX
        self.phi = nn.Sequential(
            nn.Linear(d_in, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout))
        self.cell_head = nn.Linear(hidden, 2)
        self.row_body = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())
        self.row_head = nn.Linear(hidden, 4)
        for head in (self.cell_head, self.row_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        cell = torch.arange(NC)
        dx = sx * ((cell % KF).float() - KF // 2) / (KF // 2)
        dy = sy * (torch.div(cell, KF, rounding_mode="floor").float() - KF // 2) / (KF // 2)
        self.register_buffer("DX", dx.view(1, NC))
        self.register_buffer("DY", dy.view(1, NC))
        self.register_buffer("R", torch.sqrt(dx * dx + dy * dy).view(1, NC))
        self.register_buffer("i3", torch.tensor(I3, dtype=torch.long))
        self.register_buffer("c_a", torch.as_tensor(c_a, dtype=torch.float32).view(1, K_LIN))
        self.register_buffer("c_b", torch.as_tensor(c_b, dtype=torch.float32).view(1, K_LIN))
        self.register_buffer("dsc", torch.as_tensor(dsc, dtype=torch.float32).view(1, 1, N_DERIV))
        self.gs = float(gs)
        self.hs = float(hs)
        self.sx = float(sx)
        self.sy = float(sy)

    def forward(self, C, M, Vl):
        eps = 1e-6
        U, V, H = C[:, 0] / self.gs, C[:, 1] / self.gs, C[:, 2] / self.hs
        n = M.sum(1, keepdim=True)
        n1 = n.clamp(min=1.0)
        m3 = M[:, self.i3]
        n3 = m3.sum(1, keepdim=True)

        def mean9(A):
            return (A * M).sum(1, keepdim=True) / n1

        def mean3(A, a9):
            a3 = (A[:, self.i3] * m3).sum(1, keepdim=True) / n3.clamp(min=1.0)
            return torch.where(n3 > 0, a3, a9)

        u9, v9, h9 = mean9(U), mean9(V), mean9(H)
        ru, rv = mean3(U, u9), mean3(V, v9)            # local mean flow
        rs = torch.sqrt(ru * ru + rv * rv + eps)
        eu, ev = ru / rs, rv / rs                      # its direction (0 when calm)
        wx, wy = Vl[:, 1, 0:1], Vl[:, 1, 1:2]          # wind, unit RMS
        wn = torch.sqrt(wx * wx + wy * wy + eps)
        ex, ey = wx / wn, wy / wn

        # Neighbour relations: vorticity, divergence, strain, ssha Laplacian.
        D, dm = _deriv_tokens(U, V, H, M, self.sx, self.sy)
        D = (D / self.dsc).clamp(-FEAT_CLIP, FEAT_CLIP)

        sp = torch.sqrt(U * U + V * V + eps)
        tok = torch.stack([
            self.R.expand_as(U),
            sp.clamp(max=FEAT_CLIP),
            (U * eu + V * ev).clamp(-FEAT_CLIP, FEAT_CLIP),   # along the mean flow
            (eu * V - ev * U).clamp(-FEAT_CLIP, FEAT_CLIP),   # across it
            self.DX * eu + self.DY * ev,                      # downstream offset
            eu * self.DY - ev * self.DX,                      # cross-stream offset
            self.DX * ex + self.DY * ey,                      # downwind offset
            ex * self.DY - ey * self.DX,                      # cross-wind offset
            (H - h9).clamp(-FEAT_CLIP, FEAT_CLIP),
            M,
        ], dim=2)
        tok = torch.cat([tok, D, dm[:, :, None]], dim=2)
        spread = torch.sqrt((((U - u9) ** 2 + (V - v9) ** 2) * M).sum(1, keepdim=True)
                            / n1 + eps)
        ctx = torch.cat([
            rs.clamp(max=FEAT_CLIP), wn.clamp(max=FEAT_CLIP),
            eu * ex + ev * ey, eu * ey - ev * ex,
            n / NC, spread.clamp(max=FEAT_CLIP),
        ], dim=1)

        h = self.phi(torch.cat([tok, ctx[:, None, :].expand(-1, NC, -1)], dim=2))
        pooled = (h * M[:, :, None]).sum(1) / n1
        g = self.rho(torch.cat([h, pooled[:, None, :].expand(-1, NC, -1)], dim=2))
        gain = torch.tanh(self.cell_head(g))
        a, b = gain[:, :, 0], gain[:, :, 1]
        scale = CELL_GAIN / n1[:, 0]
        cu = ((a * U - b * V) * M).sum(1) * scale
        cv = ((a * V + b * U) * M).sum(1) * scale

        row = ROW_BOUND * torch.tanh(self.row_head(self.row_body(pooled)))
        wu_c, wv_c = _combine(row[:, :2], row[:, 2:], Vl[:, 1:3])
        lu, lv = _combine(self.c_a, self.c_b, Vl)
        return torch.stack([lu + cu + wu_c, lv + cv + wv_c], dim=1)


def _val_mse(net, data_v, device, bs=8192):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    C_v, M_v, L_v, Y_v, W_v = data_v
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(C_v), bs):
            p = net(C_v[i:i + bs].to(device), M_v[i:i + bs].to(device),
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
            pred = net(C_t[idx].to(device), M_t[idx].to(device), L_t[idx].to(device))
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


def _predict_nets(nets, C, M, Vl, device, bs=8192):
    """Mean member prediction (normalised target units), numpy (n, 2)."""
    out = np.zeros((len(C), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(C), bs):
            c = torch.as_tensor(C[i:i + bs]).to(device)
            m = torch.as_tensor(M[i:i + bs]).to(device)
            v = torch.as_tensor(Vl[i:i + bs]).to(device)
            acc = torch.zeros((len(c), 2), device=device)
            for net in nets:
                acc += net(c, m, v)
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
    # Extended basis for the f0 search: one latitude-attenuated copy of the
    # 3x3-mean geostrophic vector per F0_GRID entry, then wind, wind|wind|,
    # mean current.
    V4 = _lin_vectors(X_train)
    n_cand = len(F0_GRID)
    V = np.concatenate(
        [np.stack([V4[:, 0] * _fw(f_col, f0)[:, None] for f0 in F0_GRID], axis=1),
         V4[:, 1:]], axis=1)
    del V4
    kx = V.shape[1]
    vscale = _rms_scale(V, train_idx)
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
    band_stats = _band_stats(V, Ys, WM, rows_sorted, bounds, band_rows)

    # Latitude attenuation (gen004_00) by leave-one-latitude-block-out, then
    # reduce everything to the chosen four-vector basis.
    j_best = _pick_cand(band_stats, nb, n_cand, kx, F0_TOL)
    f0 = float(F0_GRID[j_best])
    vec = _vec_index(j_best, n_cand)
    band_stats = _reduce_stats(band_stats, j_best, n_cand, kx)
    V = np.ascontiguousarray(V[:, vec])
    vscale = vscale[vec]

    # Local-energy Wiener gate on the geostrophic vector (gen004_01). The
    # noise power is chosen by the same leave-one-latitude-block-out error;
    # index 0 means no gate.
    noise, g_scale, s_row = 0.0, 1.0, None
    e_row = (V[:, 0].astype(np.float64) ** 2).sum(axis=1)
    E_row = _local_energy(f_col, X_train[:, iM + CI], e_row)
    del e_row
    e_ref = float(np.median(E_row[train_idx])) if len(train_idx) else 0.0
    if np.isfinite(e_ref) and e_ref > 1e-12:
        n2 = len(NU_GRID)
        s_c = [_snr(E_row, nu * e_ref) for nu in NU_GRID]
        Vx = np.concatenate(
            [np.stack([V[:, 0] * s[:, None] for s in s_c], axis=1), V[:, 1:]], axis=1)
        sc = _rms_scale(Vx, train_idx)
        sc[n2:] = 1.0                      # wind and mean current are already unit RMS
        Vx /= sc[None, :, None]
        kx2 = Vx.shape[1]
        stats2 = _band_stats(Vx, Ys, WM, rows_sorted, bounds, band_rows)
        j2 = _pick_cand(stats2, nb, n2, kx2, NU_TOL)
        if j2 > 0:
            noise = float(NU_GRID[j2] * e_ref)
            g_scale = float(sc[j2])
            s_row = s_c[j2]
            band_stats = _reduce_stats(stats2, j2, n2, kx2)
            V = np.ascontiguousarray(Vx[:, _vec_index(j2, n2)])
        del Vx, stats2, s_c
    del E_row, rows_sorted

    # Per-row weight of every geostrophic vector: latitude x local energy.
    gw_all = _fw(f_col, f0)
    if s_row is not None:
        gw_all = gw_all * s_row
    del f_col, s_row

    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(V, Ys, WM, train_idx)
    c_ridge = _solve(Gt, rt, LAM_REL)
    c, band_fac = _dro_gains(band_stats, band_rows, LAM_REL, c_ridge)
    c = np.asarray(c, dtype=np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    del band_stats

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # ---- subsample for the set network -------------------------------------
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

    C_s, M_s = _cells(X_train, sub, gw_all[sub])
    C_v, M_v = _cells(X_train, vsub, gw_all[vsub])
    del gw_all
    msum = max(float(M_s.sum()), 1.0)
    gs = float(np.sqrt((C_s[:, 0].astype(np.float64) ** 2
                        + C_s[:, 1].astype(np.float64) ** 2).sum() / msum))
    gs = gs if np.isfinite(gs) and gs > 1e-6 else 1.0
    hmean = float(C_s[:, 2].astype(np.float64).sum() / msum)
    hs = float(np.sqrt((((C_s[:, 2].astype(np.float64) - hmean) ** 2) * M_s).sum() / msum))
    hs = hs if np.isfinite(hs) and hs > 1e-6 else 1.0

    # One global RMS per gradient scalar, from a strided sample of the
    # training subsample (cells with all four neighbours valid).
    dsc = np.ones(N_DERIV, dtype=np.float32)
    if len(C_s) > 0:
        st = max(1, len(C_s) // 100_000)
        Cc = torch.from_numpy(np.ascontiguousarray(C_s[::st]))
        Mc = torch.from_numpy(np.ascontiguousarray(M_s[::st]))
        D, dm = _deriv_tokens(Cc[:, 0] / gs, Cc[:, 1] / gs, Cc[:, 2] / hs, Mc, sx, sy)
        d2 = (D.double() ** 2).sum((0, 1)) / dm.double().sum().clamp(min=1.0)
        d = torch.sqrt(d2).numpy()
        dsc = np.where(np.isfinite(d) & (d > 1e-8), d, 1.0).astype(np.float32)
        del Cc, Mc, D, dm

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
        return CellKernelNet(c_a, c_b, gs, hs, sx, sy, dsc)

    # Two seeds, equal wall-clock slices.
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.88 * (m + 1) / M_ens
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

    # Shrink the cell-kernel correction toward the linear model on the
    # held-out latitude block (one shared alpha keeps equivariance).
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

    # ---- test: row vectors for the whole set first, because the local
    # energy is a statistic over all passes of a cell (inputs only) ----------
    n_test = len(X_test)
    out = np.zeros((n_test, 2), dtype=np.float32)
    if n_test == 0:
        return out
    f_test = X_test[:, -1].copy()
    Vl_all = _lin_vectors(X_test)
    gw_t = _fw(f_test, f0)
    Vl_all[:, 0] *= gw_t[:, None]
    Vl_all /= vscale[None, :, None]
    if noise > 0:
        e_t = (Vl_all[:, 0].astype(np.float64) ** 2).sum(axis=1)
        s_t = _snr(_local_energy(f_test, X_test[:, iM + CI], e_t), noise)
        Vl_all[:, 0] *= (s_t / g_scale)[:, None]
        gw_t = gw_t * s_t
    Vl_all = _nz(Vl_all)

    step = 100_000
    for i in range(0, n_test, step):
        Vl = Vl_all[i:i + step]
        pred = _linear(Vl)
        if keep and alpha > 0.0:
            Cc, Mc = _cells(X_test[i:i + step], None, gw_t[i:i + step])
            pred = pred + alpha * (_predict_nets(keep, Cc, Mc, Vl, device) - pred)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
