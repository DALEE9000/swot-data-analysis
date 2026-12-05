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

EQUIVARIANT GATED VECTOR BASIS (gen001_02). The predictor is

    (u, v) = sum_k [ a_k(s) * V_k + b_k(s) * J V_k ],   J (x, y) = (-y, x)

where V_k are K locally observed vectors (geostrophic velocity: 3x3 mean,
centre minus 3x3 mean, 9x9 mean minus 3x3 mean; wind; wind * |wind|; the
advective acceleration (u.grad)u; the mean current, see below) and s is a
vector of rotation-INVARIANT scalars (speeds, current-wind angle, vorticity,
divergence, strain, Okubo-Weiss, ssha statistics, missingness). (a_k, b_k)
is a complex gain: a scale and a turn. It equals a closed-form constant
(the calibrated linear model) plus a bounded MLP correction of s.
There is no intercept and no absolute-orientation or location input, so the
model is exactly equivariant to any rotation of the horizontal plane.
mdt is used ONLY to detect the grid axis directions. f is used only for the
latitude bands (validation split, loss weights, robust gain fit).
Northern-hemisphere data only: the turn gains b_k and the vorticity-like
pseudo-scalars would need a sign(f) factor to cover the southern hemisphere.

GROUP-R^2 WEIGHTS (gen001_03). Every valid target entry carries the weight
1 / ((band count + N0_BAND) * band variance of that component), so the
weighted squared error is the mean over latitude bands of (1 - R^2_u) and
(1 - R^2_v), which is what the fitness measures per region.

BLOCKED LATITUDE CROSS-VALIDATION (gen002_00). Occupied bands are cut into
N_BLOCKS contiguous latitude blocks; one whole block validates the gain
network (early stopping, LR schedule, shrinkage alpha); the ridge strength
of the closed-form gains is chosen by exact leave-one-block-out error over
the remaining blocks, preferring the largest ridge within CV_TOL of the best.

MEAN-CURRENT SPLIT (gen002_02). The mean current (3x3 mean of ugos - ugosa)
is a seventh basis vector with its own constant complex gain. It is
LINEAR-ONLY: the MLP correction is masked to zero for it and it is never an
invariant input.

HALF-ADVERSARIAL BAND-ROBUST GAINS (this generation's one change). The
constant gains were a pooled ridge fit, so bands where the basis vectors
predict well set an amplitude that over-predicts where they do not, and
over-prediction is what drives R^2 negative on an unseen coast. They are now
the solution of

    max_c  (1 - RHO) * mean_g f_g(c) + RHO * min_g f_g(c),
    f_g(c) = 1 - (weighted SSE of c on band g) / (weighted sum y^2 on band g)

over the training latitude bands g (explained fraction per band). By the
minimax theorem this equals min over band mixture weights w of a convex
function whose gradient is f_g at the ridge solution for w, so it is solved
by exponentiated gradient on w with a closed-form 14 x 14 solve per step.
The gain network then trains under the same final mixture (entry weights
times w_g / band energy), so the robust gains are a stationary point of its
loss and it cannot undo the shrinkage with a constant shift. Validation
(early stopping, alpha) keeps the plain group-R^2 weights on the held-out
block.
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
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands (blocked CV)
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_VEC = 7                  # number of basis vectors
I_MEAN = 6                 # index of the mean-current vector (linear-only)
GAIN_BOUND = 1.5           # max |MLP correction| per gain (unit-RMS basis, unit-RMS target)
INV_CLIP = 5.0             # clip on standardized invariants (out-of-range coasts)
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights (keeps SGD noise bounded)
LAM_GRID = (1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)   # ridge, relative to trace(G)/dim
CV_TOL = 0.003             # prefer the largest ridge within this of the best CV (1 - R^2)
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0              # step size (explained fractions are O(0.1 - 1))
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
W_DRO_CLIP = (0.01, 50.0)  # clip on the mean-1 robust entry weights


def _axis_signs(X):
    """(sx, sy): +1 if the stencil index dx points east / dy points north,
    -1 if reversed. Detected from geostrophy on the raw matrix (ugosa =
    -(g/f) d(ssha)/dy, vgosa = (g/f) d(ssha)/dx). Defaults to +1 when
    undetermined."""
    step = max(1, len(X) // 200_000)
    S = X[::step]
    i_h = FEATURES.index("ssha_filtered") * NC
    ua = S[:, FEATURES.index("ugosa_filtered") * NC + CI].astype(np.float64)
    va = S[:, FEATURES.index("vgosa_filtered") * NC + CI].astype(np.float64)
    dy = (S[:, i_h + CI + KF] - S[:, i_h + CI - KF]).astype(np.float64)
    dx = (S[:, i_h + CI + 1] - S[:, i_h + CI - 1]).astype(np.float64)
    sf = np.sign(np.nan_to_num(S[:, -1].astype(np.float64), nan=1.0))
    sf[sf == 0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cy = np.nanmean(sf * ua * dy)
        cx = np.nanmean(sf * va * dx)
    sy = -1.0 if (np.isfinite(cy) and cy > 0) else 1.0   # dy north => cy < 0
    sx = -1.0 if (np.isfinite(cx) and cx < 0) else 1.0   # dx east  => cx > 0
    return sx, sy


def _spatial_split(f_col, seed):
    """Blocked latitude split from the Coriolis column. Occupied 2-degree
    bands (sorted by latitude) are cut into contiguous blocks; one whole
    block is the validation set.
    Returns (train_idx, val_idx, band_rank, band_counts, row_block, val_block);
    row_block is None when the fallback (last 10 % of rows) is used."""
    n = len(f_col)
    s = np.clip(np.nan_to_num(f_col.astype(np.float64), nan=0.0) / TWO_OMEGA_1E4,
                -1.0, 1.0)
    band = np.floor(np.degrees(np.arcsin(s)) / BAND_DEG).astype(np.int64)
    uniq, inv, counts = np.unique(band, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    nb = len(uniq)
    if nb >= 4:
        G = min(N_BLOCKS, nb)
        block_of_band = (np.arange(nb) * G) // nb
        row_block = block_of_band[inv]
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
            return (np.flatnonzero(~is_val), np.flatnonzero(is_val), inv, counts,
                    row_block, best[1])
    n_val = max(1, int(n * 0.1))
    return np.arange(0, n - n_val), np.arange(n - n_val, n), inv, counts, None, -1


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
    return np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _build(X, sx, sy, chunk=200_000):
    """Raw matrix -> (V, S): V (n, K_VEC, 2) basis vectors in (east, north)
    components, S (n, n_inv) rotation-invariant scalars. Physical units,
    unscaled. Chunked so no wide intermediate copy of X is made."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    off = (KF - 3) // 2
    I3 = [(off + dy) * KF + (off + dx) for dy in range(3) for dx in range(3)]
    iH, iU, iV = (FEATURES.index(f) * NC for f in
                  ("ssha_filtered", "ugos_filtered", "vgos_filtered"))
    iUA, iVA = FEATURES.index("ugosa_filtered") * NC, FEATURES.index("vgosa_filtered") * NC
    iWU, iWV = FEATURES.index("era5_u") * NC, FEATURES.index("era5_v") * NC
    eps = 1e-6
    V_out, S_out = None, None

    def deriv(A, s):
        dx = sx * (A[:, CI + s] - A[:, CI - s]) / (2.0 * s)
        dy = sy * (A[:, CI + s * KF] - A[:, CI - s * KF]) / (2.0 * s)
        return _nz(dx), _nz(dy)

    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U = X[i:j, iU:iU + NC]
        Vv = X[i:j, iV:iV + NC]
        H = X[i:j, iH:iH + NC]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u9, v9 = np.nanmean(U, axis=1), np.nanmean(Vv, axis=1)
            u3, v3 = np.nanmean(U[:, I3], axis=1), np.nanmean(Vv[:, I3], axis=1)
            wu = np.nanmean(X[i:j, iWU:iWU + NC][:, I3], axis=1)
            wv = np.nanmean(X[i:j, iWV:iWV + NC][:, I3], axis=1)
            # mean current = total minus anomaly geostrophic velocity (static per cell)
            mu = np.nanmean(U[:, I3] - X[i:j, iUA:iUA + NC][:, I3], axis=1)
            mv = np.nanmean(Vv[:, I3] - X[i:j, iVA:iVA + NC][:, I3], axis=1)
            spread = np.sqrt(np.nanvar(U, axis=1) + np.nanvar(Vv, axis=1))
            hmean = np.nanmean(H, axis=1)
            hstd = np.nanstd(H, axis=1)
        u9, v9, wu, wv = _nz(u9), _nz(v9), _nz(wu), _nz(wv)
        mu, mv = _nz(mu), _nz(mv)
        spread, hmean, hstd = _nz(spread), _nz(hmean), _nz(hstd)
        u3 = np.where(np.isfinite(u3), u3, u9)
        v3 = np.where(np.isfinite(v3), v3, v9)
        uc, vc = U[:, CI], Vv[:, CI]
        m1 = (~(np.isfinite(uc) & np.isfinite(vc))).astype(np.float32)
        u1 = np.where(np.isfinite(uc), uc, u3)
        v1 = np.where(np.isfinite(vc), vc, v3)
        missfrac = np.isnan(U).mean(axis=1)

        ux, uy = deriv(U, 1)
        vx, vy = deriv(Vv, 1)
        ux3, uy3 = deriv(U, 3)
        vx3, vy3 = deriv(Vv, 3)
        vort1, div1 = vx - uy, ux + vy
        str1 = np.sqrt((ux - vy) ** 2 + (vx + uy) ** 2)
        vort3, div3 = vx3 - uy3, ux3 + vy3
        str3 = np.sqrt((ux3 - vy3) ** 2 + (vx3 + uy3) ** 2)
        ow1 = str1 ** 2 - vort1 ** 2
        advx = u1 * ux + v1 * uy
        advy = u1 * vx + v1 * vy
        hx, hy = deriv(H, 1)
        h1 = np.where(np.isfinite(H[:, CI]), H[:, CI], hmean)
        lap = _nz(H[:, CI + 1] + H[:, CI - 1] + H[:, CI + KF] + H[:, CI - KF]
                  - 4.0 * H[:, CI])

        sp1 = np.sqrt(u1 * u1 + v1 * v1)
        sp3 = np.sqrt(u3 * u3 + v3 * v3)
        sp9 = np.sqrt(u9 * u9 + v9 * v9)
        spw = np.sqrt(wu * wu + wv * wv)
        dgw = u3 * wu + v3 * wv
        xgw = u3 * wv - v3 * wu
        dg9 = u1 * u9 + v1 * v9
        xg9 = u1 * v9 - v1 * u9

        Vc = np.stack([
            np.stack([u3, v3], axis=1),
            np.stack([u1 - u3, v1 - v3], axis=1),
            np.stack([u9 - u3, v9 - v3], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([advx, advy], axis=1),
            np.stack([mu, mv], axis=1),          # I_MEAN: linear-only
        ], axis=1).astype(np.float32)
        Sc = np.stack([
            sp1, sp3, sp9, spw,
            dgw, xgw, dgw / (sp3 * spw + eps), xgw / (sp3 * spw + eps),
            dg9 / (sp1 * sp9 + eps), xg9 / (sp1 * sp9 + eps),
            vort1, div1, str1, vort3, div3, str3, ow1,
            np.sqrt(advx * advx + advy * advy),
            h1, hstd, lap, np.sqrt(hx * hx + hy * hy),
            spread, missfrac, m1,
        ], axis=1).astype(np.float32)
        if V_out is None:
            V_out = np.empty((n,) + Vc.shape[1:], dtype=np.float32)
            S_out = np.empty((n, Sc.shape[1]), dtype=np.float32)
        V_out[i:j] = _nz(Vc)
        S_out[i:j] = _nz(Sc)
    if V_out is None:
        V_out = np.zeros((0, K_VEC, 2), dtype=np.float32)
        S_out = np.zeros((0, 25), dtype=np.float32)
    return V_out, S_out


def _combine(a, b, V):
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x). Works for torch
    tensors and numpy arrays; a, b broadcast against (n, K)."""
    vx, vy = V[..., 0], V[..., 1]
    pu = (a * vx - b * vy).sum(-1)
    pv = (a * vy + b * vx).sum(-1)
    return pu, pv


def _gram(V, Y, WM, idx, chunk=500_000):
    """Weighted normal-equation statistics of the complex-gain regression on
    rows idx: (G, rhs, sum w y^2, sum w). Weighted SSE of any coefficient
    vector c on these rows is c'Gc - 2 c'rhs + yy."""
    d = 2 * K_VEC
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
    return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)


def _cv_ridge(stats):
    """stats: list of per-block (G, rhs, yy, sw). Ridge strength by exact
    leave-one-block-out weighted error (= mean band 1 - R^2 on blocks the
    gains never saw); the largest ridge within CV_TOL of the best wins.
    Returns (c, lam): the pooled ridge gains (2 * K_VEC,) and the strength."""
    Gt = sum(s[0] for s in stats)
    rt = sum(s[1] for s in stats)
    lam_best = LAM_GRID[0]
    if len(stats) >= 3:
        scores = []
        for lam in LAM_GRID:
            err, den = 0.0, 0.0
            for G, r, yy, sw in stats:
                c = _solve(Gt - G, rt - r, lam)
                err += float(c @ G @ c - 2.0 * (c @ r) + yy)
                den += sw
            scores.append(err / max(den, 1e-12))
        scores = np.asarray(scores, dtype=np.float64)
        if np.isfinite(scores).any():
            best = np.nanmin(np.where(np.isfinite(scores), scores, np.nan))
            ok = [l for l, sc in zip(LAM_GRID, scores)
                  if np.isfinite(sc) and sc <= best + CV_TOL]
            lam_best = max(ok)
    return _solve(Gt, rt, lam_best), lam_best


def _dro_gains(band_stats, band_rows, lam_rel, c_fallback):
    """Half-adversarial band-robust gains.

    band_stats: {band: (G, rhs, yy, sw)} on training rows; band_rows: rows
    per band. Maximises (1 - RHO) * mean_g f_g + RHO * min_g f_g, with
    f_g(c) = (2 c'r_g - c'G_g c) / yy_g the explained fraction of band g.
    Solved as min over the adversary's band distribution q (convex) by
    exponentiated gradient; the gradient at q is f_g of the ridge solution
    under the mixture w = (1 - RHO) * uniform + RHO * q.
    Returns (c, {band: w_g / yy_g}) or (c_fallback, None) when there are too
    few bands to be robust against."""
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
    """Invariants -> bounded correction to the complex gains. Last layer is
    zero-initialised so training starts exactly at the linear model. The
    correction is masked to zero for the mean-current vector (I_MEAN), whose
    gain stays the closed-form constant."""

    def __init__(self, n_inv, c_a, c_b, hidden=(128, 128), dropout=0.1):
        super().__init__()
        layers, d = [], n_inv
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 2 * K_VEC)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("c_a", torch.as_tensor(c_a).view(1, K_VEC))
        self.register_buffer("c_b", torch.as_tensor(c_b).view(1, K_VEC))
        gate = torch.ones(1, 2 * K_VEC)
        gate[0, I_MEAN] = 0.0
        gate[0, K_VEC + I_MEAN] = 0.0
        self.register_buffer("gate", gate)

    def forward(self, s, V):
        delta = GAIN_BOUND * torch.tanh(self.head(self.body(s))) * self.gate
        a = self.c_a + delta[:, :K_VEC]
        b = self.c_b + delta[:, K_VEC:]
        pu, pv = _combine(a, b, V)
        return torch.stack([pu, pv], dim=1)


def _weighted_mse(pred, target, w):
    """w (n, 2): entry weights, zero where the target is invalid."""
    return ((pred - target).pow(2) * w).sum() / w.sum().clamp(min=1e-8)


def _val_mse(net, S_v, V_v, Y_v, W_v, device, bs=32768):
    """Weighted MSE on the held-out block = mean band (1 - R^2)."""
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(S_v), bs):
            p = net(S_v[i:i + bs].to(device), V_v[i:i + bs].to(device))
            w = W_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * w).sum())
            den += float(w.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, c_a, c_b,
                  S_t, V_t, Y_t, W_t, S_v, V_v, Y_v, W_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    net = GainNet(S_t.shape[1], c_a, c_b).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 8192, 7
    n_train = len(S_t)
    best_val = _val_mse(net, S_v, V_v, Y_v, W_v, device)   # the linear model
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(S_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            pred = net(S_t[idx].to(device), V_t[idx].to(device))
            loss = _weighted_mse(pred, Y_t[idx].to(device), W_t[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if bi % 100 == 0 and time.time() > deadline:
                out_of_time = True
                break
        val = _val_mse(net, S_v, V_v, Y_v, W_v, device)
        sched.step(val)
        if val < best_val - 1e-7:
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
                acc += net(s, v)
            out[i:i + bs] = (acc / len(nets)).cpu().numpy()
    return out


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(params["device"])
    max_epochs = int(params["max_epochs"])
    time_budget_s = float(params["time_budget_s"])
    t0 = time.time()

    sx, sy = _axis_signs(X_train)
    train_idx, val_idx, band_rank, band_counts, row_block, val_block = _spatial_split(
        X_train[:, -1].copy(), seed)
    nb = len(band_counts)

    V, S = _build(X_train, sx, sy)

    # Global scales only (one scalar per basis vector, one for the target):
    # per-component scaling would break rotation equivariance.
    vscale = np.sqrt((V[train_idx].astype(np.float64) ** 2).mean(axis=(0, 2)))
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]
    s_mean = S[train_idx].mean(axis=0).astype(np.float32)
    s_std = S[train_idx].std(axis=0)
    s_std = np.where(np.isfinite(s_std) & (s_std > 1e-8), s_std, 1.0).astype(np.float32)
    S = np.clip((S - s_mean) / s_std, -INV_CLIP, INV_CLIP).astype(np.float32)

    Y = np.asarray(Y_train, dtype=np.float32)
    mask = np.isfinite(Y).astype(np.float32)
    Ys = np.nan_to_num(Y, nan=0.0)
    ystd = float(np.sqrt((Ys[train_idx] ** 2 * mask[train_idx]).sum()
                         / max(mask[train_idx].sum(), 1.0)))
    ystd = ystd if np.isfinite(ystd) and ystd > 1e-6 else 1.0
    Ys = (Ys / ystd).astype(np.float32)

    # Group-R^2 entry weights (gen001_03): each latitude band and component
    # contributes MSE / its own variance, bands weighted equally.
    WM = _group_r2_weights(Ys, mask, band_rank, nb)
    del mask

    # Normal-equation statistics per latitude band, training rows only (the
    # validation block never enters the gains).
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

    # Ridge strength by leave-one-latitude-block-out over the band sums.
    if band_stats and row_block is not None:
        block_of_band = np.zeros(nb, dtype=np.int64)
        block_of_band[band_rank] = row_block
        per_block = {}
        for b, st in band_stats.items():
            g = int(block_of_band[b])
            if g in per_block:
                per_block[g] = tuple(x + y for x, y in zip(per_block[g], st))
            else:
                per_block[g] = st
        stats = list(per_block.values())
    elif band_stats:
        stats = [tuple(sum(st[k] for st in band_stats.values()) for k in range(4))]
    else:
        stats = [_gram(V, Ys, WM, train_idx)]
    c_ridge, lam = _cv_ridge(stats)
    del row_block, stats

    # This generation: half-adversarial band-robust gains, and the matching
    # entry weights for the gain network.
    c, band_fac = _dro_gains(band_stats, band_rows, lam, c_ridge)
    c = np.asarray(c, dtype=np.float32)
    c_a, c_b = c[:K_VEC], c[K_VEC:]
    W_train = WM[train_idx]
    if band_fac is not None:
        fac = np.full(nb, float(np.mean(list(band_fac.values()))), dtype=np.float64)
        for b, v in band_fac.items():
            fac[b] = v
        Wd = W_train.astype(np.float64) * fac[tb][:, None]
        tot = float((W_train > 0).sum())
        if tot > 0 and Wd.sum() > 0:
            Wd /= Wd.sum() / tot
            Wd = np.where(W_train > 0, np.clip(Wd, W_DRO_CLIP[0], W_DRO_CLIP[1]), 0.0)
            Wd /= Wd.sum() / tot
            W_train = _nz(Wd).astype(np.float32)
        del Wd
    del band_stats, tb

    S_t, V_t, Y_t = (torch.from_numpy(a[train_idx]) for a in (S, V, Ys))
    W_t = torch.from_numpy(W_train)
    S_v, V_v, Y_v, W_v = (torch.from_numpy(a[val_idx]) for a in (S, V, Ys, WM))
    del S, V, WM, W_train

    if device.type == "cuda":
        try:
            S_t, V_t, Y_t, W_t = (a.to(device) for a in (S_t, V_t, Y_t, W_t))
            S_v, V_v, Y_v, W_v = (a.to(device) for a in (S_v, V_v, Y_v, W_v))
        except RuntimeError:
            torch.cuda.empty_cache()
            S_t, V_t, Y_t, W_t = (a.cpu() for a in (S_t, V_t, Y_t, W_t))
            S_v, V_v, Y_v, W_v = (a.cpu() for a in (S_v, V_v, Y_v, W_v))

    # Two seeds of the gain network, equal wall-clock slices.
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.90 * (m + 1) / M_ens
        if time.time() > deadline:
            break
        members.append(_train_member(
            seed + 101 * m, deadline, device, max_epochs, c_a, c_b,
            S_t, V_t, Y_t, W_t, S_v, V_v, Y_v, W_v))
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    keep = []
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # Shrinkage of the gated correction toward the linear model, fitted on
    # the held-out contiguous latitude block under the group-R^2 weights;
    # one shared alpha for u and v keeps the predictor equivariant.
    alpha = 0.0
    if keep and len(S_v) > 0:
        lin_v = _linear(V_v.cpu().numpy())
        r = (_predict_nets(keep, S_v, V_v, device) - lin_v).astype(np.float64)
        t = (Y_v.cpu().numpy() - lin_v).astype(np.float64)
        wv = W_v.cpu().numpy().astype(np.float64)
        num = float((r * t * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))

    del S_t, V_t, Y_t, W_t, S_v, V_v, Y_v, W_v

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    for i in range(0, len(X_test), 200_000):
        Vc, Sc = _build(X_test[i:i + 200_000], sx, sy)
        Vc /= vscale[None, :, None]
        Sc = np.clip((Sc - s_mean) / s_std, -INV_CLIP, INV_CLIP).astype(np.float32)
        pred = _linear(Vc)
        if keep and alpha > 0.0:
            pred = pred + alpha * (_predict_nets(keep, Sc, Vc, device) - pred)
        out[i:i + 200_000] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
