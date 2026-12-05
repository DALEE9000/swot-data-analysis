"""SWOTxAI evolve candidate, hourly run v3: the seed (daily transfer champion without its network)
plus FOUR hourly row vectors in the closed-form complex-gain model:
  - slab-model inertial current (slab_u, slab_v; given, 4-day damping, 25 m),
  - ERA5 wind at the target hour (w_u_lag0h, w_v_lag0h),
  - short-memory inertial current: |w|w at lags 0..24 h through the slab kernel
    exp(-(r + i f) s), r = 1 / T_MEM_H, phase per row from the Coriolis column,
  - stress memory: the same weights without the inertial phase.
THIS GENERATION: out-of-distribution guard. Each (RMS-scaled) row vector's norm is capped at its
train 99.9th-percentile norm (direction kept, so the model stays rotation-equivariant), identically
in training and prediction; the predicted speed is capped at the train 99.9th-percentile target
speed. Targets extrapolation at unseen latitude extremes (Gulf of Alaska) where quadratic wind
vectors blow up and drive R^2 strongly negative.
All other machinery is the seed's. Original header follows.
"""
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

See the seed for the full description of the linear model (gate, latitude
attenuation prior, compressed companions, centre-referencing correction,
band-robust gains, half-adversarial held-out shrinkage).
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
EXTRA = (["offset_h"]
         + [f"w_u_lag{h}h" for h in (0, 3, 6, 9, 12, 15, 18, 21, 24, 36, 48)]
         + [f"w_v_lag{h}h" for h in (0, 3, 6, 9, 12, 15, 18, 21, 24, 36, 48)]
         + ["slab_u", "slab_v"])
KF = 9                     # stencil window stored in data.npz
NC = KF * KF
CI = NC // 2
NST = len(FEATURES) * NC
_OFF = (KF - 3) // 2
I3 = [(_OFF + dy) * KF + (_OFF + dx) for dy in range(3) for dx in range(3)]
iH, iU, iV, iUA, iVA, iWU, iWV = (FEATURES.index(f) * NC for f in (
    "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered",
    "vgosa_filtered", "era5_u", "era5_v"))
_XS = (np.arange(NC) % KF - KF // 2).astype(np.float32)
_YS = (np.arange(NC) // KF - KF // 2).astype(np.float32)
BAND_DEG = 2.0
N_BLOCKS = 5
TWO_OMEGA_1E4 = 1.4584
# Row vectors: 7 stencil-derived (g9, wind, wind|wind|, mean current, c(g9),
# c(mean), centre correction) + 4 hourly (slab current, wind at target hour,
# short-memory inertial current, stress memory).
K_BASE = 7
K_HOUR = 4
K_LIN = K_BASE + K_HOUR
SWOT_VECS = [0, 3, 4, 5, 6]
# Short-memory slab kernel.
LAGS_K = (0, 3, 6, 9, 12, 15, 18, 21, 24)   # hours before the target hour, uniform 3 h grid
T_MEM_H = 24.0                              # e-folding memory of the kernel, hours
PHASE_PER_H = 0.36                          # f_1e4 * 1e-4 s^-1 * 3600 s/h
# Out-of-distribution guard (this generation).
NORM_Q = 0.999                              # row-vector norm cap quantile (train)
SPEED_Q = 0.999                             # predicted-speed cap quantile (train targets)
COMP_E = 0.1
PLANE_RIDGE = 2.0
CORR_CLIP = 0.5
RES_BOUND = 3.0
FEAT_CLIP = 5.0
N_SUB = 500_000
N_VAL = 150_000
N0_BAND = 2000.0
VAR_FLOOR = 0.05
W_CLIP = (0.02, 20.0)
LAM_REL = 0.1
RHO = 0.5
DRO_ITERS = 400
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000
W_DRO_CLIP = (0.01, 50.0)
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004
SHRINK_SWEEPS = 200
RHO_S = 0.5
SHRINK_DRO_ITERS = 200
SHRINK_INNER = 20
ADV_MIN_SHARE = 0.05
GATE_Q = 0.01
GATE_LO = 0.75
GATE_MAX = 0.5
GATE_MIN_ROWS = 1000


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _clip_norm(V, cap, chunk=500_000):
    """In place: scale each row vector V[i, k] (2-vector) so its norm <= cap[k]."""
    for i in range(0, len(V), chunk):
        Vc = V[i:i + chunk]
        nrm = np.sqrt((Vc * Vc).sum(-1))
        fac = np.minimum(1.0, cap[None, :] / np.maximum(nrm, 1e-12))
        Vc *= fac[..., None].astype(V.dtype)


def _hourly_vectors(X, chunk=500_000):
    """(n, K_HOUR, 2) float32: slab current, ERA5 wind at the target hour,
    short-memory inertial current and stress memory. Zeros when the matrix
    carries no hourly columns.

    With tau = |w| w (complex u + i v) at lag s hours before the target hour
    and kernel weights k_s = dt_s * exp(-s / T_MEM_H) (trapezoid dt_s):
      inertial = sum_s k_s tau_s exp(-i f s)   (slab solution, d/dt Z = -(r + i f) Z + tau)
      memory   = sum_s k_s tau_s
    f s = f_1e4 * PHASE_PER_H * s_hours, per row from the Coriolis column."""
    n = len(X)
    out = np.zeros((n, K_HOUR, 2), dtype=np.float32)
    if X.shape[1] != NST + len(EXTRA) + 1:
        return out
    isu, isv = NST + EXTRA.index("slab_u"), NST + EXTRA.index("slab_v")
    i0u, i0v = NST + EXTRA.index("w_u_lag0h"), NST + EXTRA.index("w_v_lag0h")
    iu = [NST + EXTRA.index(f"w_u_lag{h}h") for h in LAGS_K]
    iv = [NST + EXTRA.index(f"w_v_lag{h}h") for h in LAGS_K]
    lag = np.asarray(LAGS_K, dtype=np.float64)
    dt = np.full(len(lag), 3.0)
    dt[0] = dt[-1] = 1.5
    kw = (dt * np.exp(-lag / T_MEM_H))[None, :]
    ph = (PHASE_PER_H * lag)[None, :]
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        Xc = X[i:j]
        out[i:j, 0, 0] = _nz(Xc[:, isu])
        out[i:j, 0, 1] = _nz(Xc[:, isv])
        out[i:j, 1, 0] = _nz(Xc[:, i0u])
        out[i:j, 1, 1] = _nz(Xc[:, i0v])
        wu = _nz(Xc[:, iu].astype(np.float64))
        wv = _nz(Xc[:, iv].astype(np.float64))
        sp = np.sqrt(wu * wu + wv * wv)
        tu, tv = wu * sp, wv * sp
        th = _nz(Xc[:, -1].astype(np.float64))[:, None] * ph
        cs, sn = np.cos(th), np.sin(th)
        out[i:j, 2, 0] = _nz(((tu * cs + tv * sn) * kw).sum(1))
        out[i:j, 2, 1] = _nz(((tv * cs - tu * sn) * kw).sum(1))
        out[i:j, 3, 0] = _nz((tu * kw).sum(1))
        out[i:j, 3, 1] = _nz((tv * kw).sum(1))
    return out


def _fw(f_col, f0):
    f = np.asarray(f_col, dtype=np.float64)
    if f0 <= 0:
        return np.ones(len(f), dtype=np.float32)
    f2 = f * f
    w = f2 / (f2 + f0 * f0)
    return np.where(np.isfinite(w), w, 1.0).astype(np.float32)


def _axis_signs(X):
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
    if not (q_hi > 0):
        return np.ones(len(q), dtype=np.float32)
    lo = GATE_LO * q_hi
    s = np.clip((np.asarray(q, dtype=np.float64) - lo) / max(q_hi - lo, 1e-6), 0.0, 1.0)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def _compress(x, y):
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _centre_correction(U, Vv):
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
    det = sxx * syy - sxy * sxy
    out = []
    for F in (U, Vv):
        Fz = np.where(Mg, F, np.float32(0.0))
        bx = np.einsum("ij,ij->i", X0, Fz)
        by = np.einsum("ij,ij->i", Y0, Fz)
        gx = (syy * bx - sxy * by) / det
        gy = (sxx * by - sxy * bx) / det
        out.append(np.clip(_nz(-(gx * cx + gy * cy)), -CORR_CLIP, CORR_CLIP))
    return out[0], out[1]


def _lin_vectors(X, chunk=200_000):
    """Stripped matrix (stencil + f) -> (V (n, K_BASE, 2), q, cen)."""
    assert X.shape[1] == NST + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_BASE, 2), dtype=np.float32)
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
        out[i:j] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
            np.stack([gcu, gcv], axis=1),
            np.stack([mcu, mcv], axis=1),
            np.stack([du, dv], axis=1),
        ], axis=1)).astype(np.float32)
    return out, q, cen


def _combine(a, b, V):
    vx, vy = V[..., 0], V[..., 1]
    pu = (a * vx - b * vy).sum(-1)
    pv = (a * vy + b * vx).sum(-1)
    return pu, pv


def _gram(V, Y, WM, idx, chunk=500_000):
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
    n_blocks = min(N_BLOCKS, nb)
    per_block = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        per_block[g] = st if g not in per_block else tuple(
            x + y for x, y in zip(per_block[g], st))
    return list(per_block.values())


def _vec_index(j, n_cand):
    """Extended-basis indices of candidate j in K_LIN order. Extended basis:
    [g9 x n_cand, wind, wind|wind|, mean x n_cand, c(g9) x n_cand,
    c(mean) x n_cand, d x n_cand, K_HOUR hourly vectors]."""
    h0 = 5 * n_cand + 2
    return [j, n_cand, n_cand + 1, n_cand + 2 + j,
            2 * n_cand + 2 + j, 3 * n_cand + 2 + j, 4 * n_cand + 2 + j] + [
                h0 + k for k in range(K_HOUR)]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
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
    s = s.copy()
    K = len(s)
    tiny = 1e-12 * max(float(np.trace(A)), 1e-30)
    for _ in range(sweeps):
        for k in range(K):
            if A[k, k] <= tiny:
                continue
            rest = float(A[k] @ s) - A[k, k] * s[k]
            s[k] = min(1.0, max(0.0, (bv[k] - rest) / A[k, k]))
    return s


def _cv_shrink(band_stats, nb):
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
        E = np.zeros((K, 2 * K), dtype=np.float64)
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


def train_and_predict(X_train, Y_train, X_test, params):
    # Hourly row vectors are read before the stencil-only view is formed.
    H_tr = _hourly_vectors(X_train)
    H_te = _hourly_vectors(X_test)
    if X_train.shape[1] != NST + 1:
        X_train = np.concatenate([X_train[:, :NST], X_train[:, -1:]], axis=1)
        X_test = np.concatenate([X_test[:, :NST], X_test[:, -1:]], axis=1)
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    f_col = X_train[:, -1].copy()
    train_idx, val_idx, band_rank, band_counts = _spatial_split(f_col, seed)
    nb = len(band_counts)

    Vr, q_tr, cen_tr = _lin_vectors(X_train)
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
         H_tr], axis=1)
    del Vr, f_col, fws, H_tr
    kx = V.shape[1]
    vscale = np.zeros(kx, dtype=np.float64)
    for k in range(kx):
        vscale[k] = np.sqrt((V[train_idx, k].astype(np.float64) ** 2).mean())
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    # OOD guard: cap each row vector's norm at its train NORM_Q quantile.
    sub = train_idx[::max(1, len(train_idx) // N_SUB)]
    nrm = np.sqrt((V[sub].astype(np.float64) ** 2).sum(-1))
    vcap = np.quantile(nrm, NORM_Q, axis=0)
    vcap = np.where(np.isfinite(vcap) & (vcap > 1e-8), vcap, np.inf).astype(np.float32)
    del nrm
    _clip_norm(V, vcap)

    Y = np.asarray(Y_train, dtype=np.float32)
    both = np.isfinite(Y).all(1)
    sp_tr = np.sqrt((Y[both].astype(np.float64) ** 2).sum(1))
    speed_cap = float(np.quantile(sp_tr, SPEED_Q)) if len(sp_tr) else np.inf
    speed_cap = speed_cap if np.isfinite(speed_cap) and speed_cap > 0 else np.inf
    del both, sp_tr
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
    vscale = vscale[vec]
    vcap = vcap[vec]

    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(np.ascontiguousarray(V[:, vec]), Ys, WM, train_idx)
    del V, Ys, WM
    c_ridge = _solve(Gt, rt, LAM_REL)
    c, _ = _dro_gains(band_stats, band_rows, LAM_REL, c_ridge)
    shrink = _cv_shrink(band_stats, nb)
    c = np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink])
    c = _nz(c).astype(np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    del band_stats

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vb, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        w_c = s_c * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vb[:, k] *= w_c[:, None]
        Vl = np.concatenate([Vb, H_te[i:i + step]], axis=1)
        Vl /= vscale[None, :, None]
        _clip_norm(Vl, vcap)
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vl)
        P = _nz(np.stack([pu, pv], axis=1) * ystd)
        sp = np.sqrt((P * P).sum(1))
        P *= np.minimum(1.0, speed_cap / np.maximum(sp, 1e-12))[:, None].astype(np.float32)
        out[i:i + step] = P
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
