"""SWOTxAI evolve candidate, hourly run v3. Parent: gen000_00 (the daily transfer champion
without its network). THIS GENERATION: the closed-form complex-gain model gains K_HOUR = 6
hourly row vectors built from the extra columns (slab inertial current, wind at the target
hour, inertially rotated 24 h stress memory, unrotated 24 h stress memory, rotated 8 h and
48 h stress memories). They are appended after the parent's seven vectors in the extended
basis, take part in the f0 search, the band-robust gain fit and the half-adversarial CV
shrinkage (which can switch any of them off), are NOT gated or latitude attenuated (they are
wind-derived), and are capped at the CAP_Q training magnitude quantile so extreme-wind rows
on unseen coasts do not extrapolate linearly. Every parent vector and index is unchanged.
Original header follows.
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

(Parent documentation: half-adversarial held-out shrinkage, centre-referenced
geostrophic vector, concave amplitude companions, latitude attenuation prior,
9x9-mean geostrophic vector, sparse-stencil support gate, cross-validated
per-vector shrinkage. The CNN ensemble is disabled, M_ens = 0.)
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
WLAGS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 36, 48)
EXTRA = (["offset_h"]
         + [f"w_u_lag{h}h" for h in WLAGS]
         + [f"w_v_lag{h}h" for h in WLAGS]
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
# Cell offsets from the centre in stencil index units (dx inner, dy outer).
_XS = (np.arange(NC) % KF - KF // 2).astype(np.float32)
_YS = (np.arange(NC) // KF - KF // 2).astype(np.float32)
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
# Hourly vectors (this generation).
LAGS_K = (0, 3, 6, 9, 12, 15, 18, 21, 24)
T_MEM_H = 24.0
PHASE_PER_H = 0.36         # f_1e4 * 0.36 = f * 3600 s: inertial phase per hour
MEM_EXTRA = ((LAGS_K, 8.0), (WLAGS, 48.0))
K_HOUR = 4 + len(MEM_EXTRA)
CAP_Q = 0.995
CAP_SUB = 500_000
# Row vectors of the linear model: g9, wind, wind|wind|, mean current,
# compressed g9, compressed mean current, centre-referencing correction of
# g9, then the K_HOUR hourly vectors.
K_BASE = 7
K_LIN = K_BASE + K_HOUR
HOUR_SEL = list(range(K_BASE, K_LIN))
SWOT_VECS = [0, 3, 4, 5, 6]  # SWOT-derived vectors: gated and latitude attenuated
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


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _trap(lags):
    """Trapezoid quadrature weights (h) for an irregular lag grid."""
    lg = np.asarray(lags, dtype=np.float64)
    d = np.empty_like(lg)
    d[1:-1] = 0.5 * (lg[2:] - lg[:-2])
    d[0] = 0.5 * (lg[1] - lg[0])
    d[-1] = 0.5 * (lg[-1] - lg[-2])
    return d


def _hourly_vectors(X, chunk=500_000):
    """Hourly row vectors (n, K_HOUR, 2) from the extra columns: slab current, wind at the
    target hour, rotated 24 h stress memory, unrotated 24 h stress memory, rotated 8 h and
    48 h stress memories. Zeros when the matrix has no hourly columns."""
    n = len(X)
    out = np.zeros((n, K_HOUR, 2), dtype=np.float32)
    if X.shape[1] != NST + len(EXTRA) + 1:
        return out
    isu, isv = NST + EXTRA.index("slab_u"), NST + EXTRA.index("slab_v")
    i0u, i0v = NST + EXTRA.index("w_u_lag0h"), NST + EXTRA.index("w_v_lag0h")
    iu = [NST + EXTRA.index(f"w_u_lag{h}h") for h in WLAGS]
    iv = [NST + EXTRA.index(f"w_v_lag{h}h") for h in WLAGS]
    nk = len(LAGS_K)
    lag = np.asarray(LAGS_K, dtype=np.float64)
    dt = np.full(len(lag), 3.0)
    dt[0] = dt[-1] = 1.5
    kw = (dt * np.exp(-lag / T_MEM_H))[None, :]
    ph = (PHASE_PER_H * lag)[None, :]
    ext = []
    for lags, tm in MEM_EXTRA:
        assert tuple(lags) == tuple(WLAGS[:len(lags)])
        lg = np.asarray(lags, dtype=np.float64)
        ext.append((len(lags), (_trap(lags) * np.exp(-lg / tm))[None, :],
                    (PHASE_PER_H * lg)[None, :]))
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
        tu_all, tv_all = wu * sp, wv * sp
        f = _nz(Xc[:, -1].astype(np.float64))[:, None]
        tu, tv = tu_all[:, :nk], tv_all[:, :nk]
        th = f * ph
        cs, sn = np.cos(th), np.sin(th)
        out[i:j, 2, 0] = _nz(((tu * cs + tv * sn) * kw).sum(1))
        out[i:j, 2, 1] = _nz(((tv * cs - tu * sn) * kw).sum(1))
        out[i:j, 3, 0] = _nz((tu * kw).sum(1))
        out[i:j, 3, 1] = _nz((tv * kw).sum(1))
        for m, (nl, kw2, ph2) in enumerate(ext):
            tu2, tv2 = tu_all[:, :nl], tv_all[:, :nl]
            th2 = f * ph2
            cs2, sn2 = np.cos(th2), np.sin(th2)
            out[i:j, 4 + m, 0] = _nz(((tu2 * cs2 + tv2 * sn2) * kw2).sum(1))
            out[i:j, 4 + m, 1] = _nz(((tv2 * cs2 - tu2 * sn2) * kw2).sum(1))
    return out


def _cap_vectors(V, ks, caps, chunk=500_000):
    """In place: scale vectors V[:, ks] so their magnitude does not exceed caps."""
    for i in range(0, len(V), chunk):
        Vc = V[i:i + chunk][:, ks]
        m = np.sqrt((Vc * Vc).sum(-1))
        s = np.minimum(1.0, caps[None, :] / np.maximum(m, 1e-12)).astype(np.float32)
        V[i:i + chunk, ks] = Vc * s[..., None]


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
    -1 if reversed. Detected from geostrophy on the raw matrix."""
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
    """Blocked latitude split from the Coriolis column. Returns
    (train_idx, val_idx, band_rank, band_counts)."""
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
    """Per-entry weights (n, 2) giving mean-over-bands (1 - R^2)."""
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
    """Sparse-stencil support gate, float32 (n,)."""
    if not (q_hi > 0):
        return np.ones(len(q), dtype=np.float32)
    lo = GATE_LO * q_hi
    s = np.clip((np.asarray(q, dtype=np.float64) - lo) / max(q_hi - lo, 1e-6), 0.0, 1.0)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def _compress(x, y):
    """Direction-preserving square-root compression."""
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _centre_correction(U, Vv):
    """Centre-referencing correction of the valid-cell mean velocity."""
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
    """Raw (stencil + f) matrix -> (V (n, K_BASE, 2), q, cen)."""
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
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x)."""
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
    """Extended-basis indices of candidate j in the K_LIN order. Extended basis:
    [g9 x n_cand, wind, wind|wind|, mean x n_cand, c(g9) x n_cand,
    c(mean) x n_cand, d x n_cand, hourly x K_HOUR]."""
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
    """Half-adversarial cross-validated per-vector shrinkage over latitude blocks."""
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
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Hourly vectors from the extra columns (zeros if absent), then reduce the
    # matrices to the stencil + f layout the daily backbone reads.
    H_tr = _hourly_vectors(X_train)
    H_te = _hourly_vectors(X_test)
    if X_train.shape[1] != NST + 1:
        X_train = np.concatenate([X_train[:, :NST], X_train[:, -1:]], axis=1)
        X_test = np.concatenate([X_test[:, :NST], X_test[:, -1:]], axis=1)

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

    # Support caps on the hourly (wind-derived) vectors.
    hour_full = list(range(5 * n_cand + 2, kx))
    rng_c = np.random.default_rng(seed + 2)
    sub_c = train_idx if len(train_idx) <= CAP_SUB else np.sort(
        rng_c.choice(train_idx, CAP_SUB, replace=False))
    Vs = V[sub_c][:, hour_full].astype(np.float64)
    caps = np.quantile(np.sqrt((Vs * Vs).sum(-1)), CAP_Q, axis=0) if len(sub_c) else \
        np.full(len(hour_full), np.inf)
    caps = np.where(np.isfinite(caps) & (caps > 1e-8), caps, np.inf).astype(np.float32)
    del Vs, sub_c
    _cap_vectors(V, hour_full, caps)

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
    vscale = vscale[vec]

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
        w_c = _gate(q_c, q_hi) * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vb[:, k] *= w_c[:, None]
        Vl = np.concatenate([Vb, H_te[i:i + step]], axis=1)
        Vl /= vscale[None, :, None]
        _cap_vectors(Vl, HOUR_SEL, caps)
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vl)
        out[i:i + step] = np.stack([pu, pv], axis=1) * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
