"""SWOTxAI evolve candidate, hourly run v3: wide closed-form path (from gen010_00, unchanged)
+ WIND-FRAME GRADIENT-BOOSTED RESIDUAL TREES (parent gen011_01) with a SUPPORT GATE on the
tree residual (this generation, grafted from the CNN lineage's support gate).

WIDE PATH: the reference complex-gain linear model (seed machinery + slab, wind at target
hour, short-memory inertial current, stress memory), CV-selected Coriolis scaling of wind
vectors, latitude-extrapolation shrink, support-capped wind vectors. Unchanged.

RESIDUAL PATH: every row gets a local physical frame: along-axis = wind at target hour
(fallback slab current, wide prediction, east), cross-axis = 90 deg left of it, signed by
sign(f). Vector inputs are projected into the frame; with rotation-invariant scalars they feed
two HistGradientBoostingRegressors predicting the along/cross residual of Y - wide.
New: the residual is multiplied per row by a support gate g in [0, 1]: the minimum over tree
features of a linear taper outside the training [SUPPORT_Q, 1 - SUPPORT_Q] quantile box
(width SUPPORT_TAPER of the range). The gate is applied to validation predictions before the
closed-form shrink alpha is fitted, and identically at test time, so rows on coasts outside the
training support fall back to the wide model.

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
"""
import copy
import math
import time
import warnings

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WLAGS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 36, 48)
EXTRA = (["offset_h"]
         + [f"w_u_lag{h}h" for h in WLAGS]
         + [f"w_v_lag{h}h" for h in WLAGS]
         + ["slab_u", "slab_v"])
KF = 9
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
K_BASE = 7
K_HOUR = 4
K_LIN = K_BASE + K_HOUR
SWOT_VECS = [0, 3, 4, 5, 6]
LAGS_K = (0, 3, 6, 9, 12, 15, 18, 21, 24)
T_MEM_H = 24.0
PHASE_PER_H = 0.36
COMP_E = 0.1
PLANE_RIDGE = 2.0
CORR_CLIP = 0.5
N0_BAND = 2000.0
VAR_FLOOR = 0.05
W_CLIP = (0.02, 20.0)
LAM_REL = 0.1
RHO = 0.5
DRO_ITERS = 400
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004
P_GRID = (0.0, 0.5, 1.0)
F_REF = TWO_OMEGA_1E4 * math.sin(math.radians(40.0))
F_MIN = TWO_OMEGA_1E4 * math.sin(math.radians(15.0))
WIND_POS = (1, 2, K_BASE + 1, K_BASE + 3)
KAPPA_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)
EXTRAP_TOL = 1e-4
WIND_SEL = [1, 2] + list(range(K_BASE, K_LIN))
CAP_Q = 0.995
CAP_SUB = 500_000
SHRINK_SWEEPS = 200
RHO_S = 0.5
SHRINK_DRO_ITERS = 200
SHRINK_INNER = 20
ADV_MIN_SHARE = 0.05
GATE_Q = 0.01
GATE_LO = 0.75
GATE_MAX = 0.5
GATE_MIN_ROWS = 1000
# Residual trees.
NW = len(WLAGS)
TREE_TIME_FRAC = 0.60      # of time_budget_s: stop boosting past this
INFER_GUARD = 0.85         # skip residual inference past this fraction
N_TR_SUB = 800_000
N_VA_SUB = 250_000
GB_STEP = 25               # boosting iterations per warm-start chunk
GB_MAX_IT = 400
GB_PATIENCE = 2
GB_LR = 0.1
GB_LEAVES = 31
GB_MIN_LEAF = 400
GB_L2 = 1.0
FRAME_W_MIN = 0.5          # m/s: below this the target-hour wind does not define the frame
FRAME_SLAB_MIN = 0.02
# Support gate on the tree residual (this generation).
SUPPORT_Q = 0.002
SUPPORT_TAPER = 0.10


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _lat(f_col):
    s = np.clip(_nz(np.asarray(f_col, dtype=np.float64)) / TWO_OMEGA_1E4, -1.0, 1.0)
    return np.degrees(np.arcsin(s))


def _extrap_shrink(lat, lo, hi, kappa):
    d = np.maximum(np.maximum(lo - lat, lat - hi), 0.0)
    s = 1.0 / (1.0 + kappa * d)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def _cv_extrap(band_stats, nb, uniq):
    if nb < 4 or len(band_stats) < 4:
        return 0.0
    n_blocks = min(N_BLOCKS, nb)
    blk = {b: (b * n_blocks) // nb for b in band_stats}
    Gt = sum(st[0] for st in band_stats.values())
    rt = sum(st[1] for st in band_stats.values())
    b_lo = BAND_DEG * uniq.astype(np.float64)
    b_hi = b_lo + BAND_DEG
    rows = []
    for g in sorted(set(blk.values())):
        inb = [b for b in band_stats if blk[b] == g]
        oth = [b for b in band_stats if blk[b] != g]
        if not inb or not oth:
            continue
        G = sum(band_stats[b][0] for b in inb)
        r = sum(band_stats[b][1] for b in inb)
        c = _solve(Gt - G, rt - r, LAM_REL)
        lo = min(b_lo[b] for b in oth)
        hi = max(b_hi[b] for b in oth)
        for b in inb:
            cen = b_lo[b] + 0.5 * BAND_DEG
            d = max(0.0, lo - cen, cen - hi)
            Gb, rb, yyb, _ = band_stats[b]
            rows.append((d, float(c @ Gb @ c), float(c @ rb), float(yyb)))
    if not rows or not any(rw[0] > 0 for rw in rows):
        return 0.0
    d = np.array([rw[0] for rw in rows])
    a = np.array([rw[1] for rw in rows])
    bt = np.array([rw[2] for rw in rows])
    yy = np.array([rw[3] for rw in rows])
    errs = []
    for k in KAPPA_GRID:
        s = 1.0 / (1.0 + k * d)
        errs.append(float((s * s * a - 2.0 * s * bt + yy).sum()))
    errs = np.asarray(errs)
    if not np.isfinite(errs).all():
        return 0.0
    tol = EXTRAP_TOL * max(float(yy.sum()), 1e-12)
    return float(KAPPA_GRID[int(np.flatnonzero(errs <= errs.min() + tol).min())])


def _wscale(f_col, p):
    af = np.maximum(np.abs(_nz(np.asarray(f_col, dtype=np.float64))), F_MIN)
    return _nz((F_REF / af) ** p).astype(np.float32)


def _hourly_vectors(X, chunk=500_000):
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
            return np.flatnonzero(~is_val), np.flatnonzero(is_val), inv, counts, uniq
    n_val = max(1, int(n * 0.1))
    return np.arange(0, n - n_val), np.arange(n - n_val, n), inv, counts, uniq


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


def _cap_vectors(V, ks, caps, chunk=500_000):
    for i in range(0, len(V), chunk):
        Vc = V[i:i + chunk][:, ks]
        m = np.sqrt((Vc * Vc).sum(-1))
        s = np.minimum(1.0, caps[None, :] / np.maximum(m, 1e-12)).astype(np.float32)
        V[i:i + chunk, ks] = Vc * s[..., None]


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


def _vec_index(j, n_cand, pi=0):
    h0 = 5 * n_cand + 2
    vec = [j, n_cand, n_cand + 1, n_cand + 2 + j,
           2 * n_cand + 2 + j, 3 * n_cand + 2 + j, 4 * n_cand + 2 + j] + [
               h0 + k for k in range(K_HOUR)]
    if pi > 0:
        x0 = h0 + K_HOUR + (pi - 1) * len(WIND_POS)
        for m, pos in enumerate(WIND_POS):
            vec[pos] = x0 + m
    return vec


def _coef_index(j, n_cand, kx, pi=0):
    vec = _vec_index(j, n_cand, pi)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    cands = [(j, pi) for pi in range(len(P_GRID)) for j in range(n_cand)]
    if nb < 4 or not band_stats:
        return 0, 0
    blocks = _lat_blocks(band_stats, nb)
    if len(blocks) < 3:
        return 0, 0
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    scores = []
    for j, pi in cands:
        ix = _coef_index(j, n_cand, kx, pi)
        sel = np.ix_(ix, ix)
        err, den = 0.0, 0.0
        for G, r, yy, sw in blocks:
            c = _solve((Gt - G)[sel], (rt - r)[ix], LAM_REL)
            err += float(c @ G[sel] @ c - 2.0 * (c @ r[ix]) + yy)
            den += sw
        scores.append(err / max(den, 1e-12))
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        return 0, 0
    return cands[int(np.flatnonzero(scores <= scores.min() + F0_TOL).min())]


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


def _linear(X_train, Y_train, X_test, seed):
    """Reference wide model with support-capped wind vectors.
    Returns (p_tr, p_te, train_idx, val_idx, WM, ystd)."""
    H_tr = _hourly_vectors(X_train)
    H_te = _hourly_vectors(X_test)
    if X_train.shape[1] != NST + 1:
        X_train = np.concatenate([X_train[:, :NST], X_train[:, -1:]], axis=1)
        X_test = np.concatenate([X_test[:, :NST], X_test[:, -1:]], axis=1)

    f_col = X_train[:, -1].copy()
    train_idx, val_idx, band_rank, band_counts, uniq = _spatial_split(f_col, seed)
    nb = len(band_counts)
    lat_tr = _lat(f_col)
    lat_lo = float(lat_tr[train_idx].min()) if len(train_idx) else -90.0
    lat_hi = float(lat_tr[train_idx].max()) if len(train_idx) else 90.0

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
    wss = [_wscale(f_col, p)[:, None] for p in P_GRID[1:]]
    V = np.concatenate(
        [np.stack([Vr[:, 0] * w for w in fws], axis=1),
         Vr[:, 1:3],
         np.stack([Vr[:, 3] * w for w in fws], axis=1),
         np.stack([Vr[:, 4] * w for w in fws], axis=1),
         np.stack([Vr[:, 5] * w for w in fws], axis=1),
         np.stack([Vr[:, 6] * w for w in fws], axis=1),
         H_tr,
         np.stack([vv * w for w in wss
                   for vv in (Vr[:, 1], Vr[:, 2], H_tr[:, 1], H_tr[:, 3])], axis=1)],
        axis=1)
    del Vr, f_col, fws, wss, H_tr
    kx = V.shape[1]
    vscale = np.zeros(kx, dtype=np.float64)
    for k in range(kx):
        vscale[k] = np.sqrt((V[train_idx, k].astype(np.float64) ** 2).mean())
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    h0 = 5 * n_cand + 2
    wind_full = [n_cand, n_cand + 1] + list(range(h0, kx))
    rng = np.random.default_rng(seed)
    sub = train_idx if len(train_idx) <= CAP_SUB else np.sort(
        rng.choice(train_idx, CAP_SUB, replace=False))
    Vs = V[sub][:, wind_full].astype(np.float64)
    caps_w = np.quantile(np.sqrt((Vs * Vs).sum(-1)), CAP_Q, axis=0)
    caps_w = np.where(np.isfinite(caps_w) & (caps_w > 1e-8), caps_w, np.inf)
    del Vs, sub
    caps_full = np.full(kx, np.inf, dtype=np.float32)
    caps_full[wind_full] = caps_w.astype(np.float32)
    _cap_vectors(V, wind_full, caps_full[wind_full])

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

    j_best, p_best = _pick_f0(band_stats, nb, n_cand, kx)
    f0 = float(F0_GRID[j_best])
    pw = float(P_GRID[p_best])
    vec = _vec_index(j_best, n_cand, p_best)
    ix = _coef_index(j_best, n_cand, kx, p_best)
    sel = np.ix_(ix, ix)
    band_stats = {b: (st[0][sel], st[1][ix], st[2], st[3])
                  for b, st in band_stats.items()}
    vscale = vscale[vec]
    caps_sel = caps_full[vec][WIND_SEL]

    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(np.ascontiguousarray(V[:, vec]), Ys, WM, train_idx)
    del Ys
    c_ridge = _solve(Gt, rt, LAM_REL)
    c, _ = _dro_gains(band_stats, band_rows, LAM_REL, c_ridge)
    shrink = _cv_shrink(band_stats, nb)
    kappa = _cv_extrap(band_stats, nb, uniq)
    c = np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink])
    c = _nz(c).astype(np.float32)
    c_a, c_b = c[:K_LIN], c[K_LIN:]
    del band_stats

    p_tr = np.zeros((len(V), 2), dtype=np.float32)
    step = 200_000
    for i in range(0, len(V), step):
        pu, pv = _combine(c_a[None, :], c_b[None, :], V[i:i + step][:, vec])
        p_tr[i:i + step] = np.stack([pu, pv], axis=1) * ystd
    del V
    if kappa > 0:
        p_tr *= _extrap_shrink(lat_tr, lat_lo, lat_hi, kappa)[:, None]
    del lat_tr

    p_te = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vb, q_c, _ = _lin_vectors(Xc)
        s_c = _gate(q_c, q_hi)
        w_c = s_c * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vb[:, k] *= w_c[:, None]
        Hc = H_te[i:i + step]
        if p_best > 0:
            ws = _wscale(Xc[:, -1], pw)[:, None]
            Vb[:, 1] *= ws
            Vb[:, 2] *= ws
            Hc = Hc.copy()
            Hc[:, 1] *= ws
            Hc[:, 3] *= ws
        Vl = np.concatenate([Vb, Hc], axis=1)
        Vl /= vscale[None, :, None]
        _cap_vectors(Vl, WIND_SEL, caps_sel)
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vl)
        pc = np.stack([pu, pv], axis=1) * ystd
        if kappa > 0:
            pc *= _extrap_shrink(_lat(Xc[:, -1]), lat_lo, lat_hi, kappa)[:, None]
        p_te[i:i + step] = pc
    return (_nz(p_tr), _nz(p_te), train_idx, val_idx, WM, ystd)


# ----------------------------------------------------------------------------- residual trees
def _frame_feats(X, idx, P, ystd, chunk=200_000):
    """Wind-frame projections of all vector inputs + invariant scalars.
    Returns F (n, nf) float32, E (n, 2) unit along-axis, S (n,) sign(f)."""
    n = len(idx)
    iu = [NST + EXTRA.index(f"w_u_lag{h}h") for h in WLAGS]
    iv = [NST + EXTRA.index(f"w_v_lag{h}h") for h in WLAGS]
    isu, isv = NST + EXTRA.index("slab_u"), NST + EXTRA.index("slab_v")
    ioff = NST + EXTRA.index("offset_h")
    m_vec = NW + 7
    F = np.zeros((n, 2 * m_vec + 5), dtype=np.float32)
    E = np.zeros((n, 2), dtype=np.float32)
    S = np.ones(n, dtype=np.float32)
    for i in range(0, n, chunk):
        ii = idx[i:i + chunk]
        j = i + len(ii)
        Xc = X[ii]
        wu = _nz(Xc[:, iu]).astype(np.float32)
        wv = _nz(Xc[:, iv]).astype(np.float32)
        su, sv = _nz(Xc[:, isu]), _nz(Xc[:, isv])
        H = _hourly_vectors(Xc)
        pw = P[ii] / ystd
        U, Vv = Xc[:, iU:iU + NC], Xc[:, iV:iV + NC]
        eta = Xc[:, iH:iH + NC]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g3u, g3v = np.nanmean(U[:, I3], 1), np.nanmean(Vv[:, I3], 1)
            g9u, g9v = np.nanmean(U, 1), np.nanmean(Vv, 1)
            pu3 = np.nanmean(Xc[:, iWU:iWU + NC][:, I3], 1)
            pv3 = np.nanmean(Xc[:, iWV:iWV + NC][:, I3], 1)
            edc = eta[:, CI] - np.nanmean(eta, 1)
        q = (np.isfinite(U) & np.isfinite(Vv) & np.isfinite(eta)).mean(1)
        m0 = np.hypot(wu[:, 0], wv[:, 0])
        ms = np.hypot(su, sv)
        mp = np.hypot(pw[:, 0], pw[:, 1])
        use_w = m0 >= FRAME_W_MIN
        use_s = ~use_w & (ms >= FRAME_SLAB_MIN)
        use_p = ~use_w & ~use_s & (mp > 1e-3)
        ex = np.where(use_w, wu[:, 0] / np.maximum(m0, 1e-6),
                      np.where(use_s, su / np.maximum(ms, 1e-6),
                               np.where(use_p, pw[:, 0] / np.maximum(mp, 1e-6), 1.0)))
        ey = np.where(use_w, wv[:, 0] / np.maximum(m0, 1e-6),
                      np.where(use_s, sv / np.maximum(ms, 1e-6),
                               np.where(use_p, pw[:, 1] / np.maximum(mp, 1e-6), 0.0)))
        f = _nz(Xc[:, -1])
        s = np.where(f >= 0, 1.0, -1.0).astype(np.float32)
        vx = np.concatenate([wu, su[:, None], H[:, 2:4, 0], pw[:, :1],
                             _nz(np.stack([g3u, g9u, pu3], 1))], axis=1)
        vy = np.concatenate([wv, sv[:, None], H[:, 2:4, 1], pw[:, 1:],
                             _nz(np.stack([g3v, g9v, pv3], 1))], axis=1)
        exc, eyc = ex[:, None], ey[:, None]
        along = vx * exc + vy * eyc
        cross = (vy * exc - vx * eyc) * s[:, None]
        F[i:j, :m_vec] = along
        F[i:j, m_vec:2 * m_vec] = cross
        F[i:j, 2 * m_vec] = np.abs(f) / TWO_OMEGA_1E4
        F[i:j, 2 * m_vec + 1] = _nz(Xc[:, ioff]) / 12.0
        F[i:j, 2 * m_vec + 2] = m0
        F[i:j, 2 * m_vec + 3] = q
        F[i:j, 2 * m_vec + 4] = _nz(edc)
        E[i:j, 0], E[i:j, 1] = ex, ey
        S[i:j] = s
    return _nz(F).astype(np.float32), E, S


def _to_frame(R, E, S):
    a = R[:, 0] * E[:, 0] + R[:, 1] * E[:, 1]
    c = (R[:, 1] * E[:, 0] - R[:, 0] * E[:, 1]) * S
    return np.stack([a, c], axis=1).astype(np.float32)


def _from_frame(D, E, S):
    a, c = D[:, 0], D[:, 1] * S
    return np.stack([a * E[:, 0] - c * E[:, 1], a * E[:, 1] + c * E[:, 0]],
                    axis=1).astype(np.float32)


def _support_gate(F, lo, hi, chunk=1_000_000):
    """min over features of a linear taper outside [lo, hi] (width SUPPORT_TAPER*range)."""
    w = (SUPPORT_TAPER * (hi - lo) + 1e-6).astype(np.float32)
    lo = lo.astype(np.float32)
    hi = hi.astype(np.float32)
    g = np.ones(len(F), dtype=np.float32)
    for i in range(0, len(F), chunk):
        Fc = F[i:i + chunk]
        d = np.maximum(np.maximum(lo - Fc, Fc - hi), 0.0) / w
        g[i:i + chunk] = np.clip(1.0 - d, 0.0, 1.0).min(axis=1)
    return _nz(g).astype(np.float32)


def _gb(seed):
    return HistGradientBoostingRegressor(
        learning_rate=GB_LR, max_iter=GB_STEP, max_leaf_nodes=GB_LEAVES,
        min_samples_leaf=GB_MIN_LEAF, l2_regularization=GB_L2, early_stopping=False,
        warm_start=True, random_state=seed)


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    budget = float(params.get("time_budget_s", 600.0))
    deadline = t0 + TREE_TIME_FRAC * budget
    hourly = X_train.shape[1] == NST + len(EXTRA) + 1

    p_tr, p_te, tr, va, WM, ystd = _linear(X_train, Y_train, X_test, seed)
    if not hourly or len(va) == 0 or len(tr) == 0 or time.time() > deadline:
        return p_te

    Y = np.asarray(Y_train, dtype=np.float32)
    both = np.isfinite(Y).all(axis=1)
    tr, va = tr[both[tr]], va[both[va]]
    if len(tr) < 10_000 or len(va) < 1_000:
        return p_te
    rng = np.random.default_rng(seed)
    tr_s = tr if len(tr) <= N_TR_SUB else np.sort(rng.choice(tr, N_TR_SUB, replace=False))
    va_s = va if len(va) <= N_VA_SUB else np.sort(rng.choice(va, N_VA_SUB, replace=False))

    def prep(idx):
        F, E, S = _frame_feats(X_train, idx, p_tr, ystd)
        R = (Y[idx] - p_tr[idx]) / ystd
        T = _to_frame(R, E, S)
        w = 0.5 * (WM[idx, 0] + WM[idx, 1])
        return F, T, w.astype(np.float64)

    F_tr, T_tr, w_tr = prep(tr_s)
    F_va, T_va, w_va = prep(va_s)
    del p_tr
    # support box of the tree inputs (training rows only)
    s_lo, s_hi = np.quantile(F_tr, [SUPPORT_Q, 1.0 - SUPPORT_Q], axis=0)
    g_va = _support_gate(F_va, s_lo, s_hi).astype(np.float64)
    if time.time() > deadline:
        return p_te

    models = [_gb(seed), _gb(seed + 1)]
    best = [float((w_va * T_va[:, c] ** 2).sum()) for c in range(2)]
    best_m = [None, None]
    bad = [0, 0]
    active = [True, True]
    it = 0
    while any(active) and it + GB_STEP <= GB_MAX_IT and time.time() < deadline:
        it += GB_STEP
        for c in range(2):
            if not active[c]:
                continue
            m = models[c]
            m.max_iter = it
            m.fit(F_tr, T_tr[:, c], sample_weight=w_tr)
            d = m.predict(F_va)
            loss = float((w_va * (d - T_va[:, c]) ** 2).sum())
            if loss < best[c] * (1 - 1e-5):
                best[c], bad[c] = loss, 0
                best_m[c] = copy.deepcopy(m)
            else:
                bad[c] += 1
                if bad[c] >= GB_PATIENCE:
                    active[c] = False
            if time.time() > deadline:
                break
    del F_tr, T_tr, w_tr, models

    # closed-form shrink per frame component on gated validation predictions
    alpha = np.zeros(2)
    for c in range(2):
        if best_m[c] is None:
            continue
        d = g_va * best_m[c].predict(F_va)
        den = float((w_va * d * d).sum())
        if den > 1e-12:
            a = float((w_va * d * T_va[:, c]).sum()) / den
            alpha[c] = float(np.clip(a, 0.0, 1.0)) if np.isfinite(a) else 0.0
    if not (alpha > 0).any() or time.time() > t0 + INFER_GUARD * budget:
        return p_te

    out = p_te.copy()
    step = 200_000
    for i in range(0, len(X_test), step):
        idx = np.arange(i, min(len(X_test), i + step))
        F, E, S = _frame_feats(X_test, idx, p_te, ystd)
        g = _support_gate(F, s_lo, s_hi)
        D = np.zeros((len(idx), 2), dtype=np.float32)
        for c in range(2):
            if alpha[c] > 0:
                D[:, c] = alpha[c] * g * best_m[c].predict(F)
        out[idx] += ystd * _from_frame(D, E, S)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
