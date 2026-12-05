"""SWOTxAI evolve candidate, hourly run v3: wide path + C4-equivariant stencil CNN (parent
gen023_02: CV-selected Coriolis scaling of wind-driven wide vectors, CV-selected latitude-
extrapolation shrink, support-capped wind vectors, multi-timescale inertial stress memory,
boundary-normal projected vectors, CV-selected ridge strength, per-stencil-validity deep-
residual shrink) with a CROSS-VALIDATED DRO ADVERSARY WEIGHT RHO (this generation).

WIDE PATH: as the parent, except the uniform/adversarial mixing weight rho of the
distributionally robust gains is chosen from RHO_GRID by leave-latitude-block CV: for each
held-out block the full DRO solve is rerun on the remaining bands, scored on the held-out
block by normalised error err/yy (a 1 - R^2 proxy), averaged with equal weight over blocks
(mirrors the per-region mean-R^2 fitness). Ties keep the parent's 0.5.

DEEP PATH: unchanged from the parent.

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
import torch.nn as nn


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
LAGS_K = (0, 3, 6, 9, 12, 15, 18, 21, 24)
T_MEM_H = 24.0
PHASE_PER_H = 0.36
# Extra inertial stress-memory vectors: (lags, e-folding memory in h).
# Lag tuples must be prefixes of WLAGS.
MEM_EXTRA = ((LAGS_K, 8.0), (WLAGS, 48.0))
K_HOUR = 4 + len(MEM_EXTRA)
# Boundary-normal projections: gated u9, slab, wind(target), stress mem.
K_PROJ = 4
NRM_S0 = 45.0              # first-moment magnitude at which the normal weight saturates
N_ORIENT_SUB = 100_000
K_LIN = K_BASE + K_HOUR + K_PROJ
SWOT_VECS = [0, 3, 4, 5, 6]
COMP_E = 0.1
PLANE_RIDGE = 2.0
CORR_CLIP = 0.5
N0_BAND = 2000.0
VAR_FLOOR = 0.05
W_CLIP = (0.02, 20.0)
LAM_REL = 0.1
# CV-selected relative ridge: parent's value first so ties keep it.
LAM_GRID = (0.1, 0.03, 0.3, 1.0, 3.0)
LAM_TOL = 1e-3
RHO = 0.5
# CV-selected DRO adversary weight (this generation): parent's value first so ties keep it.
RHO_GRID = (0.5, 0.0, 0.25, 0.75, 0.9)
RHO_TOL = 1e-3
DRO_ITERS = 400
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004
# Coriolis scaling of the wind-driven wide vectors.
P_GRID = (0.0, 0.5, 1.0)                         # p = 0 first: ties keep the parent
F_REF = TWO_OMEGA_1E4 * math.sin(math.radians(40.0))
F_MIN = TWO_OMEGA_1E4 * math.sin(math.radians(15.0))
WIND_POS = (1, 2, K_BASE + 1, K_BASE + 3)        # positions in vec: wind, stress, w(target), stress mem
# Latitude-extrapolation shrink of the wide prediction.
KAPPA_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)    # per degree outside the training range
EXTRAP_TOL = 1e-4                                # relative CV tie tolerance (prefer smaller kappa)
# Support caps on wind-derived (and projected) vectors.
WIND_SEL = [1, 2] + list(range(K_BASE, K_LIN))   # capped positions in the selected layout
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
# Deep path (CNN).
IMG_CH = 6                 # ssha_dev, ugos, vgos, wind_u, wind_v, mask
CNN_CH = 32
DEEP_HIDDEN = 128
DEEP_BS = 4096
DEEP_LR = 1e-3
DEEP_WD = 1e-4
DEEP_PATIENCE = 3
DEEP_TIME_FRAC = 0.60      # of time_budget_s, wall-clock deadline for deep training
INFER_GUARD = 0.85         # skip deep test inference if past this fraction of the budget
DEEP_IN_CLIP = 8.0
N_TR_SUB = 1_200_000
N_VA_SUB = 250_000
N_SCALE_SUB = 100_000
NW = len(WLAGS)
M_VEC = NW + 4             # wind lags, slab, stress-memory x2, wide prediction
_CS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
# Support gate.
SUPPORT_Q = 0.002
SUPPORT_TAPER = 0.10
# Per-validity-bin residual shrink: bin edges on the valid-cell fraction,
# and a pseudo-count (fraction of the mean per-bin denominator) pulling toward global alpha.
Q_BINS = (0.999, 0.8, 0.5)
ALPHA_POOL = 0.25


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _lat(f_col):
    s = np.clip(_nz(np.asarray(f_col, dtype=np.float64)) / TWO_OMEGA_1E4, -1.0, 1.0)
    return np.degrees(np.arcsin(s))


def _extrap_shrink(lat, lo, hi, kappa):
    d = np.maximum(np.maximum(lo - lat, lat - hi), 0.0)
    s = 1.0 / (1.0 + kappa * d)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def _cv_extrap(band_stats, nb, uniq, lam=LAM_REL):
    """Leave-latitude-block CV choice of kappa for s = 1 / (1 + kappa * d)."""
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
        c = _solve(Gt - G, rt - r, lam)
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
    """Ekman-type latitude scaling (F_REF / max(|f|, F_MIN))^p of wind-driven vectors."""
    af = np.maximum(np.abs(_nz(np.asarray(f_col, dtype=np.float64))), F_MIN)
    return _nz((F_REF / af) ** p).astype(np.float32)


def _trap(lags):
    """Trapezoid quadrature weights (h) for an irregular lag grid."""
    lg = np.asarray(lags, dtype=np.float64)
    d = np.empty_like(lg)
    d[1:-1] = 0.5 * (lg[2:] - lg[:-2])
    d[0] = 0.5 * (lg[1] - lg[0])
    d[-1] = 0.5 * (lg[-1] - lg[-2])
    return d


def _hourly_vectors(X, chunk=500_000):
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


def _normals(X, sx, sy, chunk=500_000):
    """Boundary-normal vector (east, north) from the stencil missingness mask: points toward
    the first moment of the missing cells, weight min(1, |moment| / NRM_S0); zero on full
    stencils."""
    n = len(X)
    out = np.zeros((n, 2), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        M = (np.isfinite(X[i:j, iH:iH + NC]) & np.isfinite(X[i:j, iU:iU + NC])
             & np.isfinite(X[i:j, iV:iV + NC]))
        inv = (~M).astype(np.float32)
        px = sx * (inv @ _XS)
        py = sy * (inv @ _YS)
        m = np.sqrt(px * px + py * py)
        w = np.minimum(1.0, m / NRM_S0)
        sc = np.where(m > 1e-6, w / np.maximum(m, 1e-6), 0.0)
        out[i:j, 0] = px * sc
        out[i:j, 1] = py * sc
    return _nz(out).astype(np.float32)


def _proj(V, N):
    """(N . V) N for vector arrays V (n, 2) and N (n, 2)."""
    d = (V * N).sum(-1, keepdims=True)
    return (d * N).astype(np.float32)


def _proj_stack(u0, H, N):
    return np.stack([_proj(u0, N), _proj(H[:, 0], N), _proj(H[:, 1], N),
                     _proj(H[:, 2], N)], axis=1)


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
    """In place: scale vectors V[:, ks] so their magnitude does not exceed caps."""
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


def _pick_lam(band_stats, nb):
    """Leave-latitude-block CV choice of the relative ridge (ties keep LAM_GRID[0])."""
    if nb < 4 or not band_stats:
        return LAM_REL
    blocks = _lat_blocks(band_stats, nb)
    if len(blocks) < 3:
        return LAM_REL
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    scores = []
    for lam in LAM_GRID:
        err, den = 0.0, 0.0
        for G, r, yy, sw in blocks:
            c = _solve(Gt - G, rt - r, lam)
            err += float(c @ G @ c - 2.0 * (c @ r) + yy)
            den += sw
        scores.append(err / max(den, 1e-12))
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        return LAM_REL
    return float(LAM_GRID[int(np.flatnonzero(scores <= scores.min() + LAM_TOL).min())])


def _vec_index(j, n_cand, pi=0):
    h0 = 5 * n_cand + 2
    xp = h0 + K_HOUR + (len(P_GRID) - 1) * len(WIND_POS)
    vec = [j, n_cand, n_cand + 1, n_cand + 2 + j,
           2 * n_cand + 2 + j, 3 * n_cand + 2 + j, 4 * n_cand + 2 + j] + [
               h0 + k for k in range(K_HOUR)] + [xp + k for k in range(K_PROJ)]
    if pi > 0:
        x0 = h0 + K_HOUR + (pi - 1) * len(WIND_POS)
        for m, pos in enumerate(WIND_POS):
            vec[pos] = x0 + m
    return vec


def _coef_index(j, n_cand, kx, pi=0):
    vec = _vec_index(j, n_cand, pi)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    """Joint CV pick of the f0 gain candidate j and the wind-scaling exponent index pi."""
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


def _cv_shrink(band_stats, nb, lam=LAM_REL):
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
        c = _solve(Gt - G, rt - r, lam)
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


def _dro_gains(band_stats, band_rows, lam_rel, c_fallback, rho=RHO):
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
        c = solve_w((1.0 - rho) * u + rho * q)
        f = 2.0 * (rs @ c) - np.einsum("i,gij,j->g", c, Gs, c)
        if not np.isfinite(f).all():
            return c_fallback, None
        q = np.where(adv, q * np.exp(-DRO_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    w = (1.0 - rho) * u + rho * q_avg / DRO_ITERS
    c = solve_w(w)
    if not np.isfinite(c).all():
        return c_fallback, None
    return c, {b: w[i] / band_stats[b][2] for i, b in enumerate(keys)}


def _pick_rho(band_stats, band_rows, nb, lam):
    """Leave-latitude-block CV choice of the DRO adversary weight. Each held-out block is
    scored by its normalised error err/yy (1 - R^2 proxy); blocks averaged with equal weight.
    Ties keep RHO_GRID[0]."""
    if nb < 4 or len(band_stats) < 4:
        return RHO
    n_blocks = min(N_BLOCKS, nb)
    blk = {b: (b * n_blocks) // nb for b in band_stats}
    groups = sorted(set(blk.values()))
    if len(groups) < 3:
        return RHO
    folds = []
    for g in groups:
        tr = {b: st for b, st in band_stats.items() if blk[b] != g}
        te = [st for b, st in band_stats.items() if blk[b] == g]
        G = sum(st[0] for st in te)
        r = sum(st[1] for st in te)
        yy = float(sum(st[2] for st in te))
        if yy <= 0 or len(tr) < 3:
            continue
        Gt = sum(st[0] for st in tr.values())
        rt = sum(st[1] for st in tr.values())
        folds.append((tr, G, r, yy, _solve(Gt, rt, lam)))
    if len(folds) < 3:
        return RHO
    scores = []
    for rho in RHO_GRID:
        s = 0.0
        for tr, G, r, yy, c_fb in folds:
            c, _ = _dro_gains(tr, band_rows, lam, c_fb, rho)
            s += float(c @ G @ c - 2.0 * (c @ r) + yy) / yy
        scores.append(s / len(folds))
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        return RHO
    return float(RHO_GRID[int(np.flatnonzero(scores <= scores.min() + RHO_TOL).min())])


def _linear(X_train, Y_train, X_test, seed):
    """Reference wide model with support-capped wind vectors, boundary-normal projections,
    a CV-selected ridge and a CV-selected DRO weight. Returns
    (p_tr, p_te, train_idx, val_idx, WM, ystd)."""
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

    # Grid orientation for the boundary normals (separate RNG keeps cap sampling unchanged).
    rng_o = np.random.default_rng(seed + 1)
    o_idx = train_idx if len(train_idx) <= N_ORIENT_SUB else np.sort(
        rng_o.choice(train_idx, N_ORIENT_SUB, replace=False))
    if len(o_idx):
        nsx, nsy = _orientation(X_train, o_idx)
    else:
        nsx, nsy = 1.0, 1.0
    N_tr = _normals(X_train, nsx, nsy)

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
                   for vv in (Vr[:, 1], Vr[:, 2], H_tr[:, 1], H_tr[:, 3])], axis=1),
         _proj_stack(Vr[:, 0], H_tr, N_tr)],
        axis=1)
    del Vr, f_col, fws, wss, H_tr, N_tr
    kx = V.shape[1]
    vscale = np.zeros(kx, dtype=np.float64)
    for k in range(kx):
        vscale[k] = np.sqrt((V[train_idx, k].astype(np.float64) ** 2).mean())
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    # Support caps on every wind-derived vector in the full candidate layout
    # (raw wind/stress, hourly vectors, Coriolis-scaled copies, boundary projections).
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
    lam = _pick_lam(band_stats, nb)
    rho = _pick_rho(band_stats, band_rows, nb, lam)
    c_ridge = _solve(Gt, rt, lam)
    c, _ = _dro_gains(band_stats, band_rows, lam, c_ridge, rho)
    shrink = _cv_shrink(band_stats, nb, lam)
    kappa = _cv_extrap(band_stats, nb, uniq, lam)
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
        Hraw = H_te[i:i + step]
        Pc = _proj_stack(Vb[:, 0] * s_c[:, None], Hraw, _normals(Xc, nsx, nsy))
        w_c = s_c * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vb[:, k] *= w_c[:, None]
        Hc = Hraw
        if p_best > 0:
            ws = _wscale(Xc[:, -1], pw)[:, None]
            Vb[:, 1] *= ws
            Vb[:, 2] *= ws
            Hc = Hc.copy()
            Hc[:, 1] *= ws
            Hc[:, 3] *= ws
        Vl = np.concatenate([Vb, Hc, Pc], axis=1)
        Vl /= vscale[None, :, None]
        _cap_vectors(Vl, WIND_SEL, caps_sel)
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vl)
        pc = np.stack([pu, pv], axis=1) * ystd
        if kappa > 0:
            pc *= _extrap_shrink(_lat(Xc[:, -1]), lat_lo, lat_hi, kappa)[:, None]
        p_te[i:i + step] = pc
    return (_nz(p_tr), _nz(p_te), train_idx, val_idx, WM, ystd)


# ----------------------------------------------------------------------------- deep path
def _orientation(X, idx):
    """Compass orientation of the stencil grid from geostrophy. Returns (sx, sy) with
    physical east = sx * grid x, physical north = sy * grid y."""
    Xs = X[idx]
    f = Xs[:, -1].astype(np.float64)
    eta = Xs[:, iH:iH + NC].astype(np.float64)
    dy = eta[:, CI + KF] - eta[:, CI - KF]
    dx = eta[:, CI + 1] - eta[:, CI - 1]
    a = np.nansum(f * Xs[:, iUA + CI].astype(np.float64) * dy)   # f*ug = -g deta/dy_north
    b = np.nansum(f * Xs[:, iVA + CI].astype(np.float64) * dx)   # f*vg = +g deta/dx_east
    sy = -1.0 if (np.isfinite(a) and a > 0) else 1.0
    sx = -1.0 if (np.isfinite(b) and b < 0) else 1.0
    return sx, sy


def _perms(sx, sy):
    """Pixel permutations for rotations by k*90 deg counter-clockwise (physical frame)."""
    h = KF // 2
    one = np.empty(NC, dtype=np.int64)
    for c in range(NC):
        px, py = sx * _XS[c], sy * _YS[c]
        spx, spy = py, -px                       # R^{-1} applied to the target cell
        gx, gy = sx * spx, sy * spy
        one[c] = int(round(gy + h)) * KF + int(round(gx + h))
    ps = [np.arange(NC)]
    for _ in range(3):
        ps.append(ps[-1][one])
    return ps


def _img_scales(X, idx):
    Xs = X[idx]
    eta = Xs[:, iH:iH + NC].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ed = eta - np.nanmean(eta, axis=1, keepdims=True)
        es = float(np.sqrt(np.nanmean(ed * ed)))
        uv = np.concatenate([Xs[:, iU:iU + NC], Xs[:, iV:iV + NC]], axis=1).astype(np.float64)
        vs = float(np.sqrt(np.nanmean(uv * uv)))
    es = es if np.isfinite(es) and es > 1e-6 else 1.0
    vs = vs if np.isfinite(vs) and vs > 1e-6 else 1.0
    return es, vs, 10.0


def _images(X, idx, sc, chunk=200_000):
    n = len(idx)
    out = np.zeros((n, IMG_CH, NC), dtype=np.float32)
    for i in range(0, n, chunk):
        ii = idx[i:i + chunk]
        j = i + len(ii)
        Xc = X[ii]
        eta = Xc[:, iH:iH + NC]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ed = eta - np.nanmean(eta, axis=1, keepdims=True)
        u, v = Xc[:, iU:iU + NC], Xc[:, iV:iV + NC]
        msk = (np.isfinite(eta) & np.isfinite(u) & np.isfinite(v)).astype(np.float32)
        st = np.stack([ed / sc[0], u / sc[1], v / sc[1],
                       Xc[:, iWU:iWU + NC] / sc[2], Xc[:, iWV:iWV + NC] / sc[2], msk], axis=1)
        out[i:j] = np.clip(_nz(st), -DEEP_IN_CLIP, DEEP_IN_CLIP)
    return out


def _scalars(X, idx, P, chunk=200_000):
    """Vector scalars sv (n, M_VEC, 2) unscaled and invariant scalars si (n, 3)."""
    n = len(idx)
    iu = [NST + EXTRA.index(f"w_u_lag{h}h") for h in WLAGS]
    iv = [NST + EXTRA.index(f"w_v_lag{h}h") for h in WLAGS]
    isu, isv = NST + EXTRA.index("slab_u"), NST + EXTRA.index("slab_v")
    ioff = NST + EXTRA.index("offset_h")
    sv = np.zeros((n, M_VEC, 2), dtype=np.float32)
    si = np.zeros((n, 3), dtype=np.float32)
    for i in range(0, n, chunk):
        ii = idx[i:i + chunk]
        j = i + len(ii)
        Xc = X[ii]
        sv[i:j, :NW, 0] = _nz(Xc[:, iu])
        sv[i:j, :NW, 1] = _nz(Xc[:, iv])
        sv[i:j, NW, 0] = _nz(Xc[:, isu])
        sv[i:j, NW, 1] = _nz(Xc[:, isv])
        H = _hourly_vectors(Xc)
        sv[i:j, NW + 1] = H[:, 2]
        sv[i:j, NW + 2] = H[:, 3]
        sv[i:j, NW + 3] = P[ii]
        si[i:j, 0] = _nz(Xc[:, -1]) / TWO_OMEGA_1E4
        si[i:j, 1] = _nz(Xc[:, ioff]) / 12.0
        si[i:j, 2] = np.hypot(sv[i:j, 0, 0], sv[i:j, 0, 1]) / 10.0
    return sv, si


def _scale_sv(sv, svs):
    sv /= svs[None, :, None]
    np.clip(sv, -DEEP_IN_CLIP, DEEP_IN_CLIP, out=sv)
    return sv


def _invariants(sv, si):
    return np.concatenate([np.sqrt((sv * sv).sum(-1)), si], axis=1).astype(np.float32)


def _support_gate(F, lo, hi, chunk=1_000_000):
    w = (SUPPORT_TAPER * (hi - lo) + 1e-6).astype(np.float32)
    lo = lo.astype(np.float32)
    hi = hi.astype(np.float32)
    g = np.ones(len(F), dtype=np.float32)
    for i in range(0, len(F), chunk):
        Fc = F[i:i + chunk]
        d = np.maximum(np.maximum(lo - Fc, Fc - hi), 0.0) / w
        g[i:i + chunk] = np.clip(1.0 - d, 0.0, 1.0).min(axis=1)
    return _nz(g).astype(np.float32)


def _valid_key(img):
    """Stencil-validity bin from the CNN mask channel: 0 = full, then coarser bins."""
    q = img[:, 5].mean(axis=1)
    key = np.zeros(len(q), dtype=np.int64)
    for t in Q_BINS:
        key += (q < t).astype(np.int64)
    return key


def _group_alphas(dv, R, W, key, alpha_g):
    """Closed-form per-group residual shrink in [0, 1], pooled toward alpha_g."""
    num = (W * dv * R).sum(1).astype(np.float64)
    den = (W * dv * dv).sum(1).astype(np.float64)
    keys = np.unique(key)
    lam = ALPHA_POOL * float(den.sum()) / max(len(keys), 1)
    out = {}
    for o in keys:
        m = key == o
        a = (float(num[m].sum()) + lam * alpha_g) / (float(den[m].sum()) + lam + 1e-12)
        out[int(o)] = float(np.clip(a, 0.0, 1.0)) if np.isfinite(a) else alpha_g
    return out


class _Net(nn.Module):
    def __init__(self, m, k):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(IMG_CH, CNN_CH, 3, padding=1), nn.SiLU(),
            nn.Conv2d(CNN_CH, CNN_CH, 3, padding=1), nn.SiLU())
        d = CNN_CH * 9 + CNN_CH + 2 * m + k
        self.head = nn.Sequential(nn.Linear(d, DEEP_HIDDEN), nn.SiLU(),
                                  nn.Linear(DEEP_HIDDEN, DEEP_HIDDEN), nn.SiLU(),
                                  nn.Linear(DEEP_HIDDEN, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, sv, si):
        n = img.shape[0]
        x = self.conv(img.reshape(n, IMG_CH, KF, KF))
        c = KF // 2
        z = torch.cat([x[:, :, c - 1:c + 2, c - 1:c + 2].flatten(1), x.mean((2, 3)),
                       sv.flatten(1), si], dim=1)
        return self.head(z)


def _rv(u, v, k):
    c, s = _CS[k % 4]
    return c * u - s * v, s * u + c * v


def _rot_in(img, sv, k, perms_t):
    if k % 4 == 0:
        return img, sv
    img = img[:, :, perms_t[k % 4]]
    u1, v1 = _rv(img[:, 1], img[:, 2], k)
    u2, v2 = _rv(img[:, 3], img[:, 4], k)
    img = torch.stack([img[:, 0], u1, v1, u2, v2, img[:, 5]], dim=1)
    su, sv2 = _rv(sv[..., 0], sv[..., 1], k)
    return img, torch.stack([su, sv2], dim=-1)


def _rot_vec(o, k):
    if k % 4 == 0:
        return o
    u, v = _rv(o[:, 0], o[:, 1], k)
    return torch.stack([u, v], dim=1)


def _cnn_predict(net, img, sv, si, dev, perms_t, bs=16384):
    """C4-averaged prediction: mean over k of R(-k) net(R(k) x)."""
    out = np.zeros((len(img), 2), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(img), bs):
            a = torch.from_numpy(img[i:i + bs]).to(dev)
            b = torch.from_numpy(sv[i:i + bs]).to(dev)
            c = torch.from_numpy(si[i:i + bs]).to(dev)
            acc = 0.0
            for k in range(4):
                ak, bk = _rot_in(a, b, k, perms_t)
                acc = acc + _rot_vec(net(ak, bk, c), -k)
            out[i:i + bs] = (acc / 4.0).float().cpu().numpy()
    return _nz(out)


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    seed = int(params["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    budget = float(params.get("time_budget_s", 600.0))
    deadline = t0 + DEEP_TIME_FRAC * budget
    hourly = X_train.shape[1] == NST + len(EXTRA) + 1

    p_tr, p_te, tr, va, WM, ystd = _linear(X_train, Y_train, X_test, seed)
    if not hourly or len(va) == 0 or len(tr) == 0 or time.time() > deadline:
        return p_te

    rng = np.random.default_rng(seed)
    tr_s = tr if len(tr) <= N_TR_SUB else np.sort(rng.choice(tr, N_TR_SUB, replace=False))
    va_s = va if len(va) <= N_VA_SUB else np.sort(rng.choice(va, N_VA_SUB, replace=False))
    sc_idx = tr_s if len(tr_s) <= N_SCALE_SUB else np.sort(
        rng.choice(tr_s, N_SCALE_SUB, replace=False))
    sx, sy = _orientation(X_train, sc_idx)
    sc = _img_scales(X_train, sc_idx)

    img_tr = _images(X_train, tr_s, sc)
    sv_tr, si_tr = _scalars(X_train, tr_s, p_tr)
    svs = np.sqrt((sv_tr.astype(np.float64) ** 2).mean(axis=(0, 2)))
    svs = np.where(np.isfinite(svs) & (svs > 1e-8), svs, 1.0).astype(np.float32)
    sv_tr = _scale_sv(sv_tr, svs)
    img_va = _images(X_train, va_s, sc)
    sv_va, si_va = _scalars(X_train, va_s, p_tr)
    sv_va = _scale_sv(sv_va, svs)

    inv_tr = _invariants(sv_tr, si_tr)
    lo, hi = np.quantile(inv_tr, [SUPPORT_Q, 1.0 - SUPPORT_Q], axis=0)
    del inv_tr
    g_va = _support_gate(_invariants(sv_va, si_va), lo, hi)

    Y = np.asarray(Y_train, dtype=np.float32)

    def resid(idx):
        Yi = Y[idx]
        R = (np.nan_to_num(Yi, nan=0.0) - p_tr[idx]) / ystd
        ok = np.isfinite(Yi)
        return (np.where(ok, R, 0.0).astype(np.float32),
                np.where(ok, WM[idx], 0.0).astype(np.float32))

    R_tr, W_tr = resid(tr_s)
    R_va, W_va = resid(va_s)
    del p_tr
    if time.time() > deadline:
        return p_te

    dev = torch.device("cuda" if (params.get("device") == "cuda"
                                  and torch.cuda.is_available()) else "cpu")
    perms_t = [torch.from_numpy(p).to(dev) for p in _perms(sx, sy)]
    I_t, S_t, C_t = (torch.from_numpy(img_tr), torch.from_numpy(sv_tr),
                     torch.from_numpy(si_tr))
    R_t, W_t = torch.from_numpy(R_tr), torch.from_numpy(W_tr)

    net = _Net(M_VEC, si_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=DEEP_LR, weight_decay=DEEP_WD)
    gen = torch.Generator().manual_seed(seed)

    def val_pred():
        return g_va[:, None] * _cnn_predict(net, img_va, sv_va, si_va, dev, perms_t)

    def val_loss():
        dv = val_pred()
        return float((W_va * (dv - R_va) ** 2).sum() / max(W_va.sum(), 1e-9))

    best = val_loss()
    best_state = copy.deepcopy(net.state_dict())
    bad = 0
    n = len(tr_s)
    stop = False
    for ep in range(int(params.get("max_epochs", 50))):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for step, i in enumerate(range(0, n, DEEP_BS)):
            b = perm[i:i + DEEP_BS]
            img = I_t[b].to(dev, non_blocking=True)
            sv = S_t[b].to(dev, non_blocking=True)
            si = C_t[b].to(dev, non_blocking=True)
            r = R_t[b].to(dev, non_blocking=True)
            w = W_t[b].to(dev, non_blocking=True)
            nb = len(b)
            outs = []
            for k in range(4):
                lo_k, hi_k = (k * nb) // 4, ((k + 1) * nb) // 4
                if hi_k <= lo_k:
                    continue
                ak, bk = _rot_in(img[lo_k:hi_k], sv[lo_k:hi_k], k, perms_t)
                outs.append(_rot_vec(net(ak, bk, si[lo_k:hi_k]), -k))
            p = torch.cat(outs, dim=0)
            loss = (w * (p - r) ** 2).sum() / w.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 20 == 0 and time.time() > deadline:
                stop = True
                break
        vl = val_loss()
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
        if stop or bad >= DEEP_PATIENCE:
            break
    net.load_state_dict(best_state)
    del I_t, S_t, C_t, R_t, W_t, img_tr, sv_tr, si_tr

    dv = val_pred()
    den = float((W_va * dv * dv).sum())
    alpha = float(np.clip((W_va * dv * R_va).sum() / den, 0.0, 1.0)) if den > 1e-12 else 0.0
    if not np.isfinite(alpha) or alpha <= 0.0 or time.time() > t0 + INFER_GUARD * budget:
        return p_te
    alpha_q = _group_alphas(dv, R_va, W_va, _valid_key(img_va), alpha)
    del img_va

    out = p_te.copy()
    step = 200_000
    for i in range(0, len(X_test), step):
        idx = np.arange(i, min(len(X_test), i + step))
        img = _images(X_test, idx, sc)
        sv, si = _scalars(X_test, idx, p_te)
        sv = _scale_sv(sv, svs)
        g = _support_gate(_invariants(sv, si), lo, hi)
        key = _valid_key(img)
        a_row = np.full(len(idx), alpha, dtype=np.float32)
        for o, a in alpha_q.items():
            a_row[key == o] = a
        d = _cnn_predict(net, img, sv, si, dev, perms_t)
        out[idx] += ystd * (a_row * g)[:, None] * d
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
