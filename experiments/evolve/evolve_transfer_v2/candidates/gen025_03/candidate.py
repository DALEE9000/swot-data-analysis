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

HALF-ADVERSARIAL HELD-OUT SHRINKAGE OF THE WIDE PATH (this generation's one
change, grafted from gen005_00 / gen021_01). On an unseen coast the wide
path can be confidently wrong (Gulf of Alaska, R2 -1.2 to -3): a gain that
suited the training coasts is applied where it does not hold. For every
latitude block g the ridge gains c_g are fitted without that block, and one
multiplier s_k in [0, 1] per basis vector (both its a and b gain) minimises

    (1 - RHO_S) * mean_g e_g(s) + RHO_S * max_g e_g(s),

e_g(s) = ((s*c_g)' G_g (s*c_g) - 2 (s*c_g)' r_g) / yy_g, the held-out
weighted error of block g relative to predicting zero. Every e_g is zero at
s = 0, so the worst-block term says: do not be worse than zero on a coast
that was not fitted. The mean is weighted by yy_g. Solved by exponentiated
gradient on the adversary's block distribution with projected coordinate
descent inside; blocks below ADV_MIN_SHARE of the weight count in the mean
but cannot be the adversary. The validation block is a fifth held-out block
(its gains are the ones fitted on all fit blocks, which never saw it). The
final gains are multiplied by s before the CNN residual targets are built.

WIDE-AND-DEEP, C4-EQUIVARIANT STENCIL CNN (gen002_01).

    (u, v) = linear(V)  +  alpha * CNN(stencil image)

WIDE PATH (gen002_00): constant complex gains on K locally observed vectors
V_k (geostrophic velocity 3x3 mean, centre minus 3x3 mean, 9x9 mean minus
3x3 mean; wind; wind * |wind|; advective acceleration),
    sum_k a_k V_k + b_k J V_k,   J (x, y) = (-y, x),
closed-form weighted least squares, ridge strength by exact
leave-one-latitude-block-out error.

DEEP PATH: a small CNN over the 9x9 stencil image predicts the residual of
the wide path. Channels: ssha minus its stencil mean, ugos, vgos, a validity
mask, and the wind broadcast over the window. The image is first oriented
(x east, y north) with the axis signs detected from geostrophy. Training
rotates every batch by a random multiple of 90 degrees (image, vector
channels, wind, target and weights co-rotated); evaluation averages the
four rotated predictions rotated back, which makes the deep path exactly
equivariant to 90-degree rotations and removes any intercept. Reflections
are NOT used: Coriolis breaks mirror symmetry. mdt / ugosa / vgosa are used
ONLY to detect the grid axis directions; f only for the latitude-block
split and the loss weights. Northern-hemisphere data only.

KEPT PLUMBING: group-R^2 entry weights (gen001_03), blocked latitude
validation (gen002_00) for early stopping, LR schedule and the shrinkage
alpha of the deep path toward the linear model. The CNN trains on a
row subsample (N_CNN_TRAIN) to bound memory: 3 x 81 float32 per row.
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
K_VEC = 6                  # number of basis vectors of the wide path
I_WIND = 3                 # index of the wind vector in the basis
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights (keeps SGD noise bounded)
LAM_GRID = (1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)   # ridge, relative to trace(G)/dim
CV_TOL = 0.003             # prefer the largest ridge within this of the best CV (1 - R^2)
N_CNN_TRAIN = 1_500_000    # row subsample for the CNN (1.5 GB of images)
N_CNN_VAL = 300_000
IMG_CLIP = 8.0             # clip on scaled image values (out-of-range coasts)
# Half-adversarial held-out shrinkage of the wide-path gains (this generation).
RHO_S = 0.5                # share of the shrinkage objective given to the worst held-out block
SHRINK_SWEEPS = 200        # coordinate-descent sweeps (first and last solve)
SHRINK_DRO_ITERS = 200     # exponentiated-gradient steps on the block mixture
SHRINK_INNER = 20          # warm-started coordinate-descent sweeps per step
SHRINK_ETA = 4.0           # exponentiated-gradient step
ADV_MIN_SHARE = 0.05       # blocks below this share of the weight cannot be the adversary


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


def _basis(X, sx, sy, chunk=200_000):
    """Raw matrix -> V (n, K_VEC, 2): basis vectors of the wide path in
    (east, north) components, physical units. Chunked so no wide
    intermediate copy of X is made."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    off = (KF - 3) // 2
    I3 = [(off + dy) * KF + (off + dx) for dy in range(3) for dx in range(3)]
    iU, iV = FEATURES.index("ugos_filtered") * NC, FEATURES.index("vgos_filtered") * NC
    iWU, iWV = FEATURES.index("era5_u") * NC, FEATURES.index("era5_v") * NC
    V_out = np.zeros((n, K_VEC, 2), dtype=np.float32)

    def deriv(A):
        dx = sx * (A[:, CI + 1] - A[:, CI - 1]) / 2.0
        dy = sy * (A[:, CI + KF] - A[:, CI - KF]) / 2.0
        return _nz(dx), _nz(dy)

    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U = X[i:j, iU:iU + NC]
        Vv = X[i:j, iV:iV + NC]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u9, v9 = np.nanmean(U, axis=1), np.nanmean(Vv, axis=1)
            u3, v3 = np.nanmean(U[:, I3], axis=1), np.nanmean(Vv[:, I3], axis=1)
            wu = np.nanmean(X[i:j, iWU:iWU + NC][:, I3], axis=1)
            wv = np.nanmean(X[i:j, iWV:iWV + NC][:, I3], axis=1)
        u9, v9, wu, wv = _nz(u9), _nz(v9), _nz(wu), _nz(wv)
        u3 = np.where(np.isfinite(u3), u3, u9)
        v3 = np.where(np.isfinite(v3), v3, v9)
        uc, vc = U[:, CI], Vv[:, CI]
        u1 = np.where(np.isfinite(uc), uc, u3)
        v1 = np.where(np.isfinite(vc), vc, v3)
        ux, uy = deriv(U)
        vx, vy = deriv(Vv)
        advx = u1 * ux + v1 * uy
        advy = u1 * vx + v1 * vy
        spw = np.sqrt(wu * wu + wv * wv)
        Vc = np.stack([
            np.stack([u3, v3], axis=1),
            np.stack([u1 - u3, v1 - v3], axis=1),
            np.stack([u9 - u3, v9 - v3], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([advx, advy], axis=1),
        ], axis=1).astype(np.float32)
        V_out[i:j] = _nz(Vc)
    return V_out


def _images(X, sx, sy, rows=None, chunk=100_000):
    """Stencil images (m, 3, 9, 9) = (ssha minus its stencil mean, ugos,
    vgos), oriented so the last axis points east and the one before it
    north. NaN (padding) is kept; the mask is derived from it on the device.
    rows: sorted row indices, or None for all rows."""
    n = len(X) if rows is None else len(rows)
    offs = [FEATURES.index(f) * NC for f in
            ("ssha_filtered", "ugos_filtered", "vgos_filtered")]
    out = np.empty((n, 3, KF, KF), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        sel = slice(i, j) if rows is None else rows[i:j]
        for c, o in enumerate(offs):
            A = np.array(X[sel, o:o + NC], dtype=np.float32)
            if c == 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    A = A - np.nanmean(A, axis=1, keepdims=True)
            A = A.reshape(-1, KF, KF)
            if sy < 0:
                A = A[:, ::-1, :]
            if sx < 0:
                A = A[:, :, ::-1]
            out[i:j, c] = A
    return out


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
    leave-one-block-out weighted error; the largest ridge within CV_TOL of
    the best wins. Returns (c, lam): the 2*K_VEC gains fitted on all given
    blocks (float64) and the chosen relative ridge."""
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


def _box_cd(A, bv, s, sweeps):
    """Projected coordinate descent on  min_s s' A s - 2 bv' s,  s in
    [0, 1]^K, warm-started at s. Coordinates with a vanishing diagonal are
    left where they are."""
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


def _cv_shrink(stats, c_full, lam, extra=None):
    """Half-adversarial cross-validated per-vector shrinkage. stats: the
    per-block (G, rhs, yy, sw) the gains were fitted on; for each of them
    the held-out gains are refitted without it. extra: an optional block
    that was never fitted (the validation block); its held-out gains are
    c_full. Returns s in [0, 1]^K_VEC (s_k scales both gains of vector k);
    ones when there are too few blocks, the summed-error solution when the
    adversarial one cannot be formed."""
    K = K_VEC
    ones = np.ones(K, dtype=np.float64)
    fit = [st for st in stats if st[2] > 0 and st[3] > 0]
    if len(stats) < 3 or len(fit) < 3:
        return ones
    Gt = sum(st[0] for st in stats)
    rt = sum(st[1] for st in stats)
    held = [(st, _solve(Gt - st[0], rt - st[1], lam)) for st in fit]
    if extra is not None and extra[2] > 0 and extra[3] > 0:
        held.append((extra, np.asarray(c_full, dtype=np.float64)))
    As, bs = [], []
    for (G, r, yy, _), c in held:
        E = np.zeros((K, 2 * K), dtype=np.float64)   # row k: gains of vector k
        for k in range(K):
            E[k, k] = c[k]
            E[k, K + k] = c[K + k]
        As.append(E @ G @ E.T / yy)
        bs.append(E @ r / yy)
    As, bs = np.stack(As), np.stack(bs)
    if not (np.isfinite(As).all() and np.isfinite(bs).all()):
        return ones
    yys = np.array([st[2] for st, _ in held], dtype=np.float64)
    sws = np.array([st[3] for st, _ in held], dtype=np.float64)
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
    q_avg = np.zeros(len(held))
    s = s_mean
    for _ in range(SHRINK_DRO_ITERS):
        q_avg += q
        s = solve_w((1.0 - RHO_S) * u + RHO_S * q, s, SHRINK_INNER)
        # Explained fraction of each held-out block (= -e_g).
        f = 2.0 * (bs @ s) - np.einsum("i,gij,j->g", s, As, s)
        if not np.isfinite(f).all():
            return s_mean
        q = np.where(adv, q * np.exp(-SHRINK_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    s = solve_w((1.0 - RHO_S) * u + RHO_S * q_avg / SHRINK_DRO_ITERS, s, SHRINK_SWEEPS)
    return s if np.isfinite(s).all() else s_mean


# ---------------------------------------------------------------- deep path

def _rot90(img, wind):
    """Rotate the physical field 90 degrees counter-clockwise.
    img (b, 3, 9, 9) = (h, u, v) with [.., y, x]; wind (b, 2).
    Scalars: h'[y, x] = h[8 - x, y]; vectors additionally (u, v) -> (-v, u)."""
    t = img.transpose(-1, -2).flip(-1)
    img2 = torch.stack([t[:, 0], -t[:, 2], t[:, 1]], dim=1)
    wind2 = torch.stack([-wind[:, 1], wind[:, 0]], dim=1)
    return img2, wind2


def _rotvec(p, k):
    """Rotate vectors (b, 2) by k * 90 degrees counter-clockwise."""
    k %= 4
    if k == 0:
        return p
    if k == 1:
        return torch.stack([-p[:, 1], p[:, 0]], dim=1)
    if k == 2:
        return -p
    return torch.stack([p[:, 1], -p[:, 0]], dim=1)


def _prep(img, wind):
    """(h, u, v) with NaN + wind -> 6 channels: h, u, v, mask, wu, wv."""
    m = torch.isfinite(img[:, 1:2]).to(img.dtype)
    x = torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).clamp(-IMG_CLIP, IMG_CLIP)
    w = wind[:, :, None, None].expand(-1, -1, KF, KF)
    return torch.cat([x, m, w], dim=1)


class StencilCNN(nn.Module):
    """Four valid 3x3 convolutions (9 -> 7 -> 5 -> 3 -> 1) and a small head.
    The output layer is zero-initialised, so training starts exactly at the
    linear model."""

    def __init__(self, dropout=0.1):
        super().__init__()
        chans = (6, 32, 48, 64, 96)
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3), nn.SiLU()]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(chans[-1], 64), nn.SiLU(),
                                  nn.Dropout(dropout))
        self.out = nn.Linear(64, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.head(self.conv(x)))


def _sym_forward(net, img, wind):
    """Average over the four 90-degree rotations (each prediction rotated
    back): exactly C4-equivariant, no intercept."""
    acc = 0.0
    for k in range(4):
        acc = acc + _rotvec(net(_prep(img, wind)), -k)
        if k < 3:
            img, wind = _rot90(img, wind)
    return acc / 4.0


def _predict_cnn(nets, img, wind, device, bs=16384):
    """Mean symmetrised member prediction, numpy (n, 2). img / wind are CPU
    tensors or numpy arrays."""
    out = np.zeros((len(img), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(img), bs):
            x = torch.as_tensor(img[i:i + bs]).to(device)
            w = torch.as_tensor(wind[i:i + bs]).to(device)
            acc = torch.zeros((len(x), 2), device=device)
            for net in nets:
                acc += _sym_forward(net, x, w)
            out[i:i + bs] = (acc / len(nets)).cpu().numpy()
    return out


def _val_err(net, img_v, wind_v, R_v, W_v, device):
    net.eval()
    p = _predict_cnn([net], img_v, wind_v, device).astype(np.float64)
    w = W_v.astype(np.float64)
    return float((((p - R_v) ** 2) * w).sum() / max(w.sum(), 1e-8))


def _train_member(member_seed, deadline, device, max_epochs,
                  img_t, wind_t, R_t, W_t, img_v, wind_v, R_v, W_v):
    """img_t, wind_t, R_t, W_t: CPU tensors (batches moved to the device).
    Validation arrays are numpy."""
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    net = StencilCNN().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    bs, patience = 4096, 5
    n_train = len(img_t)
    best_val = _val_err(net, img_v, wind_v, R_v, W_v, device)   # the linear model
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train))
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            x = img_t[idx].to(device)
            w = wind_t[idx].to(device)
            y = R_t[idx].to(device)
            wt = W_t[idx].to(device)
            k = int(rng.integers(4))
            for _ in range(k):
                x, w = _rot90(x, w)
            y = _rotvec(y, k)
            if k % 2 == 1:
                wt = wt.flip(1)
            pred = net(_prep(x, w))
            loss = ((pred - y).pow(2) * wt).sum() / wt.sum().clamp(min=1e-8)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if bi % 50 == 0 and time.time() > deadline:
                out_of_time = True
                break
        val = _val_err(net, img_v, wind_v, R_v, W_v, device)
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

    # ---- wide path: calibrated complex-gain linear model (parent plumbing)
    V = _basis(X_train, sx, sy)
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
    WM = _group_r2_weights(Ys, mask, band_rank, len(band_counts))
    del mask

    val_stat = None
    if row_block is not None:
        stats = []
        for g in np.unique(row_block):
            st = _gram(V, Ys, WM, np.flatnonzero(row_block == g))
            if g == val_block:
                val_stat = st
            elif st[3] > 0:
                stats.append(st)
        if not stats:
            stats, val_stat = [_gram(V, Ys, WM, train_idx)], None
    else:
        stats = [_gram(V, Ys, WM, train_idx)]
    c, lam = _cv_ridge(stats)
    # Half-adversarial held-out shrinkage: one multiplier per basis vector,
    # applied to both of its gains (keeps the model equivariant).
    shrink = _cv_shrink(stats, c, lam, val_stat)
    c = _nz(c * np.concatenate([shrink, shrink])).astype(np.float32)
    c_a, c_b = c[:K_VEC], c[K_VEC:]
    del row_block, stats, val_stat

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # ---- deep path data: row subsample, residual targets, stencil images
    rng = np.random.default_rng(seed)
    tr_rows = train_idx if len(train_idx) <= N_CNN_TRAIN else np.sort(
        rng.choice(train_idx, N_CNN_TRAIN, replace=False))
    va_rows = val_idx if len(val_idx) <= N_CNN_VAL else np.sort(
        rng.choice(val_idx, N_CNN_VAL, replace=False))

    def _pack(rows):
        Vr = V[rows]
        res = (Ys[rows] - _linear(Vr)) * (WM[rows] > 0)
        return (np.ascontiguousarray(Vr[:, I_WIND, :]), res.astype(np.float32),
                WM[rows].copy())

    wind_t, R_t, W_t = _pack(tr_rows)
    wind_v, R_v, W_v = _pack(va_rows)
    del V, Ys, WM

    img_t = _images(X_train, sx, sy, tr_rows)
    img_v = _images(X_train, sx, sy, va_rows)
    sub = img_t[:: max(1, len(img_t) // 300_000)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h_scale = float(np.nanstd(sub[:, 0]))
        uv_scale = float(np.sqrt(np.nanmean(sub[:, 1:3].astype(np.float64) ** 2)))
    h_scale = h_scale if np.isfinite(h_scale) and h_scale > 1e-8 else 1.0
    uv_scale = uv_scale if np.isfinite(uv_scale) and uv_scale > 1e-8 else 1.0
    img_scale = np.array([h_scale, uv_scale, uv_scale], dtype=np.float32)[None, :, None, None]
    del sub
    img_t /= img_scale
    img_v /= img_scale

    # ---- train the CNN members on the residual of the linear model
    tensors_t = tuple(torch.from_numpy(a) for a in (img_t, wind_t, R_t, W_t))
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.85 * (m + 1) / M_ens
        if time.time() > deadline - 5.0 or len(img_t) == 0 or len(img_v) == 0:
            continue
        try:
            members.append(_train_member(seed + 101 * m, deadline, device, max_epochs,
                                         *tensors_t, img_v, wind_v, R_v, W_v))
        except RuntimeError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    keep = []
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]

    # Shrinkage of the deep path toward the linear model, fitted on the
    # held-out latitude block under the group-R^2 weights; one shared alpha
    # for u and v keeps the predictor equivariant.
    alpha = 0.0
    if keep and len(img_v) > 0:
        r = _predict_cnn(keep, img_v, wind_v, device).astype(np.float64)
        wv = W_v.astype(np.float64)
        num = float((r * R_v * wv).sum())
        den = float((r * r * wv).sum())
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
    del tensors_t, img_t, img_v, wind_t, wind_v, R_t, R_v, W_t, W_v

    # ---- predict
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vc = _basis(Xc, sx, sy)
        Vc /= vscale[None, :, None]
        pred = _linear(Vc)
        if keep and alpha > 0.0:
            img = _images(Xc, sx, sy)
            img /= img_scale
            pred = pred + alpha * _predict_cnn(
                keep, img, np.ascontiguousarray(Vc[:, I_WIND, :]), device)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
