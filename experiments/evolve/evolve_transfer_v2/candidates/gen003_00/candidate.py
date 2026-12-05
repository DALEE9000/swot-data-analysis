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

WIDE PATH (kept from gen002_02). Calibrated linear model

    (u, v) = sum_k [ a_k V_k + b_k J V_k ],   J (x, y) = (-y, x)

over seven locally observed vectors (geostrophic velocity: 3x3 mean, centre
minus 3x3 mean, 9x9 mean minus 3x3 mean; wind; wind * |wind|; advective
acceleration; mean current), constant complex gains in closed form, ridge
strength by exact leave-one-latitude-block-out error under group-R^2 weights
(each 2-degree latitude band and component contributes MSE / its variance).

DEEP PATH (this wildcard generation: CNN CELL ATTENTION, replaces the MLP on
hand-made invariants). The 9x9 stencil is an image with channels ugos, vgos,
ssha minus its window mean, validity mask, and the wind broadcast to every
cell. mdt, ugosa, vgosa are NOT inputs. A small CNN produces
  - HEADS attention maps over the valid cells (softmax), giving HEADS
    attention-weighted mean geostrophic velocities (convex combinations of
    observed vectors, so bounded by what is in the window), and
  - bounded complex gains (tanh) for those vectors, the wind and wind*|wind|.
The correction is sum_h (a_h + b_h J) Ubar_h + wind terms: no intercept, no
location input, last layer zero-initialised so training starts at the linear
model. The CNN is trained on the residual of the linear model with random
quarter-turn rotations of image, vectors and targets, and predictions are
averaged over the four rotations (exact equivariance to quarter turns).
Rotation only, never reflection: the Coriolis turn has a handedness.
Northern-hemisphere data only, as in the parent.

A shared shrinkage alpha in [0, 1] of the correction is fitted on a whole
held-out latitude block, so a kernel that does not transfer falls back to
the linear model.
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
K_VEC = 7                  # number of basis vectors of the linear model
GAIN_BOUND = 1.5           # max |CNN gain| (unit-RMS vectors, unit-RMS target)
IMG_CLIP = 8.0             # clip on scaled image values (out-of-range coasts)
HEADS = 4                  # attention maps over the stencil cells
WIDTH = 48                 # CNN channels
N_CNN_TRAIN = 1_500_000    # rows subsampled for the CNN (memory and time)
N_CNN_VAL = 300_000
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights (keeps SGD noise bounded)
LAM_GRID = (1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)   # ridge, relative to trace(G)/dim
CV_TOL = 0.003             # prefer the largest ridge within this of the best CV (1 - R^2)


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
    """Raw matrix -> V (n, K_VEC, 2): basis vectors of the linear model in
    (east, north) components, physical units, unscaled. Chunked so no wide
    intermediate copy of X is made."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    off = (KF - 3) // 2
    I3 = [(off + dy) * KF + (off + dx) for dy in range(3) for dx in range(3)]
    iU, iV = FEATURES.index("ugos_filtered") * NC, FEATURES.index("vgos_filtered") * NC
    iUA, iVA = FEATURES.index("ugosa_filtered") * NC, FEATURES.index("vgosa_filtered") * NC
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
            # mean current = total minus anomaly geostrophic velocity (static per cell)
            mu = np.nanmean(U[:, I3] - X[i:j, iUA:iUA + NC][:, I3], axis=1)
            mv = np.nanmean(Vv[:, I3] - X[i:j, iVA:iVA + NC][:, I3], axis=1)
        u9, v9, wu, wv = _nz(u9), _nz(v9), _nz(wu), _nz(wv)
        mu, mv = _nz(mu), _nz(mv)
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
            np.stack([mu, mv], axis=1),
        ], axis=1).astype(np.float32)
        V_out[i:j] = _nz(Vc)
    return V_out


def _images(X, idx, sx, sy, chunk=100_000):
    """Rows of the raw matrix -> (n, 4, KF, KF) float32 image, channels
    (ugos, vgos, ssha minus its window mean, valid mask), invalid cells 0,
    oriented so the last axis points east and the one before points north.
    idx None means every row of X."""
    n = len(X) if idx is None else len(idx)
    iH, iU, iV = (FEATURES.index(f) * NC for f in
                  ("ssha_filtered", "ugos_filtered", "vgos_filtered"))
    out = np.zeros((n, 4, KF, KF), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        rows = X[i:j] if idx is None else X[idx[i:j]]
        U, Vv, H = rows[:, iU:iU + NC], rows[:, iV:iV + NC], rows[:, iH:iH + NC]
        m = np.isfinite(U) & np.isfinite(Vv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hm = np.nanmean(H, axis=1)
        img = np.stack([np.where(m, U, 0.0), np.where(m, Vv, 0.0),
                        _nz(H - hm[:, None]), m.astype(np.float32)],
                       axis=1).reshape(-1, 4, KF, KF)
        if sy < 0:
            img = img[:, :, ::-1, :]
        if sx < 0:
            img = img[:, :, :, ::-1]
        out[i:j] = img
    return out


def _scale_images(img, vs, hs):
    img[:, 0:2] /= vs
    img[:, 2] /= hs
    np.clip(img[:, 0:3], -IMG_CLIP, IMG_CLIP, out=img[:, 0:3])
    return img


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
    Returns (c_a, c_b) fitted on all given blocks."""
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
    c = _solve(Gt, rt, lam_best).astype(np.float32)
    return c[:K_VEC], c[K_VEC:]


def _rot_vec(v, k):
    """Rotate vectors (..., 2) by k quarter turns counter-clockwise."""
    for _ in range(k % 4):
        v = torch.stack([-v[..., 1], v[..., 0]], dim=-1)
    return v


def _rot_img(img, k):
    """Rotate the stencil image (B, 4, KF, KF) by k quarter turns
    counter-clockwise: cells move (east -> north) and the (u, v) channels
    turn with them. Axes: [-2] north, [-1] east."""
    for _ in range(k % 4):
        img = img.transpose(-1, -2).flip(-1)
        img = torch.cat([-img[:, 1:2], img[:, 0:1], img[:, 2:]], dim=1)
    return img


class AttnKernelNet(nn.Module):
    """CNN over the stencil image -> attention maps over valid cells and
    bounded complex gains. Output = sum_h (a_h + b_h J) Ubar_h + gains on
    wind and wind*|wind|. Zero-initialised last layer: starts at zero
    correction (the linear model)."""

    def __init__(self, heads=HEADS, width=WIDTH, dropout=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(6, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.att = nn.Conv2d(width, heads, 1)
        self.k = heads + 2
        self.head = nn.Sequential(nn.Linear(2 * width, 128), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(128, 2 * self.k))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, vw):
        """img (B, 4, KF, KF) scaled; vw (B, 2, 2) = wind, wind*|wind| (scaled)."""
        B = img.shape[0]
        mflat = img[:, 3:4].flatten(2)                           # (B, 1, NC)
        wind = vw[:, 0, :]
        x = torch.cat([img, wind[:, :, None, None].expand(B, 2, KF, KF)], dim=1)
        F = self.body(x)
        logits = self.att(F).flatten(2).masked_fill(mflat < 0.5, -1e4)
        w = torch.softmax(logits, dim=-1) * mflat                # (B, H, NC)
        ub = (w * img[:, 0].flatten(1)[:, None, :]).sum(-1)
        vb = (w * img[:, 1].flatten(1)[:, None, :]).sum(-1)
        vec = torch.cat([torch.stack([ub, vb], dim=-1), vw], dim=1)   # (B, k, 2)
        pooled = (F.flatten(2) * mflat).sum(-1) / mflat.sum(-1).clamp(min=1.0)
        centre = F[:, :, KF // 2, KF // 2]
        g = GAIN_BOUND * torch.tanh(self.head(torch.cat([pooled, centre], dim=1)))
        pu, pv = _combine(g[:, :self.k], g[:, self.k:], vec)
        return torch.stack([pu, pv], dim=1)


def _predict(net, IMG, VW, device, tta=True, bs=8192):
    """Correction (normalised target units), numpy (n, 2); with tta the mean
    over the four quarter turns, each rotated back."""
    net.eval()
    ks = (0, 1, 2, 3) if tta else (0,)
    out = np.zeros((len(IMG), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(IMG), bs):
            img = IMG[i:i + bs].to(device)
            vw = VW[i:i + bs].to(device)
            acc = torch.zeros((len(img), 2), device=device)
            for k in ks:
                acc += _rot_vec(net(_rot_img(img, k), _rot_vec(vw, k)), 4 - k)
            out[i:i + bs] = (acc / len(ks)).cpu().numpy()
    return out


def _wmse(p, r, w):
    return float((((p - r) ** 2) * w).sum() / max(float(w.sum()), 1e-8))


def _train_cnn(seed, deadline, device, max_epochs,
               IMG_t, VW_t, R_t, W_t, IMG_v, VW_v, R_v, W_v):
    """Fit the attention-kernel CNN on the residual of the linear model.
    Returns (net, best_val) or (None, baseline) when nothing beat zero."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = AttnKernelNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    bs, patience = 4096, 5
    n_train = len(IMG_t)
    r_v, w_v = R_v.numpy(), W_v.numpy()
    base_val = _wmse(0.0, r_v, w_v)              # zero correction = linear model
    best_val, best_state, best_epoch = base_val, None, 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train))
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            k = int(rng.integers(4))
            img = _rot_img(IMG_t[idx].to(device), k)
            vw = _rot_vec(VW_t[idx].to(device), k)
            r = _rot_vec(R_t[idx].to(device), k)
            w = W_t[idx].to(device)
            if k % 2 == 1:
                w = w.flip(1)                    # u and v swap under a quarter turn
            pred = net(img, vw)
            loss = ((pred - r).pow(2) * w).sum() / w.sum().clamp(min=1e-8)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if bi % 20 == 0 and time.time() > deadline:
                out_of_time = True
                break
        val = _wmse(_predict(net, IMG_v, VW_v, device, tta=False), r_v, w_v)
        if not np.isfinite(val):
            break
        sched.step(val)
        if val < best_val - 1e-7:
            best_val = val
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
        if epoch - best_epoch >= patience or out_of_time or time.time() > deadline:
            break
    if best_state is None:
        return None, base_val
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

    V = _build(X_train, sx, sy)

    # Global scales only (one scalar per basis vector, one for the target):
    # per-component scaling would break rotation equivariance.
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

    # Wide path: constant complex gains, closed form, ridge strength by
    # leave-one-latitude-block-out.
    if row_block is not None:
        stats = []
        for g in np.unique(row_block):
            if g == val_block:
                continue
            st = _gram(V, Ys, WM, np.flatnonzero(row_block == g))
            if st[3] > 0:
                stats.append(st)
        if not stats:
            stats = [_gram(V, Ys, WM, train_idx)]
    else:
        stats = [_gram(V, Ys, WM, train_idx)]
    c_a, c_b = _cv_ridge(stats)
    del row_block, stats

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # Deep path: CNN cell attention on a row subsample, trained on the
    # residual of the linear model.
    rng = np.random.default_rng(seed)
    sub_t = np.sort(rng.choice(train_idx, min(N_CNN_TRAIN, len(train_idx)), replace=False))
    sub_v = np.sort(rng.choice(val_idx, min(N_CNN_VAL, len(val_idx)), replace=False))
    del train_idx, val_idx

    net, alpha, hscale = None, 0.0, 1.0
    deadline = t0 + 0.80 * time_budget_s
    if time.time() < deadline and len(sub_t) > 0 and len(sub_v) > 0:
        IMG_t = _images(X_train, sub_t, sx, sy)
        hs = float(np.sqrt((IMG_t[:, 2].astype(np.float64) ** 2).mean()))
        hscale = hs if np.isfinite(hs) and hs > 1e-8 else 1.0
        IMG_t = torch.from_numpy(_scale_images(IMG_t, vscale[0], hscale))
        IMG_v = torch.from_numpy(_scale_images(_images(X_train, sub_v, sx, sy),
                                               vscale[0], hscale))
        VW_t = torch.from_numpy(V[sub_t][:, 3:5].copy())
        VW_v = torch.from_numpy(V[sub_v][:, 3:5].copy())
        R_t = torch.from_numpy(Ys[sub_t] - _linear(V[sub_t]))
        R_v = torch.from_numpy(Ys[sub_v] - _linear(V[sub_v]))
        W_t = torch.from_numpy(WM[sub_t])
        W_v = torch.from_numpy(WM[sub_v])
        del V, WM, Ys
        try:
            net, _ = _train_cnn(seed, deadline, device, max_epochs,
                                IMG_t, VW_t, R_t, W_t, IMG_v, VW_v, R_v, W_v)
        except RuntimeError:
            net = None                       # e.g. GPU out of memory: linear model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        # Shrinkage of the correction toward the linear model, fitted on the
        # held-out latitude block; one alpha for u and v (equivariant).
        if net is not None:
            p = _predict(net, IMG_v, VW_v, device).astype(np.float64)
            t = R_v.numpy().astype(np.float64)
            wv = W_v.numpy().astype(np.float64)
            num = float((p * t * wv).sum())
            den = float((p * p * wv).sum())
            a = num / den if den > 1e-12 else 0.0
            alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))
        del IMG_t, IMG_v, VW_t, VW_v, R_t, R_v, W_t, W_v

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    for i in range(0, len(X_test), 200_000):
        Xc = X_test[i:i + 200_000]
        Vc = _build(Xc, sx, sy)
        Vc /= vscale[None, :, None]
        pred = _linear(Vc)
        if net is not None and alpha > 0.0:
            img = torch.from_numpy(_scale_images(_images(Xc, None, sx, sy),
                                                 vscale[0], hscale))
            vw = torch.from_numpy(Vc[:, 3:5].copy())
            pred = pred + alpha * _predict(net, img, vw, device)
        out[i:i + 200_000] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
