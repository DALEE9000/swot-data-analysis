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

EQUIVARIANT GATED VECTOR BASIS (from gen001_02). The predictor is

    (u, v) = sum_k [ a_k(s) * V_k + b_k(s) * J V_k ],   J (x, y) = (-y, x)

where V_k are K locally observed vectors (geostrophic velocity: 3x3 mean,
centre minus 3x3 mean, 9x9 mean minus 3x3 mean; wind; wind * |wind|; the
advective acceleration (u.grad)u) and s is a vector of rotation-INVARIANT
scalars (speeds, current-wind angle, vorticity, divergence, strain,
Okubo-Weiss, ssha statistics, missingness). (a_k, b_k) is a complex gain:
a scale and a turn. It equals a closed-form least-squares constant (the
calibrated linear model) plus a bounded MLP correction of s. There is no
intercept and no absolute-orientation or location input, so the model is
exactly equivariant to any rotation of the horizontal plane and cannot key
on a coast. mdt / ugosa / vgosa are used ONLY to detect the grid axis
directions, never as model inputs. f is used only for the latitude-band
validation split and the loss weights.
Northern-hemisphere data only: the turn gains b_k and the vorticity-like
pseudo-scalars would need a sign(f) factor to cover the southern hemisphere.

GROUP-R^2 OBJECTIVE (this generation's one change). The fitness is the mean
over unseen regions of per-component R^2: each region counts equally and is
normalised by its own variance. Pooled MSE is instead dominated by the most
energetic, most populated coasts, whose gains over-predict variance on quiet
coasts (negative R^2 there). Every valid target entry now carries the weight
1 / ((band count + N0_BAND) * band variance of that component), with the
latitude bands standing in for regions, so the weighted squared error is the
mean over bands of (1 - R^2_u) and (1 - R^2_v). The same weights are used in
the closed-form linear fit, the gain-network loss, early stopping / LR
schedule on the held-out bands, and the shrinkage alpha.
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
BAND_DEG = 2.0             # latitude band width for the spatial validation split
VAL_EVERY = 4              # every VAL_EVERY-th occupied band is held out
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_VEC = 6                  # number of basis vectors
GAIN_BOUND = 1.5           # max |MLP correction| per gain (unit-RMS basis, unit-RMS target)
INV_CLIP = 5.0             # clip on standardized invariants (out-of-range coasts)
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights (keeps SGD noise bounded)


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
    """Latitude-band validation split from the Coriolis column.
    Returns (train_idx, val_idx, band_rank, band_counts)."""
    n = len(f_col)
    s = np.clip(np.nan_to_num(f_col.astype(np.float64), nan=0.0) / TWO_OMEGA_1E4,
                -1.0, 1.0)
    band = np.floor(np.degrees(np.arcsin(s)) / BAND_DEG).astype(np.int64)
    uniq, inv, counts = np.unique(band, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    best = None
    if len(uniq) >= 4:
        ranks = np.arange(len(uniq))
        for off in range(VAL_EVERY):
            frac = counts[ranks % VAL_EVERY == off].sum() / max(n, 1)
            if 0.03 <= frac <= 0.40:
                key = (abs(frac - 0.15), (off - seed) % VAL_EVERY)
                if best is None or key < best[0]:
                    best = (key, off)
    if best is None:
        n_val = max(1, int(n * 0.1))
        return np.arange(0, n - n_val), np.arange(n - n_val, n), inv, counts
    is_val = (inv % VAL_EVERY) == best[1]
    return np.flatnonzero(~is_val), np.flatnonzero(is_val), inv, counts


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
            spread = np.sqrt(np.nanvar(U, axis=1) + np.nanvar(Vv, axis=1))
            hmean = np.nanmean(H, axis=1)
            hstd = np.nanstd(H, axis=1)
        u9, v9, wu, wv = _nz(u9), _nz(v9), _nz(wu), _nz(wv)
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


def _fit_linear(V, Y, WM):
    """Closed-form weighted ridge for the constant complex gains (a_k, b_k).
    WM (n, 2) are the group-R^2 entry weights (zero where invalid)."""
    V = V.astype(np.float64)
    vx, vy = V[:, :, 0], V[:, :, 1]
    Au = np.concatenate([vx, -vy], axis=1)
    Av = np.concatenate([vy, vx], axis=1)
    wu = WM[:, 0].astype(np.float64)
    wv = WM[:, 1].astype(np.float64)
    G = Au.T @ (Au * wu[:, None]) + Av.T @ (Av * wv[:, None])
    rhs = Au.T @ (wu * Y[:, 0]) + Av.T @ (wv * Y[:, 1])
    lam = 1e-3 * np.trace(G) / G.shape[0] + 1e-12
    c = np.linalg.solve(G + lam * np.eye(G.shape[0]), rhs)
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return c[:K_VEC], c[K_VEC:]


class GainNet(nn.Module):
    """Invariants -> bounded correction to the complex gains. Last layer is
    zero-initialised so training starts exactly at the linear model."""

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

    def forward(self, s, V):
        delta = GAIN_BOUND * torch.tanh(self.head(self.body(s)))
        a = self.c_a + delta[:, :K_VEC]
        b = self.c_b + delta[:, K_VEC:]
        pu, pv = _combine(a, b, V)
        return torch.stack([pu, pv], dim=1)


def _weighted_mse(pred, target, w):
    """w (n, 2): group-R^2 entry weights, zero where the target is invalid."""
    return ((pred - target).pow(2) * w).sum() / w.sum().clamp(min=1e-8)


def _val_mse(net, S_v, V_v, Y_v, W_v, device, bs=32768):
    """Weighted MSE on the held-out bands = mean band (1 - R^2)."""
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
    train_idx, val_idx, band_rank, band_counts = _spatial_split(
        X_train[:, -1].copy(), seed)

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

    # Group-R^2 entry weights (the one change): each latitude band and each
    # component contributes MSE / its own variance, bands weighted equally.
    WM = _group_r2_weights(Ys, mask, band_rank, len(band_counts))
    del mask

    # Calibrated linear model: constant complex gains, closed form, fit on
    # the training latitude bands only, under the group-R^2 weights.
    rng0 = np.random.default_rng(seed)
    sub = rng0.choice(train_idx, size=min(len(train_idx), 2_000_000), replace=False)
    sub.sort()
    c_a, c_b = _fit_linear(V[sub], Ys[sub], WM[sub])

    S_t, V_t, Y_t, W_t = (torch.from_numpy(a[train_idx]) for a in (S, V, Ys, WM))
    S_v, V_v, Y_v, W_v = (torch.from_numpy(a[val_idx]) for a in (S, V, Ys, WM))
    del S, V, WM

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
    # the held-out latitude bands under the same group-R^2 weights; one
    # shared alpha for u and v.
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
