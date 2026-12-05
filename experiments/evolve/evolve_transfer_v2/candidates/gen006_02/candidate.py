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

    (u, v) = sum_k m_k [ a_k(s) * V_k + b_k(s) * J V_k ],   J (x, y) = (-y, x)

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
directions, never as model inputs. f is used only for the latitude bands
(validation split, row weights, transfer calibration).
Northern-hemisphere data only: the turn gains b_k and the vorticity-like
pseudo-scalars would need a sign(f) factor to cover the southern hemisphere.

TRANSFER-CALIBRATED AMPLITUDES (gen003_02). Multipliers m_k in [0, 1] (one
real number per basis vector, so equivariance is kept): the training
latitude bands are cut into contiguous blocks, the constant gains are
refitted with each block left out (exact, from per-band normal equations),
and m maximises the mean over left-out bands of the explained fraction

    f_g(m) = (2 (m c)' r_g - (m c)' G_g (m c)) / SST_g,

a bounded K-variable least squares. m is applied at prediction time by
scaling the basis vectors, so it shrinks the linear model and the gain
network's correction together.

BLOCKED LATITUDE VALIDATION (this generation's one change). The parent held
out every fourth 2-degree band; those bands are interleaved with the
training bands and come from the same coasts, so early stopping and the
alpha shrinkage of the gain network were measured in-distribution and
passed a correction that does not survive on an unseen coast. Now the
occupied bands are cut into N_BLOCKS contiguous blocks and one whole block
(closest to 15 % of the rows) is held out (gen002_00 of the leading
lineage). Early stopping and alpha therefore score the network on a
latitude range it never trained on; alpha = 0 is exactly the
transfer-calibrated linear model.
"""
import copy
import math
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
KF = 9                     # stencil window stored in data.npz
NC = KF * KF
CI = NC // 2
BAND_DEG = 2.0             # latitude band width
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
K_VEC = 6                  # number of basis vectors
GAIN_BOUND = 1.5           # max |MLP correction| per gain (unit-RMS basis, unit-RMS target)
INV_CLIP = 5.0             # clip on standardized invariants (out-of-range coasts)
LAM_REL = 1e-3             # ridge on the constant gains, relative to trace(G)/dim
N_BLOCKS = 5               # contiguous latitude blocks (validation split and transfer calibration)
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's vote
SST_FLOOR = 0.05           # floor on band variance (normalised target units)


def _axis_signs(X):
    """(sx, sy): +1 if the stencil index dx points east / dy points north,
    -1 if reversed. Detected from geostrophy on the raw matrix (ugosa =
    -(g/f) d(ssha)/dy, vgosa = (g/f) d(ssha)/dx).
    Defaults to +1 when undetermined."""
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
    """Blocked latitude split from the Coriolis column: occupied 2-degree
    bands are cut into contiguous blocks and one whole block validates (the
    one closest to 15 % of the rows; the seed breaks ties).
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


def _gram(V, Y, M, idx, chunk=500_000):
    """Unweighted (mask only) normal-equation statistics of the complex-gain
    regression on rows idx: (G, rhs). SSE of gains c on these rows is
    c'Gc - 2 c'rhs + sum y^2."""
    d = 2 * K_VEC
    G = np.zeros((d, d), dtype=np.float64)
    r = np.zeros(d, dtype=np.float64)
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        Vc = V[ii].astype(np.float64)
        vx, vy = Vc[:, :, 0], Vc[:, :, 1]
        Au = np.concatenate([vx, -vy], axis=1)
        Av = np.concatenate([vy, vx], axis=1)
        mu = M[ii, 0].astype(np.float64)
        mv = M[ii, 1].astype(np.float64)
        G += Au.T @ (Au * mu[:, None]) + Av.T @ (Av * mv[:, None])
        r += Au.T @ (mu * Y[ii, 0]) + Av.T @ (mv * Y[ii, 1])
    return G, r


def _solve(G, r):
    d = G.shape[0]
    lam = LAM_REL * np.trace(G) / d + 1e-12
    try:
        c = np.linalg.solve(G + lam * np.eye(d), r)
    except np.linalg.LinAlgError:
        c = np.zeros(d)
    return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)


def _transfer_multipliers(stats):
    """stats: list (sorted by latitude) of per-band (G, rhs, wb, sst, n):
    unweighted normal equations, the band's fitting weight, the centred
    target sum of squares and the valid-entry count.

    Gains are refitted with each contiguous block of bands left out; the
    multipliers m (K_VEC,) in [0, 1] maximise the mean explained fraction on
    the left-out bands, sum_g om_g (2 (m c)'r_g - (m c)'G_g (m c)), which is
    a bounded least squares in m. Returns ones when there are too few bands."""
    B = len(stats)
    ones = np.ones(K_VEC)
    if B < 3:
        return ones
    Gt = sum(wb * G for G, _, wb, _, _ in stats)
    rt = sum(wb * r for _, r, wb, _, _ in stats)
    blocks = (np.arange(B) * min(N_BLOCKS, B)) // B
    A = np.zeros((K_VEC, K_VEC))
    h = np.zeros(K_VEC)
    K = K_VEC
    for blk in np.unique(blocks):
        members = np.flatnonzero(blocks == blk)
        G_in = sum(stats[g][2] * stats[g][0] for g in members)
        r_in = sum(stats[g][2] * stats[g][1] for g in members)
        c = _solve(Gt - G_in, rt - r_in)
        for g in members:
            G, r, _, sst, n = stats[g]
            om = (n / (n + N0_BAND)) / max(sst, SST_FLOOR * max(n, 1.0))
            D = c[:, None] * G * c[None, :]
            A += om * (D[:K, :K] + D[:K, K:] + D[K:, :K] + D[K:, K:])
            cr = c * r
            h += om * (cr[:K] + cr[K:])
    if not (np.isfinite(A).all() and np.isfinite(h).all()) or np.trace(A) <= 0:
        return ones
    try:
        L = np.linalg.cholesky(A + 1e-8 * np.trace(A) / K * np.eye(K))
        res = lsq_linear(L.T, solve_triangular(L, h, lower=True), bounds=(0.0, 1.0))
        m = np.asarray(res.x, dtype=np.float64)
    except Exception:
        # scalar fallback: one amplitude for the whole predictor
        m = ones * float(np.clip(h.sum() / max(A.sum(), 1e-12), 0.0, 1.0))
    if not np.isfinite(m).all():
        return ones
    return np.clip(m, 0.0, 1.0)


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


def _masked_mse(pred, target, mask, row_w=None):
    w = mask if row_w is None else mask * row_w.unsqueeze(1)
    return ((pred - target).pow(2) * w).sum() / w.sum().clamp(min=1e-8)


def _val_mse(net, S_v, V_v, Y_v, M_v, device, bs=32768):
    net.eval()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(S_v), bs):
            p = net(S_v[i:i + bs].to(device), V_v[i:i + bs].to(device))
            m = M_v[i:i + bs].to(device)
            num += float(((p - Y_v[i:i + bs].to(device)).pow(2) * m).sum())
            den += float(m.sum())
    return num / max(den, 1e-8)


def _train_member(member_seed, deadline, device, max_epochs, c_a, c_b,
                  S_t, V_t, Y_t, M_t, W_t, S_v, V_v, Y_v, M_v):
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)
    net = GainNet(S_t.shape[1], c_a, c_b).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    bs, patience = 8192, 7
    n_train = len(S_t)
    best_val = _val_mse(net, S_v, V_v, Y_v, M_v, device)   # the linear model
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(S_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            pred = net(S_t[idx].to(device), V_t[idx].to(device))
            loss = _masked_mse(pred, Y_t[idx].to(device), M_t[idx].to(device),
                               W_t[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if bi % 100 == 0 and time.time() > deadline:
                out_of_time = True
                break
        val = _val_mse(net, S_v, V_v, Y_v, M_v, device)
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
    # This generation: one whole contiguous latitude block validates.
    train_idx, val_idx, band_rank, band_counts = _spatial_split(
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

    # Band-balancing row weights: inverse sqrt of band population (constant
    # within a band).
    w_all = (1.0 / np.sqrt(band_counts[band_rank].astype(np.float64))).astype(np.float32)
    w_all /= w_all.mean()
    w_all = np.clip(w_all, 0.25, 4.0)
    w_all /= w_all.mean()

    # Per-band normal equations on the training bands (all rows, chunked).
    tb = band_rank[train_idx]
    rows_sorted = train_idx[np.argsort(tb, kind="stable")]
    bounds = np.concatenate([[0], np.cumsum(np.bincount(tb, minlength=nb))])
    stats = []                      # ascending latitude
    for b in range(nb):
        rows = rows_sorted[bounds[b]:bounds[b + 1]]
        if len(rows) == 0:
            continue
        G, r = _gram(V, Ys, mask, rows)
        sst, n_valid = 0.0, 0.0
        for comp in range(2):
            yc = Ys[rows, comp][mask[rows, comp] > 0].astype(np.float64)
            if len(yc) > 1:
                sst += float(((yc - yc.mean()) ** 2).sum())
                n_valid += len(yc)
        if n_valid > 0 and np.isfinite(G).all() and np.isfinite(r).all():
            stats.append((G, r, float(w_all[rows[0]]), sst, n_valid))
    del rows_sorted, tb

    # Calibrated linear model: constant complex gains, closed form, fit on
    # the training latitude bands under the band-balancing weights.
    if stats:
        c = _solve(sum(wb * G for G, _, wb, _, _ in stats),
                   sum(wb * r for _, r, wb, _, _ in stats))
    else:
        c = _solve(*_gram(V, Ys, mask, train_idx))
    c = c.astype(np.float32)
    c_a, c_b = c[:K_VEC], c[K_VEC:]

    # Per-vector amplitudes calibrated on latitude blocks the gains never
    # saw (gen003_02). Applied at prediction time only.
    m_vec = _transfer_multipliers(stats).astype(np.float32)
    del stats

    S_t, V_t, Y_t, M_t, W_t = (torch.from_numpy(a[train_idx])
                               for a in (S, V, Ys, mask, w_all))
    S_v, V_v, Y_v, M_v = (torch.from_numpy(a[val_idx]) for a in (S, V, Ys, mask))
    bands_v = band_rank[val_idx]
    del S, V

    if device.type == "cuda":
        try:
            S_t, V_t, Y_t, M_t, W_t = (a.to(device) for a in (S_t, V_t, Y_t, M_t, W_t))
            S_v, V_v, Y_v, M_v = (a.to(device) for a in (S_v, V_v, Y_v, M_v))
        except RuntimeError:
            torch.cuda.empty_cache()
            S_t, V_t, Y_t, M_t, W_t = (a.cpu() for a in (S_t, V_t, Y_t, M_t, W_t))
            S_v, V_v, Y_v, M_v = (a.cpu() for a in (S_v, V_v, Y_v, M_v))

    # Two seeds of the gain network, equal wall-clock slices.
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.90 * (m + 1) / M_ens
        if time.time() > deadline:
            break
        members.append(_train_member(
            seed + 101 * m, deadline, device, max_epochs, c_a, c_b,
            S_t, V_t, Y_t, M_t, W_t, S_v, V_v, Y_v, M_v))
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    keep = []
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]

    def _linear(Vn):
        pu, pv = _combine(c_a[None, :], c_b[None, :], Vn)
        return np.stack([pu, pv], axis=1).astype(np.float32)

    # Shrinkage of the gated correction toward the linear model, fitted on
    # the held-out latitude block with its bands weighted equally; one shared
    # alpha for u and v keeps the predictor equivariant.
    alpha = 0.0
    if keep and len(S_v) > 0:
        V_vn = V_v.cpu().numpy()
        lin_v = _linear(V_vn)
        r = _predict_nets(keep, S_v, V_v, device) - lin_v
        t = Y_v.cpu().numpy() - lin_v
        mv = M_v.cpu().numpy()
        num, den = 0.0, 0.0
        for b in np.unique(bands_v):
            sel = bands_v == b
            cnt = max(float(mv[sel].sum()), 1.0)
            num += float((r[sel] * t[sel] * mv[sel]).sum()) / cnt
            den += float((r[sel] ** 2 * mv[sel]).sum()) / cnt
        a = num / den if den > 1e-12 else 0.0
        alpha = float(np.clip(a if np.isfinite(a) else 0.0, 0.0, 1.0))

    del S_t, V_t, Y_t, M_t, W_t, S_v, V_v, Y_v, M_v
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Scaling basis vector k by m_k multiplies its whole gain (constant plus
    # network correction) by m_k.
    v_fac = (m_vec / vscale).astype(np.float32)
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    for i in range(0, len(X_test), 200_000):
        Vc, Sc = _build(X_test[i:i + 200_000], sx, sy)
        Vc *= v_fac[None, :, None]
        Sc = np.clip((Sc - s_mean) / s_std, -INV_CLIP, INV_CLIP).astype(np.float32)
        pred = _linear(Vc)
        if keep and alpha > 0.0:
            pred = pred + alpha * (_predict_nets(keep, Sc, Vc, device) - pred)
        out[i:i + 200_000] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
