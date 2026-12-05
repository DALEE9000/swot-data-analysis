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


INPUT SELECTION (transfer run, 2026-12-02). The data.npz columns are
FEATURES x (STENCIL_FULL x STENCIL_FULL) stencil cells, feature-major, cells
row-major (dy outer, dx inner, centre at index cells // 2), followed by ONE
extra column, f_1e4 (Coriolis parameter x 1e4 from the row's latitude).
_select_inputs() below picks a square sub-window (STENCIL), zeroes the
features in DROP (static per cell: they make the net key on location and
collapse on coasts it never saw), and keeps or drops f (USE_CORIOLIS).

SPATIAL VALIDATION (from gen001). The f_1e4 column is NOT fed to the
networks; it bins rows into latitude bands (BAND_DEG wide). Every
VAL_EVERY-th band is the validation set, so early stopping, raw-vs-EMA
selection, the LR schedule, the member guard and the residual shrinkage
optimize skill at latitudes the nets never trained on. Row weights balance
band populations (inverse sqrt).

ROTATION EQUIVARIANCE (this generation's one change). f-plane geostrophy
and Ekman dynamics are equivariant to rotations of the horizontal plane, so
a coast facing another direction is the same physics in a rotated frame.
Each training row is rotated by a seeded random multiple of 90 degrees:
stencil cells are permuted, the vector pairs (ugos, vgos), (ugosa, vgosa),
(era5_u, era5_v) and the target (u, v) are rotated as vectors, scalars are
only permuted. At test time the prediction is averaged over all four
rotations of the input, each rotated back, which makes the complete
predictor (ridge + nets) exactly quarter-turn equivariant: its intercept
and every orientation-keyed bias cancel in the group average. Only
rotations are used, never reflections (the Ekman deflection is to the
right in the northern hemisphere, which a mirror would flip). The grid's
handedness (does dy point north, dx east?) is detected from the data via
geostrophy, so the image rotation matches the vector rotation either way.
NOTE: DROP must contain both or neither member of a vector pair, or the
rotation would move a live component into a zeroed slot.
"""
import copy
import math
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
VEC_PAIRS = ((2, 3), (4, 5), (6, 7))   # (u-like, v-like) feature indices
STENCIL_FULL = 9           # window stored in data.npz
STENCIL = 3                # window used (odd, <= STENCIL_FULL)
DROP = ("mdt", "ugosa_filtered", "vgosa_filtered")   # zeroed, not removed (layout stays F x cells)
USE_CORIOLIS = False       # append the f_1e4 column after the stencil block
BAND_DEG = 2.0             # latitude band width for the spatial validation split
VAL_EVERY = 4              # every VAL_EVERY-th occupied band is held out
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)


def _select_inputs(X):
    n_feat, kf, k = len(FEATURES), STENCIL_FULL, STENCIL
    assert X.shape[1] == n_feat * kf * kf + 1, X.shape
    off = (kf - k) // 2
    cells = [(off + dy) * kf + (off + dx) for dy in range(k) for dx in range(k)]
    cols = [f * kf * kf + c for f in range(n_feat) for c in cells]
    out = X[:, cols].copy()
    for name in DROP:
        i = FEATURES.index(name)
        out[:, i * k * k:(i + 1) * k * k] = 0.0
    if USE_CORIOLIS:
        out = np.concatenate([out, X[:, -1:]], axis=1)
    return out


def _handedness(X):
    """+1 if the stencil index frame (dx, dy) has the same handedness as
    (east, north), -1 if mirrored. Detected from geostrophy on the raw
    full-stencil matrix: ugosa = -(g/f) d(ssha)/dy and vgosa = (g/f)
    d(ssha)/dx, so the signs of the correlations between the centre-cell
    anomaly velocities and the centred ssha differences give the direction
    of each index axis. Defaults to +1 (dy north, dx east, the convention
    the lineage's vorticity feature already assumes) when undetermined."""
    kf = STENCIL_FULL
    C = kf * kf
    ci = C // 2
    step = max(1, len(X) // 200_000)
    S = X[::step]
    i_ssha = FEATURES.index("ssha_filtered") * C
    ua = S[:, FEATURES.index("ugosa_filtered") * C + ci].astype(np.float64)
    va = S[:, FEATURES.index("vgosa_filtered") * C + ci].astype(np.float64)
    dy = (S[:, i_ssha + ci + kf] - S[:, i_ssha + ci - kf]).astype(np.float64)
    dx = (S[:, i_ssha + ci + 1] - S[:, i_ssha + ci - 1]).astype(np.float64)
    sf = np.sign(np.nan_to_num(S[:, -1].astype(np.float64), nan=1.0))
    sf[sf == 0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cy = np.nanmean(sf * ua * dy)
        cx = np.nanmean(sf * va * dx)
    sy = -1.0 if (np.isfinite(cy) and cy > 0) else 1.0   # dy north => cy < 0
    sx = -1.0 if (np.isfinite(cx) and cx < 0) else 1.0   # dx east  => cx > 0
    return int(sx * sy)


def _rotation_maps(k, hand, d):
    """Column gather + sign for a physical counter-clockwise rotation by
    r * 90 degrees, r = 0..3, on the selected (F x k*k [+ tail]) layout:
    X_rot = X[:, cols[r]] * sgn[r]. Cells: the rotated field at p is the
    old field at R^-1 p (index-frame direction set by `hand`). Vectors:
    (u, v) -> (-v, u) per quarter turn."""
    F, C = len(FEATURES), k * k
    p1 = np.empty(C, dtype=np.int64)
    for j in range(k):
        for i in range(k):
            p1[j * k + i] = ((k - 1 - i) * k + j) if hand > 0 else (i * k + (k - 1 - j))
    # (src is the other component?, sign) for the u-like and v-like slots.
    table = {0: ((False, 1.0), (False, 1.0)),
             1: ((True, -1.0), (True, 1.0)),
             2: ((False, -1.0), (False, -1.0)),
             3: ((True, 1.0), (True, -1.0))}
    cols, sgn = [], []
    perm = np.arange(C)
    for r in range(4):
        src = list(range(F))
        sg = [1.0] * F
        for a, b in VEC_PAIRS:
            (swap_u, s_u), (swap_v, s_v) = table[r]
            src[a], sg[a] = (b if swap_u else a), s_u
            src[b], sg[b] = (a if swap_v else b), s_v
        c = np.concatenate([src[f] * C + perm for f in range(F)]
                           + [np.arange(F * C, d)])
        s = np.concatenate([np.repeat(np.asarray(sg, dtype=np.float32), C),
                            np.ones(d - F * C, dtype=np.float32)])
        cols.append(c)
        sgn.append(s)
        perm = perm[p1]
    return cols, sgn


def _rotate_vec(P, r):
    """R^r applied to an (n, 2) vector array (counter-clockwise quarter turns)."""
    r = r % 4
    if r == 0:
        return P
    if r == 1:
        return np.stack([-P[:, 1], P[:, 0]], axis=1)
    if r == 2:
        return -P
    return np.stack([P[:, 1], -P[:, 0]], axis=1)


def _spatial_split(f_col, seed):
    """Latitude-band validation split from the Coriolis column.

    Returns (train_idx, val_idx, band_rank, band_counts). band_rank is the
    per-row index of its latitude band among the occupied bands. Every
    VAL_EVERY-th occupied band is validation; the offset is the one whose
    row fraction is closest to 15% (ties broken by seed). Falls back to the
    temporal last-10% split when the latitudes do not support a spatial one.
    """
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


def _cells(d):
    # Columns are k*k spatial-stencil copies of base features, feature-major.
    for c in (9, 25, 49):
        if d % c == 0:
            return c
    return 1


def _featurize(X, mean, scale, n_cells):
    """Standardize, gradient-fill missing stencil cells, append missingness,
    spatial std, explicit per-feature spatial derivatives (first AND second
    order), and NONLINEAR flow-regime features (unchanged from the parent).

    Layout matters downstream: the conv-wide-and-deep net slices the FIRST
    F*C columns as the raw standardized/imputed stencil image and the NEXT
    C columns as the per-cell missingness mask channel; everything after
    the image block (mask included) feeds the dense path. The MLP member
    consumes the whole vector flat.
    """
    Xs = (X.astype(np.float32) - mean) / scale
    n, d = Xs.shape
    F = d // n_cells
    miss = np.isnan(X).reshape(n, F, n_cells).mean(axis=1).astype(np.float32)
    Z = Xs.reshape(n, F, n_cells)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spat = np.nanstd(Z, axis=2).astype(np.float32)
    spat = np.nan_to_num(spat, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    center = Z[:, :, n_cells // 2]
    mirror = Z[:, :, ::-1].copy()
    for c in range(n_cells):
        if c == n_cells // 2:
            continue
        col = Z[:, :, c]
        hole = np.isnan(col)
        if hole.any():
            lin = 2.0 * center - mirror[:, :, c]
            fill = np.where(np.isfinite(lin), np.clip(lin, -4.0, 4.0), center)
            col[hole] = fill[hole]
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    blocks = [Xs, miss, spat]
    k = int(round(math.sqrt(n_cells)))
    if k >= 2 and k * k == n_cells:
        Zf = Xs[:, :F * n_cells].reshape(n, F, n_cells)
        ci = n_cells // 2
        gx = (0.5 * (Zf[:, :, ci + 1] - Zf[:, :, ci - 1])).astype(np.float32)
        gy = (0.5 * (Zf[:, :, ci + k] - Zf[:, :, ci - k])).astype(np.float32)
        blocks += [gx, gy]
        if k >= 3:
            lap = (Zf[:, :, ci + 1] + Zf[:, :, ci - 1] + Zf[:, :, ci + k]
                   + Zf[:, :, ci - k] - 4.0 * Zf[:, :, ci]).astype(np.float32)
            inv2 = np.float32(0.5 / math.sqrt(2.0))
            gp = (inv2 * (Zf[:, :, ci + k + 1] - Zf[:, :, ci - k - 1])).astype(np.float32)
            gq = (inv2 * (Zf[:, :, ci - k + 1] - Zf[:, :, ci + k - 1])).astype(np.float32)
            blocks += [lap, gp, gq]
        gmag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        blocks.append(gmag)
        if F == 8:
            cu, cv = Zf[:, 2, ci], Zf[:, 3, ci]
            au, av = Zf[:, 4, ci], Zf[:, 5, ci]
            wu, wv = Zf[:, 6, ci], Zf[:, 7, ci]
            spd = np.sqrt(cu * cu + cv * cv)
            spda = np.sqrt(au * au + av * av)
            spdw = np.sqrt(wu * wu + wv * wv)
            vort = gx[:, 3] - gy[:, 2]
            sn = gx[:, 2] - gy[:, 3]
            ss = gx[:, 3] + gy[:, 2]
            ow = np.clip(sn * sn + ss * ss - vort * vort, -16.0, 16.0)
            reg = np.stack([spd, spda, spdw, vort, sn, ss, ow],
                           axis=1).astype(np.float32)
            adv = np.clip(cu[:, None] * gx + cv[:, None] * gy,
                          -16.0, 16.0).astype(np.float32)
            blocks += [reg, adv]
    return np.hstack(blocks)


class ConvWideDeep(nn.Module):
    """Conv path over the raw stencil image (+ missingness mask channel) and
    a dense path over the engineered scalars, joined into one trunk
    (unchanged from the parent). Heads: mu (ridge-residual predictions) and
    logvar (anchored-NLL weighting)."""

    def __init__(self, d_total, n_feat, n_cells, dropout=0.1,
                 logvar_init=-3.5):
        super().__init__()
        self.F = n_feat
        self.C = n_cells
        self.k = int(round(math.sqrt(n_cells)))
        self.img_dim = n_feat * n_cells
        ch1, ch2 = 32, 48
        self.conv = nn.Sequential(
            nn.Conv2d(n_feat + 1, ch1, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch1, ch2, 3, padding=1), nn.SiLU(),
        )
        self.conv_proj = nn.Sequential(
            nn.Linear(ch2 * n_cells, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(dropout),
        )
        dd = d_total - self.img_dim  # mask block + all engineered scalars
        self.dense = nn.Sequential(
            nn.Linear(dd, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
        )
        self.trunk = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
        )
        self.mu = nn.Linear(128, 2)
        self.logvar = nn.Linear(128, 2)
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, logvar_init)

    def forward(self, x):
        b = x.shape[0]
        img = x[:, :self.img_dim].view(b, self.F, self.k, self.k)
        msk = x[:, self.img_dim:self.img_dim + self.C].view(b, 1, self.k, self.k)
        zc = self.conv_proj(self.conv(torch.cat([img, msk], dim=1)).flatten(1))
        zd = self.dense(x[:, self.img_dim:])
        z = self.trunk(torch.cat([zc, zd], dim=1))
        return self.mu(z), self.logvar(z)


class HeteroMLP(nn.Module):
    """Lineage MLP core, kept as the architecture-diverse second ensemble
    member (unchanged from the parent)."""

    def __init__(self, n_inputs, hidden=(256, 256, 128), dropout=0.1,
                 logvar_init=-3.5):
        super().__init__()
        layers = []
        d = n_inputs
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.mu = nn.Linear(d, 2)
        self.logvar = nn.Linear(d, 2)
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, logvar_init)

    def forward(self, x):
        z = self.trunk(x)
        return self.mu(z), self.logvar(z)


def _make_net(d_total, n_feat, n_cells, device, arch):
    """arch is "conv" or "mlp". Non-square stencils force the MLP."""
    k = int(round(math.sqrt(n_cells)))
    if arch == "conv" and n_cells > 1 and k * k == n_cells:
        return ConvWideDeep(d_total, n_feat, n_cells, dropout=0.1).to(device)
    return HeteroMLP(d_total, hidden=(256, 256, 128), dropout=0.1).to(device)


def _masked_nll_anchored(mu, logvar, target, mask, row_w, comp_w):
    """Gaussian NLL plus an unweighted MSE anchor, per valid component,
    scaled by a per-row weight (latitude-band balancing) and a
    per-component inverse-variance weight."""
    logvar = logvar.clamp(-7.0, 2.0)
    err2 = (mu - target).pow(2)
    per = 0.5 * (logvar + err2 * torch.exp(-logvar)) + err2
    w = mask * row_w.unsqueeze(1) * comp_w.unsqueeze(0)
    return (per * w).sum() / w.sum().clamp(min=1e-8)


def _masked_mse(pred, target, mask, comp_w):
    """Component-weighted masked MSE (the mean per-component R^2 deficit up
    to a constant)."""
    w = mask * comp_w.unsqueeze(0)
    diff2 = (pred - target).pow(2) * w
    return diff2.sum() / w.sum().clamp(min=1e-8)


class _EMA:
    """Exponential moving average of a net's weights along the SGD
    trajectory."""

    def __init__(self, net, decay):
        self.decay = decay
        self.net = copy.deepcopy(net)
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, net):
        for pe, pn in zip(self.net.parameters(), net.parameters()):
            pe.lerp_(pn, 1.0 - self.decay)
        for be, bn in zip(self.net.buffers(), net.buffers()):
            be.copy_(bn)


def _val_mse(net, X_v, Y_v, M_v, bs, comp_w):
    # X_v may be stored fp16 on-device; cast per batch (no-op for fp32).
    net.eval()
    with torch.no_grad():
        losses = []
        for i in range(0, len(X_v), bs):
            mu, _ = net(X_v[i:i + bs].float())
            losses.append(_masked_mse(mu, Y_v[i:i + bs], M_v[i:i + bs],
                                      comp_w).item())
    return float(np.mean(losses))


def _train_member(member_seed, arch, deadline, device, max_epochs,
                  n_feat, n_cells, comp_w,
                  X_t, Y_t, M_t, W_t, X_v, Y_v, M_v):
    """Train one ensemble member with the band-balanced, component-weighted
    anchored heteroscedastic NLL. Early stopping, the plateau schedule and
    raw-vs-EMA selection all read the HELD-OUT-LATITUDE-BAND masked MSE
    (unchanged from the parent). Returns (net, best_val)."""
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed)

    net = _make_net(X_t.shape[1], n_feat, n_cells, device, arch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

    bs = 4096
    patience = 15
    best_val = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    n_train = len(X_t)

    ema = _EMA(net, decay=0.999)

    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(n_train)).to(X_t.device)
        out_of_time = False
        for bi, i in enumerate(range(0, n_train, bs)):
            idx = order[i:i + bs]
            xb = X_t[idx].to(device).float()
            yb = Y_t[idx].to(device)
            mb = M_t[idx].to(device)
            wb = W_t[idx].to(device)
            optimizer.zero_grad()
            mu, lv = net(xb)
            loss = _masked_nll_anchored(mu, lv, yb, mb, wb, comp_w)
            loss.backward()
            optimizer.step()
            ema.update(net)
            if bi % 200 == 0 and time.time() > deadline:
                out_of_time = True
                break

        val_raw = _val_mse(net, X_v, Y_v, M_v, bs, comp_w)
        val_ema = _val_mse(ema.net, X_v, Y_v, M_v, bs, comp_w)
        scheduler.step(val_raw)
        val_loss = min(val_raw, val_ema)

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            src = net if val_raw <= val_ema else ema.net
            best_state = copy.deepcopy(src.state_dict())
            best_epoch = epoch

        if epoch - best_epoch >= patience:
            break
        if out_of_time or time.time() > deadline:
            break

    net.load_state_dict(best_state)
    net.eval()
    return net, best_val


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    torch.manual_seed(seed)
    device = torch.device(params["device"])
    max_epochs = int(params["max_epochs"])
    time_budget_s = float(params["time_budget_s"])
    t0 = time.time()

    # Grid handedness from geostrophy (needs the raw ssha / ugosa / vgosa
    # columns, so it runs before the selection zeroes them).
    hand = _handedness(X_train)

    # Latitude bands from the Coriolis column (used for the split and the
    # row weights only; never shown to the networks).
    train_idx, val_idx, band_rank, band_counts = _spatial_split(
        X_train[:, -1].copy(), seed)

    X_train = _select_inputs(X_train)
    X_test = _select_inputs(X_test)
    n = len(X_train)

    # ---- Rotation augmentation (the one change) ----
    # One seeded quarter-turn count per training row, applied in place to
    # the selected stencil block and to a copy of the targets. After this
    # the per-column statistics, the ridge and the nets all see a training
    # set with no preferred direction.
    rot_cols, rot_sgn = _rotation_maps(STENCIL, hand, X_train.shape[1])
    rot = np.random.default_rng(seed + 7).integers(0, 4, size=n).astype(np.int8)
    Y_rot = np.array(Y_train, dtype=np.float32, copy=True)
    for r in (1, 2, 3):
        idx = np.flatnonzero(rot == r)
        for i in range(0, len(idx), 500_000):
            ch = idx[i:i + 500_000]
            X_train[ch] = X_train[ch][:, rot_cols[r]] * rot_sgn[r]
        Y_rot[idx] = _rotate_vec(Y_rot[idx], r)
    del rot

    # Per-column standardization ignoring NaNs; NaN -> 0 (the feature mean).
    mean = np.nan_to_num(np.nanmean(X_train, axis=0), nan=0.0).astype(np.float32)
    scale = np.nanstd(X_train, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0).astype(np.float32)

    n_cells = _cells(X_train.shape[1])
    n_feat = X_train.shape[1] // n_cells
    Xs = _featurize(X_train, mean, scale, n_cells)
    del X_train
    mask = np.isfinite(Y_rot).astype(np.float32)
    Ys = np.nan_to_num(Y_rot, nan=0.0)

    # Per-component inverse-variance weights (unchanged; close to (1, 1)
    # once the targets are rotation-symmetrized).
    cw = np.ones(2, dtype=np.float32)
    for c in range(2):
        vc = float(np.var(Y_rot[mask[:, c] > 0, c])) if mask[:, c].sum() > 1000 else 0.0
        cw[c] = 1.0 / vc if vc > 1e-8 else 1.0
    cw = np.clip(cw / cw.mean(), 0.5, 2.0).astype(np.float32)
    cw /= cw.mean()
    comp_w = torch.from_numpy(cw).to(device)
    del Y_rot

    # ---- Linear baseline + residual learning ----
    # Ridge from the engineered block to (u, v), fit on rows from the
    # TRAINING latitude bands only.
    rng0 = np.random.default_rng(seed)
    sub = rng0.choice(train_idx, size=min(len(train_idx), 1_500_000), replace=False)
    sub.sort()
    W_lin = np.zeros((Xs.shape[1], 2), dtype=np.float32)
    b_lin = np.zeros(2, dtype=np.float32)
    for c in range(2):
        rows = sub[mask[sub, c] > 0]
        if len(rows) > 1000:
            ridge = Ridge(alpha=1.0)
            ridge.fit(Xs[rows], Ys[rows, c])
            W_lin[:, c] = ridge.coef_.astype(np.float32)
            b_lin[c] = np.float32(ridge.intercept_)

    def _baseline(Xf):
        return np.clip(Xf @ W_lin + b_lin, -3.0, 3.0).astype(np.float32)

    base_tr = np.empty((n, 2), dtype=np.float32)
    for i in range(0, n, 1_000_000):
        base_tr[i:i + 1_000_000] = _baseline(Xs[i:i + 1_000_000])
    Ys = np.where(mask > 0, Ys - base_tr, 0.0).astype(np.float32)
    del base_tr

    # Band-balancing row weights: inverse sqrt of the band's row count,
    # mean-1 normalized and clipped (unchanged).
    w_all = (1.0 / np.sqrt(band_counts[band_rank].astype(np.float64))).astype(np.float32)
    w_all /= w_all.mean()
    w_all = np.clip(w_all, 0.25, 4.0)
    w_all /= w_all.mean()

    X_t, Y_t, M_t = (torch.from_numpy(a[train_idx]) for a in (Xs, Ys, mask))
    W_t = torch.from_numpy(w_all[train_idx])
    X_v = torch.from_numpy(Xs[val_idx])
    Y_v = torch.from_numpy(Ys[val_idx])
    M_v = torch.from_numpy(mask[val_idx])
    B_v = torch.from_numpy(band_rank[val_idx].astype(np.int64))
    del Xs

    # Stage the featurized matrices on the GPU in float16 (unchanged); fall
    # back to CPU-resident training tensors on CUDA OOM.
    if device.type == "cuda":
        try:
            X_t = X_t.to(device, dtype=torch.float16)
            Y_t = Y_t.to(device)
            M_t = M_t.to(device)
            W_t = W_t.to(device)
            X_v = X_v.to(device, dtype=torch.float16)
        except RuntimeError:
            torch.cuda.empty_cache()
            X_t = X_t.cpu()
            Y_t = Y_t.cpu()
            M_t = M_t.cpu()
            W_t = W_t.cpu()
            X_v = X_v.cpu().to(device)
        Y_v = Y_v.to(device)
        M_v = M_v.to(device)
        B_v = B_v.to(device)

    # Two-member architecture-diverse ensemble with per-member wall-clock
    # slices (unchanged): conv-wide-and-deep + HeteroMLP. Slightly smaller
    # total share (0.90) to leave room for the 4x test-time rotations.
    archs = ["conv", "mlp"]
    M_ens = 2
    members = []
    for m in range(M_ens):
        deadline = t0 + time_budget_s * 0.90 * (m + 1) / M_ens
        if time.time() > deadline:
            break
        net, best_val = _train_member(
            seed + 101 * m, archs[m % len(archs)], deadline, device, max_epochs,
            n_feat, n_cells, comp_w,
            X_t, Y_t, M_t, W_t, X_v, Y_v, M_v)
        members.append((net, best_val))

    # Guard: drop members whose held-out-band loss is >15% worse than the best.
    finite = [(net, v) for net, v in members if np.isfinite(v)]
    if finite:
        v_best = min(v for _, v in finite)
        keep = [net for net, v in finite if v <= v_best * 1.15]
    elif members:
        keep = [members[0][0]]
    else:
        keep = []

    # Residual shrinkage fitted on the held-out latitude bands (unchanged):
    # per-component alpha in [0, 1], bands weighted equally.
    alpha = np.zeros(2, dtype=np.float32)
    if keep:
        with torch.no_grad():
            num = torch.zeros(2, device=device)
            den = torch.zeros(2, device=device)
            R = torch.empty((len(X_v), 2), device=device)
            for i in range(0, len(X_v), 16384):
                xb = X_v[i:i + 16384].float()
                acc = torch.zeros((xb.shape[0], 2), device=device)
                for net in keep:
                    mu, _ = net(xb)
                    acc += mu
                R[i:i + 16384] = acc / len(keep)
            for b in torch.unique(B_v).tolist():
                sel = B_v == b
                mb = M_v[sel]
                cnt = mb.sum(dim=0).clamp(min=1.0)
                r = R[sel]
                num += (r * Y_v[sel] * mb).sum(dim=0) / cnt
                den += (r * r * mb).sum(dim=0) / cnt
            a = (num / den.clamp(min=1e-12)).cpu().numpy()
        alpha = np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0),
                        0.0, 1.0).astype(np.float32)
        # The rotation symmetry makes u and v exchangeable, so one shared
        # alpha keeps the group-averaged predictor exactly equivariant.
        alpha[:] = alpha.mean()

    # Predict: average over the four rotations of the input of
    # (ridge baseline + alpha * averaged residual mu), each rotated back
    # into the original frame. The group average is exactly quarter-turn
    # equivariant, so intercepts and orientation-keyed biases cancel.
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(X_test), 65536):
            chunk = X_test[i:i + 65536]
            total = np.zeros((len(chunk), 2), dtype=np.float32)
            for r in range(4):
                Xr = chunk if r == 0 else chunk[:, rot_cols[r]] * rot_sgn[r]
                Xf = _featurize(Xr, mean, scale, n_cells)
                pred = _baseline(Xf)
                if keep:
                    xb = torch.from_numpy(Xf).to(device)
                    acc = torch.zeros((xb.shape[0], 2), device=device)
                    for net in keep:
                        mu, _ = net(xb)
                        acc += mu
                    pred = pred + alpha * (acc / len(keep)).cpu().numpy()
                total += _rotate_vec(pred, -r)
            out[i:i + 65536] = total / 4.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
