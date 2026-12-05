"""SWOTxAI evolve candidate (wildcard): rotation-symmetrised stencil CNN, residual on a complex ridge (2026-12-04).

CONTRACT - the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d); may contain NaN (stencil padding at swath edges, missing SWOT).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid component.
  X_test  : float32 (n_test, d).
  params  : dict with seed (int), device ("cuda"/"cpu"), max_epochs (int), time_budget_s (float).
            The harness kills the process at time_budget_s / 0.9 seconds: any search loop must
            check time.time() against params["time_budget_s"] and stop early.
  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports: numpy, torch, math,
random, time, copy, typing, dataclasses, collections, itertools, functools, warnings, sklearn,
scipy. No file, network, or OS access.

INPUT LAYOUT. Columns are FEATURES x (9 x 9) stencil cells, feature-major, cells row-major
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4.
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE.

1. BASE: a closed-form complex ridge u + i v = sum_k a_k z_k on six rotation-equivariant
   regressors: capped geostrophic velocity averaged over 9x9, 3x3, 1x1, and three wind vectors
   (W, W / sqrt(|f|), |W| W).

2. RESIDUAL: a small CNN over the stencil image. Channels: ssha minus its window mean, capped
   ugos, capped vgos, validity mask (4 x 9 x 9); four valid 3x3 convolutions reduce 9x9 to 1x1,
   then the three wind vectors are concatenated and a small MLP gives the (u, v) residual in
   units of the residual standard deviation. mdt, ugosa, vgosa and raw f are NOT inputs (they
   are static per cell or a latitude label; the anomalies are read once, on the first chunk,
   only to detect the orientation of the stencil axes).

3. ROTATION SYMMETRY: each training batch is rotated by a random multiple of 90 degrees
   (cells permuted; velocity, wind and target vectors rotated with them). At test time the
   prediction is the average over the four rotations, each rotated back, so the predictor is
   exactly equivariant under quarter turns and cannot memorise coast orientation. The base
   ridge is equivariant, so the residual of a rotated problem is the rotated residual.

4. TRANSFER GUARD: every third populated latitude band is held out of the gradient steps. On
   those bands the residual amplitude alpha = clip(<r, t> / <r, r>, 0, 1) is fitted in closed
   form at each evaluation; the weights with the lowest held-out error are kept. If the
   network never beats the base on unseen bands, alpha = 0 and the output is the base ridge.

Training rows are a strided subsample (at most N_SUB rows) held on the CPU as compact arrays;
batches are moved to the device. All loops check the wall clock.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
GEO_CAP = 1.5            # m/s, cap on geostrophic speed per cell (coastal SWOT outliers)
F_MIN = 0.2              # floor on |f_1e4|
H_SCALE = 20.0           # ssha (metres, window mean removed) -> order one
V_SCALE = 3.0            # geostrophic velocity (m/s) -> order one
BIN = 0.05               # latitude band width in f_1e4 units
NG = 32
BAND_MIN = 2000          # subsample rows a band needs to be eligible as a held-out band
N_SUB = 1_500_000        # training subsample (about 2 GB of compact float32 arrays)
CHUNK = 200_000
TEST_CHUNK = 100_000
BATCH = 2048
VAL_MAX = 60_000
LR = 2e-3
WD = 1e-4
T_CLIP = 5.0             # clip on the scaled residual target
R_CLIP = 3.0             # clip on the scaled network output at prediction time
NZ = 6                   # complex regressors of the base ridge

DX = (np.arange(NC) % K - K // 2).astype(np.float64)
DY = (np.arange(NC) // K - K // 2).astype(np.float64)


def _mask(w):
    h, c = w // 2, K // 2
    m = np.zeros(NC, dtype=np.float32)
    for r in range(c - h, c + h + 1):
        for q in range(c - h, c + h + 1):
            m[r * K + q] = 1.0
    return m


MASKS = [_mask(w) for w in (9, 3, 1)]


def _blk(X, k):
    return np.asarray(X[:, k * NC:(k + 1) * NC], dtype=np.float32)


def _orient(X):
    """Sign s = xs * ys of the stencil axes (+1: dx eastward and dy northward, or both flipped),
    from geostrophy: v_anom ~ (g/f) dh/dx and u_anom ~ -(g/f) dh/dy. Default +1."""
    h = _blk(X, 1).astype(np.float64)
    ok = np.isfinite(h)
    full = ok.all(1)
    c = NC // 2
    ua = np.asarray(X[:, 4 * NC + c], dtype=np.float64)
    va = np.asarray(X[:, 5 * NC + c], dtype=np.float64)
    f = np.asarray(X[:, -1], dtype=np.float64)
    good = full & np.isfinite(ua) & np.isfinite(va) & np.isfinite(f)
    if good.sum() < 100:
        return 1.0
    hg = h[good]
    hg = hg - hg.mean(1, keepdims=True)
    sg = np.sign(f[good])
    sx = float((va[good] * (hg @ DX) * sg).sum())
    sy = float((-ua[good] * (hg @ DY) * sg).sum())
    xs = -1.0 if sx < 0 else 1.0
    ys = -1.0 if sy < 0 else 1.0
    return xs * ys


def _perm1(s):
    """Cell permutation of a 90-degree counter-clockwise rotation: new[r, c] = old[4 - s (c - 4),
    4 + s (r - 4)], i.e. new_flat = old_flat[perm]."""
    p = np.zeros(NC, dtype=np.int64)
    for r in range(K):
        for c in range(K):
            p[r * K + c] = int(4 - s * (c - 4)) * K + int(4 + s * (r - 4))
    return p


def _perms(s):
    p1 = _perm1(s)
    out = [np.arange(NC, dtype=np.int64)]
    for _ in range(3):
        out.append(out[-1][p1])
    return out


def _extract(X):
    """Compact per-row arrays: image (n, 4, 81), wind vectors (n, 3, 2), base regressors
    (n, 6, 2), latitude band (n,). No NaN in the outputs."""
    gu, gv = _blk(X, 2), _blk(X, 3)
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0).astype(np.float32)
    gv = np.where(ok, gv, 0.0).astype(np.float32)
    sc = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(gu, gv), 1e-9)).astype(np.float32)
    gu *= sc
    gv *= sc
    okf = ok.astype(np.float32)

    h = _blk(X, 1)
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    hm = hz.sum(1) / np.maximum(hok.sum(1), 1)
    hz = np.where(hok, hz - hm[:, None], 0.0).astype(np.float32)

    img = np.stack([hz * H_SCALE, gu * V_SCALE, gv * V_SCALE, okf], axis=1)
    img = np.clip(np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float32)

    wu, wv = _blk(X, 6), _blk(X, 7)
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    mu = np.where(wok, wu, 0.0).sum(1) / wc
    mv = np.where(wok, wv, 0.0).sum(1) / wc
    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    e = 1.0 / np.sqrt(np.maximum(np.abs(f), F_MIN))
    sp = np.hypot(mu, mv)
    V = np.stack([
        np.stack([mu * 0.1, mv * 0.1], 1),
        np.stack([mu * e * 0.1, mv * e * 0.1], 1),
        np.stack([mu * sp * 0.01, mv * sp * 0.01], 1),
    ], axis=1)
    V = np.clip(np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float32)

    geo = []
    for m in MASKS:
        cnt = np.maximum(okf @ m, 1.0)
        geo.append(np.stack([(gu @ m) / cnt, (gv @ m) / cnt], 1))
    Z = np.concatenate([np.stack(geo, axis=1).astype(np.float32), V], axis=1)

    band = np.clip(np.abs(f) / BIN, 0, NG - 1).astype(np.int64)
    return img, V, Z, band


# ------------------------------------------------------------------------- base complex ridge

def _ridge(Z, Y):
    P = Z[:, :, 0].astype(np.float64)
    Q = Z[:, :, 1].astype(np.float64)
    G = np.zeros((2 * NZ, 2 * NZ))
    b = np.zeros(2 * NZ)
    for c, (A, B) in enumerate(((P, -Q), (Q, P))):      # u = P.ar - Q.ai ; v = Q.ar + P.ai
        m = np.isfinite(Y[:, c])
        if not m.any():
            continue
        D = np.hstack([A[m], B[m]])
        G += D.T @ D
        b += D.T @ Y[m, c].astype(np.float64)
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return np.zeros(2 * NZ)
    G[np.diag_indices_from(G)] += 1e-3 * dg + 1e-9 * dg.max()
    th = np.linalg.lstsq(G, b, rcond=None)[0]
    return th if np.all(np.isfinite(th)) else np.zeros(2 * NZ)


def _base(Z, th):
    P = Z[:, :, 0].astype(np.float64)
    Q = Z[:, :, 1].astype(np.float64)
    ar, ai = th[:NZ], th[NZ:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


# ------------------------------------------------------------------------------- the network

class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 3), nn.GELU(),
            nn.Conv2d(32, 48, 3), nn.GELU(),
            nn.Conv2d(48, 64, 3), nn.GELU(),
            nn.Conv2d(64, 96, 3), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(96 + 6, 128), nn.GELU(),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.head[-1].weight)             # residual starts at zero
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, V):
        x = self.conv(img.reshape(-1, 4, K, K)).flatten(1)
        return self.head(torch.cat([x, V.flatten(1)], dim=1))


def _rotv(a, k):
    """Rotate vectors (..., 2) counter-clockwise by k quarter turns."""
    if k == 0:
        return a
    if k == 2:
        return -a
    u, v = a[..., 0], a[..., 1]
    return torch.stack([-v, u], -1) if k == 1 else torch.stack([v, -u], -1)


def _rot_inputs(img, V, k, perms):
    if k == 0:
        return img, V
    x = img[:, :, perms[k]]
    g = _rotv(torch.stack([x[:, 1], x[:, 2]], -1), k)
    x = torch.stack([x[:, 0], g[..., 0], g[..., 1], x[:, 3]], 1)
    return x, _rotv(V, k)


def _net_predict(net, IMG, VV, perms, dev, bs=8192):
    """Prediction averaged over the four rotations (each rotated back); CPU tensor (n, 2)."""
    n = IMG.shape[0]
    out = torch.zeros((n, 2), dtype=torch.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = IMG[i:i + bs].to(dev)
            vb = VV[i:i + bs].to(dev)
            acc = 0.0
            for k in range(4):
                xr, vr = _rot_inputs(xb, vb, k, perms)
                acc = acc + _rotv(net(xr, vr), (4 - k) % 4)
            out[i:i + bs] = (acc / 4.0).float().cpu()
    net.train()
    return out


def _fit_net(IMG, VV, T, band, perms_np, dev, seed, max_epochs, t_end, nt_test):
    """Train the residual network; returns (net, alpha). alpha = 0 means: do not use it."""
    n = IMG.shape[0]
    cnt = np.bincount(band, minlength=NG)
    pop = [b for b in range(NG) if cnt[b] >= BAND_MIN]
    if len(pop) >= 3:
        is_val = np.isin(band, pop[1::3])
    else:                                                 # too few bands: hold out the last 15 %
        is_val = np.arange(n) >= int(0.85 * n)
    tr = np.nonzero(~is_val)[0]
    va = np.nonzero(is_val)[0]
    if len(tr) < 5000 or len(va) < 500:
        return None, 0.0
    va = va[::max(1, len(va) // VAL_MAX)]

    ctr = np.bincount(band[tr], minlength=NG).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(ctr[band], 1.0))         # mild balancing across latitude bands
    w = (w / w[tr].mean()).astype(np.float32)

    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = _Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    perms = [torch.from_numpy(p).to(dev) for p in perms_np]
    Wt = torch.from_numpy(w)
    tr_t = torch.from_numpy(tr)
    va_t = torch.from_numpy(va)
    IMGv, VVv, Tv = IMG[va_t], VV[va_t], T[va_t]
    mv = torch.isfinite(Tv)
    tv0 = torch.where(mv, Tv, torch.zeros_like(Tv))
    mse0 = float((tv0 ** 2).sum() / mv.sum().clamp(min=1))

    best = {"mse": mse0 * (1.0 - 1e-4), "state": None, "alpha": 0.0}

    def evaluate():
        r = _net_predict(net, IMGv, VVv, perms, dev).clamp(-R_CLIP, R_CLIP)
        r = torch.where(mv, r, torch.zeros_like(r))
        rr = float((r * r).sum())
        if not math.isfinite(rr) or rr <= 1e-12:
            return
        a = min(1.0, max(0.0, float((r * tv0).sum()) / rr))
        mse = float(((tv0 - a * r) ** 2).sum() / mv.sum().clamp(min=1))
        if math.isfinite(mse) and mse < best["mse"]:
            best["mse"], best["alpha"] = mse, a
            best["state"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    B = min(BATCH, len(tr))
    eval_every = max(100, min(500, len(tr) // B))
    t_start = time.time()
    step, ep, stop = 0, 0, False
    net.train()
    while not stop:
        perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(tr) - B + 1, B):
            now = time.time()
            thr = step * B / max(now - t_start, 1e-3) if step >= 20 else 20_000.0
            # Reserve the symmetrised test inference (four forward passes per row).
            deadline = t_end - 4.0 * nt_test / (2.0 * max(thr, 1.0))
            if now > deadline:
                stop = True
                break
            prog = min(1.0, (now - t_start) / max(deadline - t_start, 1e-3))
            lr = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))) * min(1.0, (step + 1) / 200.0)
            for pg in opt.param_groups:
                pg["lr"] = lr
            idx = tr_t[perm[i:i + B]]
            k = int(torch.randint(4, (1,), generator=g))
            xb, vb = _rot_inputs(IMG[idx].to(dev), VV[idx].to(dev), k, perms)
            tb = _rotv(T[idx].to(dev), k)
            wb = Wt[idx].to(dev)
            m = torch.isfinite(tb)
            pred = net(xb, vb)
            err = (pred - torch.where(m, tb, torch.zeros_like(tb))) ** 2
            loss = (err * m * wb[:, None]).sum() / m.sum().clamp(min=1)
            if not torch.isfinite(loss):
                stop = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            if step % eval_every == 0:
                evaluate()
        ep += 1
        if ep >= max_epochs:
            stop = True
    if step > 0 and time.time() < t_end:
        evaluate()
    if best["state"] is None:
        return None, 0.0
    net.load_state_dict(best["state"])
    return net, float(best["alpha"])


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    max_epochs = int(params.get("max_epochs", 50))
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if (str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available()) else "cpu")

    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    if n == 0 or nt == 0:
        return out

    # ---- compact training subsample (strided inside each chunk; interleaved chunk order so an
    # early stop on the clock still spans the whole record)
    stride = max(1, -(-n // N_SUB))
    starts = list(range(0, n, CHUNK))
    parts = {}
    s_axes = None
    rows = 0
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.30 * budget:
            break
        Xc = X_train[i:i + CHUNK:stride]
        if s_axes is None:
            try:
                s_axes = _orient(Xc)
            except Exception:
                s_axes = 1.0
        parts[i] = _extract(Xc) + (np.asarray(Y_train[i:i + CHUNK:stride], dtype=np.float32),)
        rows += len(Xc)
    if not parts:
        return out
    if s_axes is None:
        s_axes = 1.0
    rate = (time.time() - t0) / max(rows, 1)              # seconds per extracted row
    keys = sorted(parts)                                  # back to chronological order
    IMG = np.concatenate([parts[k][0] for k in keys])
    VV = np.concatenate([parts[k][1] for k in keys])
    Z = np.concatenate([parts[k][2] for k in keys])
    band = np.concatenate([parts[k][3] for k in keys])
    Y = np.concatenate([parts[k][4] for k in keys])
    del parts

    theta = _ridge(Z, Y)
    res = Y.astype(np.float64) - _base(Z, theta)
    sig = float(np.sqrt(np.nanmean(res ** 2))) if np.isfinite(res).any() else 0.0
    del Z

    net, alpha = None, 0.0
    perms_np = _perms(s_axes)
    if sig > 1e-6 and math.isfinite(sig):
        try:
            T = torch.from_numpy(np.clip(res / sig, -T_CLIP, T_CLIP).astype(np.float32))   # NaN kept
            t_end = t0 + 0.85 * budget - (1.5 * rate * nt + 10.0)
            net, alpha = _fit_net(torch.from_numpy(IMG), torch.from_numpy(VV), T, band, perms_np,
                                  dev, seed, max_epochs, t_end, nt)
        except Exception:
            net, alpha = None, 0.0                        # any failure: base ridge only
    del IMG, VV, Y, res

    perms = [torch.from_numpy(p).to(dev) for p in perms_np] if net is not None else None
    for i in range(0, nt, TEST_CHUNK):
        img, V, Zt, _ = _extract(X_test[i:i + TEST_CHUNK])
        pred = _base(Zt, theta)
        if net is not None and alpha > 0.0 and time.time() - t0 < 0.98 * budget:
            try:
                r = _net_predict(net, torch.from_numpy(img), torch.from_numpy(V), perms, dev)
                r = r.clamp(-R_CLIP, R_CLIP).numpy().astype(np.float64)
                if np.all(np.isfinite(r)):
                    pred = pred + alpha * sig * r
            except Exception:
                pass
        out[i:i + len(pred)] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _demo():
    """Self-checks: four quarter turns are the identity; a field increasing eastward becomes a
    field increasing northward; the symmetrised network is equivariant under a quarter turn."""
    for s in (1.0, -1.0):
        p = _perms(s)
        assert np.array_equal(p[3][_perm1(s)], np.arange(NC))
    east = DX.copy()                                      # h = x with s = +1
    assert np.allclose(east[_perm1(1.0)], DY)             # rotated: h' = y
    torch.manual_seed(0)
    net = _Net()
    nn.init.normal_(net.head[-1].weight, std=0.1)
    perms = [torch.from_numpy(q) for q in _perms(1.0)]
    img, V = torch.randn(5, 4, NC), torch.randn(5, 3, 2)
    a = _net_predict(net, img, V, perms, torch.device("cpu"))
    xr, vr = _rot_inputs(img, V, 1, perms)
    b = _net_predict(net, xr, vr, perms, torch.device("cpu"))
    assert torch.allclose(_rotv(a, 1), b, atol=1e-5)


if __name__ == "__main__":
    _demo()
    print("ok")
