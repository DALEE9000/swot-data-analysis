"""SWOTxAI evolve candidate: C4-equivariant residual CNN over the stencil image on a complex ridge (wildcard, 2026-12-03).

CONTRACT - the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d); may contain NaN (stencil padding at swath edges, missing SWOT).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid component.
  X_test  : float32 (n_test, d).
  params  : dict with seed (int), device ("cuda"/"cpu"), max_epochs (int), time_budget_s (float).
            The harness kills the process at time_budget_s / 0.9 seconds: any loop must
            check time.time() against params["time_budget_s"] and stop early.
  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports: numpy, torch, math,
random, time, copy, typing, dataclasses, collections, itertools, functools, warnings, sklearn,
scipy. No file, network, or OS access.

INPUT LAYOUT. Columns are FEATURES x (9 x 9) stencil cells, feature-major, cells row-major
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4.

THIS CANDIDATE.
  1. Row subsample with a per-latitude-band cap (about N_SUB rows), evenly spaced in time.
  2. Base model: complex ridge u + i v = sum_k a_k z_k on five rotation-equivariant regressors
     (9x9 and 3x3 mean geostrophic velocity, wind W, |W| W, W / sqrt|f|), rows weighted by the
     inverse target variance of their band (clipped).
  3. Residual model: a small CNN over a 5-channel 9x9 image (mean-removed ssha, capped ugos,
     vgos, velocity mask, ssha mask) plus the wind vector (W, |W| W). No mdt, no anomaly
     fields, no latitude enter the network. Last layer zero-initialised (start = ridge).
  4. Rotation equivariance: each batch is rotated by a random multiple of 90 degrees (image
     rot90, input and target vectors multiplied by i^m); test predictions are averaged over
     the four rotations (exact C4 equivariance). The handedness of the stencil axes is
     detected from geostrophy (v ~ (g/f) dh/dx, u ~ -(g/f) dh/dy). No reflections: Coriolis
     veering is not mirror-symmetric.
  5. Transfer validation: every third populated latitude band is held out of CNN training.
     Epoch and shrink alpha (prediction = ridge + alpha * CNN) are chosen on the mean floored
     band R2; the CNN is used only if it gains MIN_GAIN there, else the output is the ridge.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
GEO_CAP = 1.5            # m/s cap on per-cell geostrophic speed
F_MIN = 0.2              # floor on |f_1e4|
BIN = 0.05               # latitude band width in f_1e4 units
NG = 32
N_SUB = 480_000          # rows kept for the ridge and the CNN
GATHER = 40_000
H_SCALE = 20.0           # mean-removed ssha (m) -> O(1)
V_SCALE = 4.0            # m/s -> O(1)
T_SCALE = 10.0           # residual target (m/s) -> O(1)
RES_CLIP = 0.5           # m/s clip on the CNN residual
BATCH = 2048
BATCH_INF = 8192
LR = 2e-3
WD = 1e-2
MAX_EPOCHS = 10
ALPHAS = (0.25, 0.5, 0.75, 1.0)
MIN_GAIN = 0.002

_c = K // 2
W3 = np.array([r * K + q for r in range(_c - 1, _c + 2) for q in range(_c - 1, _c + 2)])
DX = (np.arange(NC) % K - _c).astype(np.float32)
DY = (np.arange(NC) // K - _c).astype(np.float32)
_CS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))   # cos, sin of m * 90 degrees


def _blk(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float32)


def _zmean(a):
    ok = np.isfinite(a)
    return np.where(ok, a, 0.0).sum(1) / np.maximum(ok.sum(1), 1)


def _prep(Xc, orient=False):
    """Image (n,5,9,9), scalars (n,4), ridge regressors P, Q (n,5), orientation sums."""
    n = len(Xc)
    with np.errstate(invalid="ignore", over="ignore"):
        gu, gv = _blk(Xc, "ugos_filtered"), _blk(Xc, "vgos_filtered")
        ok = np.isfinite(gu) & np.isfinite(gv)
        gu = np.where(ok, gu, 0.0)
        gv = np.where(ok, gv, 0.0)
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(gu, gv), 1e-9))
        gu, gv = gu * s, gv * s
        okf = ok.astype(np.float32)
        d9 = np.maximum(okf.sum(1), 1.0)
        m9u, m9v = gu.sum(1) / d9, gv.sum(1) / d9
        c3 = okf[:, W3].sum(1)
        d3 = np.maximum(c3, 1.0)
        m3u = np.where(c3 > 0, gu[:, W3].sum(1) / d3, m9u)
        m3v = np.where(c3 > 0, gv[:, W3].sum(1) / d3, m9v)

        h = _blk(Xc, "ssha_filtered")
        hok = np.isfinite(h)
        hm = np.where(hok, h, 0.0).sum(1) / np.maximum(hok.sum(1), 1)
        hz = np.clip(np.where(hok, h - hm[:, None], 0.0) * H_SCALE, -5.0, 5.0).astype(np.float32)

        wu, wv = _blk(Xc, "era5_u"), _blk(Xc, "era5_v")
        wok = np.isfinite(wu) & np.isfinite(wv)
        wc = np.maximum(wok.sum(1), 1)
        mwu = np.where(wok, wu, 0.0).sum(1) / wc
        mwv = np.where(wok, wv, 0.0).sum(1) / wc
        cu = np.clip(np.where(wok[:, _c * K + _c], wu[:, _c * K + _c], mwu), -40.0, 40.0)
        cv = np.clip(np.where(wok[:, _c * K + _c], wv[:, _c * K + _c], mwv), -40.0, 40.0)
        sp = np.hypot(cu, cv)

        f = np.asarray(Xc[:, -1], dtype=np.float64)
        f = np.where(np.isfinite(f), f, 1.0)
        sg = np.where(f < 0, -1.0, 1.0)
        e = 1.0 / np.sqrt(np.maximum(np.abs(f), F_MIN))

        img = np.stack([hz, gu * V_SCALE, gv * V_SCALE, okf, hok.astype(np.float32)], 1)
        img = np.nan_to_num(img.reshape(n, 5, K, K).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc = np.column_stack([cu * 0.1, cv * 0.1, cu * sp * 0.01, cv * sp * 0.01]).astype(np.float32)
        P = np.column_stack([m9u, m3u, cu * 0.01, cu * sp * 0.001, cu * e * 0.01]).astype(np.float64)
        Q = np.column_stack([m9v, m3v, cv * 0.01, cv * sp * 0.001, cv * e * 0.01]).astype(np.float64)
        ox = oy = 0.0
        if orient:
            ua, va = _zmean(_blk(Xc, "ugosa_filtered")), _zmean(_blk(Xc, "vgosa_filtered"))
            ox = float(np.nansum((hz @ DX) * va * sg))       # v ~ (g/f) dh/dx
            oy = float(np.nansum(-(hz @ DY) * ua * sg))      # u ~ -(g/f) dh/dy
    clean = lambda a: np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return img, clean(sc), clean(P), clean(Q), ox, oy


def _ridge(P, Q, Y, w, lam=1e-3):
    M = P.shape[1]
    G = np.zeros((2 * M, 2 * M))
    b = np.zeros(2 * M)
    for c, (A, B) in enumerate(((P, -Q), (Q, P))):       # u = P.ar - Q.ai ; v = Q.ar + P.ai
        m = np.isfinite(Y[:, c])
        if not m.any():
            continue
        D = np.hstack([A[m], B[m]])
        G += (D * w[m, None]).T @ D
        b += D.T @ (w[m] * Y[m, c])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += lam * dg + 1e-12 * dg.max()
    th = np.linalg.lstsq(G, b, rcond=None)[0]
    return th if np.all(np.isfinite(th)) else None


def _predict(P, Q, th):
    M = P.shape[1]
    ar, ai = th[:M], th[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _rotvec(a, b, m):
    c, s = _CS[m % 4]
    return c * a - s * b, s * a + c * b


def _rot(img, sc, m, hand):
    """Rotate the physical field by m * 90 degrees counter-clockwise. hand = +1 when the
    (column, row) axes of the stencil are right-handed (x east, y north or both flipped)."""
    if m % 4 == 0:
        return img, sc
    img = torch.rot90(img, k=-hand * m, dims=(2, 3))
    u, v = _rotvec(img[:, 1], img[:, 2], m)
    img = torch.stack([img[:, 0], u, v, img[:, 3], img[:, 4]], 1)
    a, b = _rotvec(sc[:, 0], sc[:, 1], m)
    c, d = _rotvec(sc[:, 2], sc[:, 3], m)
    return img, torch.stack([a, b, c, d], 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(5, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 48, 3), nn.GELU(),                 # 7x7
            nn.Conv2d(48, 64, 3, stride=2), nn.GELU(),       # 3x3
        )
        self.head = nn.Sequential(nn.Linear(64 * 9 + 4, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, sc):
        return self.head(torch.cat([self.conv(img).flatten(1), sc], 1))


def _infer(net, img, sc, device, hand, nrot):
    """Residual in m/s, averaged over nrot rotations (each un-rotated before averaging)."""
    n = len(img)
    out = np.zeros((n, 2), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, n, BATCH_INF):
            a = img[i:i + BATCH_INF].to(device)
            s = sc[i:i + BATCH_INF].to(device)
            acc = 0.0
            for m in range(nrot):
                ra, rs = _rot(a, s, m, hand)
                o = net(ra, rs)
                u, v = _rotvec(o[:, 0], o[:, 1], 4 - m)
                acc = acc + torch.stack([u, v], 1)
            out[i:i + BATCH_INF] = (acc / nrot).float().cpu().numpy()
    return np.clip(np.nan_to_num(out / T_SCALE, nan=0.0, posinf=0.0, neginf=0.0), -RES_CLIP, RES_CLIP)


def _score(base, res, Y, bands, vb, alpha):
    """Mean over held-out bands of mean(R2_u, R2_v), floored at -1."""
    sc = []
    for h in vb:
        r = bands == h
        r2 = []
        for c in range(2):
            m = r & np.isfinite(Y[:, c])
            if m.sum() < 100:
                continue
            y = Y[m, c]
            st = float(((y - y.mean()) ** 2).sum())
            if st <= 0:
                continue
            p = base[m, c] + alpha * res[m, c]
            r2.append(1.0 - float(((p - y) ** 2).sum()) / st)
        if r2:
            sc.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(sc)) if sc else -np.inf


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = str(params.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # ---- band-capped, time-spanning row subsample
    b_all = np.clip(np.abs(np.nan_to_num(np.asarray(X_train[:, -1], dtype=np.float64))) / BIN, 0, NG - 1).astype(np.int64)
    counts = np.bincount(b_all, minlength=NG)
    cap = int(counts.max())
    if counts.sum() > N_SUB:
        lo, hi = 1, cap
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if np.minimum(counts, mid).sum() <= N_SUB:
                lo = mid
            else:
                hi = mid - 1
        cap = lo
    idx = []
    for h in np.nonzero(counts)[0]:
        r = np.nonzero(b_all == h)[0]
        if len(r) > cap:
            r = r[np.linspace(0, len(r) - 1, cap).astype(np.int64)]
        idx.append(r)
    idx = np.sort(np.concatenate(idx))
    del b_all

    N = len(idx)
    IMG = np.empty((N, 5, K, K), dtype=np.float32)
    SC = np.empty((N, 4), dtype=np.float32)
    Pm = np.empty((N, 5))
    Qm = np.empty((N, 5))
    Ys = np.empty((N, 2))
    bs = np.empty(N, dtype=np.int64)
    pos = 0
    ox = oy = 0.0
    starts = list(range(0, N, GATHER))
    for i in starts[::2] + starts[1::2]:          # interleaved: an early stop still spans the record
        if pos > 0 and time.time() - t0 > 0.30 * budget:
            break
        ii = idx[i:i + GATHER]
        Xc = np.asarray(X_train[ii])
        img, sc, P, Q, a, b = _prep(Xc, orient=True)
        m = len(ii)
        IMG[pos:pos + m], SC[pos:pos + m], Pm[pos:pos + m], Qm[pos:pos + m] = img, sc, P, Q
        Ys[pos:pos + m] = np.asarray(Y_train[ii], dtype=np.float64)
        bs[pos:pos + m] = np.clip(np.abs(np.nan_to_num(Xc[:, -1].astype(np.float64))) / BIN, 0, NG - 1).astype(np.int64)
        ox += a
        oy += b
        pos += m
        del Xc
    N = pos
    IMG, SC, Pm, Qm, Ys, bs = IMG[:N], SC[:N], Pm[:N], Qm[:N], Ys[:N], bs[:N]
    Ys = np.where(np.isfinite(Ys), Ys, np.nan)
    hand = -1 if ox * oy < 0 else 1
    feat_rate = (time.time() - t0) / max(N, 1)

    # ---- band-balanced row weights (R2 is normalised per region)
    wrow = np.full(N, np.nan)
    pop = []
    for h in np.unique(bs):
        r = bs == h
        v = []
        for c in range(2):
            y = Ys[r, c]
            y = y[np.isfinite(y)]
            if len(y) > 50 and y.var() > 0:
                v.append(float(y.var()))
        if v:
            wrow[r] = 1.0 / max(float(np.mean(v)), 1e-6)
            if r.sum() >= 500:
                pop.append(int(h))
    ref = np.nanmedian(wrow) if np.isfinite(wrow).any() else 1.0
    w = np.clip(np.nan_to_num(wrow / ref, nan=1.0), 0.25, 4.0)

    theta = _ridge(Pm, Qm, Ys, w)
    if theta is None:
        theta = _ridge(Pm, Qm, Ys, np.ones(N))
    if theta is None:
        return out
    base = _predict(Pm, Qm, theta)
    del Pm, Qm

    # ---- residual CNN, validated on held-out latitude bands
    alpha, net = 0.0, None
    try:
        vb = pop[1::3] if len(pop) >= 4 else []
        va = np.isin(bs, vb)
        if vb and va.sum() >= 1000 and (~va).sum() >= 5000:
            res = np.clip(Ys - base, -1.0, 1.0)
            IMG_t, SC_t = torch.from_numpy(IMG), torch.from_numpy(SC)
            R_t = torch.from_numpy((res * T_SCALE).astype(np.float32))
            W_t = torch.from_numpy(w.astype(np.float32))
            tr_idx = torch.from_numpy(np.nonzero(~va)[0])
            va_idx = torch.from_numpy(np.nonzero(va)[0])
            img_va, sc_va = IMG_t[va_idx], SC_t[va_idx]
            base_va, Y_va, bs_va = base[va], Ys[va], bs[va]

            net = Net().to(device)
            probe = min(len(img_va), 4096)
            _infer(net, img_va[:probe], sc_va[:probe], device, hand, 1)       # warm-up
            tp = time.time()
            _infer(net, img_va[:probe], sc_va[:probe], device, hand, 1)
            inf_rate = (time.time() - tp) / probe
            reserve = 1.5 * feat_rate * nt + 6.0 * inf_rate * nt + 10.0
            deadline = t0 + 0.88 * budget - reserve

            ntr = len(tr_idx)
            epochs = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
            steps_per = int(math.ceil(ntr / BATCH))
            total = epochs * steps_per
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
            g = torch.Generator()
            g.manual_seed(seed)
            best_sc = _score(base_va, np.zeros_like(base_va), Y_va, bs_va, vb, 0.0) + MIN_GAIN
            best_state = None
            step, stop = 0, False
            for ep in range(epochs):
                net.train()
                perm = tr_idx[torch.randperm(ntr, generator=g)]
                for bi in range(steps_per):
                    if time.time() > deadline:
                        stop = True
                        break
                    ib = perm[bi * BATCH:(bi + 1) * BATCH]
                    a = IMG_t[ib].to(device)
                    s = SC_t[ib].to(device)
                    y = R_t[ib].to(device)
                    ww = W_t[ib].to(device)
                    m = int(torch.randint(0, 4, (1,), generator=g))
                    a, s = _rot(a, s, m, hand)
                    mask = torch.isfinite(y)
                    y0 = torch.nan_to_num(y, nan=0.0)
                    yu, yv = _rotvec(y0[:, 0], y0[:, 1], m)
                    yr = torch.stack([yu, yv], 1)
                    if m % 2:
                        mask = mask.flip(1)              # components swap under odd rotations
                    mk = mask.float()
                    lr = LR * min(1.0, (step + 1) / 100.0) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * step / total)))
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    o = net(a, s)
                    loss = (ww[:, None] * mk * (o - yr) ** 2).sum() / mk.sum().clamp(min=1.0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    step += 1
                rv = _infer(net, img_va, sc_va, device, hand, 1)
                for al in ALPHAS:
                    sc_ = _score(base_va, rv, Y_va, bs_va, vb, al)
                    if sc_ > best_sc:
                        best_sc, alpha = sc_, al
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                if stop:
                    break
            if best_state is None:
                alpha = 0.0
            else:
                net.load_state_dict(best_state)
            del IMG_t, SC_t, R_t, W_t, img_va, sc_va
    except Exception:
        alpha = 0.0                                       # any failure: ridge only
    del IMG, SC

    # ---- test: ridge + alpha * rotation-averaged CNN residual
    CH = 50_000
    for i in range(0, nt, CH):
        img, sc, P, Q, _, _ = _prep(np.asarray(X_test[i:i + CH]))
        pred = _predict(P, Q, theta)
        if alpha > 0 and net is not None and time.time() - t0 < 1.0 * budget:
            try:
                nrot = 4 if time.time() - t0 < 0.85 * budget else 1
                pred = pred + alpha * _infer(net, torch.from_numpy(img), torch.from_numpy(sc), device, hand, nrot)
            except Exception:
                pass
        out[i:i + CH] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
