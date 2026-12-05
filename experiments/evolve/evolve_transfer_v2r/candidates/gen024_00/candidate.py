"""SWOTxAI evolve candidate (wildcard): wide-and-deep, complex ridge + rotation-augmented stencil CNN (2026-12-04).

CONTRACT - the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d); may contain NaN (stencil padding at swath edges, missing SWOT).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid component.
  X_test  : float32 (n_test, d).
  params  : dict with seed (int), device ("cuda"/"cpu"), max_epochs (int), time_budget_s (float).
            The harness kills the process at time_budget_s / 0.9 seconds: every loop below
            checks time.time() against params["time_budget_s"] and stops early.
  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports: numpy, torch, math,
random, time, copy, typing, dataclasses, collections, itertools, functools, warnings, sklearn,
scipy. No file, network, or OS access.

INPUT LAYOUT. Columns are FEATURES x (9 x 9) stencil cells, feature-major, cells row-major
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4.
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE. prediction = wide + alpha * deep.

  WIDE: a complex ridge  u + i v = sum_k a_k z_k  (closed form, fixed relative ridge) on ten
        rotation-equivariant regressors: capped geostrophic velocity averaged over 9x9, 5x5,
        3x3, 1x1; wind W and |W| W; the same two scaled by 1/sqrt(|f|) (Ekman); geostrophic
        anomaly averaged over 9x9 and 3x3.
  DEEP: a small convolutional neural network (CNN) on the stencil IMAGE, trained on the
        residual of the wide path. Channels (7 x 9 x 9): ssha de-meaned over the stencil and
        scaled by g / (f dx) (velocity units per cell), ugos, vgos, ugosa, vgosa (capped,
        zero-filled), velocity validity mask, ssha validity mask. Four valid 3x3 convolutions
        take 9x9 to 1x1, so the output unit is centred on the radar cell; wind (u, v), wind
        speed and |f| join at the head. mdt is never an input.

WHY IT MIGHT TRANSFER. Networks in this project key on location and collapse on an unseen
coast. Three devices work against that:
  1. Rotation augmentation. Each batch is rotated by a random multiple of 90 degrees: images
     by torch.rot90, vector channels and wind multiplied by c = (-i s)^k, network output
     multiplied back by conj(c); s = +-1 is the handedness of the stencil axes, detected from
     the sign agreement of the ssha-gradient geostrophic velocity with ugosa / vgosa. The
     f-plane dynamics are isotropic, coastline orientation is not: the augmentation removes
     the latter as a cue. Test predictions are averaged over the four rotations.
  2. Held-out latitude bands. Every third band of |f| (width 0.05 in f x 1e4) is never trained
     on; those bands choose the stopping epoch and the residual gain alpha in
     {0, 0.25, 0.5, 0.75, 1}, scored like the fitness (per-band mean of R2_u, R2_v, floored at
     -1). The network is admitted only if it beats the ridge there by MIN_GAIN; otherwise
     alpha = 0 and the candidate is the plain ridge.
  3. Residual learning with a zero-initialised output layer and a clamp on the residual.

MEMORY / TIME. Only a strided subsample of at most SUB_ROWS training rows is read (strided
views, no 13 GB copy); its image tensor is about 2 GB on the CPU and batches move to the
device. The training deadline reserves the measured cost of featurising and predicting the
test rows; the number of test-time rotations drops (4, 2, 1, 0) if time runs short.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)   # g / (grid spacing * 1e-4): metres per cell / f_1e4 -> m/s
VS = 0.3                    # m/s: scale of the velocity channels
HS = 0.5                    # scale applied to ssha * g / (f dx)
H_CLIP = 4.0                # clip on the scaled ssha channel
TS = 0.1                    # m/s: scale of the residual target
HUBER = 3.0                 # Huber delta in scaled units (0.3 m/s)
RES_CLIP = 5.0              # clamp on the scaled network residual (0.5 m/s)
RIDGE = 1e-2                # relative ridge of the wide path
BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
VAL_MOD = 3                 # bands with index % VAL_MOD == 1 are held out of network training
ALPHAS = (0.25, 0.5, 0.75, 1.0)
MIN_GAIN = 0.001            # held-out-band gain the network must show over the ridge
SUB_ROWS = 800_000          # training rows read (strided across the whole record)
CHUNK = 100_000
BATCH = 2048
WIDTH = 32
LR = 2e-3
N_IMG = 7                   # image channels; vector pairs at (1, 2) and (3, 4)
N_SC = 4                    # scalars: wind u, wind v (vector pair 0, 1), wind speed, |f|


def _window_mask(w):
    h, c = w // 2, K // 2
    m = np.zeros(NC, dtype=np.float32)
    for r in range(c - h, c + h + 1):
        m[r * K + c - h: r * K + c + h + 1] = 1.0
    return m


WM = np.stack([_window_mask(w) for w in WINDOWS])      # (4, 81)


def _blk(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float32)


def _capf(a, b):
    s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(a, b), 1e-6)).astype(np.float32)
    return a * s, b * s


def _vec(X, name_u, name_v, ok_extra=None):
    a, b = _blk(X, name_u), _blk(X, name_v)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok_extra is not None:
        ok &= ok_extra
    a, b = _capf(np.where(ok, a, 0.0).astype(np.float32), np.where(ok, b, 0.0).astype(np.float32))
    return a, b, ok


def _means(a, b, okf, wins):
    """Window means over valid cells, widest first with fallback on the wider window."""
    cnt, su, sv = okf @ WM.T, a @ WM.T, b @ WM.T
    pu = np.zeros(len(a), dtype=np.float32)
    pv = np.zeros(len(a), dtype=np.float32)
    U, V = [], []
    for wi in range(len(WINDOWS)):
        have = cnt[:, wi] > 0
        d = np.maximum(cnt[:, wi], 1.0)
        pu = np.where(have, su[:, wi] / d, pu)
        pv = np.where(have, sv[:, wi] / d, pv)
        if wi in wins:
            U.append(pu)
            V.append(pv)
    return U, V


def _extract(X):
    """Return (img (n,7,9,9), sc (n,4), P (n,10), Q (n,10), band (n,), sx, sy).
    P / Q are the real / imaginary parts of the wide-path regressors; sx, sy are the sums whose
    signs give the orientation of the stencil axes."""
    n = len(X)
    gu, gv, ok = _vec(X, "ugos_filtered", "vgos_filtered")
    au, av, _ = _vec(X, "ugosa_filtered", "vgosa_filtered", ok)
    okf = ok.astype(np.float32)

    f = np.asarray(X[:, -1], dtype=np.float32)
    f = np.where(np.isfinite(f), f, 1.0).astype(np.float32)
    fs = (np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)).astype(np.float32)

    h = _blk(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0).astype(np.float32)
    mean = hz.sum(1) / np.maximum(hok.sum(1), 1)
    hz = np.where(hok, hz - mean[:, None], 0.0).astype(np.float32)
    hs = np.clip(hz * (HS * G_OVER_DXF / fs)[:, None], -H_CLIP, H_CLIP).astype(np.float32)

    # Axis orientation: geostrophy is u = -(g/f) h_y, v = (g/f) h_x.
    c = NC // 2
    mx = hok[:, c - 1] & hok[:, c + 1]
    my = hok[:, c - K] & hok[:, c + K]
    sx = float((mx * (hs[:, c + 1] - hs[:, c - 1]) * av[:, c]).sum(dtype=np.float64))
    sy = float((my * -(hs[:, c + K] - hs[:, c - K]) * au[:, c]).sum(dtype=np.float64))

    wu, wv = _blk(X, "era5_u"), _blk(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu).astype(np.float32)
    cv = np.where(wok[:, c], wv[:, c], mwv).astype(np.float32)
    cu = np.clip(np.nan_to_num(cu), -60.0, 60.0)
    cv = np.clip(np.nan_to_num(cv), -60.0, 60.0)
    sp = np.hypot(cu, cv)
    e = 1.0 / np.sqrt(np.abs(fs))

    U, V = _means(gu, gv, okf, (0, 1, 2, 3))
    Ua, Va = _means(au, av, okf, (0, 2))
    P = U + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Ua
    Q = V + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Va
    P = np.nan_to_num(np.column_stack(P).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Q = np.nan_to_num(np.column_stack(Q).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    img = np.stack([hs, gu / VS, gv / VS, au / VS, av / VS, okf, hok.astype(np.float32)], axis=1)
    img = np.nan_to_num(img.reshape(n, N_IMG, K, K).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc = np.column_stack([cu * 0.1, cv * 0.1, sp * 0.1, np.abs(fs)]).astype(np.float32)
    band = np.clip(np.abs(f) / BIN, 0, NG - 1).astype(np.int64)
    return img, sc, P, Q, band, sx, sy


# ------------------------------------------------------------------------------- wide path

def _ridge(P, Q, Y):
    m = P.shape[1]
    G = np.zeros((2 * m, 2 * m))
    b = np.zeros(2 * m)
    # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
    for c, (A, B) in enumerate(((P, -Q), (Q, P))):
        ok = np.isfinite(Y[:, c])
        if not ok.any():
            continue
        D = np.hstack([A[ok], B[ok]]).astype(np.float64)
        G += D.T @ D
        b += D.T @ Y[ok, c].astype(np.float64)
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return np.zeros(2 * m)
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    return theta if np.all(np.isfinite(theta)) else np.zeros(2 * m)


def _base_pred(P, Q, theta):
    m = P.shape[1]
    ar, ai = theta[:m], theta[m:]
    P, Q = P.astype(np.float64), Q.astype(np.float64)
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai]).astype(np.float32)


def _score(pred, Y, groups):
    """Mean over groups of mean(R2_u, R2_v), each group floored at -1 (as the fitness)."""
    sc = []
    for r in groups:
        r2 = []
        for c in range(2):
            y = Y[r, c].astype(np.float64)
            m = np.isfinite(y)
            if m.sum() < 50:
                continue
            y = y[m]
            st = float(((y - y.mean()) ** 2).sum())
            if st <= 0:
                continue
            r2.append(1.0 - float(((pred[r, c][m] - y) ** 2).sum()) / st)
        if r2:
            sc.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(sc)) if sc else -np.inf


# ------------------------------------------------------------------------------- deep path

class _Net(nn.Module):
    def __init__(self, w=WIDTH):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(N_IMG, w, 3), nn.GELU(),          # 9 -> 7
            nn.Conv2d(w, w, 3), nn.GELU(),              # 7 -> 5
            nn.Conv2d(w, 2 * w, 3), nn.GELU(),          # 5 -> 3
            nn.Conv2d(2 * w, 2 * w, 3), nn.GELU(),      # 3 -> 1
        )
        self.head = nn.Sequential(nn.Linear(2 * w + N_SC, 96), nn.GELU(), nn.Dropout(0.1), nn.Linear(96, 2))
        nn.init.zeros_(self.head[-1].weight)            # residual starts at zero
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, sc):
        return self.head(torch.cat([self.conv(img).flatten(1), sc], dim=1))


def _cplx(k, s):
    """Vector multiplier of k quarter turns of the array: c = (-i s)^k, s the axis handedness."""
    c = (-1j * s) ** (k % 4)
    return float(round(c.real)), float(round(c.imag))


def _rot(img, sc, k, c):
    """Rotate the stencil image by k quarter turns and the vector channels by c."""
    if k % 4 == 0:
        return img, sc
    cr, ci = c
    r = torch.rot90(img, k, dims=(2, 3))
    out = r.clone()
    for a, b in ((1, 2), (3, 4)):
        out[:, a] = cr * r[:, a] - ci * r[:, b]
        out[:, b] = ci * r[:, a] + cr * r[:, b]
    s2 = sc.clone()
    s2[:, 0] = cr * sc[:, 0] - ci * sc[:, 1]
    s2[:, 1] = ci * sc[:, 0] + cr * sc[:, 1]
    return out, s2


def _back(o, c):
    """Multiply the network output by conj(c): back to the unrotated frame."""
    cr, ci = c[0], -c[1]
    return torch.stack([cr * o[:, 0] - ci * o[:, 1], ci * o[:, 0] + cr * o[:, 1]], dim=1)


def _infer(net, img, sc, device, ks, s, bs=8192):
    """Scaled residual, averaged over the rotations ks; (n, 2) numpy."""
    net.eval()
    outs = []
    with torch.no_grad():
        for b in range(0, len(img), bs):
            xb, sb = img[b:b + bs].to(device), sc[b:b + bs].to(device)
            acc = None
            for k in ks:
                c = _cplx(k, s)
                xr, sr = _rot(xb, sb, k, c)
                o = _back(net(xr, sr), c)
                acc = o if acc is None else acc + o
            outs.append((acc / len(ks)).clamp(-RES_CLIP, RES_CLIP).cpu())
    return torch.nan_to_num(torch.cat(outs)).numpy()


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    max_epochs = int(params.get("max_epochs", 30))
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    want_cuda = str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if want_cuda else "cpu")

    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    if n == 0 or nt == 0:
        return out

    # ---- strided training subsample (views, interleaved chunk order) -----------------------
    stride = max(1, -(-n // SUB_ROWS))
    ns = len(range(0, n, stride))
    starts = list(range(0, ns, CHUNK))
    parts, sx, sy, rows = [], 0.0, 0.0, 0
    for a in starts[::2] + starts[1::2]:
        if rows > 0 and time.time() - t0 > 0.30 * budget:
            break
        sl = slice(a * stride, min((a + CHUNK) * stride, n), stride)
        e = _extract(X_train[sl])
        parts.append(e[:5] + (np.asarray(Y_train[sl], dtype=np.float32),))
        sx += e[5]
        sy += e[6]
        rows += len(e[0])
    ext_rate = (time.time() - t0) / max(rows, 1)
    IMG, SC, P, Q, band, Y = (np.concatenate([p[i] for p in parts]) for i in range(6))
    del parts
    hand = 1.0 if sx * sy >= 0 else -1.0             # handedness of the stencil axes

    theta = _ridge(P, Q, Y)
    base = _base_pred(P, Q, theta)
    del P, Q

    # ---- deep path: CNN on the ridge residual, admitted on held-out latitude bands ---------
    net, alpha, per_row = None, 0.0, None
    try:
        val = band % VAL_MOD == 1
        if val.sum() < 5000 or (~val).sum() < 20000:
            val = np.arange(len(band)) % 7 == 3       # too few bands: strided fallback
        vi, ti = np.nonzero(val)[0], np.nonzero(~val)[0]
        if len(vi) >= 1000 and len(ti) >= 5000:
            vb = band[vi]
            groups = [np.nonzero(vb == h)[0] for h in np.unique(vb) if (vb == h).sum() >= 200]
            if not groups:
                groups = [np.arange(len(vi))]
            Yv, basev = Y[vi], base[vi]
            tIMG, tSC = torch.from_numpy(IMG), torch.from_numpy(SC)
            tRES = torch.from_numpy((Y - base) / TS)
            tvi = torch.from_numpy(vi)
            vIMG, vSC = tIMG[tvi], tSC[tvi]
            tti = torch.from_numpy(ti)

            model = _Net().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            best_score, best_state = _score(basev, Yv, groups) + MIN_GAIN, None
            lr, bad, seen, t_train, stop = LR, 0, 0, 0.0, False

            def deadline():
                pr = per_row if per_row is not None else (t_train / seen if seen else 0.0)
                reserve = min(0.45 * budget, 1.3 * ext_rate * nt + 4.4 * nt * pr + 5.0)
                return t0 + 0.85 * budget - reserve

            ep = 0
            while ep < max_epochs and not stop:
                model.train()
                perm = tti[torch.randperm(len(tti), generator=gen)]
                trained = False
                for b in range(0, len(perm), BATCH):
                    tb0 = time.time()
                    if tb0 > deadline():
                        stop = True
                        break
                    idx = perm[b:b + BATCH]
                    xb, sb, yb = tIMG[idx].to(device), tSC[idx].to(device), tRES[idx].to(device)
                    k = int(torch.randint(0, 4, (1,), generator=gen))
                    c = _cplx(k, hand)
                    xr, sr = _rot(xb, sb, k, c)
                    o = _back(model(xr, sr), c)       # loss in the unrotated frame: NaN masks stay put
                    mask = torch.isfinite(yb)
                    l = F.huber_loss(o, torch.where(mask, yb, torch.zeros_like(yb)), reduction="none", delta=HUBER)
                    loss = (l * mask).sum() / mask.sum().clamp(min=1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    trained = True
                    seen += len(idx)
                    t_train += time.time() - tb0
                if not trained:
                    break
                ep += 1
                tv = time.time()
                r = _infer(model, vIMG, vSC, device, (0,), hand)
                per_row = (time.time() - tv) / max(len(vi), 1)
                improved = False
                if np.all(np.isfinite(r)):
                    for a in ALPHAS:
                        sc = _score(basev + a * TS * r, Yv, groups)
                        if sc > best_score + 1e-4:
                            best_score, alpha, improved = sc, a, True
                if improved:
                    best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad in (2, 4):
                        lr *= 0.5
                        for gp in opt.param_groups:
                            gp["lr"] = lr
                    if bad >= 5:
                        break
            if best_state is not None and alpha > 0:
                model.load_state_dict(best_state)
                net = model
            del tIMG, tSC, tRES, vIMG, vSC
    except Exception:
        net, alpha = None, 0.0                        # any failure: plain ridge
    del IMG, SC, Y, base

    # ---- test rows ---------------------------------------------------------------------------
    for i in range(0, nt, CHUNK):
        e = _extract(X_test[i:i + CHUNK])
        pred = _base_pred(e[2], e[3], theta)
        if net is not None:
            try:
                left = t0 + 0.97 * budget - time.time() - 1.3 * ext_rate * (nt - i)
                need = (nt - i) * (per_row if per_row is not None else 1e-4)
                ks = (0, 1, 2, 3) if 4.4 * need < left else ((0, 2) if 2.2 * need < left else ((0,) if 1.1 * need < left else ()))
                if ks:
                    r = _infer(net, torch.from_numpy(e[0]), torch.from_numpy(e[1]), device, ks, hand)
                    pred = pred + alpha * TS * r
            except Exception:
                pass
        out[i:i + len(pred)] = pred
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _demo():
    """Self-checks: rotation algebra, geostrophic consistency of the rotation, tiny end-to-end run."""
    assert _cplx(1, 1.0) == (0.0, -1.0) and _cplx(2, 1.0) == (-1.0, 0.0) and _cplx(1, -1.0) == (0.0, 1.0)
    g = torch.Generator().manual_seed(0)
    img = torch.randn(3, N_IMG, K, K, generator=g)
    sc = torch.randn(3, N_SC, generator=g)
    a, b = img, sc
    for _ in range(4):
        a, b = _rot(a, b, 1, _cplx(1, 1.0))
    assert torch.allclose(a, img, atol=1e-6) and torch.allclose(b, sc, atol=1e-6)
    # Geostrophy u = -h_y, v = h_x on right-handed axes (row = y, column = x) survives a turn.
    yy, xx = torch.meshgrid(torch.arange(K, dtype=torch.float32), torch.arange(K, dtype=torch.float32), indexing="ij")
    h = 0.3 * xx + 0.1 * yy * yy
    f = torch.zeros(1, N_IMG, K, K)
    f[0, 0], f[0, 1], f[0, 2] = h, -0.2 * yy, 0.3 * torch.ones(K, K)
    r, _ = _rot(f, torch.zeros(1, N_SC), 1, _cplx(1, 1.0))
    hy = r[0, 0, 5, 4] - r[0, 0, 3, 4]
    hx = r[0, 0, 4, 5] - r[0, 0, 4, 3]
    assert abs(float(r[0, 1, 4, 4] + hy / 2)) < 1e-5 and abs(float(r[0, 2, 4, 4] - hx / 2)) < 1e-5
    o = torch.randn(5, 2, generator=g)
    assert torch.allclose(_back(_back(o, _cplx(1, 1.0)), _cplx(3, 1.0)), o, atol=1e-6)

    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.2, (30000, len(FEATURES) * NC + 1)).astype(np.float32)
    X[:, -1] = rng.uniform(0.4, 1.3, len(X))
    X[rng.random(X.shape) < 0.02] = np.nan
    X[:, -1] = np.nan_to_num(X[:, -1], nan=1.0)
    Y = np.column_stack([X[:, 2 * NC + 40], X[:, 3 * NC + 40]]) + rng.normal(0, 0.05, (len(X), 2)).astype(np.float32)
    Y = np.nan_to_num(Y).astype(np.float32)
    Y[::17, 0] = np.nan
    p = train_and_predict(X[:26000], Y[:26000], X[26000:], {"seed": 0, "device": "cpu", "max_epochs": 1, "time_budget_s": 60.0})
    assert p.shape == (4000, 2) and np.all(np.isfinite(p))


if __name__ == "__main__":
    _demo()
    print("ok")
