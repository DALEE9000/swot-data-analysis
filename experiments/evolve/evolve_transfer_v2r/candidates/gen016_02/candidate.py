"""SWOTxAI evolve candidate: rotation-equivariant gain-gated network on steerable regressors (2026-12-03).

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

THIS CANDIDATE (wildcard). The plumbing (_features: 22 rotation-equivariant complex regressors
z_k of the stencil image) is the parent's. The predictive core is new:

    u + i v = sum_{k in SEL} (a_k + alpha * g_k(s)) z_k

  * a_k : complex ridge gains, closed form (weighting mode chosen on held-out latitude bands).
  * g_k(s) = GMAX * tanh(MLP(s)) : complex gain corrections from a small MLP whose inputs s are
    ROTATION-INVARIANT and LOCATION-FREE scalars only (regressor magnitudes, 9x9 / 5x5 coherence,
    9x9 coverage, relative angles wind-flow / fine-coarse flow / gradient-flow, vort/f, div/f).
    The net can only re-weight and veer physical regressors by flow regime; it never sees mdt,
    f, or position, and it cannot output a free vector.
  * The MLP is trained on the ridge residual with whole latitude bands held out, early-stopped
    on the mean floored band R2 of those bands; alpha in {0, .25, .5, .75, 1} is chosen on the
    same bands and stays 0 (plain ridge) unless the gate gains MIN_GAIN.
"""
import copy
import math
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
COH_WINDOWS = (9, 5)
GEO_CAP = 1.5
F_MIN = 0.2
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)
INV_DXF = 1.0 / (2000.0 * 1e-4)
RO_CLIP = 3.0
DIR_EPS = 0.02
CHUNK = 200_000
M = 22

SEL = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12)   # geostrophy x4, wind x2, Ekman wind x2, ssha gradient x3
KS = len(SEL)
BIN = 0.05
NG = 32
RIDGE = 1e-2
MODES = ("pooled", "balanced")
N_TRAIN = 1_200_000        # strided row subsample that is featurised and trained on
BAND_MIN = 500             # subsample rows a latitude band needs to count as a fold
MIN_GAIN = 0.002
ALPHAS = (0.25, 0.5, 0.75, 1.0)
GMAX = 0.5                 # bound on a gain correction, in units of the regressor's rms
HIDDEN = 48
BATCH = 4096
MAX_EPOCHS = 10
N_INV = 16


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}
DX = (np.arange(NC) % K - K // 2).astype(np.float64)
DY = (np.arange(NC) // K - K // 2).astype(np.float64)
R2 = DX * DX + DY * DY
MASK = {}
for _w in WINDOWS:
    _m = np.zeros(NC)
    _m[WIN_IDX[_w]] = 1.0
    MASK[_w] = _m


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _cap(a, b):
    s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(a, b), 1e-9))
    return a * s, b * s


def _multiscale(X, name_u, name_v, windows):
    gu, gv = _block(X, name_u), _block(X, name_v)
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    P, Q = [], []
    prev_u = np.zeros(len(X))
    prev_v = np.zeros(len(X))
    for w in windows:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        have = cnt > 0
        d = np.maximum(cnt, 1)
        mu = np.where(have, gu[:, idx].sum(1) / d, prev_u)
        mv = np.where(have, gv[:, idx].sum(1) / d, prev_v)
        prev_u, prev_v = mu, mv
        cu, cv = _cap(mu, mv)
        P.append(cu)
        Q.append(cv)
    return P, Q, gu, gv, ok.astype(np.float64)


def _grad(v, okf, w, xs, ys):
    m = MASK[w]
    cnt = okf @ m
    mean = (v @ m) / np.maximum(cnt, 1.0)
    norm = 0.5 * (okf @ (R2 * m))
    good = (cnt >= 3) & (norm > 0)
    inv = np.where(good, 1.0 / np.where(good, norm, 1.0), 0.0)
    gx = xs * (v @ (DX * m) - mean * (okf @ (DX * m))) * inv
    gy = ys * (v @ (DY * m) - mean * (okf @ (DY * m))) * inv
    return gx, gy


def _coherence(gu, gv, e2, okf, w):
    m = MASK[w]
    cnt = okf @ m
    d = np.maximum(cnt, 1.0)
    mu = (gu @ m) / d
    mv = (gv @ m) / d
    m2 = mu * mu + mv * mv
    var = np.maximum((e2 @ m) / d - m2, 0.0)
    q = np.where(cnt >= 3, m2 / (m2 + var + 1e-8), 0.0)
    return np.clip(q, 0.0, 1.0), cnt


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _features(X, xs=1.0, ys=1.0):
    """(P, Q): real / imaginary parts of the M complex regressors (parent's plumbing, unchanged)."""
    P, Q, gu, gv, okf = _multiscale(X, "ugos_filtered", "vgos_filtered", WINDOWS)

    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)

    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    fs = np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)
    e = 1.0 / np.sqrt(np.abs(fs))

    Pa, Qa, _, _, _ = _multiscale(X, "ugosa_filtered", "vgosa_filtered", ANOM_WINDOWS)

    h = _block(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    hokf = hok.astype(np.float64)
    Pg, Qg = [], []
    for w in GRAD_WINDOWS:
        hx, hy = _grad(hz, hokf, w, xs, ys)
        a, b = _cap(-G_OVER_DXF * hy / fs, G_OVER_DXF * hx / fs)
        Pg.append(a)
        Qg.append(b)

    ux, uy = _grad(gu, okf, 5, xs, ys)
    vx, vy = _grad(gv, okf, 5, xs, ys)
    k = INV_DXF / fs
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    sr = np.clip((ux - vy) * k, -RO_CLIP, RO_CLIP)
    si = np.clip((vx + uy) * k, -RO_CLIP, RO_CLIP)
    zu, zv = P[1], Q[1]
    Pt = [vort * zu, div * zu, sr * zu + si * zv]
    Qt = [vort * zv, div * zv, si * zu - sr * zv]

    e2 = gu * gu + gv * gv
    q9, cnt9 = _coherence(gu, gv, e2, okf, COH_WINDOWS[0])
    q5, _ = _coherence(gu, gv, e2, okf, COH_WINDOWS[1])
    c9 = cnt9 / float(NC)
    Pc = [q9 * P[0], q5 * P[1], c9 * P[0]]
    Qc = [q9 * Q[0], q5 * Q[1], c9 * Q[0]]

    mcu = P[0] - Pa[0]
    mcv = Q[0] - Qa[0]
    wgt = 1.0 / (mcu * mcu + mcv * mcv + DIR_EPS * DIR_EPS)
    dr = (mcu * mcu - mcv * mcv) * wgt
    di = 2.0 * mcu * mcv * wgt
    Pn = [dr * P[0] + di * Q[0], dr * P[2] + di * Q[2], (dr * cu + di * cv) * 0.01]
    Qn = [di * P[0] - dr * Q[0], di * P[2] - dr * Q[2], (di * cu - dr * cv) * 0.01]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)).astype(np.float32), _clean(np.column_stack(Q)).astype(np.float32)


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _invariants(P, Q):
    """Rotation-invariant, location-free gate inputs (N_INV columns) from the regressors."""
    def mag(k):
        return np.hypot(P[:, k], Q[:, k])

    m0, m1 = mag(0), mag(1)
    cols = [m0, mag(3), mag(4), mag(10), mag(12)]
    cols += [np.clip(mag(16) / (m0 + 1e-4), 0, 1.5), np.clip(mag(17) / (m1 + 1e-4), 0, 1.5),
             np.clip(mag(18) / (m0 + 1e-4), 0, 1.5)]
    for a, b in ((4, 0), (3, 0), (12, 2)):          # cos / sin of the angle of z_a relative to z_b
        d = mag(a) * mag(b) + 1e-6
        cols += [(P[:, a] * P[:, b] + Q[:, a] * Q[:, b]) / d, (Q[:, a] * P[:, b] - P[:, a] * Q[:, b]) / d]
    d = m1 * m1 + 1e-6
    for k in (13, 14):                               # vort/f and div/f recovered from (x/f) z5
        cols.append(np.clip((P[:, k] * P[:, 1] + Q[:, k] * Q[:, 1]) / d, -RO_CLIP, RO_CLIP))
    return _clean(np.column_stack(cols)).astype(np.float32)


def _row_weights(Y, g, mode):
    """Per-row, per-component weights (0 where the target is invalid), mean about 1."""
    ok = np.isfinite(Y)
    W = ok.astype(np.float64)
    if mode == "balanced":
        for h in np.unique(g):
            r = g == h
            for c in range(2):
                m = r & ok[:, c]
                n = int(m.sum())
                var = float(Y[m, c].var()) if n > 1 else 0.0
                W[m, c] = min(1.0, n / BAND_MIN) / (n * var) if var > 0 else 0.0
        s = W.sum()
        if s > 0:
            W *= ok.sum() / s
    return W


def _ridge(P, Q, Y, W):
    """Weighted complex ridge on SEL: u = P.ar - Q.ai, v = Q.ar + P.ai, theta = [ar, ai]."""
    j = list(SEL)
    Pj, Qj = P[:, j].astype(np.float64), Q[:, j].astype(np.float64)
    Y0 = np.where(np.isfinite(Y), Y, 0.0)
    Du, Dv = np.hstack([Pj, -Qj]), np.hstack([Qj, Pj])
    G = Du.T @ (Du * W[:, :1]) + Dv.T @ (Dv * W[:, 1:])
    b = Du.T @ (W[:, 0] * Y0[:, 0]) + Dv.T @ (W[:, 1] * Y0[:, 1])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    th = np.linalg.lstsq(G, b, rcond=None)[0]
    return th if np.all(np.isfinite(th)) else None


def _predict(P, Q, th):
    j = list(SEL)
    Pj, Qj = P[:, j].astype(np.float64), Q[:, j].astype(np.float64)
    ar, ai = th[:KS], th[KS:]
    return np.column_stack([Pj @ ar - Qj @ ai, Qj @ ar + Pj @ ai])


def _score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (mirrors the fitness)."""
    out = []
    for h in bands:
        r = g == h
        r2 = []
        for c in range(2):
            m = r & np.isfinite(Y[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[m, c] - y) ** 2).sum()) / st)
        if r2:
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


def _gate_apply(net, A, Zn, device):
    """Gate contribution sum_k g_k z_k for rows (A, Zn), as numpy (n, 2)."""
    out = np.zeros((len(A), 2), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(A), 65536):
            a = torch.from_numpy(A[i:i + 65536]).to(device)
            z = torch.from_numpy(Zn[i:i + 65536]).to(device)
            gch = GMAX * torch.tanh(net(a))
            gr, gi, zr, zi = gch[:, :KS], gch[:, KS:], z[:, :KS], z[:, KS:]
            out[i:i + 65536] = torch.stack([(gr * zr - gi * zi).sum(1), (gr * zi + gi * zr).sum(1)], 1).cpu().numpy()
    return out


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = params.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    n = len(X_train)
    stride = max(1, n // N_TRAIN)
    step = CHUNK * stride
    Ps, Qs, Ys, Gs = [], [], [], []
    xs = ys = None
    rows = 0
    starts = list(range(0, n, step))
    for i in starts[::2] + starts[1::2]:            # interleaved: an early stop still spans the record
        if time.time() - t0 > 0.40 * budget:
            break
        Xc = X_train[i:i + step:stride]
        if xs is None:
            P, Q = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q = _features(Xc, xs, ys)
        else:
            P, Q = _features(Xc, xs, ys)
        Ps.append(P)
        Qs.append(Q)
        Ys.append(np.asarray(Y_train[i:i + step:stride], dtype=np.float64))
        Gs.append(_bands(Xc))
        rows += len(Xc)
    out = np.zeros((len(X_test), 2), dtype=np.float32)
    if not Ps:
        return out
    if xs is None:
        xs = ys = 1.0
    rate = (time.time() - t0) / max(rows, 1)
    deadline = t0 + 0.85 * budget - (1.5 * rate * len(X_test) + 10.0)
    P, Q, Y, g = np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Ys), np.concatenate(Gs)
    del Ps, Qs, Ys, Gs

    # ---- linear part: complex ridge, weighting mode chosen on held-out latitude bands
    cnt = np.bincount(g, minlength=NG)
    elig = [h for h in range(NG) if cnt[h] >= BAND_MIN]
    val_bands = elig[1::3] if len(elig) >= 3 else []
    isval = np.isin(g, val_bands)
    tr = ~isval
    mode, th_tr, s0 = MODES[0], None, -np.inf
    if val_bands:
        for md in MODES:
            th = _ridge(P[tr], Q[tr], Y[tr], _row_weights(Y[tr], g[tr], md))
            if th is None:
                continue
            sc = _score(_predict(P[isval], Q[isval], th), Y[isval], g[isval], val_bands)
            if sc > s0:
                mode, th_tr, s0 = md, th, sc
    theta = _ridge(P, Q, Y, _row_weights(Y, g, mode))
    if theta is None:
        theta = _ridge(P, Q, Y, _row_weights(Y, g, "pooled"))
    if theta is None:
        return out

    # ---- gate: MLP on invariants -> bounded complex gain corrections, trained on the residual
    alpha, net, stats = 0.0, None, None
    try:
        if th_tr is not None and time.time() < deadline:
            j = list(SEL)
            A = _invariants(P, Q)
            mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-6
            rms = np.sqrt((P[tr][:, j].astype(np.float64) ** 2 + Q[tr][:, j].astype(np.float64) ** 2).mean(0)) + 1e-9

            def prep(Pm, Qm, Am):
                An = np.clip((Am - mu) / sd, -5.0, 5.0).astype(np.float32)
                Zn = np.hstack([Pm[:, j] / rms, Qm[:, j] / rms]).astype(np.float32)
                return An, Zn

            A_tr, Z_tr = prep(P[tr], Q[tr], A[tr])
            A_va, Z_va = prep(P[isval], Q[isval], A[isval])
            Ytr = Y[tr]
            W = _row_weights(Ytr, g[tr], mode)
            R = np.where(np.isfinite(Ytr), Ytr - _predict(P[tr], Q[tr], th_tr), 0.0)
            base_va = _predict(P[isval], Q[isval], th_tr)
            Y_va, g_va = Y[isval], g[isval]
            del A

            tA, tZ = torch.from_numpy(A_tr), torch.from_numpy(Z_tr)
            tR, tW = torch.from_numpy(R.astype(np.float32)), torch.from_numpy(W.astype(np.float32))
            net = torch.nn.Sequential(
                torch.nn.Linear(N_INV, HIDDEN), torch.nn.SiLU(),
                torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.SiLU(),
                torch.nn.Linear(HIDDEN, 2 * KS),
            ).to(device)
            torch.nn.init.zeros_(net[-1].weight)       # start exactly at the ridge
            torch.nn.init.zeros_(net[-1].bias)
            epochs = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
            ntr = len(tA)
            nb = max(1, math.ceil(ntr / BATCH))
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * nb)
            gen = torch.Generator().manual_seed(seed)
            best_gv, best_sc, best_state, stop = None, s0, None, False
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(ntr, generator=gen)
                for bi in range(nb):
                    if bi % 20 == 0 and time.time() > deadline:
                        stop = True
                        break
                    idx = perm[bi * BATCH:(bi + 1) * BATCH]
                    a, z = tA[idx].to(device), tZ[idx].to(device)
                    r, w = tR[idx].to(device), tW[idx].to(device)
                    gch = GMAX * torch.tanh(net(a))
                    gr, gi, zr, zi = gch[:, :KS], gch[:, KS:], z[:, :KS], z[:, KS:]
                    pu = (gr * zr - gi * zi).sum(1)
                    pv = (gr * zi + gi * zr).sum(1)
                    loss = (w[:, 0] * (pu - r[:, 0]) ** 2 + w[:, 1] * (pv - r[:, 1]) ** 2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                gv = _gate_apply(net, A_va, Z_va, device)
                sc = _score(base_va + gv, Y_va, g_va, val_bands)
                if np.isfinite(sc) and sc > best_sc:
                    best_sc, best_gv, best_state = sc, gv, copy.deepcopy(net.state_dict())
                if stop:
                    break
            if best_state is not None:
                net.load_state_dict(best_state)
                top = s0 + MIN_GAIN
                for al in ALPHAS:
                    sc = _score(base_va + al * best_gv, Y_va, g_va, val_bands)
                    if sc > top:
                        top, alpha = sc, al
                stats = (mu, sd, rms)
            del tA, tZ, tR, tW
    except Exception:
        alpha = 0.0                                     # any failure: plain ridge
    del P, Q, Y, g

    j = list(SEL)
    for i in range(0, len(X_test), CHUNK):
        P, Q = _features(X_test[i:i + CHUNK], xs, ys)
        pred = _predict(P, Q, theta)
        if alpha > 0 and net is not None and stats is not None:
            try:
                mu, sd, rms = stats
                An = np.clip((_invariants(P, Q) - mu) / sd, -5.0, 5.0).astype(np.float32)
                Zn = np.hstack([P[:, j] / rms, Q[:, j] / rms]).astype(np.float32)
                gp = _gate_apply(net, An, Zn, device)
                if np.all(np.isfinite(gp)):
                    pred = pred + alpha * gp
            except Exception:
                pass
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
