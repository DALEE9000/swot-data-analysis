"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of complex-linear experts (2026-12-04).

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

THIS CANDIDATE (wildcard). The plumbing of the complex-ridge lineage is reused: 19 rotation-
equivariant complex regressors z_k = x_k + i y_k of the stencil image

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z), z the 5x5 mean velocity
    16-18 : q9 z9, q5 z5, c9 z9 (Wiener coherence factors q, valid-cell fraction c9)

The predictive core is NEW: a gated mixture of experts

    u + i v = sum_e g_e(s) * sum_k a_{e,k} z_k,     a_{e,k} complex,   sum_e g_e = 1

where the gate g = softmax(MLP(s)) sees only ROTATION-INVARIANT, location-free scalars s (log
speeds, wind-to-current angle signed by hemisphere, vort/f, div/f, |strain/f|, coherence,
coverage). The output is therefore rotation-equivariant, and the gain and veering angle of
every regressor can differ between flow regimes. mdt, latitude and the mean-current direction
are not given to the gate, so it cannot identify a coast.

Training: experts start at the weighted ridge solution (times small noise to break the
symmetry between experts), the gate starts uniform, loss is masked MSE with rows weighted by
1 / (band target variance * sqrt(band rows)). Latitude bands (every third band with enough
rows) are held out for early stopping; the mixture is used only if it beats the ridge fitted
on the same bands by MIN_GAIN on the held-out bands, otherwise the all-band ridge is returned.
The label-free test-support shrink of the parent is kept as the last step.
"""
import copy
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
COH_WINDOWS = (9, 5)
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)
INV_DXF = 1.0 / (2000.0 * 1e-4)
RO_CLIP = 3.0
CHUNK = 200_000

M = 19                      # complex regressors
DG = 11                     # gate inputs
N_EXPERTS = 4
GATE_HIDDEN = 32
RIDGE = 1e-2                # ponytail: fixed relative ridge, no search; the lineage's CV covers that
MIN_GAIN = 0.002            # held-out-band gain the mixture must show over the ridge

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
N_MIN = 2000                # rows a band needs to be a validation candidate
TRAIN_ROWS = 2_000_000      # ponytail: strided cap on rows the network sees; raise if time allows
VAL_ROWS = 300_000
BATCH = 4096
EVAL_EVERY = 250
LR = 2e-3

# Location key and test-support shrink (unchanged from the parent)
FINE = 0.0125
N_FINE = 128
N_MDT = 64
MDT_BIN = 0.1
SUPPORT_N = 500.0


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


def _fcol(X):
    f = np.asarray(X[:, -1], dtype=np.float64)
    return np.where(np.isfinite(f), f, 1.0)


def _features(X, xs=1.0, ys=1.0):
    """Return (P, Q): real / imaginary parts of the M complex regressors (raw units)."""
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

    f = _fcol(X)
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

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q))


def _invariants(P, Q, f):
    """Rotation-invariant, location-free gate inputs from the RAW regressors (DG columns)."""
    P = P.astype(np.float64)
    Q = Q.astype(np.float64)

    def mag(k):
        return np.hypot(P[:, k], Q[:, k])

    z9, z5, z3, w, za = mag(0), mag(1), mag(2), mag(4), mag(8)
    sgn = np.where(f < 0, -1.0, 1.0)
    den = z9 * w + 1e-6
    cosw = (P[:, 0] * P[:, 4] + Q[:, 0] * Q[:, 4]) / den
    sinw = sgn * (Q[:, 0] * P[:, 4] - P[:, 0] * Q[:, 4]) / den       # Im(z9 conj(W)), hemisphere-signed
    d5 = z5 * z5 + 1e-4
    vort = np.clip((P[:, 13] * P[:, 1] + Q[:, 13] * Q[:, 1]) / d5, -RO_CLIP, RO_CLIP)
    div = np.clip((P[:, 14] * P[:, 1] + Q[:, 14] * Q[:, 1]) / d5, -RO_CLIP, RO_CLIP)
    strain = np.clip(mag(15) / (z5 + 1e-2), 0.0, RO_CLIP)
    q9 = np.clip(mag(16) / (z9 + 1e-6), 0.0, 1.0)
    c9 = np.clip(mag(18) / (z9 + 1e-6), 0.0, 1.0)
    eps = 1e-3
    return _clean(np.column_stack([
        np.log(z9 + eps), np.log(z3 + eps), np.log(w + eps), np.log(za + eps),
        cosw, sinw, vort, div, strain, q9, c9])).astype(np.float32)


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _gkey(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    fb = np.clip(f / FINE, 0, N_FINE - 1).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, N_MDT - 1).astype(np.int64)
    return fb * N_MDT + mb


def _support_scale(keys):
    cnt = np.bincount(keys, minlength=N_FINE * N_MDT).astype(np.float64).reshape(N_FINE, N_MDT)
    pad = np.pad(cnt, 1)
    nb = np.zeros_like(cnt)
    for a in range(3):
        for b in range(3):
            nb += pad[a:a + N_FINE, b:b + N_MDT]
    return np.minimum(1.0, nb.ravel()[keys] / SUPPORT_N)


def _ridge(PA, QA, Y0, W):
    """Weighted complex ridge on scaled regressors. theta = [ar, ai]; u = P.ar - Q.ai, v = Q.ar + P.ai."""
    G = np.zeros((2 * M, 2 * M))
    b = np.zeros(2 * M)
    for i in range(0, len(PA), CHUNK):
        P = PA[i:i + CHUNK].astype(np.float64)
        Q = QA[i:i + CHUNK].astype(np.float64)
        y = Y0[i:i + CHUNK]
        w = W[i:i + CHUNK]
        for c, (A, B) in enumerate(((P, -Q), (Q, P))):
            m = w[:, c] > 0
            if not m.any():
                continue
            D = np.hstack([A[m], B[m]])
            wc = w[m, c].astype(np.float64)
            G += (D * wc[:, None]).T @ D
            b += D.T @ (wc * y[m, c])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    return theta if np.all(np.isfinite(theta)) else None


def _lin(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _band_score(pred, Y, g):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (the harness's flooring)."""
    out = []
    for h in np.unique(g):
        r = g == h
        r2 = []
        for c in range(2):
            m = r & np.isfinite(Y[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c].astype(np.float64)
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[m, c] - y) ** 2).sum()) / st)
        if r2:
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


class _MoE(torch.nn.Module):
    def __init__(self, theta, ysc):
        super().__init__()
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(DG, GATE_HIDDEN), torch.nn.SiLU(), torch.nn.Linear(GATE_HIDDEN, N_EXPERTS))
        torch.nn.init.zeros_(self.gate[2].weight)          # uniform gate at the start
        torch.nn.init.zeros_(self.gate[2].bias)
        a = torch.tensor(theta / ysc, dtype=torch.float32)
        # identical experts would receive identical gradients forever: break the symmetry
        self.ar = torch.nn.Parameter(a[:M].repeat(N_EXPERTS, 1) * (1.0 + 0.1 * torch.randn(N_EXPERTS, M)))
        self.ai = torch.nn.Parameter(a[M:].repeat(N_EXPERTS, 1) * (1.0 + 0.1 * torch.randn(N_EXPERTS, M)))
        self.ysc = float(ysc)

    def forward(self, P, Q, S):
        g = torch.softmax(self.gate(S), dim=-1)
        eu = P @ self.ar.T - Q @ self.ai.T
        ev = Q @ self.ar.T + P @ self.ai.T
        return self.ysc * torch.stack([(g * eu).sum(1), (g * ev).sum(1)], dim=1)


def _moe_predict(model, P, Q, S, dev):
    out = np.zeros((len(P), 2), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(P), 65536):
            p = torch.from_numpy(np.ascontiguousarray(P[i:i + 65536], dtype=np.float32)).to(dev)
            q = torch.from_numpy(np.ascontiguousarray(Q[i:i + 65536], dtype=np.float32)).to(dev)
            s = torch.from_numpy(np.ascontiguousarray(S[i:i + 65536], dtype=np.float32)).to(dev)
            out[i:i + 65536] = model(p, q, s).cpu().numpy()
    return out


def _train_moe(T, val, theta, ysc, dev, seed, max_epochs, deadline):
    """T: CPU tensor [P | Q | S | Y0 | W]. val = (P, Q, S, Y, g). Returns (best score, model) or None."""
    gen = torch.Generator().manual_seed(seed)
    model = _MoE(theta, ysc).to(dev)
    opt = torch.optim.Adam([
        {"params": model.gate.parameters(), "weight_decay": 1e-4},
        {"params": [model.ar, model.ai]}], lr=LR)
    best, state, step, stop = -np.inf, None, 0, False
    nT = len(T)

    def evaluate():
        nonlocal best, state
        sc = _band_score(_moe_predict(model, val[0], val[1], val[2], dev), val[3], val[4])
        if np.isfinite(sc) and sc > best:
            best, state = sc, copy.deepcopy(model.state_dict())
        model.train()

    for _ in range(max(1, int(max_epochs))):
        perm = torch.randperm(nT, generator=gen)
        for s0 in range(0, nT, BATCH):
            if time.time() > deadline:
                stop = True
                break
            xb = T[perm[s0:s0 + BATCH]].to(dev)
            pred = model(xb[:, :M], xb[:, M:2 * M], xb[:, 2 * M:2 * M + DG])
            y, w = xb[:, -4:-2], xb[:, -2:]
            loss = (w * (pred - y) ** 2).sum() / (w.sum() + 1e-9) / (ysc * ysc)
            if not torch.isfinite(loss):
                stop = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % EVAL_EVERY == 0:
                evaluate()
        if stop:
            break
    if step % EVAL_EVERY != 0 and step > 0:
        evaluate()
    if state is None:
        return None
    model.load_state_dict(state)
    return best, model


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if params.get("device", "cpu") == "cuda" and torch.cuda.is_available() else "cpu")

    n = len(X_train)
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    PA = np.zeros((n, M), dtype=np.float32)
    QA = np.zeros((n, M), dtype=np.float32)
    SA = np.zeros((n, DG), dtype=np.float32)
    GA = np.zeros(n, dtype=np.int64)
    proc = np.zeros(n, dtype=bool)
    xs = ys = None
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.55 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        if xs is None:
            # Axis orientation: the 3x3 ssha-gradient velocity must correlate positively with
            # the 3x3 geostrophic anomaly (regressors 12 and 9). Default +1 when undetermined.
            P, Q = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q = _features(Xc, xs, ys)
        else:
            P, Q = _features(Xc, xs, ys)
        j1 = i + len(Xc)
        PA[i:j1] = P
        QA[i:j1] = Q
        SA[i:j1] = _invariants(P, Q, _fcol(Xc))
        GA[i:j1] = _bands(Xc)
        proc[i:j1] = True
    if xs is None:
        xs = ys = 1.0
    rows = int(proc.sum())
    if rows == 0:
        return out
    rate = (time.time() - t0) / rows
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.88 * budget - (1.3 * rate * nt + 5.0)

    # Rotation-preserving scaling: one real scale per complex regressor.
    sc = np.sqrt(((PA.astype(np.float64) ** 2).sum(0) + (QA.astype(np.float64) ** 2).sum(0)) / rows)
    sc = np.where(sc > 0, sc, 1.0).astype(np.float32)
    PA /= sc
    QA /= sc
    s_mu = SA[proc].mean(0)
    s_sd = SA[proc].std(0)
    s_sd = np.where(s_sd > 1e-6, s_sd, 1.0).astype(np.float32)
    SA -= s_mu
    SA /= s_sd
    np.clip(SA, -5.0, 5.0, out=SA)

    # Row weights: 1 / (band target variance * sqrt(band rows)), per component; 0 where invalid.
    Y = np.asarray(Y_train, dtype=np.float32)
    fin = np.isfinite(Y) & proc[:, None]
    Y0 = np.where(fin, Y, 0.0).astype(np.float64)
    W = np.zeros((n, 2), dtype=np.float32)
    for c in range(2):
        m = fin[:, c]
        nb = np.bincount(GA[m], minlength=NG).astype(np.float64)
        sy = np.bincount(GA[m], weights=Y0[m, c], minlength=NG)
        syy = np.bincount(GA[m], weights=Y0[m, c] ** 2, minlength=NG)
        var = syy / np.maximum(nb, 1.0) - (sy / np.maximum(nb, 1.0)) ** 2
        good = (nb >= 50) & (var > 0)
        wb = np.where(good, 1.0 / (np.where(good, var, 1.0) * np.sqrt(np.maximum(nb, 1.0))), 0.0)
        W[:, c] = wb[GA] * m
    pos = W > 0
    if not pos.any():
        return out
    W /= W[pos].mean()
    ysc = float(np.sqrt((W * Y0 ** 2).sum() / W.sum()))
    ysc = ysc if np.isfinite(ysc) and ysc > 0 else 0.1

    theta = _ridge(PA, QA, Y0, W)                     # fallback model: all bands
    if theta is None:
        return out

    model = None
    try:
        nb_rows = np.bincount(GA[proc], minlength=NG)
        elig = [h for h in range(NG) if nb_rows[h] >= N_MIN]
        if len(elig) >= 3 and time.time() < deadline:
            vb = np.zeros(NG, dtype=bool)
            vb[elig[1::3]] = True
            isval = vb[GA] & proc
            Wf = W.copy()
            Wf[isval] = 0.0
            theta_fit = _ridge(PA, QA, Y0, Wf)
            vidx = np.nonzero(isval)[0]
            vidx = vidx[::max(1, len(vidx) // VAL_ROWS)]
            tidx = np.nonzero((Wf > 0).any(1))[0]
            tidx = tidx[::max(1, len(tidx) // TRAIN_ROWS)]
            if theta_fit is not None and len(vidx) >= 200 and len(tidx) >= 5000:
                val = (PA[vidx], QA[vidx], SA[vidx], Y[vidx], GA[vidx])
                ridge_sc = _band_score(_lin(val[0].astype(np.float64), val[1].astype(np.float64), theta_fit),
                                       val[3], val[4])
                T = torch.from_numpy(np.hstack([
                    PA[tidx], QA[tidx], SA[tidx], Y0[tidx].astype(np.float32), Wf[tidx]]))
                res = _train_moe(T, val, theta_fit, ysc, dev, seed, params.get("max_epochs", 10), deadline)
                del T
                # ponytail: the admitted mixture is the one fitted without the validation bands;
                # refit on all bands for a fixed step count if this direction pays off.
                if res is not None and np.isfinite(ridge_sc) and res[0] > ridge_sc + MIN_GAIN:
                    model = res[1]
    except Exception:
        model = None                                   # any failure: all-band ridge
    del PA, QA, SA, GA, W, Y0

    keyt = np.zeros(nt, dtype=np.int64)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        keyt[i:i + len(Xc)] = _gkey(Xc)
        pred = None
        if model is not None:
            try:
                S = np.clip((_invariants(P, Q, _fcol(Xc)) - s_mu) / s_sd, -5.0, 5.0)
                pred = _moe_predict(model, P / sc, Q / sc, S, dev)
                if not np.all(np.isfinite(pred)):
                    pred = None
            except Exception:
                pred = None
        if pred is None:
            pred = _lin(P / sc, Q / sc, theta)
        out[i:i + len(Xc)] = pred.astype(np.float32)

    # Test-support shrink (ungated): thinly sampled patches of coast are pulled toward zero.
    if nt > 0:
        try:
            s = _support_scale(keyt)
            if np.all(np.isfinite(s)):
                out *= s[:, None].astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
