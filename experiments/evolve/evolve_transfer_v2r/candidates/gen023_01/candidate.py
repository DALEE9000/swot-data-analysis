"""SWOTxAI evolve candidate (wildcard): rotation-equivariant gated mixture of experts (2026-12-04).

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

THIS CANDIDATE. The 22 row-wise complex regressors z_k of the steerable ridge lineage are kept
(multi-scale geostrophic means, wind and Ekman-scaled wind, geostrophic anomaly, ssha-gradient
geostrophy, velocity-gradient tensor terms, coherence terms, mean-current anisotropy terms).
The predictive core is new:

    u + i v = sum_k c_k(s) z_k,     c_k(s) = sum_e g_e(s) a_ek,     g = softmax(MLP(s))

s holds ten ROTATION-INVARIANT regime scalars (log geostrophic speed, log wind speed, 9x9
coherence, 9x9 coverage, cos and sin of the wind-to-current angle, vort/f, strain/f, anomaly
fraction, div/f). Latitude, f and mdt are NOT gate inputs, so the gate cannot key on location.
Each of the N_EXP experts is a full complex coefficient vector (gain + veering per regressor);
the output stays rotation-equivariant because the gate only sees invariants.

Training: closed-form ridge first (per-band Gram matrices, mode and ridge chosen on held-out
latitude-band blocks). All experts start at that ridge solution plus small noise and are weakly
anchored to it; Adam on a row subsample, early stopping on the floored band-mean R2 of the
held-out bands. The gated model is used only if it beats the ridge on the held-out bands by
MIN_GAIN; otherwise the ridge refit on all rows is returned.
"""
import copy
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
GEO_CAP = 1.5
F_MIN = 0.2
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)
INV_DXF = 1.0 / (2000.0 * 1e-4)
RO_CLIP = 3.0
DIR_EPS = 0.02
CHUNK = 200_000

M = 22                      # complex regressors
NS = 10                     # rotation-invariant regime scalars (gate inputs)
BIN = 0.05                  # latitude band width in f_1e4 units
NG = 32
N_MIN = 2000
RIDGES = (1e-3, 3e-2, 3e-1)
MODES = ("pooled", "balanced")
MIN_GAIN = 0.002

N_EXP = 4                   # experts
HID = 32                    # gate hidden width
NOISE = 0.05                # symmetry-breaking noise on the experts (relative to mean |theta|)
ANCHOR = 1e-3               # pull of the experts toward the ridge solution
LR = 2e-3
BATCH = 16384
TRAIN_ROWS = 2_000_000
VAL_ROWS = 400_000
PATIENCE = 4
MAX_EPOCHS = 40
W_CLIP = 20.0               # cap on a row's relative loss weight
S_CLIP = 5.0
OUT_CLIP = 3.0              # m/s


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
    """Return (P, Q, S): real / imaginary parts of the M complex regressors and the NS
    rotation-invariant regime scalars."""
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
    sgn = np.where(f < 0, -1.0, 1.0)
    fs = sgn * np.maximum(np.abs(f), F_MIN)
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
    q9, cnt9 = _coherence(gu, gv, e2, okf, 9)
    q5, _ = _coherence(gu, gv, e2, okf, 5)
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

    # Regime scalars: all invariant under a rotation of the velocity axes; none encodes location.
    z9u, z9v = P[0], Q[0]
    a9 = np.hypot(z9u, z9v)
    den = sp * a9 + 1e-6
    S = [np.log(a9 + 0.01), np.log(sp + 0.5), q9, c9,
         (cu * z9u + cv * z9v) / den, sgn * (cu * z9v - cv * z9u) / den,
         vort, np.hypot(sr, si), np.minimum(np.hypot(Pa[0], Qa[0]) / (a9 + 0.02), 3.0), div]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q)), _clean(np.column_stack(S))


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


# ------------------------------------------------------------------------------ complex ridge

def _accumulate(P, Q, g, Y, St):
    for h in np.unique(g):
        r = g == h
        Ph, Qh, Yh = P[r], Q[r], Y[r]
        # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
        for c, (A, B) in enumerate(((Ph, -Qh), (Qh, Ph))):
            m = np.isfinite(Yh[:, c])
            if not m.any():
                continue
            D = np.hstack([A[m], B[m]])
            y = Yh[m, c]
            St["G"][h, c] += D.T @ D
            St["b"][h, c] += D.T @ y
            St["n"][h, c] += m.sum()
            St["sy"][h, c] += y.sum()
            St["syy"][h, c] += (y * y).sum()


def _solve(St, W, lam):
    G = np.einsum("gc,gcij->ij", W, St["G"])
    b = np.einsum("gc,gci->i", W, St["b"])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += lam * dg + 1e-12 * dg.max()
    sol = np.linalg.lstsq(G, b, rcond=None)[0]
    return sol if np.all(np.isfinite(sol)) else None


def _predict(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _weights(St, sst, mode):
    has = St["n"] > 0
    if mode == "pooled":
        return has.astype(np.float64)
    good = has & (sst > 0)
    return np.where(good, np.minimum(1.0, St["n"] / N_MIN) / np.where(good, sst, 1.0), 0.0)


def _band_score(pred, Y, g):
    """Mean over latitude bands of mean(R2_u, R2_v), each band floored at -1 (as the harness
    floors each region)."""
    scores = []
    for h in np.unique(g):
        r = g == h
        r2 = []
        for c in range(2):
            y = Y[r, c]
            m = np.isfinite(y)
            if m.sum() < 50:
                continue
            y = y[m].astype(np.float64)
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[r, c][m] - y) ** 2).sum()) / st)
        if r2:
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if scores else -np.inf


# ---------------------------------------------------------------- gated mixture of experts

class _MoE(torch.nn.Module):
    """c(s) = softmax(gate(s)) @ A, A = (N_EXP, 2M) real/imag expert coefficients."""

    def __init__(self, theta, noise=NOISE):
        super().__init__()
        self.gate = torch.nn.Sequential(torch.nn.Linear(NS, HID), torch.nn.Tanh(), torch.nn.Linear(HID, N_EXP))
        t = torch.as_tensor(np.asarray(theta), dtype=torch.float32)
        self.register_buffer("t0", t.repeat(N_EXP, 1))
        self.A = torch.nn.Parameter(self.t0 + noise * t.abs().mean() * torch.randn(N_EXP, 2 * M))

    def forward(self, p, q, s):
        c = torch.softmax(self.gate(s), dim=1) @ self.A
        cr, ci = c[:, :M], c[:, M:]
        return torch.stack([(p * cr - q * ci).sum(1), (q * cr + p * ci).sum(1)], dim=1)

    def anchor(self):
        return ((self.A - self.t0) ** 2).sum() / (self.t0 ** 2).sum().clamp_min(1e-12)


def _moe_predict(net, P, Q, S, dev):
    out = np.zeros((len(P), 2), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(P), CHUNK):
            a = [torch.from_numpy(np.ascontiguousarray(x[i:i + CHUNK], dtype=np.float32)).to(dev) for x in (P, Q, S)]
            out[i:i + CHUNK] = net(*a).cpu().numpy()
    return out


def _fit_moe(tr, va, theta, seed, dev, max_epochs, deadline):
    """tr = (P, Q, S, Y, W) float32 arrays (Y NaN-free, W the row loss weights);
    va = (P, Q, S, Y, bands). Returns (net at its best held-out epoch, best score)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = _MoE(theta).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    tens = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for x in tr]
    n = len(tens[0])
    best, state, bad = -np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for s0 in range(0, n, BATCH):
            if time.time() > deadline:
                break
            b = perm[s0:s0 + BATCH]
            p, q, s, y, w = [t[b].to(dev) for t in tens]
            loss = (w * (net(p, q, s) - y) ** 2).mean() + ANCHOR * net.anchor()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        score = _band_score(_moe_predict(net, va[0], va[1], va[2], dev), va[3], va[4])
        if np.isfinite(score) and score > best + 1e-5:
            best, state, bad = score, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
        if bad >= PATIENCE or time.time() > deadline:
            break
    if state is None:
        return None, -np.inf
    net.load_state_dict(state)
    return net, best


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available() else "cpu")
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    if n == 0 or nt == 0:
        return out

    # Pass 1: features of every training row (float32, kept on CPU).
    PA = np.zeros((n, M), dtype=np.float32)
    QA = np.zeros((n, M), dtype=np.float32)
    SA = np.zeros((n, NS), dtype=np.float32)
    GA = np.zeros(n, dtype=np.int64)
    WA = np.zeros(n, dtype=bool)
    ss, s1, s2 = np.zeros(M), np.zeros(NS), np.zeros(NS)
    done = []
    xs = ys = None
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:       # interleaved: an early stop still spans the record
        if time.time() - t0 > 0.50 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        if xs is None:
            # Axis orientation: ssha-gradient velocity must correlate with the geostrophic anomaly.
            P, Q, S = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q, S = _features(Xc, xs, ys)
        else:
            P, Q, S = _features(Xc, xs, ys)
        j1 = i + len(Xc)
        PA[i:j1], QA[i:j1], SA[i:j1] = P, Q, S
        GA[i:j1] = _bands(Xc)
        WA[i:j1] = True
        ss += (P * P + Q * Q).sum(0)
        s1 += S.sum(0)
        s2 += (S * S).sum(0)
        done.append(i)
    if not done:
        return out
    rows = float(WA.sum())
    rate = (time.time() - t0) / rows
    deadline = t0 + 0.90 * budget - (1.3 * rate * nt + 5.0)

    # Rotation-invariant scaling: one real scale per complex regressor; standardised scalars.
    sc = np.sqrt(ss / rows)
    sc[~(sc > 0)] = 1.0
    mu = s1 / rows
    sd = np.sqrt(np.maximum(s2 / rows - mu * mu, 0.0))
    sd[~(sd > 1e-6)] = 1.0
    sc32, mu32, sd32 = sc.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)
    St = {"G": np.zeros((NG, 2, 2 * M, 2 * M)), "b": np.zeros((NG, 2, 2 * M)), "n": np.zeros((NG, 2)),
          "sy": np.zeros((NG, 2)), "syy": np.zeros((NG, 2))}
    for i in done:
        j1 = min(i + CHUNK, n)
        PA[i:j1] /= sc32
        QA[i:j1] /= sc32
        SA[i:j1] = np.clip((SA[i:j1] - mu32) / sd32, -S_CLIP, S_CLIP)
        _accumulate(PA[i:j1].astype(np.float64), QA[i:j1].astype(np.float64), GA[i:j1],
                    np.asarray(Y_train[i:j1], dtype=np.float64), St)
    sst = St["syy"] - St["sy"] ** 2 / np.maximum(St["n"], 1.0)

    # Held-out latitude-band blocks (pairs of adjacent populated bands, every third pair).
    folds = [h for h in range(NG) if St["n"][h].sum() >= N_MIN]
    valb = [h for p, h in enumerate(folds) if (p // 2) % 3 == 1]
    mode, lam = MODES[0], RIDGES[1]
    net = None
    try:
        if len(folds) >= 4 and valb and time.time() < deadline:
            idx = np.flatnonzero(WA)
            isval = np.isin(GA[idx], valb)
            vi, ti = idx[isval], idx[~isval]
            if len(vi) > VAL_ROWS:
                vi = np.sort(rng.choice(vi, VAL_ROWS, replace=False))
            if len(ti) > TRAIN_ROWS:
                ti = np.sort(rng.choice(ti, TRAIN_ROWS, replace=False))
            del idx, isval
            Pv, Qv, Sv, gv = PA[vi], QA[vi], SA[vi], GA[vi]
            Yv = np.asarray(Y_train[vi], dtype=np.float32)
            Pv64, Qv64 = Pv.astype(np.float64), Qv.astype(np.float64)
            best, theta_tr = -np.inf, None
            for md in MODES:
                for lm in RIDGES:
                    W = _weights(St, sst, md)
                    W[valb] = 0.0
                    th = _solve(St, W, lm) if W.sum() > 0 else None
                    if th is None:
                        continue
                    sc_r = _band_score(_predict(Pv64, Qv64, th), Yv, gv)
                    if sc_r > best + 1e-9:
                        best, theta_tr, mode, lam = sc_r, th, md, lm
            del Pv64, Qv64
            if theta_tr is not None and time.time() < deadline and len(ti) >= 10 * BATCH // 10:
                Yt = np.asarray(Y_train[ti], dtype=np.float32)
                Wt = (_weights(St, sst, mode)[GA[ti]] * np.isfinite(Yt)).astype(np.float64)
                Yt = np.nan_to_num(Yt, nan=0.0, posinf=0.0, neginf=0.0)
                if Wt.sum() > 0:
                    Wt = np.minimum(Wt / Wt[Wt > 0].mean(), W_CLIP)
                    vy = float((Wt * Yt.astype(np.float64) ** 2).sum() / Wt.sum())
                    Wt = (Wt / max(vy, 1e-8)).astype(np.float32)        # loss of order 1
                    epochs = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
                    cand, sc_m = _fit_moe((PA[ti], QA[ti], SA[ti], Yt, Wt), (Pv, Qv, Sv, Yv, gv),
                                          theta_tr, seed, dev, epochs, deadline)
                    if cand is not None and sc_m > best + MIN_GAIN:
                        net = cand                      # the gate earned its place on unseen bands
    except Exception:
        net = None                                      # any failure: plain ridge
    theta = _solve(St, _weights(St, sst, mode), lam)
    if theta is None:
        theta = _solve(St, _weights(St, sst, MODES[0]), RIDGES[1])
    del PA, QA, SA, GA, WA
    if theta is None and net is None:
        return out

    for i in range(0, nt, CHUNK):
        P, Q, S = _features(X_test[i:i + CHUNK], xs, ys)
        P, Q = P / sc, Q / sc
        pred = None
        if net is not None:
            try:
                pred = _moe_predict(net, P, Q, np.clip((S - mu) / sd, -S_CLIP, S_CLIP), dev)
            except Exception:
                pred = None
        if pred is None or not np.all(np.isfinite(pred)):
            pred = _predict(P, Q, theta) if theta is not None else np.zeros((len(P), 2))
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -OUT_CLIP, OUT_CLIP)


def _demo():
    """Self-checks: noise-free experts reproduce the ridge; the band score of a perfect
    prediction is 1 and of a zero prediction is at most 0."""
    r = np.random.default_rng(0)
    P = r.normal(size=(200, M)).astype(np.float32)
    Q = r.normal(size=(200, M)).astype(np.float32)
    S = r.normal(size=(200, NS)).astype(np.float32)
    theta = r.normal(size=2 * M)
    a = _moe_predict(_MoE(theta, noise=0.0), P, Q, S, torch.device("cpu"))
    assert np.allclose(a, _predict(P.astype(np.float64), Q.astype(np.float64), theta), atol=1e-3)
    Y = r.normal(size=(200, 2)).astype(np.float32)
    g = np.repeat([3, 7], 100)
    assert abs(_band_score(Y.astype(np.float64), Y, g) - 1.0) < 1e-9
    assert _band_score(np.zeros((200, 2)), Y, g) <= 0.0


if __name__ == "__main__":
    _demo()
    print("ok")
