"""SWOTxAI evolve candidate (wildcard): varying-coefficient gain-field network on a complex ridge (2026-12-04).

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

THIS CANDIDATE. A complex ridge (closed form, band weighting and ridge chosen by leave-one-
latitude-band-out)

    u + i v = sum_k a_k z_k,     a_k complex (gain + veering angle)

over 8 rotation-equivariant regressors:

    0-3 : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5 : 10 m wind W and |W| W
    6   : Ekman-scaled wind W / sqrt(|f|)
    7   : geostrophic anomaly averaged over 9x9 (capped)

plus a GAIN-FIELD NETWORK: a small multilayer perceptron maps 14 rotation-INVARIANT scalars s
(|f|, wind speed, |z9|, |z3|, anomaly speed, 9x9 coherence, 9x9 coverage, cos/sin of the
wind-to-current angle, cos/sin of the anomaly-to-current angle, vorticity/f, divergence/f,
strain/f) to a bounded complex correction of every coefficient:

    u + i v = sum_k (a_k + alpha * delta_k(s)) z_k,    delta = DMAX tanh(MLP(s)).

The output layer is zero-initialised (training starts at the ridge). The network never sees
mdt or raw stencil values, so it can modulate gain and veering by flow regime but cannot key
on location. Every third populated latitude band is held out: the network is trained on the
other bands, the best epoch and the blend alpha are chosen on the held-out bands (mean over
bands of mean(R2_u, R2_v), floored at -1), and the correction is dropped unless it gains
MIN_GAIN there. The final prediction uses the ridge fitted on ALL bands plus the correction.

The parent's test-support shrink (thin test patches pulled toward zero) is kept unchanged.
"""
import copy
import math
import time

import torch
import torch.nn as nn
import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
INV_DXF = 1.0 / (2000.0 * 1e-4)       # (m/s per cell) / f_1e4 -> gradient / f, dimensionless
RO_CLIP = 3.0               # clip on vort/f, div/f, strain/f
CHUNK = 200_000

KZ = 8                      # complex regressors
NS = 14                     # invariant scalars fed to the gain network

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands
N_MIN = 2000                # rows below which a band is down-weighted and not used as a fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")
MIN_GAIN = 0.002            # held-out-band gain the network must show to be used

# Gain network
HIDDEN = 64
DMAX = 1.0                  # bound on each real / imaginary coefficient correction
BATCH = 16384
EPOCHS = 10
LR = 2e-3
S_CLIP = 3.0                # clip on standardised invariants (no extrapolation on a new coast)
VAL_ROWS = 600_000
ALPHAS = (0.25, 0.5, 0.75, 1.0)

# Test-support shrink (ungated), location key = fine latitude bin x mdt bin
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


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _multiscale(X, name_u, name_v, windows):
    """Capped window means of a vector field, widest first; also the zero-filled field and mask."""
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


def _grad(v, okf, w):
    """Least-squares plane slope (per grid cell) of the zero-filled field v over window w."""
    m = MASK[w]
    cnt = okf @ m
    mean = (v @ m) / np.maximum(cnt, 1.0)
    norm = 0.5 * (okf @ (R2 * m))
    good = (cnt >= 3) & (norm > 0)
    inv = np.where(good, 1.0 / np.where(good, norm, 1.0), 0.0)
    gx = (v @ (DX * m) - mean * (okf @ (DX * m))) * inv
    gy = (v @ (DY * m) - mean * (okf @ (DY * m))) * inv
    return gx, gy


def _features(X):
    """Return (P, Q, S): real / imaginary parts of the KZ complex regressors (float32) and the
    NS rotation-invariant scalars (float32)."""
    P, Q, gu, gv, okf = _multiscale(X, "ugos_filtered", "vgos_filtered", WINDOWS)

    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = _clean(np.where(wok[:, c], wu[:, c], mwu))
    cv = _clean(np.where(wok[:, c], wv[:, c], mwv))
    sp = np.hypot(cu, cv)

    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    fs = np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)
    e = 1.0 / np.sqrt(np.abs(fs))

    Pa, Qa, _, _, _ = _multiscale(X, "ugosa_filtered", "vgosa_filtered", (9,))
    au, av = Pa[0], Qa[0]

    # 9x9 coherence (Wiener factor of the window mean) and coverage
    m9 = MASK[9]
    cnt9 = okf @ m9
    d9 = np.maximum(cnt9, 1.0)
    mu, mv = (gu @ m9) / d9, (gv @ m9) / d9
    m2 = mu * mu + mv * mv
    var = np.maximum(((gu * gu + gv * gv) @ m9) / d9 - m2, 0.0)
    q9 = np.clip(np.where(cnt9 >= 3, m2 / (m2 + var + 1e-8), 0.0), 0.0, 1.0)
    c9 = cnt9 / float(NC)

    # velocity-gradient tensor over 5x5, scaled by 1/f
    ux, uy = _grad(gu, okf, 5)
    vx, vy = _grad(gv, okf, 5)
    k = INV_DXF / fs
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    strain = np.clip(np.hypot(ux - vy, vx + uy) * np.abs(k), 0.0, RO_CLIP)

    zu, zv = P[0], Q[0]
    g9 = np.hypot(zu, zv)
    g3 = np.hypot(P[2], Q[2])
    a9 = np.hypot(au, av)
    # conj(z9) W and conj(z9) za: rotation-invariant relative angles (damped at small speeds)
    dw = g9 * sp + 0.05
    cw, sw = (zu * cu + zv * cv) / dw, (zu * cv - zv * cu) / dw
    da = g9 * a9 + 1e-3
    ca, sa = (zu * au + zv * av) / da, (zu * av - zv * au) / da

    Zp = np.column_stack(P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, au])
    Zq = np.column_stack(Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, av])
    S = np.column_stack([np.abs(fs), sp * 0.1, g9, g3, a9, q9, c9, cw, sw, ca, sa, vort, div, strain])
    return _clean(Zp).astype(np.float32), _clean(Zq).astype(np.float32), _clean(S).astype(np.float32)


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _gkey(X):
    """Location key: fine latitude bin x mdt bin (mdt is a grouping key only)."""
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    fb = np.clip(f / FINE, 0, N_FINE - 1).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, N_MDT - 1).astype(np.int64)
    return fb * N_MDT + mb


def _support_scale(keys):
    """Per row, min(1, n / SUPPORT_N), n = test rows in the 3x3 neighbourhood of the row's key."""
    cnt = np.bincount(keys, minlength=N_FINE * N_MDT).astype(np.float64).reshape(N_FINE, N_MDT)
    pad = np.pad(cnt, 1)
    nb = np.zeros_like(cnt)
    for a in range(3):
        for b in range(3):
            nb += pad[a:a + N_FINE, b:b + N_MDT]
    return np.minimum(1.0, nb.ravel()[keys] / SUPPORT_N)


# ----------------------------------------------------------------------------- complex ridge

def _accumulate(P, Q, g, Y, S):
    """Add one chunk to the per-band, per-component sufficient statistics S."""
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
            S["G"][h, c] += D.T @ D
            S["b"][h, c] += D.T @ y
            S["n"][h, c] += m.sum()
            S["sy"][h, c] += y.sum()
            S["syy"][h, c] += (y * y).sum()


def _solve(S, W, lam):
    G = np.einsum("gc,gcij->ij", W, S["G"])
    b = np.einsum("gc,gci->i", W, S["b"])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += lam * dg + 1e-12 * dg.max()
    sol = np.linalg.lstsq(G, b, rcond=None)[0]
    return sol if np.all(np.isfinite(sol)) else None


def _predict(P, Q, theta):
    ar, ai = theta[:KZ], theta[KZ:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _weights(S, sst, mode):
    has = S["n"] > 0
    if mode == "pooled":
        return has.astype(np.float64)
    good = has & (sst > 0)
    return np.where(good, np.minimum(1.0, S["n"] / N_MIN) / np.where(good, sst, 1.0), 0.0)


def _select(S, sst, folds, deadline):
    """Leave-one-band-out choice of (mode, ridge)."""
    best = (-np.inf, MODES[0], 1e-3)
    if len(folds) < 3:
        return best[1], best[2]
    for mode in MODES:
        W = _weights(S, sst, mode)
        for lam in RIDGES:
            if time.time() > deadline:
                return best[1], best[2]
            scores = []
            for h in folds:
                W2 = W.copy()
                W2[h] = 0.0
                if W2.sum() <= 0:
                    continue
                theta = _solve(S, W2, lam)
                if theta is None:
                    continue
                r2 = []
                for c in range(2):
                    if S["n"][h, c] < 50 or sst[h, c] <= 0:
                        continue
                    sse = S["syy"][h, c] - 2.0 * theta @ S["b"][h, c] + theta @ S["G"][h, c] @ theta
                    r2.append(1.0 - sse / sst[h, c])
                if r2:
                    scores.append(max(float(np.mean(r2)), -1.0))
            if len(scores) >= 3 and np.mean(scores) > best[0] + 1e-9:
                best = (float(np.mean(scores)), mode, lam)
    return best[1], best[2]


# ------------------------------------------------------------------------- gain-field network

class Gain(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NS, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
                                 nn.Linear(HIDDEN, 2 * KZ))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))

    def forward(self, P, Q, S):
        """Correction (du, dv) = sum_k delta_k(s) z_k, delta complex and bounded."""
        s = torch.clamp((S - self.mu) / self.sd, -S_CLIP, S_CLIP)
        d = DMAX * torch.tanh(self.net(s))
        dr, di = d[:, :KZ], d[:, KZ:]
        return torch.stack([(P * dr - Q * di).sum(1), (Q * dr + P * di).sum(1)], 1)


def _delta_np(model, P, Q, S, dev):
    out = np.zeros((len(P), 2), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(P), CHUNK):
            d = model(torch.from_numpy(P[i:i + CHUNK]).to(dev), torch.from_numpy(Q[i:i + CHUNK]).to(dev),
                      torch.from_numpy(S[i:i + CHUNK]).to(dev))
            out[i:i + CHUNK] = d.double().cpu().numpy()
    return _clean(out)


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1."""
    sc = []
    for h in bands:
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
            sc.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(sc)) if sc else -np.inf


def _fit_gain(PA, QA, SA, Y, GA, tr, vi, theta_a, W, val_bands, params, deadline, dev):
    """Train the gain network on the non-validation bands; returns (model, alpha) or None."""
    seed = int(params.get("seed", 0))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    sub = tr[::max(1, len(tr) // 500_000)]
    mu = SA[sub].mean(0)
    sd = np.maximum(SA[sub].std(0), 1e-6)
    model = Gain(mu, sd).to(dev)
    theta_t = torch.tensor(theta_a, dtype=torch.float32, device=dev)
    ar, ai = theta_t[:KZ], theta_t[KZ:]
    Wt = torch.tensor(W / max(float(W.max()), 1e-30), dtype=torch.float32, device=dev)
    tP, tQ, tS, tY, tG = (torch.from_numpy(a) for a in (PA, QA, SA, Y, GA))
    tr_t = torch.from_numpy(tr)

    n_ep = max(1, min(int(params.get("max_epochs", EPOCHS)), EPOCHS))
    opt = torch.optim.AdamW(model.net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_ep * math.ceil(len(tr) / BATCH))

    Pv, Qv, Sv, Yv, gv = PA[vi], QA[vi], SA[vi], Y[vi], GA[vi]
    base_v = _predict(Pv.astype(np.float64), Qv.astype(np.float64), theta_a)
    s0 = _band_score(base_v, Yv, gv, val_bands)
    if not np.isfinite(s0):
        return None
    best_sc, best_state, best_dv = s0, None, None
    stop = False
    for _ in range(n_ep):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), generator=gen)]
        for i in range(0, len(perm), BATCH):
            if time.time() > deadline:
                stop = True
                break
            idx = perm[i:i + BATCH]
            pb, qb, sb = tP[idx].to(dev), tQ[idx].to(dev), tS[idx].to(dev)
            yb, wb = tY[idx].to(dev), Wt[tG[idx].to(dev)]
            base = torch.stack([pb @ ar - qb @ ai, qb @ ar + pb @ ai], 1)
            pred = base + model(pb, qb, sb)
            m = torch.isfinite(yb)
            wm = wb * m
            loss = (((pred - torch.where(m, yb, torch.zeros_like(yb))) ** 2) * wm).sum() / wm.sum().clamp_min(1e-12)
            if not torch.isfinite(loss):
                stop = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.net.parameters(), 5.0)
            opt.step()
            sched.step()
        dv = _delta_np(model, Pv, Qv, Sv, dev)
        sc = _band_score(base_v + dv, Yv, gv, val_bands)
        if sc > best_sc + 1e-9:
            best_sc, best_state, best_dv = sc, copy.deepcopy(model.state_dict()), dv
        if stop:
            break
    if best_state is None:
        return None
    model.load_state_dict(best_state)
    sc, alpha = max((_band_score(base_v + a * best_dv, Yv, gv, val_bands), a) for a in ALPHAS)
    if sc < s0 + MIN_GAIN:
        return None
    model.eval()
    return model, float(alpha)


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = params.get("device", "cpu")
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"

    n = len(X_train)
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)
    S = {
        "G": np.zeros((NG, 2, 2 * KZ, 2 * KZ)),
        "b": np.zeros((NG, 2, 2 * KZ)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    PA = np.zeros((n, KZ), dtype=np.float32)
    QA = np.zeros((n, KZ), dtype=np.float32)
    SA = np.zeros((n, NS), dtype=np.float32)
    GA = np.zeros(n, dtype=np.int64)
    filled = np.zeros(n, dtype=bool)
    Y = np.array(Y_train, dtype=np.float32)
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.5 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        j1 = i + len(Xc)
        P, Q, Sc = _features(Xc)
        g = _bands(Xc)
        PA[i:j1], QA[i:j1], SA[i:j1], GA[i:j1] = P, Q, Sc, g
        filled[i:j1] = True
        _accumulate(P.astype(np.float64), Q.astype(np.float64), g, Y[i:j1].astype(np.float64), S)
    rows = int(filled.sum())
    if rows == 0:
        return out
    rate = (time.time() - t0) / rows
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.90 * budget - (1.3 * rate * nt + 5.0)

    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    mode, lam = _select(S, sst, folds, deadline)
    W = _weights(S, sst, mode)
    theta = _solve(S, W, lam)
    if theta is None:
        mode, lam = MODES[0], 1e-3
        W = _weights(S, sst, mode)
        theta = _solve(S, W, lam)
    if theta is None:
        return out

    gain = None           # (model, alpha)
    try:
        val_bands = folds[1::3]
        if len(val_bands) >= 2 and len(folds) - len(val_bands) >= 2 and time.time() < deadline:
            W2 = W.copy()
            W2[val_bands] = 0.0
            theta_a = _solve(S, W2, lam)
            idx = np.nonzero(filled)[0]
            isval = np.isin(GA[idx], val_bands)
            tr, vi = idx[~isval], idx[isval]
            vi = vi[::max(1, len(vi) // VAL_ROWS)]
            if theta_a is not None and len(tr) >= 10_000 and len(vi) >= 1000:
                gain = _fit_gain(PA, QA, SA, Y, GA, tr, vi, theta_a, W2, val_bands, params, deadline, dev)
    except Exception:
        gain = None                                               # any failure: plain ridge
    del PA, QA, SA, GA, Y

    keyt = np.zeros(nt, dtype=np.int64)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q, Sc = _features(Xc)
        pred = _predict(P.astype(np.float64), Q.astype(np.float64), theta)
        if gain is not None:
            try:
                pred = pred + gain[1] * _delta_np(gain[0], P, Q, Sc, dev)
            except Exception:
                pass
        out[i:i + len(Xc)] = pred.astype(np.float32)
        keyt[i:i + len(Xc)] = _gkey(Xc)

    # Test-support shrink (ungated): thinly sampled patches of coast are pulled toward zero.
    if nt > 0:
        try:
            s = _support_scale(keyt)
            if np.all(np.isfinite(s)):
                out *= s[:, None].astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
