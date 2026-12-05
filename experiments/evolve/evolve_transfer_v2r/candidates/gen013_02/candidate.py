"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of complex-gain experts (2026-12-03).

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
(centre at index 40), followed by ONE extra column, f_1e4.

THIS CANDIDATE. u + i v = sum_k a_k(s) z_k.
  z_k (M = 10 complex, rotation-equivariant regressors): capped total geostrophic velocity
      averaged over 9x9, 5x5, 3x3, 1x1; wind W, |W| W, W / sqrt|f|, |W| W / sqrt|f|;
      geostrophic anomaly averaged over 9x9 and 3x3.
  s (13 rotation-invariant scalars, no mdt, no latitude): log speeds of the 9x9 and 1x1 flow,
      log wind speed, coherence of the 9x9 and 5x5 windows, 9x9 coverage, cos / sin of the
      wind-to-current angle (sin signed by hemisphere), log anomaly speed, cos / sin of the
      anomaly-to-total angle, small-scale shear ratio, centre-cell validity.
  a_k(s) = softmax(MLP(s)) @ A, A = N_EXP expert complex gain vectors, all initialised at the
      weighted complex ridge solution (the gate's last layer starts at zero).
Row weights are 1 / (band variance x sqrt(band rows)) per latitude band and component, a
tempered version of the per-region R2 the harness averages.
Phase A: hold out every third populated latitude band, train, and pick (steps, alpha) for the
blend ridge + alpha (mixture - ridge); alpha = 0 (pure ridge) unless the held-out-band score
improves by MIN_GAIN. Phase B: refit on all rows for the chosen number of steps.
"""
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)
ANOM_WINDOWS = (9, 3)
GEO_CAP = 1.5
F_MIN = 0.2
CHUNK = 200_000
M = 10                  # complex regressors
DS = 13                 # invariant gate inputs
NX = 2 * M + DS         # model input columns; then Y (2) and W (2)
N_EXP = 4
HID = 32
BIN = 0.05
NG = 32
N_MIN = 2000
RIDGE = 1e-2
MIN_GAIN = 0.002
ALPHAS = (0.25, 0.5, 0.75, 1.0)
BATCH = 8192
LR = 1e-3
EVAL = 250
PATIENCE = 8
VAL_ROWS = 400_000
S_CLIP = 5.0


def _window_idx(w):
    h, c = w // 2, K // 2
    return np.array([r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)])


WIN_IDX = {w: _window_idx(w) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _cap(a, b):
    s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(a, b), 1e-9))
    return a * s, b * s


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _means(X, name_u, name_v, windows):
    """Capped window means (widest first, narrower windows fall back on the wider one), plus
    the coherence factor of each window, the coverage of the widest, and the validity mask."""
    gu, gv = _block(X, name_u), _block(X, name_v)
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    P, Q, coh = [], [], []
    pu = np.zeros(len(X))
    pv = np.zeros(len(X))
    cover = None
    for w in windows:
        idx = WIN_IDX[w]
        cnt = ok[:, idx].sum(1)
        d = np.maximum(cnt, 1)
        have = cnt > 0
        mu = np.where(have, gu[:, idx].sum(1) / d, pu)
        mv = np.where(have, gv[:, idx].sum(1) / d, pv)
        pu, pv = mu, mv
        a, b = _cap(mu, mv)
        P.append(a)
        Q.append(b)
        m2 = mu * mu + mv * mv
        var = np.maximum((gu[:, idx] ** 2 + gv[:, idx] ** 2).sum(1) / d - m2, 0.0)
        coh.append(np.where(cnt >= 3, m2 / (m2 + var + 1e-8), 0.0))
        if cover is None:
            cover = cnt / float(len(idx))
    return P, Q, coh, cover, ok


def _features(X):
    """Return (Z, S): Z = [P | Q] real / imaginary parts of the M regressors, S = invariants."""
    P, Q, coh, c9, ok = _means(X, "ugos_filtered", "vgos_filtered", WINDOWS)
    Pa, Qa, _, _, _ = _means(X, "ugosa_filtered", "vgosa_filtered", ANOM_WINDOWS)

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
    e = 1.0 / np.sqrt(np.maximum(np.abs(f), F_MIN))

    sp9 = np.hypot(P[0], Q[0])
    sp1 = np.hypot(P[3], Q[3])
    spa = np.hypot(Pa[0], Qa[0])
    dw = (sp9 + 0.01) * (sp + 0.1)
    da = (sp9 + 0.01) * (spa + 0.01)
    S = [
        np.log(sp9 + 0.01), np.log(sp1 + 0.01), np.log(sp + 0.5),
        coh[0], coh[1], c9,
        (P[0] * cu + Q[0] * cv) / dw, sgn * (Q[0] * cu - P[0] * cv) / dw,
        np.log(spa + 0.01),
        (P[0] * Pa[0] + Q[0] * Qa[0]) / da, sgn * (Q[0] * Pa[0] - P[0] * Qa[0]) / da,
        np.clip(np.hypot(P[2] - P[0], Q[2] - Q[0]) / (sp9 + 0.05), 0.0, 5.0),
        ok[:, c].astype(np.float64),
    ]
    Pl = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa
    Ql = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa
    Z = _clean(np.column_stack(Pl + Ql)).astype(np.float32)
    return Z, _clean(np.column_stack(S)).astype(np.float32)


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


def _ridge(arr, idx):
    """Weighted complex ridge on rows idx: theta = [ar, ai], u = P.ar - Q.ai, v = Q.ar + P.ai."""
    G = np.zeros((2 * M, 2 * M))
    b = np.zeros(2 * M)
    for i in range(0, len(idx), CHUNK):
        a = arr[idx[i:i + CHUNK]].astype(np.float64)
        Pm, Qm = a[:, :M], a[:, M:2 * M]
        y, w = a[:, NX:NX + 2], a[:, NX + 2:NX + 4]
        for c, D in enumerate((np.hstack([Pm, -Qm]), np.hstack([Qm, Pm]))):
            G += (D * w[:, c:c + 1]).T @ D
            b += D.T @ (w[:, c] * y[:, c])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    th = np.linalg.lstsq(G, b, rcond=None)[0]
    return th if np.all(np.isfinite(th)) else None


def _lin(x, theta):
    Pm, Qm = x[:, :M].astype(np.float64), x[:, M:2 * M].astype(np.float64)
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([Pm @ ar - Qm @ ai, Qm @ ar + Pm @ ai])


class _MoE(torch.nn.Module):
    def __init__(self, theta):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(DS, HID), torch.nn.SiLU(),
            torch.nn.Linear(HID, HID), torch.nn.SiLU(),
            torch.nn.Linear(HID, N_EXP))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        t = torch.tensor(theta, dtype=torch.float32)
        # small noise so the experts can separate; the mixture starts (almost) at the ridge
        self.A = torch.nn.Parameter(t.repeat(N_EXP, 1) + 0.01 * t.abs().mean() * torch.randn(N_EXP, 2 * M))

    def forward(self, x):
        Pm, Qm, s = x[:, :M], x[:, M:2 * M], x[:, 2 * M:NX]
        a = torch.softmax(self.net(s), dim=-1) @ self.A
        ar, ai = a[:, :M], a[:, M:]
        return torch.stack([(Pm * ar - Qm * ai).sum(1), (Qm * ar + Pm * ai).sum(1)], dim=1)


def _moe_predict(model, x, device):
    model.eval()
    out = np.zeros((len(x), 2))
    with torch.no_grad():
        for i in range(0, len(x), CHUNK):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + CHUNK])).to(device)
            out[i:i + CHUNK] = model(xb).double().cpu().numpy()
    return out


def _score(pred, y, ok, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (as the harness does)."""
    out = []
    for h in np.unique(bands):
        r = bands == h
        r2 = []
        for c in range(2):
            m = r & ok[:, c]
            if m.sum() < 50:
                continue
            yy = y[m, c]
            st = float(((yy - yy.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[m, c] - yy) ** 2).sum()) / st)
        if r2:
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


def _fit(T, rows, theta, device, seed, max_steps, deadline, val=None):
    """Train the mixture on `rows`. With `val` (a callable model -> (score, alpha)) returns the
    best (score, steps, alpha) seen; stops on patience, max_steps or the deadline."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = _MoE(theta).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rows_t = torch.from_numpy(rows)
    best, bad, step = (-np.inf, 0, 0.0), 0, 0
    while step < max_steps and time.time() < deadline:
        model.train()
        b = T[rows_t[torch.randint(len(rows_t), (BATCH,), generator=gen)]].to(device)
        w = b[:, NX + 2:NX + 4]
        loss = (w * (model(b[:, :NX]) - b[:, NX:NX + 2]) ** 2).sum() / w.sum().clamp_min(1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if val is not None and step % EVAL == 0:
            sc, al = val(model)
            if sc > best[0] + 1e-5:
                best, bad = (sc, step, al), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    return model, best


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = str(params.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # ---- featurise the training rows (interleaved chunks: an early stop still spans the record)
    n = len(X_train)
    parts, Gs = [], []
    rows = 0
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.40 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        Z, S = _features(Xc)
        a = np.zeros((len(Xc), NX + 4), dtype=np.float32)
        a[:, :2 * M] = Z
        a[:, 2 * M:NX] = S
        a[:, NX:NX + 2] = np.asarray(Y_train[i:i + CHUNK], dtype=np.float32)   # NaN kept for now
        parts.append(a)
        Gs.append(_bands(Xc))
        rows += len(Xc)
    if not parts:
        return out
    rate = (time.time() - t0) / max(rows, 1)
    deadline = t0 + 0.85 * budget - (1.5 * rate * nt + 5.0)
    arr = np.concatenate(parts)
    g = np.concatenate(Gs)
    del parts, Gs

    # ---- row weights: 1 / (band variance x sqrt(band rows)), per component; then zero the NaNs
    Y = arr[:, NX:NX + 2]
    okY = np.isfinite(Y)
    for h in np.unique(g):
        r = g == h
        for c in range(2):
            m = r & okY[:, c]
            k = int(m.sum())
            if k == 0:
                continue
            var = max(float(np.var(Y[m, c].astype(np.float64))), 1e-4)
            arr[m, NX + 2 + c] = 1.0 / (var * np.sqrt(max(k, 50)))
    W = arr[:, NX + 2:NX + 4]
    if not (W > 0).any():
        return out
    W /= float(W[W > 0].mean())
    Y[~okY] = 0.0

    # ---- scale the regressors (real positive scale: equivariance kept), standardise invariants
    sc = np.sqrt((arr[:, :M].astype(np.float64) ** 2 + arr[:, M:2 * M].astype(np.float64) ** 2).mean(0))
    sc = np.maximum(sc, 1e-6).astype(np.float32)
    arr[:, :M] /= sc
    arr[:, M:2 * M] /= sc
    mu = arr[:, 2 * M:NX].mean(0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(arr[:, 2 * M:NX].std(0, dtype=np.float64), 1e-3).astype(np.float32)
    arr[:, 2 * M:NX] = np.clip((arr[:, 2 * M:NX] - mu) / sd, -S_CLIP, S_CLIP)

    def prep(Xc):
        Z, S = _features(Xc)
        x = np.zeros((len(Xc), NX), dtype=np.float32)
        x[:, :M] = Z[:, :M] / sc
        x[:, M:2 * M] = Z[:, M:] / sc
        x[:, 2 * M:] = np.clip((S - mu) / sd, -S_CLIP, S_CLIP)
        return x

    all_idx = np.arange(len(arr))
    theta_all = _ridge(arr, all_idx)
    if theta_all is None:
        return out

    # ---- phase A: held-out latitude bands choose (steps, alpha); phase B: refit on all rows
    model, alpha = None, 0.0
    try:
        if time.time() < deadline:
            counts = np.bincount(g, minlength=NG)
            pop = [h for h in range(NG) if counts[h] >= N_MIN]
            if len(pop) >= 3:
                vmask = np.isin(g, pop[1::3])
                vb_all = g
            else:
                vmask = (all_idx % 7) == 0
                vb_all = np.zeros(len(arr), dtype=np.int64)
            fit_idx = all_idx[~vmask]
            vi = all_idx[vmask]
            vi = vi[::max(1, len(vi) // VAL_ROWS)]
            theta_fit = _ridge(arr, fit_idx)
            if theta_fit is not None and len(vi) >= 200 and len(fit_idx) >= 1000:
                V = arr[vi]
                vx, vy, vok, vb = V[:, :NX], V[:, NX:NX + 2].astype(np.float64), V[:, NX + 2:NX + 4] > 0, vb_all[vi]
                vlin = _lin(vx, theta_fit)
                base = _score(vlin, vy, vok, vb)

                def val(mdl):
                    d = _moe_predict(mdl, vx, device) - vlin
                    return max((_score(vlin + a * d, vy, vok, vb), a) for a in ALPHAS)

                T = torch.from_numpy(arr)
                cap = int(params.get("max_epochs", 50)) * max(1, len(fit_idx) // BATCH)
                tA = time.time() + 0.5 * (deadline - time.time())
                _, best = _fit(T, fit_idx, theta_fit, device, seed, cap, tA, val)
                if np.isfinite(base) and best[0] > base + MIN_GAIN and best[1] > 0:
                    model, _ = _fit(T, all_idx, theta_all, device, seed, best[1], deadline)
                    alpha = float(best[2])
    except Exception:
        model, alpha = None, 0.0                       # any failure: the ridge alone

    for i in range(0, nt, CHUNK):
        x = prep(X_test[i:i + CHUNK])
        p = _lin(x, theta_all)
        if model is not None and alpha > 0:
            try:
                pm = _moe_predict(model, x, device)
                if np.all(np.isfinite(pm)):
                    p = p + alpha * (pm - p)
            except Exception:
                pass
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-9))
        out[i:i + CHUNK] = (p * s[:, None]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
