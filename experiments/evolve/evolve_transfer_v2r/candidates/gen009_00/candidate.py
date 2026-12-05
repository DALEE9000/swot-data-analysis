"""SWOTxAI evolve candidate: rotation-equivariant gated mixture of experts over flow regimes (2026-12-03).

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

THIS CANDIDATE. The parent's 22 rotation-equivariant complex regressors z_k (window-mean
geostrophic velocity, wind, Ekman-scaled wind, anomaly, ssha-gradient velocity, velocity-
gradient tensor terms, coherence-attenuated means, alongshore/cross-shore terms) are kept, and
so is the closed-form complex ridge with leave-one-latitude-band-out selection. NEW CORE:

    u + i v = sum_e g_e(s) * sum_k a_{e,k} z_k,      e = 1..N_EXPERTS, plus a null expert (0)

where g = softmax(MLP(s)) and s are ROTATION-INVARIANT, non-static scalars of the stencil
(speeds, wind speed, wind-to-current angle, coherence, coverage, vort/f, div/f, strain/f).
The gate never sees mdt, latitude or the mean current, so it cannot key on location; the
output rotates with the input for any gate. The null expert lets the network shrink the
prediction in unreliable regimes (a learned replacement of the parent's extrapolation guards).

TRAINING. Experts start at the ridge solution (small noise breaks the symmetry). Loss is the
band-weighted squared error used by the ridge. Every third populated latitude band is held out:
it picks the epoch and the blend weight alpha between the mixture and the full-data ridge
(alpha = 0, the plain ridge, unless the mixture gains MIN_GAIN on the held-out bands).
"""
import copy
import time

import torch
import numpy as np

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
DIR_EPS = 0.02
CHUNK = 200_000

M = 22                      # size of the regressor superset
SUBSETS = (
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
)
GROUPS = (
    ("grad", (10, 11, 12)),
    ("tensor", (13, 14, 15)),
    ("coh", (16, 17, 18)),
    ("aniso", (19, 20, 21)),
)
MIN_GAIN = 0.002            # held-out-band gain a group or the mixture must show to be admitted

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32
N_MIN = 2000
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

# Mixture of experts
N_EXPERTS = 4
HIDDEN = 48
NULL_BIAS = -4.0            # initial logit of the null expert (about 0.5 % of the gate mass)
LR = 2e-3
BATCH = 32768
MAX_EP = 30
PATIENCE = 4
VAL_ROWS = 300_000
INV_CLIP = 4.0              # clip on standardised invariants (limits gate extrapolation)
ALPHAS = (0.25, 0.5, 0.75, 1.0)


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


def _grad(v, okf, w, xs, ys):
    """Least-squares plane slope (per grid cell) of the zero-filled field v over window w."""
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
    """Wiener factor q = |mean|^2 / (|mean|^2 + within-window variance) and valid-cell count."""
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
    """Return (P, Q, I): real / imaginary parts of the M complex regressors and the rotation-
    invariant gate inputs. xs, ys = +-1 are the orientation of the stencil axes."""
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

    # Rotation-invariant gate inputs (none of them static per cell).
    s9 = np.hypot(P[0], Q[0])
    den = sp * s9 + 1e-6
    inv = [
        s9, np.hypot(P[2], Q[2]), np.hypot(Pa[0], Qa[0]), np.hypot(Pg[0], Qg[0]), sp,
        (cu * P[0] + cv * Q[0]) / den, (cu * Q[0] - cv * P[0]) / den,
        q9, q5, c9, vort, div, np.hypot(sr, si),
    ]

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q)), _clean(np.column_stack(inv))


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NG - 1).astype(np.int64)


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


def _solve(S, W, lam, cols):
    """Ridge solve on the regressor subset `cols`; returns a full-size theta (zeros elsewhere)."""
    j = np.array(list(cols) + [c + M for c in cols])
    G = np.einsum("gc,gcij->ij", W, S["G"])[np.ix_(j, j)]
    b = np.einsum("gc,gci->i", W, S["b"])[j]
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += lam * dg + 1e-12 * dg.max()
    sol = np.linalg.lstsq(G, b, rcond=None)[0]
    if not np.all(np.isfinite(sol)):
        return None
    theta = np.zeros(2 * M)
    theta[j] = sol
    return theta


def _weights(S, sst, mode):
    has = S["n"] > 0
    if mode == "pooled":
        return has.astype(np.float64)
    good = has & (sst > 0)
    return np.where(good, np.minimum(1.0, S["n"] / N_MIN) / np.where(good, sst, 1.0), 0.0)


def _cv(S, sst, cols, folds, deadline):
    """Leave-one-band-out score of a regressor subset: best (score, mode, ridge)."""
    best = (-np.inf, MODES[0], RIDGES[0])
    for mode in MODES:
        W = _weights(S, sst, mode)
        for lam in RIDGES:
            if time.time() > deadline:
                return best
            scores = []
            for h in folds:
                W2 = W.copy()
                W2[h] = 0.0
                if W2.sum() <= 0:
                    continue
                theta = _solve(S, W2, lam, cols)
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
    return best


def _select(S, sst, deadline):
    """Reference subsets first, then greedy admission of the steerable groups."""
    cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 3:
        return cols, mode, lam
    score = -np.inf
    for _, cand in SUBSETS:
        sc, md, lm = _cv(S, sst, cand, folds, deadline)
        if sc > score + 1e-9:
            score, cols, mode, lam = sc, cand, md, lm
    if not np.isfinite(score):
        return cols, mode, lam
    for _, extra in GROUPS:
        if time.time() > deadline:
            break
        cand = tuple(cols) + tuple(extra)
        sc, md, lm = _cv(S, sst, cand, folds, deadline)
        if sc > score + MIN_GAIN:
            score, cols, mode, lam = sc, cand, md, lm
    return cols, mode, lam


def _ridge_pred(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


# ------------------------------------------------------------------------ mixture of experts

class _MoE(torch.nn.Module):
    def __init__(self, n_inv, a0):
        super().__init__()
        nn = torch.nn
        self.gate = nn.Sequential(
            nn.Linear(n_inv, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, N_EXPERTS + 1),
        )
        with torch.no_grad():
            last = self.gate[-1]
            last.weight.mul_(0.1)
            last.bias.zero_()
            last.bias[-1] = NULL_BIAS
        a = a0[None].repeat(N_EXPERTS, 1, 1)
        self.A = nn.Parameter(a * (1.0 + 0.1 * torch.randn_like(a)) + 0.003 * torch.randn_like(a))

    def forward(self, p, q, s):
        g = torch.softmax(self.gate(s), dim=1)[:, :N_EXPERTS]     # null expert contributes zero
        cr = g @ self.A[:, :, 0]
        ci = g @ self.A[:, :, 1]
        return torch.stack([(p * cr - q * ci).sum(1), (q * cr + p * ci).sum(1)], dim=1)


def _moe_pred(net, norm, P, Q, I):
    """Mixture prediction for numpy float arrays (batched to the device)."""
    rms, mu, sd, dev = norm
    out = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(P), CHUNK):
            p = torch.as_tensor(P[i:i + CHUNK], dtype=torch.float32).to(dev) / rms
            q = torch.as_tensor(Q[i:i + CHUNK], dtype=torch.float32).to(dev) / rms
            s = ((torch.as_tensor(I[i:i + CHUNK], dtype=torch.float32).to(dev) - mu) / sd).clamp(-INV_CLIP, INV_CLIP)
            out.append(net(p, q, s).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1 (the harness's shape)."""
    out = []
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
            out.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(out)) if out else -np.inf


def _fit_moe(S, sst, cols, mode, lam, data, params, deadline, seed):
    """Train the mixture with every third populated band held out. Returns (alpha, net, norm)
    or None when the mixture cannot be validated or does not beat the ridge."""
    P, Q, I, Y, g = data
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    if len(folds) < 3:
        return None
    val = folds[1::3]
    W = _weights(S, sst, mode)
    W[val] = 0.0
    if W.sum() <= 0:
        return None
    theta = _solve(S, W, lam, cols)
    if theta is None:
        return None
    keep = np.ones(NG, dtype=bool)
    keep[val] = False
    dg = np.diag(S["G"][keep, 0].sum(0))
    rms = np.sqrt((dg[:M] + dg[M:]) / max(float(S["n"][keep, 0].sum()), 1.0))
    rms = np.where(np.isfinite(rms) & (rms > 0), rms, 1.0)

    isval = np.isin(g, val)
    tr = np.flatnonzero(~isval)
    va = np.flatnonzero(isval)
    va = va[::max(1, len(va) // VAL_ROWS)]
    if len(tr) < 10_000 or len(va) < 1000:
        return None
    sub = tr[::max(1, len(tr) // 200_000)]
    mu = I[sub].mean(0)
    sd = I[sub].std(0) + 1e-6

    fin = np.isfinite(Y)
    Wr = np.where(fin, W[g], 0.0)
    Wr = (Wr / max(float(Wr[tr].mean()), 1e-30)).astype(np.float32)
    Y0 = np.where(fin, Y, 0.0).astype(np.float32)

    want = str(params.get("device", "cpu"))
    dev = torch.device(want if (want == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    a0 = torch.tensor(np.stack([theta[:M] * rms, theta[M:] * rms], 1), dtype=torch.float32)
    net = _MoE(I.shape[1], a0).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    norm = (
        torch.tensor(rms, dtype=torch.float32, device=dev),
        torch.tensor(mu, dtype=torch.float32, device=dev),
        torch.tensor(sd, dtype=torch.float32, device=dev),
        dev,
    )
    tP, tQ, tI = torch.from_numpy(P), torch.from_numpy(Q), torch.from_numpy(I)
    tY, tW = torch.from_numpy(Y0), torch.from_numpy(Wr)
    ttr = torch.from_numpy(tr)

    Pv, Qv, Iv, Yv, gv = P[va], Q[va], I[va], Y[va], g[va]
    pr = _ridge_pred(Pv.astype(np.float64), Qv.astype(np.float64), theta)
    base = _band_score(pr, Yv, gv, val)

    best, best_state, best_pm, bad = -np.inf, None, None, 0
    for _ in range(max(1, min(int(params.get("max_epochs", MAX_EP)), MAX_EP))):
        net.train()
        perm = ttr[torch.randperm(len(ttr), generator=gen)]
        for i in range(0, len(perm), BATCH):
            if time.time() > deadline:
                break
            idx = perm[i:i + BATCH]
            p = tP[idx].to(dev) / norm[0]
            q = tQ[idx].to(dev) / norm[0]
            s = ((tI[idx].to(dev) - norm[1]) / norm[2]).clamp(-INV_CLIP, INV_CLIP)
            loss = (tW[idx].to(dev) * (net(p, q, s) - tY[idx].to(dev)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        pm = _moe_pred(net, norm, Pv, Qv, Iv)
        sc = _band_score(pm, Yv, gv, val) if np.all(np.isfinite(pm)) else -np.inf
        if sc > best + 1e-6:
            best, best_state, best_pm, bad = sc, copy.deepcopy(net.state_dict()), pm, 0
        else:
            bad += 1
        if bad >= PATIENCE or time.time() > deadline:
            break
    if best_state is None:
        return None
    net.load_state_dict(best_state)

    alpha, top = 0.0, base + MIN_GAIN
    for a in ALPHAS:
        sc = _band_score(a * best_pm + (1.0 - a) * pr, Yv, gv, val)
        if sc > top:
            alpha, top = a, sc
    return (alpha, net, norm) if alpha > 0 else None


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    Ps, Qs, Is, Ys, Gs = [], [], [], [], []
    xs = ys = None
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.45 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        Yc = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        if xs is None:
            # Axis orientation: the 3x3 ssha-gradient velocity must correlate positively with
            # the 3x3 geostrophic anomaly (regressors 12 and 9). Default +1 when undetermined.
            P, Q, I = _features(Xc)
            xs = -1.0 if float((Q[:, 9] * Q[:, 12]).sum()) < 0 else 1.0
            ys = -1.0 if float((P[:, 9] * P[:, 12]).sum()) < 0 else 1.0
            if xs < 0 or ys < 0:
                P, Q, I = _features(Xc, xs, ys)
        else:
            P, Q, I = _features(Xc, xs, ys)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        Ps.append(P.astype(np.float32))
        Qs.append(Q.astype(np.float32))
        Is.append(I.astype(np.float32))
        Ys.append(Yc.astype(np.float32))
        Gs.append(g)
        rows += len(Xc)
    if xs is None:
        xs = ys = 1.0
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.88 * budget - (1.3 * rate * len(X_test) + 5.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, deadline)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    moe = None            # (alpha, net, norm)
    try:
        if Ps and time.time() < deadline:
            data = (np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Is),
                    np.concatenate(Ys), np.concatenate(Gs))
            del Ps, Qs, Is, Ys, Gs
            moe = _fit_moe(S, sst, cols, mode, lam, data, params, deadline, seed)
            del data
    except Exception:
        moe = None                                                # any failure: plain ridge

    for i in range(0, len(X_test), CHUNK):
        P, Q, I = _features(X_test[i:i + CHUNK], xs, ys)
        pred = _ridge_pred(P, Q, theta)
        if moe is not None:
            try:
                pm = _moe_pred(moe[1], moe[2], P, Q, I)
                if np.all(np.isfinite(pm)):
                    pred = moe[0] * pm + (1.0 - moe[0]) * pred
            except Exception:
                pass
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
