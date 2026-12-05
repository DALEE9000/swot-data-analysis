"""SWOTxAI evolve candidate: gated mixture of complex-ridge experts + CV-learned extrapolation shrinkage (2026-12-03).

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
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4 (used to group
training rows into latitude bands and to scale the wind regressors by 1/sqrt(|f|)).
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE. Stage 1 is the reference complex ridge (closed form, leave-one-band-out choice
of regressor subset, weighting mode and ridge):

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

Stage 2 (parent) is a gated mixture of E experts, each with its own complex coefficient vector,

    u + i v = sum_k [ sum_e g_e(s) a_ek ] z_k,     g = softmax(MLP(s))

where s are ROTATION-INVARIANT regime scalars; whole latitude bands are held out to choose the
number of epochs and a shrinkage blend alpha toward the ridge (alpha = 0 unless the mixture wins).

Stage 3 is NEW: extrapolation shrinkage. The final prediction of a row is multiplied by

    s(d) = 1 / (1 + d / tau),   d = bands between the row and the nearest well-sampled training band

so rows inside the training latitude range are untouched (d = 0). tau is chosen in closed form by
leave-latitude-BLOCK-out cross-validation on the stored Gram statistics: the 1..3 most poleward
and most equatorward training bands are held out as a block, the ridge is refit without them,
and each held-out band's error is the exact quadratic syy - 2 s theta.b + s^2 theta.G.theta.
The score is the harness's (per-band mean R2 floored at -1). No shrinkage is the default and is
kept unless a finite tau wins by SHRINK_MIN_GAIN.

Regressor superset (index: regressor)
    0-3 : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5 : 10 m wind W and |W| W
    6-7 : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9 : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
"""
import time

import numpy as np
import torch

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| in the Ekman scaling (about 8 degrees latitude)
CHUNK = 200_000

M = 10                      # size of the regressor superset
NI = 9                      # number of rotation-invariant gate inputs
SUBSETS = (
    ("base", (0, 1, 2, 3, 4, 5)),
    ("ekman", (0, 1, 2, 3, 6, 7)),
    ("base+anom", (0, 1, 2, 3, 4, 5, 8, 9)),
    ("ekman+anom", (0, 1, 2, 3, 6, 7, 8, 9)),
)

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

N_EXPERTS = 4
HIDDEN = 32
BATCH = 8192
STEPS_PER_EPOCH = 150
MAX_EPOCHS = 20
LR = 2e-3
ALPHAS = (0.25, 0.5, 0.75, 1.0)   # blend toward the mixture; 0 = pure ridge is the baseline
MIN_GAIN = 0.002                  # held-out-band gain the mixture must show to be used
INV_CLIP = 4.0                    # clip on standardised gate inputs (bounded extrapolation)

TAUS = (16.0, 8.0, 4.0, 2.0)      # extrapolation shrinkage scales, in latitude bands; None = no shrinkage
MAX_BLOCK = 3                     # widest block of edge bands held out when learning tau
SHRINK_MIN_GAIN = 0.005           # held-out-block gain a finite tau must show to be used


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _multiscale(X, name_u, name_v, windows):
    """Capped window means of a vector field, widest first; also the stencil valid fraction."""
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
        s = np.minimum(1.0, GEO_CAP / np.maximum(np.hypot(mu, mv), 1e-9))
        P.append(mu * s)
        Q.append(mv * s)
    return P, Q, ok.mean(1)


def _absf(X):
    f = np.abs(np.asarray(X[:, -1], dtype=np.float64))
    return np.where(np.isfinite(f), f, 1.0)


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _features(X):
    """Return (P, Q, I): real / imaginary parts of the M complex regressors and NI invariants."""
    P, Q, frac = _multiscale(X, "ugos_filtered", "vgos_filtered", WINDOWS)
    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)
    e = 1.0 / np.sqrt(np.maximum(_absf(X), F_MIN))
    Pa, Qa, _ = _multiscale(X, "ugosa_filtered", "vgosa_filtered", ANOM_WINDOWS)

    # Rotation-invariant regime scalars for the gate (no mdt, no latitude, no f).
    g9u, g9v = P[0], Q[0]
    gs9 = np.hypot(g9u, g9v)
    gs3 = np.hypot(P[2], Q[2])
    den = sp * gs9 + 1e-6
    h = _block(X, "ssha_filtered")
    hok = np.isfinite(h)
    hz = np.where(hok, h, 0.0)
    hc = np.maximum(hok.sum(1), 1)
    hm = hz.sum(1) / hc
    hstd = np.sqrt(np.maximum((hz * hz).sum(1) / hc - hm * hm, 0.0))
    I = np.column_stack([
        np.log(1e-3 + gs9),
        np.log(1e-3 + gs3),
        sp / 10.0,
        (cu * g9u + cv * g9v) / den,            # cos of wind-to-current angle
        (cv * g9u - cu * g9v) / den,            # sin of wind-to-current angle
        frac,
        np.log(1e-3 + hstd),
        np.log(1e-3 + np.hypot(Pa[0], Qa[0])),
        np.log(1e-3 + np.hypot(P[3] - P[0], Q[3] - Q[0])),
    ])

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q)), _clean(I)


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


def _folds(S):
    return [h for h in range(NG) if S["n"][h].sum() >= N_MIN]


def _select(S, sst, deadline):
    """Leave-one-band-out choice of (subset, mode, ridge)."""
    best = (SUBSETS[0][1], MODES[0], RIDGES[0])
    folds = _folds(S)
    if len(folds) < 3:
        return best
    best_score = -np.inf
    for _, cols in SUBSETS:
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
                if len(scores) >= 3 and np.mean(scores) > best_score + 1e-9:
                    best_score = float(np.mean(scores))
                    best = (cols, mode, lam)
    return best


# ----------------------------------------------------------------------------- extrapolation shrinkage

def _dist(bands, supported):
    """Distance, in latitude bands, from each band to the nearest supported training band."""
    bands = np.atleast_1d(np.asarray(bands))
    return np.abs(bands[:, None] - np.asarray(supported)[None, :]).min(1).astype(np.float64)


def _shrink(d, tau):
    return np.ones_like(d) if tau is None else 1.0 / (1.0 + d / tau)


def _select_tau(S, sst, cols, mode, lam, deadline):
    """Leave-latitude-block-out choice of the shrinkage scale tau (None = no shrinkage).

    Each record is one held-out band at a known distance d from the remaining training bands,
    with its exact error quadratic in the shrink factor s: sse(s) = syy - 2 s cb + s^2 p."""
    folds = _folds(S)
    if len(folds) < 4:
        return None
    W = _weights(S, sst, mode)
    recs = []
    for j in range(1, min(MAX_BLOCK, len(folds) // 2) + 1):
        for held in (folds[-j:], folds[:j]):
            if time.time() > deadline:
                return None
            keep = [h for h in folds if h not in held]
            W2 = W.copy()
            W2[:keep[0]] = 0.0            # drop the held block and any thin bands beyond it
            W2[keep[-1] + 1:] = 0.0
            if W2.sum() <= 0:
                continue
            theta = _solve(S, W2, lam, cols)
            if theta is None:
                continue
            for h, d in zip(held, _dist(held, keep)):
                comps = [(S["syy"][h, c], theta @ S["b"][h, c], theta @ S["G"][h, c] @ theta, sst[h, c])
                         for c in range(2) if S["n"][h, c] >= 50 and sst[h, c] > 0]
                if comps:
                    recs.append((d, comps))
    if len(recs) < 3:
        return None

    def score(tau):
        sc = []
        for d, comps in recs:
            s = float(_shrink(np.array([d]), tau)[0])
            r2 = [1.0 - (syy - 2.0 * s * cb + s * s * p) / st for syy, cb, p, st in comps]
            sc.append(max(float(np.mean(r2)), -1.0))
        return float(np.mean(sc))

    best_tau, best_score = None, score(None) + SHRINK_MIN_GAIN
    for tau in TAUS:
        sc = score(tau)
        if sc > best_score:
            best_tau, best_score = tau, sc
    return best_tau


# ----------------------------------------------------------------------------- mixture of experts

class _MoE(torch.nn.Module):
    """Convex, gate-weighted mix of complex coefficient vectors applied to the complex regressors."""

    def __init__(self, theta, cols, gen):
        super().__init__()
        ar = torch.tensor(theta[:M], dtype=torch.float32)
        ai = torch.tensor(theta[M:], dtype=torch.float32)
        mag = torch.hypot(ar, ai)
        n1 = torch.randn(N_EXPERTS, M, generator=gen) * 0.15
        n2 = torch.randn(N_EXPERTS, M, generator=gen) * 0.15
        n1 = n1 - n1.mean(0)          # zero-mean across experts: uniform gate == ridge exactly
        n2 = n2 - n2.mean(0)
        self.Ar = torch.nn.Parameter(ar + mag * n1)
        self.Ai = torch.nn.Parameter(ai + mag * n2)
        cm = torch.zeros(M)
        cm[list(cols)] = 1.0
        self.register_buffer("cm", cm)
        self.gate = torch.nn.Sequential(torch.nn.Linear(NI, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, N_EXPERTS))
        torch.nn.init.zeros_(self.gate[2].weight)
        torch.nn.init.zeros_(self.gate[2].bias)

    def forward(self, P, Q, I):
        g = torch.softmax(self.gate(I), dim=1)
        ar = g @ (self.Ar * self.cm)
        ai = g @ (self.Ai * self.cm)
        return torch.stack([(P * ar - Q * ai).sum(1), (Q * ar + P * ai).sum(1)], dim=1)


def _predict(model, P, Q, I, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(P), 262144):
            s = slice(i, i + 262144)
            out.append(model(P[s].to(dev), Q[s].to(dev), I[s].to(dev)).cpu())
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros((0, 2))


def _train(T, prob, ratio, theta, cols, steps, dev, seed, deadline, on_epoch=None):
    """Adam on the band-weighted squared error. Rows are drawn with probability `prob`
    (band weight) and each component's loss carries ratio[band, comp] = W / band weight."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _MoE(theta, cols, gen).to(dev)
    cdf = np.cumsum(prob)
    if len(cdf) == 0 or cdf[-1] <= 0:
        return model
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ratio_t = torch.tensor(ratio, dtype=torch.float32, device=dev)
    P, Q, I, Y, g = T
    step = 0
    while step < steps:
        ne = min(STEPS_PER_EPOCH, steps - step)
        idx = np.minimum(np.searchsorted(cdf, rng.random(ne * BATCH) * cdf[-1]), len(cdf) - 1)
        idx = torch.from_numpy(idx)
        model.train()
        for b in range(ne):
            if time.time() > deadline:
                return model
            j = idx[b * BATCH:(b + 1) * BATCH]
            p, q, ii, y, gg = P[j].to(dev), Q[j].to(dev), I[j].to(dev), Y[j].to(dev), g[j].to(dev)
            w = ratio_t[gg] * torch.isfinite(y)
            err = model(p, q, ii) - torch.nan_to_num(y)
            loss = (w * err * err).sum() / w.sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        step += ne
        if on_epoch is not None:
            on_epoch(model, step // STEPS_PER_EPOCH)
    return model


def _band_sums(g, a):
    return np.stack([np.bincount(g, weights=a[:, c], minlength=NG) for c in range(2)], axis=1)


def _fit_moe(P, Q, I, Y, g, S, sst, cols, mode, lam, theta, params, seed, deadline):
    """Returns (model, alpha, mu, sd, dev) or None when the mixture does not beat the ridge on
    held-out latitude bands."""
    folds = _folds(S)
    if len(folds) < 4 or time.time() > deadline:
        return None
    val = folds[1::3]
    W = _weights(S, sst, mode)
    W2 = W.copy()
    W2[val] = 0.0
    theta_a = _solve(S, W2, lam, cols)
    if theta_a is None:
        return None

    mu = I.mean(0)
    sd = I.std(0) + 1e-6
    I = np.clip((I - mu) / sd, -INV_CLIP, INV_CLIP).astype(np.float32)
    dev = torch.device(params.get("device", "cpu") if torch.cuda.is_available() else "cpu")
    T = (torch.from_numpy(P), torch.from_numpy(Q), torch.from_numpy(I), torch.from_numpy(Y), torch.from_numpy(g))

    def sampling(Wm):
        wb = Wm.mean(1)
        return wb[g], Wm / np.where(wb > 0, wb, 1.0)[:, None]

    # ---- stage A: fit without the validation bands, choose epochs and blend alpha on them
    vi = np.flatnonzero(np.isin(g, val))
    if len(vi) == 0:
        return None
    Pv, Qv, Iv, gv = P[vi].astype(np.float64), Q[vi].astype(np.float64), I[vi], g[vi]
    Yv = Y[vi].astype(np.float64)
    okv = np.isfinite(Yv)
    rv = np.column_stack([Pv @ theta_a[:M] - Qv @ theta_a[M:], Qv @ theta_a[:M] + Pv @ theta_a[M:]])
    e = np.where(okv, rv - np.nan_to_num(Yv), 0.0)
    A = _band_sums(gv, e * e)
    Tv = (torch.from_numpy(P[vi]), torch.from_numpy(Q[vi]), torch.from_numpy(Iv))

    def score(sse):
        r2 = 1.0 - sse / np.where(sst > 0, sst, 1.0)
        sc = []
        for h in val:
            ok = (S["n"][h] >= 50) & (sst[h] > 0)
            if ok.any():
                sc.append(max(float(r2[h][ok].mean()), -1.0))
        return float(np.mean(sc)) if sc else -np.inf

    base = score(A)
    best = {"score": base + MIN_GAIN, "epoch": 0, "alpha": 0.0}

    def on_epoch(model, ep):
        d = np.where(okv, _predict(model, *Tv, dev) - rv, 0.0)
        B = _band_sums(gv, e * d)
        C = _band_sums(gv, d * d)
        for a in ALPHAS:
            sc = score(A + 2.0 * a * B + a * a * C)
            if sc > best["score"]:
                best.update(score=sc, epoch=ep, alpha=a)

    max_ep = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
    prob, ratio = sampling(W2)
    now = time.time()
    _train(T, prob, ratio, theta_a, cols, max_ep * STEPS_PER_EPOCH, dev, seed,
           now + 0.55 * (deadline - now), on_epoch)
    if best["epoch"] == 0:
        return None

    # ---- stage B: refit on every band for the chosen number of epochs
    prob, ratio = sampling(W)
    model = _train(T, prob, ratio, theta, cols, best["epoch"] * STEPS_PER_EPOCH, dev, seed + 1, deadline)
    return model, best["alpha"], mu, sd, dev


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
    rows = 0
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.40 * budget:
            break
        Xc = X_train[i:i + CHUNK]
        Yc = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        P, Q, I = _features(Xc)
        g = _bands(Xc)
        _accumulate(P, Q, g, Yc, S)
        Ps.append(P.astype(np.float32))
        Qs.append(Q.astype(np.float32))
        Is.append(I.astype(np.float32))
        Ys.append(Yc.astype(np.float32))
        Gs.append(g)
        rows += len(Xc)
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.90 * budget - (1.3 * rate * len(X_test) + 5.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, min(t0 + 0.50 * budget, deadline))
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    # Extrapolation shrinkage: per-band multiplier, 1 inside the training latitude range.
    shrink_tab = np.ones(NG)
    try:
        tau = _select_tau(S, sst, cols, mode, lam, deadline)
        if tau is not None:
            shrink_tab = _shrink(_dist(np.arange(NG), _folds(S)), tau)
    except Exception:
        shrink_tab = np.ones(NG)                                  # any failure: no shrinkage

    fit = None
    try:
        if rows > 0:
            fit = _fit_moe(np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Is), np.concatenate(Ys),
                           np.concatenate(Gs), S, sst, cols, mode, lam, theta, params, seed, deadline)
    except Exception:
        fit = None                                                # any failure: pure ridge
    del Ps, Qs, Is, Ys, Gs

    ar, ai = theta[:M], theta[M:]
    for i in range(0, len(X_test), CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q, I = _features(Xc)
        pred = np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])
        if fit is not None:
            model, alpha, mu, sd, dev = fit
            try:
                Iz = np.clip((I - mu) / sd, -INV_CLIP, INV_CLIP).astype(np.float32)
                mp = _predict(model, torch.from_numpy(P.astype(np.float32)), torch.from_numpy(Q.astype(np.float32)),
                              torch.from_numpy(Iz), dev)
                if np.all(np.isfinite(mp)):
                    pred = pred + alpha * (mp - pred)
            except Exception:
                pass
        pred = pred * shrink_tab[_bands(Xc)][:, None]
        out[i:i + CHUNK] = pred.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
