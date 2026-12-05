"""SWOTxAI evolve candidate: band-balanced gated mixture of complex-linear experts + Mahalanobis extrapolation guard (2026-12-03).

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

THIS CANDIDATE. Complex regressors z_k (multi-scale geostrophic velocity, wind, |W| W) as in the
rotation-equivariant ridge, but the complex coefficients vary per row:

    u + i v = sum_k a_k(s) z_k,     a_k(s) = sum_e gate_e(s) A_ek

with N_EXPERTS expert coefficient sets A_e and a small gate network over ROTATION-INVARIANT
scalars s (speeds, shear, wind-current angle, valid fraction, SSH roughness, vorticity,
divergence). No intercept, no static fields, no f in the inputs: the model cannot key on location.
f is used only to cut the training rows into latitude bands; two bands are held out as
pseudo-unseen coasts for early stopping and to choose the shrinkage alpha of the mixture's
correction towards the global ridge solution (alpha = 0 reproduces the ridge).

Band-balanced objective (from the parent): each row's component weight is 1 / (n_band x
var_band); the held-out bands choose pooled vs balanced weighting, and the mixture must beat
the ridge there by MIN_GAIN to be used at all.

NEW IN THIS GENERATION: EXTRAPOLATION GUARD (grafted from the steerable-ridge lineage). With
H = E[z z^H] the Hermitian second moment of the complex regressors on the training rows, the
final prediction is scaled by

    s = min(1, sqrt(tau / d2)),     d2 = z^H H^-1 z   (rotation invariant)

so rows inside the training cloud are untouched and rows outside it are pulled back to its
edge instead of being extrapolated linearly. tau is a training quantile of d2 chosen on the
held-out latitude bands, with "no guard" as a candidate: the model reduces exactly to the
parent when the guard does not help there.
"""
import time

import numpy as np
import torch
import torch.nn as nn

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
RIDGE = 1e-4                # relative to the diagonal of the Gram matrix
CHUNK = 200_000
N_REG = len(WINDOWS) + 2    # complex regressors
N_INV = 10                  # invariant gate inputs
N_EXPERTS = 4
N_BANDS = 6
VAL_BANDS = (1, 4)          # latitude bands held out as pseudo-unseen coasts
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BATCH = 8192
N_MIN = 2000                # rows below which a band is down-weighted in the balanced objective
W_CAP = 25.0                # cap on a row weight relative to the mean (gradient-noise guard)
MIN_GAIN = 0.002            # held-out-band gain the mixture must show over the ridge

SUB_ROWS = 300_000          # strided row subsample used for the d2 quantiles
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when the guard cannot be validated
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}
_OFF = np.arange(K, dtype=np.float64) - K // 2
DX = np.tile(_OFF, K)       # column offset of each cell (row-major)
DY = np.repeat(_OFF, K)     # row offset of each cell


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _features(X):
    """Return (P, Q, S): real/imaginary parts of the complex regressors (n, N_REG) and the
    rotation-invariant gate inputs (n, N_INV); all finite float32."""
    n = len(X)
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    okf = ok.astype(np.float64)
    P, Q = [], []
    prev_u = np.zeros(n)
    prev_v = np.zeros(n)
    for w in WINDOWS:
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
    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    c = NC // 2
    mwu = np.where(wok, wu, 0.0).sum(1) / wc      # stencil mean; zero if no wind at all
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    cu = np.where(wok[:, c], wu[:, c], mwu)
    cv = np.where(wok[:, c], wv[:, c], mwv)
    sp = np.hypot(cu, cv)
    P += [cu * 0.01, cu * sp * 0.001]             # scaled to roughly current-sized units
    Q += [cv * 0.01, cv * sp * 0.001]

    # ---- rotation-invariant scalars for the gate ----
    g9 = np.hypot(P[0], Q[0])
    g1 = np.hypot(P[3], Q[3])
    shear = np.hypot(P[3] - P[0], Q[3] - Q[0])
    g3u, g3v = P[2], Q[2]
    den = sp * np.hypot(g3u, g3v) + 1e-6
    cosang = (cu * g3u + cv * g3v) / den          # wind relative to the current: invariant
    sinang = (cu * g3v - cv * g3u) / den
    frac = okf.mean(1)
    sh = _block(X, "ssha_filtered")
    sok = np.isfinite(sh)
    sh = np.where(sok, sh, 0.0)
    sc = np.maximum(sok.sum(1), 1)
    sm = sh.sum(1) / sc
    rough = np.sqrt(np.maximum((sh * sh).sum(1) / sc - sm * sm, 0.0)) * 10.0
    # least-squares-like velocity gradients over the valid cells, per 2 km cell -> x 1e4 s^-1
    au = okf * (gu - P[0][:, None])
    av = okf * (gv - Q[0][:, None])
    sxx = np.maximum(okf @ (DX * DX), 1.0)
    syy = np.maximum(okf @ (DY * DY), 1.0)
    vort = ((av @ DX) / sxx - (au @ DY) / syy) * 5.0
    div = ((au @ DX) / sxx + (av @ DY) / syy) * 5.0
    S = np.column_stack([g9, g1, shear, sp * 0.1, cosang, sinang, frac, rough, vort, div])
    f32 = lambda a: np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return f32(np.column_stack(P)), f32(np.column_stack(Q)), f32(S)


def _balanced_weights(Y, band):
    """Row weights (n, 2), zero where Y is NaN, mean 1 over valid entries: each latitude band
    and component carries 1 / (n x var), so the weighted squared error is a sum of per-band
    1 - R2 terms. Returns None when no band has usable variance."""
    fin = np.isfinite(Y)
    tab = np.zeros((N_BANDS + 1, 2))                # row 0 = rows with non-finite f
    for b in range(-1, N_BANDS):
        rb = band == b
        for c in (0, 1):
            y = Y[rb & fin[:, c], c].astype(np.float64)
            if len(y) < 50:
                continue
            var = y.var()
            if var > 0:
                tab[b + 1, c] = min(1.0, len(y) / N_MIN) / (len(y) * var)
    W = tab[band + 1] * fin
    tot = W.sum()
    if not np.isfinite(tot) or tot <= 0:
        return None
    W *= fin.sum() / tot
    return np.minimum(W, W_CAP).astype(np.float32)


def _gram(P, Q, Y, W):
    """Weighted normal equations; W (n, 2) must be zero where Y is NaN."""
    m = P.shape[1]
    G = np.zeros((2 * m, 2 * m))
    b = np.zeros(2 * m)
    for i in range(0, len(P), 500_000):
        p = P[i:i + 500_000].astype(np.float64)
        q = Q[i:i + 500_000].astype(np.float64)
        y = np.nan_to_num(Y[i:i + 500_000].astype(np.float64))
        w = W[i:i + 500_000].astype(np.float64)
        # u = P.ar - Q.ai ; v = Q.ar + P.ai   with theta = [ar, ai]
        Du = np.hstack([p, -q])
        Dv = np.hstack([q, p])
        Duw = Du * w[:, :1]
        Dvw = Dv * w[:, 1:]
        G += Duw.T @ Du + Dvw.T @ Dv
        b += Duw.T @ y[:, 0] + Dvw.T @ y[:, 1]
    return G, b


def _solve(G, b):
    G = G.copy()
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return None
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    sol = np.linalg.lstsq(G, b, rcond=None)[0]
    return sol if np.all(np.isfinite(sol)) else None


def _lin(P, Q, theta):
    m = P.shape[1]
    ar, ai = theta[:m].astype(np.float32), theta[m:].astype(np.float32)
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _score(pred, Y, band):
    """Mean over bands and components of R2 (floored at -1): mimics the per-region fitness."""
    rs = []
    for bnd in np.unique(band):
        for c in (0, 1):
            m = (band == bnd) & np.isfinite(Y[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c].astype(np.float64)
            sst = ((y - y.mean()) ** 2).sum()
            if sst <= 0:
                continue
            rs.append(max(1.0 - ((pred[m, c] - y) ** 2).sum() / sst, -1.0))
    return float(np.mean(rs)) if rs else -1.0


# ------------------------------------------------------------------------- extrapolation guard

def _second_moment(P, Q):
    """Unnormalised Hermitian second moment sum_rows z z^H of the complex regressors."""
    m = P.shape[1]
    H = np.zeros((m, m), dtype=np.complex128)
    for i in range(0, len(P), 500_000):
        Z = P[i:i + 500_000].astype(np.float64) + 1j * Q[i:i + 500_000].astype(np.float64)
        H += Z.T @ Z.conj()
    return H


def _hinv(Hsum, n):
    H = Hsum / max(float(n), 1.0)
    dg = np.real(np.diag(H)).copy()
    if not np.all(np.isfinite(dg)) or dg.max() <= 0:
        return None
    H[np.diag_indices_from(H)] += MAHA_EPS * dg + 1e-12 * dg.max()
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    return Hi if np.all(np.isfinite(Hi)) else None


def _d2(P, Q, Hi):
    """Rotation-invariant Mahalanobis norm z^H H^-1 z of each row."""
    out = np.zeros(len(P))
    for i in range(0, len(P), 500_000):
        Z = P[i:i + 500_000].astype(np.float64) + 1j * Q[i:i + 500_000].astype(np.float64)
        out[i:i + 500_000] = np.maximum(np.real(((Z.conj() @ Hi) * Z).sum(1)), 0.0)
    return out


def _shrink(d2, tau):
    return np.minimum(1.0, np.sqrt(tau / np.maximum(d2, 1e-12))).astype(np.float32)


def _guard(P, Q, tr_idx, va_idx, val_pred, Yv, bv):
    """Choose the d2 quantile on the held-out bands (None = no guard is best), then return
    (Hinv, tau) fitted on all rows."""
    q = DEFAULT_Q
    H_tr = _second_moment(P[tr_idx], Q[tr_idx])
    H_va = _second_moment(P[va_idx], Q[va_idx])
    if val_pred is not None:
        Hi = _hinv(H_tr, len(tr_idx))
        if Hi is None:
            return None
        sub = tr_idx[::max(1, len(tr_idx) // SUB_ROWS)]
        taus = np.quantile(_d2(P[sub], Q[sub], Hi), QUANTS)
        d2v = _d2(P[va_idx], Q[va_idx], Hi)
        best_sc, best_k = _score(val_pred, Yv, bv), -1
        for k, tau in enumerate(taus):
            sc = _score(val_pred * _shrink(d2v, tau)[:, None], Yv, bv)
            if sc > best_sc + 1e-9:
                best_sc, best_k = sc, k
        if best_k < 0:
            return None
        q = QUANTS[best_k]
    Hi = _hinv(H_tr + H_va, len(P))
    if Hi is None:
        return None
    step = max(1, len(P) // SUB_ROWS)
    tau = float(np.quantile(_d2(P[::step], Q[::step], Hi), q))
    if not np.isfinite(tau) or tau <= 0:
        return None
    return Hi, tau


class _MoE(nn.Module):
    def __init__(self, theta, hidden=32):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(N_INV, hidden), nn.Tanh(), nn.Linear(hidden, N_EXPERTS))
        nn.init.zeros_(self.gate[2].weight)       # uniform gate at start: model == ridge
        nn.init.zeros_(self.gate[2].bias)
        a0 = torch.tensor(theta, dtype=torch.float32).view(2, N_REG).T      # (m, 2) = (ar, ai)
        self.A = nn.Parameter(a0.unsqueeze(0).repeat(N_EXPERTS, 1, 1) + 0.02 * torch.randn(N_EXPERTS, N_REG, 2))

    def forward(self, P, Q, S):
        g = torch.softmax(self.gate(S), dim=-1)
        c = torch.einsum("be,ekc->bkc", g, self.A)
        ar, ai = c[..., 0], c[..., 1]
        return torch.stack([(P * ar - Q * ai).sum(1), (Q * ar + P * ai).sum(1)], dim=1)


def _predict(model, P, Q, S, device):
    out = np.zeros((len(P), 2), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(P), 262_144):
            sl = slice(i, i + 262_144)
            out[sl] = model(torch.from_numpy(P[sl]).to(device), torch.from_numpy(Q[sl]).to(device),
                            torch.from_numpy(S[sl]).to(device)).cpu().numpy()
    return out


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device(params.get("device", "cpu") if torch.cuda.is_available() else "cpu")
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # Test features first, so the prediction step can never be starved by training.
    Pt = np.zeros((nt, N_REG), np.float32)
    Qt = np.zeros((nt, N_REG), np.float32)
    St = np.zeros((nt, N_INV), np.float32)
    for i in range(0, nt, CHUNK):
        Pt[i:i + CHUNK], Qt[i:i + CHUNK], St[i:i + CHUNK] = _features(X_test[i:i + CHUNK])

    # Compact training features; interleaved chunk order so an early stop spans the whole record.
    n = len(X_train)
    P = np.zeros((n, N_REG), np.float32)
    Q = np.zeros((n, N_REG), np.float32)
    S = np.zeros((n, N_INV), np.float32)
    done = np.zeros(n, dtype=bool)
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.5 * budget:
            break
        P[i:i + CHUNK], Q[i:i + CHUNK], S[i:i + CHUNK] = _features(X_train[i:i + CHUNK])
        done[i:i + CHUNK] = True
    rows = np.flatnonzero(done)
    if len(rows) == 0:
        return out
    if len(rows) < n:
        P, Q, S = P[rows], Q[rows], S[rows]
    Y = np.asarray(Y_train, dtype=np.float32)[rows] if len(rows) < n else np.asarray(Y_train, dtype=np.float32)
    f = np.asarray(X_train[:, -1], dtype=np.float64)[rows]

    # Latitude bands from f: pseudo-regions for transfer-aware validation (f is never an input).
    band = np.full(len(f), -1)
    fin = np.isfinite(f)
    if fin.any():
        edges = np.quantile(f[fin], np.arange(1, N_BANDS) / N_BANDS)
        band[fin] = np.searchsorted(edges, f[fin])
    val = np.isin(band, VAL_BANDS)
    tr_idx = np.flatnonzero(~val)
    va_idx = np.flatnonzero(val)
    Pv, Qv, Yv, bv = P[va_idx], Q[va_idx], Y[va_idx], band[va_idx]
    can_val = len(tr_idx) >= 1000 and len(va_idx) >= 1000

    # Row weights: pooled or band-balanced; the held-out bands choose.
    modes = [np.isfinite(Y).astype(np.float32)]
    bal = _balanced_weights(Y, band)
    if bal is not None:
        modes.append(bal)
    chosen = None
    for Wm in modes:
        G_tr, b_tr = _gram(P[tr_idx], Q[tr_idx], Y[tr_idx], Wm[tr_idx])
        th = _solve(G_tr, b_tr)
        sc = _score(_lin(Pv, Qv, th), Yv, bv) if (th is not None and can_val) else -np.inf
        if chosen is None or sc > chosen[0] + 1e-9:
            chosen = (sc, Wm, G_tr, b_tr, th)
    _, W, G_tr, b_tr, theta_tr = chosen
    del modes, bal, chosen
    G_va, b_va = _gram(Pv, Qv, Yv, W[va_idx])
    theta_all = _solve(G_tr + G_va, b_tr + b_va)
    if theta_all is None:
        return out
    base = _lin(Pt, Qt, theta_all)

    alpha, corr = 0.0, None
    val_pred = None                                 # held-out-band prediction of the final model
    if theta_tr is not None and can_val:
        lin_v = _lin(Pv, Qv, theta_tr)
        val_pred = lin_v
        try:
            mu = S[tr_idx].mean(0)
            sd = S[tr_idx].std(0) + 1e-6
            for A in (S, St):                       # standardise in place, clip for extrapolation
                A -= mu
                A /= sd
                np.clip(A, -5.0, 5.0, out=A)
            Sv = S[va_idx]
            model = _MoE(theta_tr).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            tP, tQ, tS, tY, tW = (torch.from_numpy(a) for a in (P, Q, S, Y, W))
            best, best_state, bad = _score(lin_v, Yv, bv), None, 0
            for _ in range(min(int(params.get("max_epochs", 20)), 25)):
                model.train()
                perm = torch.from_numpy(rng.permutation(tr_idx))
                stop = False
                for j in range(0, len(perm), BATCH):
                    if (j // BATCH) % 50 == 0 and time.time() - t0 > 0.75 * budget:
                        stop = True
                        break
                    idx = perm[j:j + BATCH]
                    y = torch.nan_to_num(tY[idx].to(device))
                    w = tW[idx].to(device)          # zero where the target is NaN
                    diff = model(tP[idx].to(device), tQ[idx].to(device), tS[idx].to(device)) - y
                    loss = (w * diff * diff).sum() / w.sum().clamp(min=1e-12)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sc = _score(_predict(model, Pv, Qv, Sv, device), Yv, bv)
                if sc > best:
                    best, bad = sc, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                if stop or bad >= 5:
                    break
            if best_state is not None:
                model.load_state_dict(best_state)
                moe_v = _predict(model, Pv, Qv, Sv, device)
                scores = [_score(lin_v + a * (moe_v - lin_v), Yv, bv) for a in ALPHAS]
                k = int(np.argmax(scores))
                if scores[k] > scores[0] + MIN_GAIN:        # ALPHAS[0] = 0 is the pure ridge
                    alpha = ALPHAS[k]
                    corr = _predict(model, Pt, Qt, St, device) - _lin(Pt, Qt, theta_tr)
                    val_pred = lin_v + alpha * (moe_v - lin_v)
        except RuntimeError:                        # e.g. GPU out of memory: fall back to the ridge
            alpha, corr, val_pred = 0.0, None, lin_v

    out = base if corr is None else base + alpha * corr

    # Extrapolation guard on the final prediction; any failure leaves the prediction unguarded.
    try:
        if time.time() - t0 < 0.85 * budget:
            guard = _guard(P, Q, tr_idx, va_idx, val_pred, Yv, bv)
            if guard is not None:
                Hi, tau = guard
                s = _shrink(_d2(Pt, Qt, Hi), tau)
                if np.all(np.isfinite(s)):
                    out = out * s[:, None]
    except Exception:
        pass

    return np.nan_to_num(np.asarray(out, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
