"""SWOTxAI evolve candidate: equivariant complex ridge + invariant-gated gains, both selected
by held-out LATITUDE BANDS instead of in-distribution holdouts (2026-12-03).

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

THIS CANDIDATE. Stage 1: complex (rotation-equivariant) ridge with no intercept,

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

regressors 0-3 = geostrophic velocity averaged over the 9x9, 5x5, 3x3 and centre windows
(narrower windows fall back on wider ones, speed capped at GEO_CAP), 4-5 = 10 m wind W and
|W| W, 6-7 = the Ekman-scaled pair W / sqrt|f| and |W| W / sqrt|f|. NEW: the wind pair (plain or
Ekman), the ridge strength and the weighting (pooled or band-balanced) are chosen by
leave-one-latitude-band-out R2 (floored at -1) from per-band sufficient statistics.

Stage 2: state-dependent gains, equivariance kept:

    u + i v = sum_k a_k * rho_k(s) * exp(i phi_k(s)) * z_k,   rho in (0, 2), |phi| < 0.5 rad

s = rotation-invariant scalars only (window speeds, scale disagreement, wind speed, valid-cell
fractions, cosine / sine of the wind-current angle), standardised and clipped to +-S_CLIP.
NEW: the gate is trained on two thirds of the latitude bands around a ridge fitted WITHOUT the
held-out bands. Its correction (gated - ridge) is added to the full-data ridge with weight
alpha, and alpha > 0 is admitted only if it raises the mean floored R2 of the held-out bands by
MIN_GAIN. The parent's random 5 % holdout approved gating that only fits the training coasts.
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
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
CHUNK = 200_000
M = 8                       # complex regressor superset
SUBSETS = ((0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 6, 7))   # plain wind / Ekman-scaled wind
NS = 12                     # invariant scalars
S_CLIP = 5.0                # clip on standardised invariants (limits gate extrapolation)
BATCH = 16384
EPOCHS = 6
HIDDEN = 64

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")
ALPHAS = (0.25, 0.5, 1.0)   # candidate weights of the gate correction
MIN_GAIN = 0.002            # held-out-band gain the gate must show to be admitted


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _features(X):
    """Return float32 (P, Q, S) and int band: regressors (n, M) real/imag, invariants (n, NS)."""
    n = len(X)
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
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
    wsp = np.hypot(cu, cv)
    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.abs(np.where(np.isfinite(f), f, 1.0))
    e = 1.0 / np.sqrt(np.maximum(f, F_MIN))       # Ekman scaling
    band = np.clip(f / BIN, 0, NG - 1).astype(np.int64)
    # Rotation-invariant scalars (no latitude, no absolute direction).
    g9 = np.hypot(P[0], Q[0])
    den = np.maximum(g9 * wsp, 1e-9)
    live = (g9 > 1e-6) & (wsp > 1e-6)
    S = [
        5.0 * g9,
        5.0 * np.hypot(P[1], Q[1]),
        5.0 * np.hypot(P[2], Q[2]),
        5.0 * np.hypot(P[3], Q[3]),
        5.0 * np.hypot(P[3] - P[0], Q[3] - Q[0]),          # centre vs 9x9 disagreement
        5.0 * np.hypot(P[2] - P[0], Q[2] - Q[0]),          # 3x3 vs 9x9 disagreement
        0.1 * wsp,
        ok.mean(1),
        ok[:, WIN_IDX[3]].mean(1),
        ok[:, c].astype(np.float64),
        np.where(live, (P[0] * cu + Q[0] * cv) / den, 0.0),  # cos(angle wind -> current)
        np.where(live, (P[0] * cv - Q[0] * cu) / den, 0.0),  # sin
    ]
    P += [cu * 0.01, cu * wsp * 0.001, cu * e * 0.01, cu * wsp * e * 0.001]
    Q += [cv * 0.01, cv * wsp * 0.001, cv * e * 0.01, cv * wsp * e * 0.001]
    f32 = np.float32
    cl = lambda a: np.nan_to_num(np.column_stack(a), nan=0.0, posinf=0.0, neginf=0.0).astype(f32)
    return cl(P), cl(Q), cl(S), band


# ------------------------------------------------- per-band ridge (sufficient statistics)

def _accumulate(P, Q, g, Y, S):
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


def _ridge_np(P, Q, theta):
    ar, ai = theta[:M].astype(np.float32), theta[M:].astype(np.float32)
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1. Y holds NaN for invalid."""
    scores = []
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
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if scores else -np.inf


# ------------------------------------------------------------------------- gated gains

def _apply(net, S, P, Q, ar, ai):
    """Gated complex gains applied to the regressors; returns (n, 2)."""
    h = net(S)
    rho = 2.0 * torch.sigmoid(h[:, :M])
    phi = 0.5 * torch.tanh(h[:, M:])
    cs, sn = torch.cos(phi), torch.sin(phi)
    cr = rho * (ar * cs - ai * sn)
    ci = rho * (ar * sn + ai * cs)
    return torch.stack([(P * cr - Q * ci).sum(1), (Q * cr + P * ci).sum(1)], dim=1)


def _masked_mse(pred, Y, W):
    return ((pred - Y) ** 2 * W).sum() / W.sum().clamp_min(1.0)


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if str(params.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available() else "cpu")
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # Test features first: bounded cost, so the prediction step at the end is cheap.
    Pt = np.zeros((nt, M), np.float32)
    Qt = np.zeros((nt, M), np.float32)
    St = np.zeros((nt, NS), np.float32)
    for i in range(0, nt, CHUNK):
        Pt[i:i + CHUNK], Qt[i:i + CHUNK], St[i:i + CHUNK], _ = _features(X_test[i:i + CHUNK])

    # Train features + per-band normal equations, interleaved chunk order so an early stop on
    # the time budget still spans the whole record.
    n = len(X_train)
    Pa = np.zeros((n, M), np.float32)
    Qa = np.zeros((n, M), np.float32)
    Sa = np.zeros((n, NS), np.float32)
    ga = np.zeros(n, np.int64)
    St8 = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    starts = list(range(0, n, CHUNK))
    done = []
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.5 * budget:
            break
        P, Q, S, g = _features(X_train[i:i + CHUNK])
        Pa[i:i + CHUNK], Qa[i:i + CHUNK], Sa[i:i + CHUNK], ga[i:i + CHUNK] = P, Q, S, g
        done.append(i)
        _accumulate(P.astype(np.float64), Q.astype(np.float64), g,
                    np.asarray(Y_train[i:i + CHUNK], dtype=np.float64), St8)
    if not done:
        return out

    # Stage 1: ridge, with wind pair / weighting / ridge strength chosen on held-out bands.
    sst = St8["syy"] - St8["sy"] ** 2 / np.maximum(St8["n"], 1.0)
    folds = [h for h in range(NG) if St8["n"][h].sum() >= N_MIN]
    cols, mode, lam = SUBSETS[0], MODES[0], RIDGES[0]
    if len(folds) >= 3:
        score = -np.inf
        for cand in SUBSETS:
            sc, md, lm = _cv(St8, sst, cand, folds, t0 + 0.6 * budget)
            if sc > score + 1e-9:
                score, cols, mode, lam = sc, cand, md, lm
    W = _weights(St8, sst, mode)
    theta = _solve(St8, W, lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0], MODES[0], RIDGES[0]
        W = _weights(St8, sst, mode)
        theta = _solve(St8, W, lam, cols)
    if theta is None:
        return out
    ridge_pred = np.nan_to_num(_ridge_np(Pt, Qt, theta), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Stage 2: gate trained without the held-out bands, admitted only on those bands.
    try:
        if len(folds) < 3 or time.time() - t0 > 0.7 * budget:
            return ridge_pred
        val_bands = folds[1::3]
        W2 = W.copy()
        W2[val_bands] = 0.0
        if W2.sum() <= 0:
            return ridge_pred
        theta_tr = _solve(St8, W2, lam, cols)
        if theta_tr is None:
            return ridge_pred

        if len(done) < len(starts):
            rows = np.concatenate([np.arange(i, min(i + CHUNK, n)) for i in sorted(done)])
            Pa, Qa, Sa, ga = Pa[rows], Qa[rows], Sa[rows], ga[rows]
            Ya = np.asarray(Y_train, dtype=np.float32)[rows]
        else:
            Ya = np.array(Y_train, dtype=np.float32)
        is_val = np.isin(ga, val_bands)
        val_np = np.nonzero(is_val)[0]
        tr_np = np.nonzero(~is_val)[0]
        if len(val_np) < 1000 or len(tr_np) < 1000:
            return ridge_pred
        Yv = Ya[val_np].copy()                    # keeps NaN: used for the band scores
        gv = ga[val_np]
        Wa = np.isfinite(Ya).astype(np.float32)
        Ya = np.nan_to_num(Ya, nan=0.0, posinf=0.0, neginf=0.0)
        s_mu = Sa.mean(0, keepdims=True)
        s_sd = Sa.std(0, keepdims=True) + 1e-6
        Sa = np.clip((Sa - s_mu) / s_sd, -S_CLIP, S_CLIP)
        St = np.clip((St - s_mu) / s_sd, -S_CLIP, S_CLIP)
        Pc, Qc, Sc = torch.from_numpy(Pa), torch.from_numpy(Qa), torch.from_numpy(Sa)
        Yc, Wc = torch.from_numpy(Ya), torch.from_numpy(Wa)
        gen = torch.Generator().manual_seed(seed)
        tr_idx = torch.from_numpy(tr_np)
        val_idx = torch.from_numpy(val_np)

        net = nn.Sequential(nn.Linear(NS, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 2 * M)).to(dev)
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)              # rho = 1, phi = 0: starts at the ridge solution
        ar = torch.tensor(theta_tr[:M], dtype=torch.float32, device=dev)
        ai = torch.tensor(theta_tr[M:], dtype=torch.float32, device=dev)

        epochs = max(1, min(int(params.get("max_epochs", EPOCHS)), EPOCHS))
        steps = epochs * (len(tr_idx) // BATCH + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
        stop = False
        for _ in range(epochs):
            net.train()
            ep = tr_idx[torch.randperm(len(tr_idx), generator=gen)]
            for j in range(0, len(ep), BATCH):
                if time.time() - t0 > 0.8 * budget:
                    stop = True
                    break
                k = ep[j:j + BATCH]
                pred = _apply(net, Sc[k].to(dev), Pc[k].to(dev), Qc[k].to(dev), ar, ai)
                loss = _masked_mse(pred, Yc[k].to(dev), Wc[k].to(dev))
                if not torch.isfinite(loss):
                    return ridge_pred
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            if stop:
                break

        net.eval()

        def gated(Sx, Px, Qx, idx=None):
            m = len(Sx) if idx is None else len(idx)
            res = np.zeros((m, 2), np.float32)
            with torch.no_grad():
                for i in range(0, m, CHUNK):
                    k = slice(i, i + CHUNK) if idx is None else idx[i:i + CHUNK]
                    res[i:i + CHUNK] = _apply(net, Sx[k].to(dev), Px[k].to(dev), Qx[k].to(dev), ar, ai).float().cpu().numpy()
            return res

        # Admission on the held-out bands: ridge_tr + alpha * (gated_tr - ridge_tr).
        base_v = _ridge_np(Pa[val_np], Qa[val_np], theta_tr).astype(np.float64)
        delta_v = gated(Sc, Pc, Qc, val_idx).astype(np.float64) - base_v
        if not np.all(np.isfinite(delta_v)):
            return ridge_pred
        best, alpha = _band_score(base_v, Yv, gv, val_bands) + MIN_GAIN, 0.0
        if not np.isfinite(best):
            return ridge_pred
        for a in ALPHAS:
            sc = _band_score(base_v + a * delta_v, Yv, gv, val_bands)
            if sc >= best:
                best, alpha = sc, a
        if alpha <= 0.0:
            return ridge_pred                     # gate did not transfer to unseen bands

        delta_t = gated(torch.from_numpy(St), torch.from_numpy(Pt), torch.from_numpy(Qt)) - _ridge_np(Pt, Qt, theta_tr)
        out = ridge_pred + alpha * delta_t.astype(np.float32)
        bad = ~np.isfinite(out)
        out[bad] = ridge_pred[bad]
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        return ridge_pred                         # any failure in the gating stage: ridge prediction
