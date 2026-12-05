"""SWOTxAI evolve candidate: equivariant complex ridge with invariant-gated gains (2026-12-03).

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
(dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4 (unused here).
FEATURES = [mdt, ssha_filtered, ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered,
era5_u, era5_v].

THIS CANDIDATE. Stage 1 is the parent: complex (rotation-equivariant) ridge with no intercept,

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

with z_k = geostrophic velocity averaged over the 9x9, 5x5, 3x3 and centre windows (narrower
windows fall back on wider ones, speed capped at GEO_CAP), the 10 m wind W and |W| W.

Stage 2 (new) makes each gain state-dependent while keeping equivariance:

    u + i v = sum_k a_k * rho_k(s) * exp(i phi_k(s)) * z_k,   rho in (0, 2), |phi| < 0.5 rad

where s holds only rotation-invariant scalars (window speeds, disagreement between scales, wind
speed, valid-cell fractions, cosine and sine of the wind-current angle) and (rho, phi) come from
a small MLP whose last layer starts at zero, so training starts exactly at the ridge solution.
The MLP never sees latitude, mdt or absolute direction, so it cannot key on location; it can only
learn when geostrophy or wind deserve more or less trust. A random 5 % holdout decides whether the
gated model or the plain ridge is returned.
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
M = len(WINDOWS) + 2        # complex regressors
NS = 12                     # invariant scalars
BATCH = 16384
EPOCHS = 6
HIDDEN = 64


def _window_idx(w):
    h = w // 2
    c = K // 2
    return [r * K + q for r in range(c - h, c + h + 1) for q in range(c - h, c + h + 1)]


WIN_IDX = {w: np.array(_window_idx(w)) for w in WINDOWS}


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _features(X):
    """Return float32 (P, Q, S): real/imaginary parts of the regressors (n, M) and invariants (n, NS)."""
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
    P += [cu * 0.01, cu * wsp * 0.001]            # scaled to roughly current-sized units
    Q += [cv * 0.01, cv * wsp * 0.001]
    f32 = np.float32
    return np.column_stack(P).astype(f32), np.column_stack(Q).astype(f32), np.column_stack(S).astype(f32)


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
        Pt[i:i + CHUNK], Qt[i:i + CHUNK], St[i:i + CHUNK] = _features(X_test[i:i + CHUNK])

    # Train features + ridge normal equations (the parent model), interleaved chunk order so an
    # early stop on the time budget still spans the whole record.
    n = len(X_train)
    Pa = np.zeros((n, M), np.float32)
    Qa = np.zeros((n, M), np.float32)
    Sa = np.zeros((n, NS), np.float32)
    G = np.zeros((2 * M, 2 * M))
    b = np.zeros(2 * M)
    starts = list(range(0, n, CHUNK))
    done = []
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.5 * budget:
            break
        P, Q, S = _features(X_train[i:i + CHUNK])
        Pa[i:i + CHUNK], Qa[i:i + CHUNK], Sa[i:i + CHUNK] = P, Q, S
        done.append(i)
        P = P.astype(np.float64)
        Q = Q.astype(np.float64)
        Y = np.asarray(Y_train[i:i + CHUNK], dtype=np.float64)
        mu = np.isfinite(Y[:, 0])
        mv = np.isfinite(Y[:, 1])
        Du = np.hstack([P[mu], -Q[mu]])           # u = P.ar - Q.ai
        Dv = np.hstack([Q[mv], P[mv]])            # v = Q.ar + P.ai
        G += Du.T @ Du + Dv.T @ Dv
        b += Du.T @ Y[mu, 0] + Dv.T @ Y[mv, 1]
    dg = np.diag(G).copy()
    if not done or not np.all(np.isfinite(G)) or dg.max() <= 0:
        return out
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    theta = np.linalg.lstsq(G, b, rcond=None)[0]
    ar_np, ai_np = theta[:M], theta[M:]
    ridge_pred = np.column_stack([Pt @ ar_np - Qt @ ai_np, Qt @ ar_np + Pt @ ai_np]).astype(np.float32)
    ridge_pred = np.nan_to_num(ridge_pred, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        if len(done) < len(starts):
            rows = np.concatenate([np.arange(i, min(i + CHUNK, n)) for i in sorted(done)])
            Pa, Qa, Sa = Pa[rows], Qa[rows], Sa[rows]
            Ya = np.asarray(Y_train, dtype=np.float32)[rows]
        else:
            Ya = np.array(Y_train, dtype=np.float32)
        Wa = np.isfinite(Ya).astype(np.float32)
        Ya = np.nan_to_num(Ya, nan=0.0, posinf=0.0, neginf=0.0)
        s_mu = Sa.mean(0, keepdims=True)
        s_sd = Sa.std(0, keepdims=True) + 1e-6
        Sa = (Sa - s_mu) / s_sd
        St = (St - s_mu) / s_sd
        Pc, Qc, Sc = torch.from_numpy(Pa), torch.from_numpy(Qa), torch.from_numpy(Sa)
        Yc, Wc = torch.from_numpy(Ya), torch.from_numpy(Wa)

        gen = torch.Generator().manual_seed(seed)
        m = len(Pc)
        perm = torch.randperm(m, generator=gen)
        n_val = max(1, m // 20)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        net = nn.Sequential(nn.Linear(NS, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 2 * M)).to(dev)
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)              # rho = 1, phi = 0: starts at the ridge solution
        ar = torch.tensor(ar_np, dtype=torch.float32, device=dev)
        ai = torch.tensor(ai_np, dtype=torch.float32, device=dev)

        def batches(idx):
            for j in range(0, len(idx), BATCH):
                k = idx[j:j + BATCH]
                yield (Sc[k].to(dev), Pc[k].to(dev), Qc[k].to(dev), Yc[k].to(dev), Wc[k].to(dev))

        def val_mse():
            net.eval()
            num = den = 0.0
            with torch.no_grad():
                for S, P, Q, Y, W in batches(val_idx):
                    num += float((((_apply(net, S, P, Q, ar, ai) - Y) ** 2) * W).sum())
                    den += float(W.sum())
            return num / max(den, 1.0)

        base = val_mse()
        epochs = max(1, min(int(params.get("max_epochs", EPOCHS)), EPOCHS))
        steps = epochs * (len(tr_idx) // BATCH + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
        stop = False
        for _ in range(epochs):
            net.train()
            ep = tr_idx[torch.randperm(len(tr_idx), generator=gen)]
            for S, P, Q, Y, W in batches(ep):
                if time.time() - t0 > 0.8 * budget:
                    stop = True
                    break
                loss = _masked_mse(_apply(net, S, P, Q, ar, ai), Y, W)
                if not torch.isfinite(loss):
                    stop = True
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            if stop:
                break
        gated = val_mse()
        if not np.isfinite(gated) or gated >= base:
            return ridge_pred                     # gating did not help in-sample holdout: keep the parent
        net.eval()
        with torch.no_grad():
            for i in range(0, nt, CHUNK):
                S = torch.from_numpy(St[i:i + CHUNK]).to(dev)
                P = torch.from_numpy(Pt[i:i + CHUNK]).to(dev)
                Q = torch.from_numpy(Qt[i:i + CHUNK]).to(dev)
                out[i:i + CHUNK] = _apply(net, S, P, Q, ar, ai).float().cpu().numpy()
        bad = ~np.isfinite(out)
        out[bad] = ridge_pred[bad]
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return ridge_pred                         # any failure in the gating stage: parent prediction
