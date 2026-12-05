"""SWOTxAI evolve candidate (wildcard): frame-aligned boosted-tree experts on a complex ridge (2026-12-04).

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

THIS CANDIDATE. No neural network; CPU only.

  1. BASE: complex ridge  u + i v = sum_k a_k z_k  on six rotation-equivariant regressors:
     total geostrophic velocity averaged over 9x9, 3x3, 1x1 (capped), wind W, |W| W, and the
     Ekman-scaled wind W / sqrt(|f|).

  2. EXPERTS: the ridge residual r is rotated into a local frame, t = r conj(e), and its
     along-frame and cross-frame parts are each fitted by gradient-boosted trees on
     ROTATION-INVARIANT inputs: speeds (|z9|, |z3|, |W|, |W|/sqrt|f|), coherence and coverage
     of the 9x9 window, vort/f, div/f, |strain|/f, and z9, z3, W and the (spin-2) strain
     expressed in the frame. The prediction is e F(inv): a regime-dependent gain and veering
     angle. Two frames, fitted in sequence: "geo" (e = direction of the 9x9 geostrophic flow)
     and "wind" (e = wind direction). mdt, the geostrophic anomaly, the mean current and f
     itself are NOT tree inputs (static fields let a model key on location).

  3. ADMISSION: an expert is fitted on the low-latitude half of the training rows and
     predicted on the high-latitude half, and the reverse. Its amplitude alpha in ALPHAS is
     the one that maximises the mean over latitude bands of mean(R2_u, R2_v) floored at -1;
     the expert is dropped unless that beats alpha = 0 by MIN_GAIN.

All fitting uses a strided subsample of SUB_ROWS training rows. max_epochs does not apply
(boosting rounds are fixed at ITERS); the time budget is checked before every tree fit.
"""
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
GEO_CAP = 1.5               # m/s, cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
INV_DXF = 1.0 / (2000.0 * 1e-4)   # (m/s per cell) / f_1e4 -> gradient / f, dimensionless
RO_CLIP = 3.0               # clip on vort/f, div/f, strain/f
CHUNK = 100_000
SUB_ROWS = 400_000          # strided training subsample used for every fit
RIDGE = 1e-2                # relative ridge of the base model
BIN = 0.05                  # f_1e4 width of a latitude band (scoring unit of the admission test)
MIN_BAND = 300              # subsample rows a band needs to be scored
ALPHAS = (0.25, 0.5, 0.75, 1.0)
MIN_GAIN = 0.002            # held-out gain an expert must show
ITERS = 100                 # boosting rounds
FRAME_EPS = {"geo": 1e-3, "wind": 1e-2}   # m/s: below this the frame direction is undefined


def _mask(w):
    h, c = w // 2, K // 2
    m = np.zeros(NC)
    for r in range(c - h, c + h + 1):
        for q in range(c - h, c + h + 1):
            m[r * K + q] = 1.0
    return m


M9, M5, M3 = _mask(9), _mask(5), _mask(3)
DX = (np.arange(NC) % K - K // 2).astype(np.float64)
DY = (np.arange(NC) // K - K // 2).astype(np.float64)
R2 = DX * DX + DY * DY


def _block(X, name):
    i = FEATURES.index(name) * NC
    return np.asarray(X[:, i:i + NC], dtype=np.float64)


def _cap(z):
    return z * np.minimum(1.0, GEO_CAP / np.maximum(np.abs(z), 1e-9))


def _grad(v, okf, m):
    """Least-squares plane slope (per grid cell) of the zero-filled field v over the valid
    cells of the window with mask m; mean-corrected when cells are missing."""
    cnt = okf @ m
    mean = (v @ m) / np.maximum(cnt, 1.0)
    norm = 0.5 * (okf @ (R2 * m))
    good = (cnt >= 3) & (norm > 0)
    inv = np.where(good, 1.0 / np.where(good, norm, 1.0), 0.0)
    gx = (v @ (DX * m) - mean * (okf @ (DX * m))) * inv
    gy = (v @ (DY * m) - mean * (okf @ (DY * m))) * inv
    return gx, gy


def _features(X):
    """Return Z (n, 6) complex ridge regressors, T (n, 9) real invariants, strain (n,) complex
    (spin-2), and |f_1e4| (n,)."""
    gu, gv = _block(X, "ugos_filtered"), _block(X, "vgos_filtered")
    ok = np.isfinite(gu) & np.isfinite(gv)
    gu = np.where(ok, gu, 0.0)
    gv = np.where(ok, gv, 0.0)
    okf = ok.astype(np.float64)

    cnt9 = okf @ M9
    d9 = np.maximum(cnt9, 1.0)
    u9, v9 = (gu @ M9) / d9, (gv @ M9) / d9            # zero when the window is empty
    cnt3 = okf @ M3
    d3 = np.maximum(cnt3, 1.0)
    u3 = np.where(cnt3 > 0, (gu @ M3) / d3, u9)
    v3 = np.where(cnt3 > 0, (gv @ M3) / d3, v9)
    c = NC // 2
    u1 = np.where(ok[:, c], gu[:, c], u3)
    v1 = np.where(ok[:, c], gv[:, c], v3)
    z9, z3, z1 = _cap(u9 + 1j * v9), _cap(u3 + 1j * v3), _cap(u1 + 1j * v1)

    # Coherence of the 9x9 window: |mean|^2 / (|mean|^2 + within-window vector variance).
    m2 = u9 * u9 + v9 * v9
    var = np.maximum((gu * gu + gv * gv).sum(1) / d9 - m2, 0.0)
    q9 = np.where(cnt9 >= 3, m2 / (m2 + var + 1e-8), 0.0)

    wu, wv = _block(X, "era5_u"), _block(X, "era5_v")
    wok = np.isfinite(wu) & np.isfinite(wv)
    wc = np.maximum(wok.sum(1), 1)
    mwu = np.where(wok, wu, 0.0).sum(1) / wc
    mwv = np.where(wok, wv, 0.0).sum(1) / wc
    W = np.where(wok[:, c], wu[:, c], mwu) + 1j * np.where(wok[:, c], wv[:, c], mwv)
    sp = np.abs(W)

    f = np.asarray(X[:, -1], dtype=np.float64)
    f = np.where(np.isfinite(f), f, 1.0)
    fs = np.where(f < 0, -1.0, 1.0) * np.maximum(np.abs(f), F_MIN)
    e = 1.0 / np.sqrt(np.abs(fs))

    ux, uy = _grad(gu, okf, M5)
    vx, vy = _grad(gv, okf, M5)
    k = INV_DXF / fs
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    strain = np.clip((ux - vy) * k, -RO_CLIP, RO_CLIP) + 1j * np.clip((vx + uy) * k, -RO_CLIP, RO_CLIP)

    Z = np.column_stack([z9, z3, z1, W * 0.01, sp * W * 0.001, W * e * 0.01])
    T = np.column_stack([np.abs(z9), np.abs(z3), sp, sp * e, q9, cnt9 / NC, vort, div, np.abs(strain)])
    return (np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(T, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(strain, nan=0.0, posinf=0.0, neginf=0.0),
            np.abs(f))


def _frame(Z, name):
    """Unit complex direction of the frame and its validity mask."""
    z = Z[:, 0] if name == "geo" else Z[:, 3] * 100.0
    a = np.abs(z)
    valid = a > FRAME_EPS[name]
    return np.where(valid, z / np.maximum(a, 1e-12), 1.0 + 0.0j), valid


def _tree_X(Z, T, strain, e):
    """Rotation-invariant tree inputs: scalars plus the vectors expressed in the frame e."""
    ce = np.conj(e)
    cols = [T]
    for a in (Z[:, 0] * ce, Z[:, 1] * ce, Z[:, 3] * 100.0 * ce, strain * ce * ce):
        cols.append(np.column_stack([a.real, a.imag]))
    return np.hstack(cols).astype(np.float32)


def _ridge(Z, Y):
    """Complex ridge; either target component may be NaN. Returns the complex coefficients."""
    P, Q = Z.real, Z.imag
    m = Z.shape[1]
    G = np.zeros((2 * m, 2 * m))
    b = np.zeros(2 * m)
    # u = P.ar - Q.ai ; v = Q.ar + P.ai
    for c, (A, B) in enumerate(((P, -Q), (Q, P))):
        ok = np.isfinite(Y[:, c])
        if not ok.any():
            continue
        D = np.hstack([A[ok], B[ok]])
        G += D.T @ D
        b += D.T @ Y[ok, c]
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return np.zeros(m, dtype=np.complex128)
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    sol = np.linalg.lstsq(G, b, rcond=None)[0]
    if not np.all(np.isfinite(sol)):
        return np.zeros(m, dtype=np.complex128)
    return sol[:m] + 1j * sol[m:]


def _score(pred, Y, bands):
    """Mean over latitude bands of mean(R2_u, R2_v), each band floored at -1."""
    s = []
    for h in np.unique(bands):
        r = bands == h
        if r.sum() < MIN_BAND:
            continue
        r2 = []
        for c, p in enumerate((pred.real, pred.imag)):
            m = r & np.isfinite(Y[:, c])
            if m.sum() < 50:
                continue
            y = Y[m, c]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((p[m] - y) ** 2).sum()) / st)
        if r2:
            s.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(s)) if s else -np.inf


def _fit(X, t, seed, clock):
    """Two boosted-tree regressors (along-frame, cross-frame); None when the budget is short."""
    mods = []
    for y in (t.real, t.imag):
        if time.time() + 2.5 * clock["dt"] > clock["deadline"]:
            return None
        s = time.time()
        m = HistGradientBoostingRegressor(
            max_iter=ITERS, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=200,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
        m.fit(X, y)
        clock["dt"] = max(clock["dt"], time.time() - s)
        mods.append(m)
    return mods


def _apply(mods, XT, e, valid):
    out = (mods[0].predict(XT) + 1j * mods[1].predict(XT)) * e
    return np.where(valid, out, 0.0)


def _expert(XT, e, valid, cur, Y, half, bands, seed, clock):
    """Fit one frame expert on the residual of `cur`; returns (models, alpha, out-of-fold
    correction) or None when it is not admitted."""
    res = (Y[:, 0] - cur.real) + 1j * (Y[:, 1] - cur.imag)
    both = np.isfinite(res)
    t = np.where(both, res, 0.0) * np.conj(e)
    use = valid & both
    oof = np.zeros(len(cur), dtype=np.complex128)
    for a in (0, 1):
        tr = use & (half != a)
        te = half == a
        if tr.sum() < 5000 or te.sum() < 1000:
            return None
        mods = _fit(XT[tr], t[tr], seed, clock)
        if mods is None:
            return None
        oof[te] = _apply(mods, XT[te], e[te], valid[te])
    best, alpha = _score(cur, Y, bands) + MIN_GAIN, 0.0
    for al in ALPHAS:
        sc = _score(cur + al * oof, Y, bands)
        if sc > best:
            best, alpha = sc, al
    if alpha == 0.0:
        return None
    mods = _fit(XT[use], t[use], seed, clock)
    if mods is None:
        return None
    return mods, alpha, oof


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    nt = len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # Strided training subsample (a view; chunks are copied one at a time in _features).
    n = len(X_train)
    stride = max(1, n // SUB_ROWS)
    Xs = X_train[::stride]
    ns = len(Xs)
    parts, idx = [], []
    starts = list(range(0, ns, CHUNK))
    for i in starts[::2] + starts[1::2]:       # interleaved: an early stop still spans the record
        if time.time() - t0 > 0.35 * budget:
            break
        parts.append(_features(Xs[i:i + CHUNK]))
        idx.append(np.arange(i, min(i + CHUNK, ns)))
    if not parts:
        return out
    Z = np.concatenate([p[0] for p in parts])
    T = np.concatenate([p[1] for p in parts])
    strain = np.concatenate([p[2] for p in parts])
    absf = np.concatenate([p[3] for p in parts])
    rows = np.concatenate(idx) * stride
    Y = np.concatenate([np.asarray(Y_train[r[0] * stride:(r[-1] * stride) + 1:stride], dtype=np.float64)
                        for r in idx])
    del parts, idx, rows
    rate = (time.time() - t0) / max(len(Z), 1)
    # Leave room to featurise and predict the test rows.
    clock = {"deadline": t0 + 0.85 * budget - (1.5 * rate * nt + 0.03 * budget + 5.0), "dt": 0.0}

    coef = _ridge(Z, Y)
    cur = Z @ coef
    bands = np.floor(np.nan_to_num(absf) / BIN).astype(np.int64)
    half = (absf > np.median(absf)).astype(np.int64)     # low- / high-latitude halves

    experts = []
    for name in ("geo", "wind"):
        if time.time() > clock["deadline"]:
            break
        try:
            e, valid = _frame(Z, name)
            got = _expert(_tree_X(Z, T, strain, e), e, valid, cur, Y, half, bands, seed, clock)
        except Exception:
            got = None                                   # any failure: expert left out
        if got is not None:
            mods, alpha, oof = got
            experts.append((name, mods, alpha))
            cur = cur + alpha * oof
    del Z, T, strain, Y, cur

    for i in range(0, nt, CHUNK):
        Zt, Tt, st, _ = _features(X_test[i:i + CHUNK])
        p = Zt @ coef
        for name, mods, alpha in experts:
            try:
                e, valid = _frame(Zt, name)
                c = _apply(mods, _tree_X(Zt, Tt, st, e), e, valid)
                if np.all(np.isfinite(c)):
                    p = p + alpha * c
            except Exception:
                pass
        out[i:i + CHUNK, 0] = p.real
        out[i:i + CHUNK, 1] = p.imag
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
