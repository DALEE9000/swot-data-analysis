"""SWOTxAI evolve candidate (wildcard): gated mixture of rotation-equivariant complex-linear experts (2026-12-04).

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

THIS CANDIDATE. The lineage so far is ONE complex ridge u + i v = sum_k a_k z_k over rotation-
equivariant stencil moments z_k, with post-hoc amplitude shrinks. Here the predictive core is a
GATED MIXTURE OF EXPERTS over flow regimes, trained end to end:

    u + i v = sum_k c_k(s) z_k,     c(s) = sum_e softmax(gate(s))_e a_e

  z_k : 16 complex regressors reused from the lineage's plumbing (multi-scale geostrophic
        means, wind, |W| W, Ekman-scaled wind, geostrophic anomaly, ssha plane-fit geostrophy,
        coherence- and coverage-attenuated means), each divided by its training rms.
  a_e : N_EXP complex coefficient vectors (gain + veering angle per regressor, per expert).
  s   : 12 ROTATION-INVARIANT, label-free regime descriptors of the row: geostrophic speed
        (9x9 and centre), wind speed, anomaly speed, 9x9 coherence and coverage, mismatch
        between the ssha-gradient velocity and the product velocity, vorticity / f,
        divergence / f, strain / f, and the cosine and sine of the wind-to-current angle.
        Standardised and clipped to +-3. No mdt, no latitude: the gate cannot key on location.

Because the gate sees invariants only and each expert is complex-linear, the whole model stays
rotation-equivariant, and every row's coefficients are a CONVEX combination of the experts'
coefficients, so an unseen coast cannot push the map outside the hull of the learned linear
models. Experts start at the closed-form complex ridge (plus noise to break symmetry).

TRANSFER-AWARE TRAINING. Loss: masked squared error weighted by the inverse target variance of
the row's latitude band (clipped), which is what per-region R2 rewards. Stage 1 holds out every
third populated latitude band, early-stops on the mean floored band R2, and compares with the
complex ridge fitted on the same training bands. Only if the mixture wins by MIN_GAIN is it
refitted on all rows for the selected number of epochs (stage 2); otherwise the prediction is
the plain complex ridge. Training rows are a strided subsample of at most N_MAX rows.
"""
import time

import torch  # before any numpy BLAS use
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

M0 = 22                                              # regressors returned by _features
USE = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18)   # regressors given to the experts
R = len(USE)
NGATE = 12                  # regime descriptors
C0 = NGATE + 2 * R          # first target column of the packed training tensor

N_MAX = 2_000_000           # training rows kept (strided subsample)
BIN = 0.05                  # width of a latitude band in f_1e4 units
NB = 32                     # number of bands
BAND_MIN = 1000             # rows a band needs to count as populated
RIDGE = 1e-3                # relative ridge of the closed-form initial / fallback solution
N_EXP = 4                   # experts
HID = 32                    # gate hidden width
LR = 2e-3
BATCH = 8192
MAX_EPOCHS = 20
PATIENCE = 4
FALLBACK_EPOCHS = 6         # epochs when too few bands exist to validate
MIN_GAIN = 0.002            # held-out-band gain over the ridge needed to use the mixture
PRED_CAP = 3.0              # m/s clip on the output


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
    """Least-squares plane slope (per grid cell) of the zero-filled field v over the valid cells
    of window w. Exact for a full window; mean-corrected when cells are missing."""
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
    """Wiener factor q = |mean|^2 / (|mean|^2 + within-window vector variance) and the valid-
    cell count of window w. q = 0 when fewer than 3 cells are valid."""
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
    """Return (P, Q): real / imaginary parts of the M0 complex regressors (lineage plumbing).
    0-3 geostrophic means over 9x9, 5x5, 3x3, 1x1; 4-5 wind and |W| W; 6-7 the same Ekman-
    scaled; 8-9 geostrophic anomaly over 9x9, 3x3; 10-12 ssha plane-fit geostrophy; 13-15
    (vort/f) z5, (div/f) z5, (strain/f) conj(z5); 16-18 q9 z9, q5 z5, c9 z9; 19-21 unused here.
    xs, ys = +-1 are the orientation of the stencil axes."""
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

    P = P + [cu * 0.01, cu * sp * 0.001, cu * e * 0.01, cu * sp * e * 0.001] + Pa + Pg + Pt + Pc + Pn
    Q = Q + [cv * 0.01, cv * sp * 0.001, cv * e * 0.01, cv * sp * e * 0.001] + Qa + Qg + Qt + Qc + Qn
    return _clean(np.column_stack(P)), _clean(np.column_stack(Q))


def _bands(X):
    f = np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))
    return np.clip(f / BIN, 0, NB - 1).astype(np.int64)


def _gate_inputs(P, Q):
    """Rotation-invariant regime descriptors (n, NGATE) from the M0 complex regressors."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    def mag(k):
        return np.hypot(P[:, k], Q[:, k])

    z9, z5, z1, an = mag(0), mag(1), mag(3), mag(8)
    w = mag(4) * 100.0                                   # m/s
    q9 = np.clip(mag(16) / (z9 + 1e-6), 0.0, 1.0)
    c9 = np.clip(mag(18) / (z9 + 1e-6), 0.0, 1.0)
    mis = np.hypot(P[:, 12] - P[:, 2], Q[:, 12] - Q[:, 2])
    d5 = z5 * z5 + 1e-6
    vort = np.clip((P[:, 13] * P[:, 1] + Q[:, 13] * Q[:, 1]) / d5, -RO_CLIP, RO_CLIP)
    div = np.clip((P[:, 14] * P[:, 1] + Q[:, 14] * Q[:, 1]) / d5, -RO_CLIP, RO_CLIP)
    strain = np.clip(mag(15) / (z5 + 1e-3), 0.0, 1.5 * RO_CLIP)
    den = mag(4) * z9 + 1e-9
    cos = (P[:, 4] * P[:, 0] + Q[:, 4] * Q[:, 0]) / den      # wind relative to the 9x9 current
    sin = (Q[:, 4] * P[:, 0] - P[:, 4] * Q[:, 0]) / den
    return _clean(np.column_stack([
        np.log1p(z9 / 0.1), np.log1p(z1 / 0.1), np.log1p(w / 5.0), np.log1p(an / 0.1), q9, c9,
        np.log1p(mis / 0.1), vort, div, strain, cos, sin])).astype(np.float32)


def _ridge(Pn, Qn, Y, w, idx):
    """Weighted complex ridge on rows idx: returns (ar, ai), u + i v = sum (ar + i ai) z."""
    G = np.zeros((2 * R, 2 * R))
    b = np.zeros(2 * R)
    for s in range(0, len(idx), 500_000):
        r = idx[s:s + 500_000]
        P, Q = Pn[r].astype(np.float64), Qn[r].astype(np.float64)
        y, ww = Y[r].astype(np.float64), w[r].astype(np.float64)
        for c, (A, B) in enumerate(((P, -Q), (Q, P))):
            m = np.isfinite(y[:, c])
            if not m.any():
                continue
            D = np.hstack([A[m], B[m]])
            G += (D * ww[m, None]).T @ D
            b += D.T @ (ww[m] * y[m, c])
    dg = np.diag(G).copy()
    if not np.all(np.isfinite(G)) or dg.max() <= 0:
        return np.zeros(R), np.zeros(R)
    G[np.diag_indices_from(G)] += RIDGE * dg + 1e-12 * dg.max()
    sol = _clean(np.linalg.lstsq(G, b, rcond=None)[0])
    return sol[:R], sol[R:]


def _lin_predict(Pn, Qn, ar, ai):
    P, Q = Pn.astype(np.float64), Qn.astype(np.float64)
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


def _band_score(pred, Y, g, bands):
    """Mean over bands of mean(R2_u, R2_v), each band floored at -1."""
    scores = []
    for h in bands:
        rows = g == h
        r2 = []
        for c in range(2):
            y = Y[rows, c].astype(np.float64)
            m = np.isfinite(y)
            if m.sum() < 50:
                continue
            y = y[m]
            st = float(((y - y.mean()) ** 2).sum())
            if st > 0:
                r2.append(1.0 - float(((pred[rows, c][m] - y) ** 2).sum()) / st)
        if r2:
            scores.append(max(float(np.mean(r2)), -1.0))
    return float(np.mean(scores)) if scores else -np.inf


class _MoE(torch.nn.Module):
    """u + i v = sum_k c_k(s) z_k, c(s) a convex combination of N_EXP complex coefficient rows."""

    def __init__(self, ar, ai, gen):
        super().__init__()
        self.gate = torch.nn.Sequential(torch.nn.Linear(NGATE, HID), torch.nn.Tanh(), torch.nn.Linear(HID, N_EXP))
        with torch.no_grad():
            self.gate[2].weight.mul_(0.1)
            self.gate[2].bias.zero_()
        a = torch.tensor(np.stack([ar, ai]), dtype=torch.float32)            # (2, R)
        rms = a.pow(2).mean().sqrt()
        self.A = torch.nn.Parameter(a[:, None, :] + 0.1 * rms * torch.randn(2, N_EXP, R, generator=gen))

    def forward(self, S, P, Q):
        w = torch.softmax(self.gate(S), dim=1)
        cr, ci = w @ self.A[0], w @ self.A[1]
        return torch.stack([(cr * P - ci * Q).sum(1), (cr * Q + ci * P).sum(1)], dim=1)


def _torch_predict(model, FE, device):
    """FE: CPU tensor (n, C0) = [S, P, Q]. Returns a float64 numpy array (n, 2)."""
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(FE), 262_144):
            b = FE[s:s + 262_144].to(device)
            out.append(model(b[:, :NGATE], b[:, NGATE:NGATE + R], b[:, NGATE + R:C0]).cpu())
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros((0, 2))


def _fit(ALL, idx, ar, ai, epochs, device, gen, deadline, val=None):
    """Train the mixture on rows idx of the packed CPU tensor ALL = [S, P, Q, y, mask, w].
    val = (FE_val, Y_val, g_val, bands): early stopping on the held-out-band score.
    Returns (model, best score, best epoch, epochs run)."""
    model = _MoE(ar, ai, gen).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_sc, best_ep, best_state = -np.inf, 0, None
    run = 0
    stop = False
    for ep in range(1, epochs + 1):
        model.train()
        perm = idx[torch.randperm(len(idx), generator=gen)]
        for s in range(0, len(perm), BATCH):
            if time.time() > deadline:
                stop = True
                break
            b = ALL[perm[s:s + BATCH]].to(device)
            pred = model(b[:, :NGATE], b[:, NGATE:NGATE + R], b[:, NGATE + R:C0])
            m = b[:, C0 + 2:C0 + 4]
            loss = (b[:, -1:] * m * (pred - b[:, C0:C0 + 2]) ** 2).sum() / m.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if stop:
            break
        run = ep
        if val is not None:
            sc = _band_score(_torch_predict(model, val[0], device), val[1], val[2], val[3])
            if np.isfinite(sc) and sc > best_sc + 1e-4:
                best_sc, best_ep = sc, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif ep - best_ep >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_sc, best_ep, run


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    seed = int(params.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = str(params.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    n, nt = len(X_train), len(X_test)
    out = np.zeros((nt, 2), dtype=np.float32)

    # Features of a strided subsample of the training rows (chunk order interleaved so an
    # early stop on the time budget still spans the whole record).
    stride = max(1, -(-n // N_MAX))
    span = CHUNK * stride
    starts = list(range(0, n, span))
    Ps, Qs, Gs, Ys = [], [], [], []
    xs = ys = None
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.40 * budget:
            break
        Xc = np.asarray(X_train[i:i + span:stride])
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
        Ps.append(P.astype(np.float32))
        Qs.append(Q.astype(np.float32))
        Gs.append(_bands(Xc))
        Ys.append(np.asarray(Y_train[i:i + span:stride], dtype=np.float32))
    if not Ps:
        return out
    P, Q, g, Y = np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Gs), np.concatenate(Ys)
    del Ps, Qs, Gs, Ys
    N = len(P)
    rate = (time.time() - t0) / max(N, 1)
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.88 * budget - (1.3 * rate * nt + 5.0)

    S = _gate_inputs(P, Q)
    mu, sd = S.mean(0), S.std(0) + 1e-6
    S = np.clip((S - mu) / sd, -3.0, 3.0).astype(np.float32)
    use = np.array(USE)
    Pn, Qn = P[:, use], Q[:, use]
    del P, Q
    sc = (np.sqrt((Pn.astype(np.float64) ** 2 + Qn.astype(np.float64) ** 2).mean(0)) + 1e-9).astype(np.float32)
    Pn = Pn / sc
    Qn = Qn / sc

    # Row weights: inverse target variance of the latitude band (what per-region R2 rewards).
    ok = np.isfinite(Y)
    y0 = np.where(ok, Y, 0.0).astype(np.float64)
    cnt = np.bincount(g, minlength=NB)
    bv = np.zeros(NB)
    bc = np.zeros(NB)
    for c in range(2):
        nc = np.bincount(g, weights=ok[:, c].astype(np.float64), minlength=NB)
        s1 = np.bincount(g, weights=y0[:, c], minlength=NB)
        s2 = np.bincount(g, weights=y0[:, c] ** 2, minlength=NB)
        var = s2 / np.maximum(nc, 1.0) - (s1 / np.maximum(nc, 1.0)) ** 2
        good = (nc >= 50) & (var > 0)
        bv += np.where(good, var, 0.0)
        bc += good
    bv = np.where(bc > 0, bv / np.maximum(bc, 1.0), np.nan)
    ref = np.nanmedian(bv) if np.isfinite(bv).any() else 1.0
    w = np.clip(np.nan_to_num(ref / bv[g], nan=1.0, posinf=1.0), 0.25, 4.0).astype(np.float32)

    ALL = torch.from_numpy(np.hstack([S, Pn, Qn, y0.astype(np.float32), ok.astype(np.float32), w[:, None]]))
    del S, y0
    max_ep = max(1, min(int(params.get("max_epochs", MAX_EPOCHS)), MAX_EPOCHS))
    all_idx = np.arange(N)
    pop = [h for h in range(NB) if cnt[h] >= BAND_MIN]
    model = None
    use_moe = time.time() < deadline
    refit = use_moe
    epochs = min(max_ep, FALLBACK_EPOCHS)
    try:
        if use_moe and len(pop) >= 6:
            # Stage 1: every third populated latitude band held out.
            vb = pop[1::3]
            vmask = np.isin(g, vb)
            tr, vi = np.nonzero(~vmask)[0], np.nonzero(vmask)[0]
            ar, ai = _ridge(Pn, Qn, Y, w, tr)
            s_lin = _band_score(_lin_predict(Pn[vi], Qn[vi], ar, ai), Y[vi], g[vi], vb)
            t1 = time.time()
            val = (ALL[torch.from_numpy(vi)][:, :C0].contiguous(), Y[vi], g[vi], vb)
            model, s_moe, epochs, run = _fit(ALL, torch.from_numpy(tr), ar, ai, max_ep, device, gen,
                                             t1 + 0.5 * (deadline - t1), val)
            per_ep = (time.time() - t1) / max(run, 1)
            use_moe = epochs > 0 and s_moe > s_lin + MIN_GAIN
            refit = use_moe and time.time() + 1.3 * per_ep * epochs * N / max(len(tr), 1) < deadline
        ar, ai = _ridge(Pn, Qn, Y, w, all_idx)
        if use_moe and refit:
            # Stage 2 (or the only stage when bands are too few to validate): all rows.
            model, _, _, _ = _fit(ALL, torch.from_numpy(all_idx), ar, ai, epochs, device, gen, deadline)
    except Exception:
        use_moe = False                                   # any failure: plain complex ridge
        ar, ai = _ridge(Pn, Qn, Y, w, all_idx)
    if model is None:
        use_moe = False
    del ALL, Pn, Qn

    for i in range(0, nt, CHUNK):
        Xc = np.asarray(X_test[i:i + CHUNK])
        P, Q = _features(Xc, xs, ys)
        Pt = (P[:, use] / sc).astype(np.float32)
        Qt = (Q[:, use] / sc).astype(np.float32)
        pred = None
        if use_moe:
            try:
                St = np.clip((_gate_inputs(P, Q) - mu) / sd, -3.0, 3.0).astype(np.float32)
                pred = _torch_predict(model, torch.from_numpy(np.hstack([St, Pt, Qt])), device)
                if not np.all(np.isfinite(pred)):
                    pred = None
            except Exception:
                pred = None
        if pred is None:
            pred = _lin_predict(Pt, Qt, ar, ai)
        out[i:i + len(Xc)] = np.clip(pred, -PRED_CAP, PRED_CAP).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _demo():
    """Self-checks: rotation equivariance of the mixture, and an end-to-end run on synthetic rows."""
    gen = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    model = _MoE(rng.normal(size=R), rng.normal(size=R), gen)
    S = torch.randn(50, NGATE, generator=gen)
    P = torch.randn(50, R, generator=gen)
    Q = torch.randn(50, R, generator=gen)
    c, s = np.cos(0.7), np.sin(0.7)
    a = model(S, P, Q)
    b = model(S, c * P - s * Q, s * P + c * Q)
    assert torch.allclose(b[:, 0], c * a[:, 0] - s * a[:, 1], atol=1e-4)
    assert torch.allclose(b[:, 1], s * a[:, 0] + c * a[:, 1], atol=1e-4)

    n = 40_000
    X = rng.normal(size=(n, len(FEATURES) * NC + 1)).astype(np.float32) * 0.2
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, -1] = rng.uniform(0.4, 1.3, n)
    cu = np.nan_to_num(X[:, 2 * NC + 40])
    cv = np.nan_to_num(X[:, 3 * NC + 40])
    gain = np.where(np.hypot(cu, cv) > 0.25, 0.3, 1.0)       # regime-dependent gain
    Y = np.column_stack([gain * cu, gain * cv]).astype(np.float32) + rng.normal(size=(n, 2)).astype(np.float32) * 0.02
    Y[rng.random(Y.shape) < 0.05] = np.nan
    pred = train_and_predict(X[:30_000], Y[:30_000], X[30_000:], {"seed": 0, "device": "cpu", "max_epochs": 8, "time_budget_s": 120.0})
    assert pred.shape == (10_000, 2) and np.all(np.isfinite(pred))
    yt = Y[30_000:]
    m = np.isfinite(yt[:, 0])
    r2 = 1.0 - ((pred[m, 0] - yt[m, 0]) ** 2).sum() / ((yt[m, 0] - yt[m, 0].mean()) ** 2).sum()
    assert r2 > 0.5, r2
    return r2


if __name__ == "__main__":
    print("ok", _demo())
