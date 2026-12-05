"""SWOTxAI evolve candidate.

CONTRACT — the harness calls exactly this function; keep the signature:

    train_and_predict(X_train, Y_train, X_test, params) -> np.ndarray

  X_train : float32 (n_train, d) feature matrix; may contain NaN (stencil
            padding at swath edges).
  Y_train : float32 (n_train, 2) targets (u, v) in m/s; NaN marks an invalid
            component (train on the valid entries only).
  X_test  : float32 (n_test, d).
  params  : dict with keys:
              seed          - int, seed all RNGs with this
              device        - "cuda" or "cpu"
              max_epochs    - int, do not train longer than this many epochs
              time_budget_s - float, soft wall-clock budget for training

  Returns predictions for X_test, shape (n_test, 2), finite everywhere.

Everything below the contract may be rewritten freely. Allowed imports:
numpy, torch, math, random, time, copy, typing, dataclasses, collections,
itertools, functools, warnings, sklearn, scipy. No file, network, or OS access.


INPUT LAYOUT (transfer run, 2026-12-02). Columns are FEATURES x (9 x 9)
stencil cells, feature-major, cells row-major (dy outer, dx inner, centre at
index 40), followed by ONE extra column, f_1e4 (Coriolis parameter x 1e4).

COMMITTEE OF LATITUDE-BLOCK EXPERTS WITH DISAGREEMENT SHRINKAGE (wildcard,
this generation's one change; replaces the stencil CNN of gen004_02 -
gen014_03). The predictor is closed-form, no gradient training:

    (u, v) = lam(row) * linear(V; c)
    lam    = |p0|^2 / (|p0|^2 + KAPPA * D),   p0 = linear(V; c)
    D      = mean_g |p_g - mean_g p_g|^2,     p_g = linear(V; c_g)

  * linear(V; c): the complex-gain model on the six row vectors (below),
    fitted with the half-adversarial band-robust objective of gen003_01 and
    shrunk per vector (gen005_00), exactly as in gen014_03.
  * c_g: one expert per contiguous latitude block (up to N_BLOCKS), ridge
    gains from that block's normal equations alone, multiplied by the same
    per-vector shrinkage. Blocks with fewer than MIN_BLOCK_ROWS rows field
    no expert.
  * D is the spread of the expert predictions for this row: large when the
    training coasts disagree about this row's mix of geostrophy, mean
    current and wind, which is the measurable proxy for "the training-coast
    gains do not apply here". lam is a Wiener-style factor, a scalar
    function of magnitudes, so the predictor stays rotation-equivariant.
  * KAPPA is chosen from KAPPA_GRID by leave-one-latitude-block-out: for
    each held-out block the central gains and the experts are refitted
    without it, and the weighted error of lam * p0 on that block's rows is
    averaged over blocks. KAPPA = 0 (committee off) is on the grid.

Motivation: every candidate so far scored R^2 of -1 to -3 on the Gulf of
Alaska when it was held out; a prediction near zero there would gain about
0.1 of fitness. Global shrinkage costs skill on coasts that transfer; the
committee shrinks only the rows whose prediction rests on gains the training
coasts themselves disagree on.

ROW VECTORS (gen014_03): K_LIN = 6: 9x9-mean geostrophy g9, wind,
wind|wind|, mean current (ugos - ugosa, inner 3x3), and the square-root
compressed companions c(g9), c(mean current) with
c(x) = x * (|x|^2 + COMP_E^2)^(-1/4).

MEAN CURRENT SHARES THE LATITUDE ATTENUATION (gen012_02). Every f0
candidate of the leave-one-latitude-block-out search carries its own
attenuated copy of every SWOT-derived vector, with
w(f) = f^2 / (f^2 + f0^2); the test rows use the chosen f0 for all of them.

LATITUDE ATTENUATION AS A PRIOR (gen011_03). The candidate order is 25, 40,
15 degrees, none and F0_TOL is 0.004: f0 = 25 degrees is kept unless another
value beats it by more than the tolerance on leave-one-latitude-block-out
error, and it is also the fallback when the blocks are too few to search.

SPARSE-STENCIL SUPPORT GATE (gen008_03). Every SWOT-derived vector is
multiplied by a per-row gate

    s(q) = clip((q - GATE_LO * q_hi) / (q_hi - GATE_LO * q_hi), 0, 1),

q the fraction of stencil cells with valid ugos, vgos and ssha, q_hi the
GATE_Q quantile of q over the centre-valid training rows (capped at
GATE_MAX). The wind terms (ERA5, always valid) are untouched.

No location or absolute orientation enters the model. ugosa / vgosa are
used only for the mean-current vectors.

MEMORY: the extended candidate basis is 18 vectors x 2 float32 = 144 bytes
per row over every training row (no validation block is held back: there is
no network to early-stop). The committee search uses at most CV_ROWS rows
per block.
"""
import math
import warnings

import numpy as np


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
KF = 9                     # stencil window stored in data.npz
NC = KF * KF
CI = NC // 2
_OFF = (KF - 3) // 2
I3 = [(_OFF + dy) * KF + (_OFF + dx) for dy in range(3) for dx in range(3)]
iH, iU, iV, iUA, iVA, iWU, iWV = (FEATURES.index(f) * NC for f in (
    "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered",
    "vgosa_filtered", "era5_u", "era5_v"))
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
# Row vectors of the linear model: g9, wind, wind|wind|, mean current,
# compressed g9, compressed mean current.
K_LIN = 6
SWOT_VECS = [0, 3, 4, 5]   # SWOT-derived vectors: gated and latitude attenuated
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
N0_BAND = 2000.0           # count offset: tiny bands do not get a full band's weight
VAR_FLOOR = 0.05           # band variance floor, as a fraction of the global variance
W_CLIP = (0.02, 20.0)      # clip on mean-1 entry weights
LAM_REL = 0.1              # ridge of the closed-form gains, relative to trace(G)/dim
RHO = 0.5                  # share of the objective given to the worst band
DRO_ITERS = 400            # exponentiated-gradient steps on the band mixture
DRO_ETA = 4.0
MIN_BAND_ROWS = 20_000     # smaller bands count in the mean but cannot be the adversary
# Candidate half-attenuation Coriolis values (f_1e4 units), in order of
# preference: 25 deg is the prior and comes first, then 40 deg, 15 deg, and
# no attenuation (0.0) last. Each applies to every SWOT-derived vector.
F0_GRID = tuple(TWO_OMEGA_1E4 * math.sin(math.radians(lat))
                for lat in (25.0, 40.0, 15.0)) + (0.0,)
F0_TOL = 0.004             # keep the earliest candidate within this of the best CV (1 - R^2)
SHRINK_SWEEPS = 200        # coordinate-descent sweeps of the per-vector shrinkage
GATE_Q = 0.01              # training quantile of the valid-cell fraction = edge of support
GATE_LO = 0.75             # gate reaches zero at this fraction of the support edge
GATE_MAX = 0.5             # never gate a row with more than this valid-cell fraction
GATE_MIN_ROWS = 1000       # fewer centre-valid training rows: gate off
# Committee (this generation).
MIN_BLOCK_ROWS = 20_000    # a latitude block needs this many rows to field an expert
MIN_EXPERTS = 3            # fewer experts: committee off (lam = 1)
KAPPA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
CV_ROWS = 150_000          # rows per held-out block in the KAPPA search


def _nz(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _fw(f_col, f0):
    """Latitude attenuation of geostrophic vectors, w = f^2 / (f^2 + f0^2),
    float32 (n,). f0 <= 0 or a non-finite f gives 1 (no attenuation)."""
    f = np.asarray(f_col, dtype=np.float64)
    if f0 <= 0:
        return np.ones(len(f), dtype=np.float32)
    f2 = f * f
    w = f2 / (f2 + f0 * f0)
    return np.where(np.isfinite(w), w, 1.0).astype(np.float32)


def _bands(f_col):
    """Occupied 2-degree latitude bands from the Coriolis column.
    Returns (band_rank (n,), band_counts (n_bands,))."""
    s = np.clip(np.nan_to_num(f_col.astype(np.float64), nan=0.0) / TWO_OMEGA_1E4,
                -1.0, 1.0)
    band = np.floor(np.degrees(np.arcsin(s)) / BAND_DEG).astype(np.int64)
    _, inv, counts = np.unique(band, return_inverse=True, return_counts=True)
    return inv.reshape(-1), counts


def _group_r2_weights(Ys, mask, band_rank, n_bands):
    """Per-entry weights (n, 2), zero where the target is invalid, such that
    sum(w * err^2) / sum(w) is (up to clipping) the mean over latitude bands
    and components of MSE / band variance = 1 - R^2."""
    W = np.zeros(mask.shape, dtype=np.float64)
    valid_all = mask > 0
    gv = []
    for c in range(2):
        yc = Ys[valid_all[:, c], c].astype(np.float64)
        gv.append(float(yc.var()) if len(yc) > 1 else 1.0)
    gvar = float(np.mean(gv))
    gvar = gvar if np.isfinite(gvar) and gvar > 1e-12 else 1.0
    for c in range(2):
        valid = valid_all[:, c]
        br = band_rank[valid]
        yc = Ys[valid, c].astype(np.float64)
        cnt = np.bincount(br, minlength=n_bands).astype(np.float64)
        s1 = np.bincount(br, weights=yc, minlength=n_bands)
        s2 = np.bincount(br, weights=yc * yc, minlength=n_bands)
        safe = np.maximum(cnt, 1.0)
        var = np.maximum(s2 / safe - (s1 / safe) ** 2, VAR_FLOOR * gvar)
        wb = 1.0 / ((cnt + N0_BAND) * var)
        W[valid, c] = wb[br]
    tot = valid_all.sum()
    if tot > 0 and W.sum() > 0:
        W /= W.sum() / tot
        W = np.where(valid_all, np.clip(W, W_CLIP[0], W_CLIP[1]), 0.0)
        W /= W.sum() / tot
    else:
        W = valid_all.astype(np.float64)
    return _nz(W).astype(np.float32)


def _gate(q, q_hi):
    """Sparse-stencil support gate (gen008_03), float32 (n,): 0 at
    q <= GATE_LO * q_hi, 1 at q >= q_hi, linear between. q_hi <= 0 or a
    non-finite q gives 1 (gate off)."""
    if not (q_hi > 0):
        return np.ones(len(q), dtype=np.float32)
    lo = GATE_LO * q_hi
    s = np.clip((np.asarray(q, dtype=np.float64) - lo) / max(q_hi - lo, 1e-6), 0.0, 1.0)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def _compress(x, y):
    """Direction-preserving square-root compression of a vector field:
    (x, y) * (x^2 + y^2 + COMP_E^2)^(-1/4). Linear below COMP_E, square-root
    above it; rotation-equivariant."""
    k = (x * x + y * y + COMP_E * COMP_E) ** -0.25
    return x * k, y * k


def _lin_vectors(X, chunk=200_000):
    """Raw matrix -> (V, q, cen). V (n, K_LIN, 2): row vectors in physical
    units, NOT yet latitude attenuated or gated:
      0 9x9 mean geostrophic velocity over the valid cells,
      1 wind, 2 wind*|wind|,
      3 mean current (ugos - ugosa over the inner 3x3, static per cell),
      4 compressed vector 0, 5 compressed vector 3.
    q (n,) float32: fraction of the 81 stencil cells with finite ugos, vgos
    and ssha. cen (n,) bool: the centre ssha is finite."""
    assert X.shape[1] == len(FEATURES) * NC + 1, X.shape
    n = len(X)
    out = np.zeros((n, K_LIN, 2), dtype=np.float32)
    q = np.zeros(n, dtype=np.float32)
    cen = np.zeros(n, dtype=bool)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        U, Vv = X[i:j, iU:iU + NC], X[i:j, iV:iV + NC]
        Hh = np.isfinite(X[i:j, iH:iH + NC])
        q[i:j] = (np.isfinite(U) & np.isfinite(Vv) & Hh).mean(axis=1)
        cen[i:j] = Hh[:, CI]
        U3, V3 = U[:, I3], Vv[:, I3]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u9, v9 = np.nanmean(U, axis=1), np.nanmean(Vv, axis=1)
            wu = np.nanmean(X[i:j, iWU:iWU + NC][:, I3], axis=1)
            wv = np.nanmean(X[i:j, iWV:iWV + NC][:, I3], axis=1)
            mu = np.nanmean(U3 - X[i:j, iUA:iUA + NC][:, I3], axis=1)
            mv = np.nanmean(V3 - X[i:j, iVA:iVA + NC][:, I3], axis=1)
        u9, v9 = _nz(u9).astype(np.float64), _nz(v9).astype(np.float64)
        mu, mv = _nz(mu).astype(np.float64), _nz(mv).astype(np.float64)
        wu, wv = _nz(wu).astype(np.float64), _nz(wv).astype(np.float64)
        spw = np.sqrt(wu * wu + wv * wv)
        gcu, gcv = _compress(u9, v9)
        mcu, mcv = _compress(mu, mv)
        out[i:j] = _nz(np.stack([
            np.stack([u9, v9], axis=1),
            np.stack([wu, wv], axis=1),
            np.stack([wu * spw, wv * spw], axis=1),
            np.stack([mu, mv], axis=1),
            np.stack([gcu, gcv], axis=1),
            np.stack([mcu, mcv], axis=1),
        ], axis=1)).astype(np.float32)
    return out, q, cen


def _linear(c, Vn):
    """Complex-gain model: sum_k a_k V_k + b_k J V_k, J (x, y) = (-y, x).
    c = [a (K), b (K)], Vn (n, K, 2) -> float32 (n, 2)."""
    K = Vn.shape[1]
    a = np.asarray(c[:K], dtype=np.float32)[None, :]
    b = np.asarray(c[K:], dtype=np.float32)[None, :]
    vx, vy = Vn[..., 0], Vn[..., 1]
    return np.stack([(a * vx - b * vy).sum(-1), (a * vy + b * vx).sum(-1)],
                    axis=1).astype(np.float32)


def _gram(V, Y, WM, idx, chunk=200_000):
    """Weighted normal-equation statistics of the complex-gain regression on
    rows idx: (G, rhs, sum w y^2, sum w)."""
    d = 2 * V.shape[1]
    G = np.zeros((d, d), dtype=np.float64)
    r = np.zeros(d, dtype=np.float64)
    yy, sw = 0.0, 0.0
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        Vc = V[ii].astype(np.float64)
        vx, vy = Vc[:, :, 0], Vc[:, :, 1]
        Au = np.concatenate([vx, -vy], axis=1)
        Av = np.concatenate([vy, vx], axis=1)
        wu = WM[ii, 0].astype(np.float64)
        wv = WM[ii, 1].astype(np.float64)
        yu = Y[ii, 0].astype(np.float64)
        yv = Y[ii, 1].astype(np.float64)
        G += Au.T @ (Au * wu[:, None]) + Av.T @ (Av * wv[:, None])
        r += Au.T @ (wu * yu) + Av.T @ (wv * yv)
        yy += float((wu * yu * yu).sum() + (wv * yv * yv).sum())
        sw += float(wu.sum() + wv.sum())
    return G, r, yy, sw


def _solve(G, r, lam_rel):
    d = G.shape[0]
    lam = lam_rel * np.trace(G) / d + 1e-12
    try:
        c = np.linalg.solve(G + lam * np.eye(d), r)
    except np.linalg.LinAlgError:
        c = np.zeros(d)
    return _nz(c)


def _block_dict(band_stats, nb):
    """Band normal equations summed into contiguous latitude blocks,
    {block id: (G, r, yy, sw)}; block of band b is (b * n_blocks) // nb."""
    n_blocks = min(N_BLOCKS, nb)
    per_block = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        per_block[g] = st if g not in per_block else tuple(
            x + y for x, y in zip(per_block[g], st))
    return per_block


def _vec_index(j, n_cand):
    """Extended-basis vector indices of candidate j, in the K_LIN order.
    The extended basis is [g9 x n_cand, wind, wind|wind|, mean x n_cand,
    c(g9) x n_cand, c(mean) x n_cand]."""
    return [j, n_cand, n_cand + 1, n_cand + 2 + j,
            2 * n_cand + 2 + j, 3 * n_cand + 2 + j]


def _coef_index(j, n_cand, kx):
    vec = _vec_index(j, n_cand)
    return vec + [kx + k for k in vec]


def _pick_f0(band_stats, nb, n_cand, kx):
    """Index into F0_GRID chosen by exact leave-one-latitude-block-out error
    of the ridge linear model on the extended basis. Returns the earliest
    candidate within F0_TOL of the best (the 25-degree prior first), and 0
    whenever the blocks are too few to search."""
    if nb < 4 or not band_stats:
        return 0
    blocks = list(_block_dict(band_stats, nb).values())
    if len(blocks) < 3:
        return 0
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    scores = []
    for j in range(n_cand):
        ix = _coef_index(j, n_cand, kx)
        sel = np.ix_(ix, ix)
        err, den = 0.0, 0.0
        for G, r, yy, sw in blocks:
            c = _solve((Gt - G)[sel], (rt - r)[ix], LAM_REL)
            err += float(c @ G[sel] @ c - 2.0 * (c @ r[ix]) + yy)
            den += sw
        scores.append(err / max(den, 1e-12))
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        return 0
    return int(np.flatnonzero(scores <= scores.min() + F0_TOL).min())


def _cv_shrink(band_stats, nb):
    """Cross-validated per-vector shrinkage (gen005_00). For each latitude
    block g the ridge gains c_g are fitted on the other blocks; the
    multipliers s in [0, 1]^K_LIN (s_k scales both gains of vector k)
    minimise the summed held-out weighted error. Convex box-constrained
    quadratic, solved by projected coordinate descent. Returns ones when the
    blocks are too few."""
    K = K_LIN
    ones = np.ones(K, dtype=np.float64)
    if nb < 4 or not band_stats:
        return ones
    blocks = list(_block_dict(band_stats, nb).values())
    if len(blocks) < 3:
        return ones
    Gt = sum(st[0] for st in blocks)
    rt = sum(st[1] for st in blocks)
    A = np.zeros((K, K), dtype=np.float64)
    bv = np.zeros(K, dtype=np.float64)
    for G, r, _, _ in blocks:
        c = _solve(Gt - G, rt - r, LAM_REL)
        E = np.zeros((K, 2 * K), dtype=np.float64)   # row k: gains of vector k
        for k in range(K):
            E[k, k] = c[k]
            E[k, K + k] = c[K + k]
        A += E @ G @ E.T
        bv += E @ r
    if not (np.isfinite(A).all() and np.isfinite(bv).all()):
        return ones
    s = ones.copy()
    tiny = 1e-12 * max(float(np.trace(A)), 1e-30)
    for _ in range(SHRINK_SWEEPS):
        for k in range(K):
            if A[k, k] <= tiny:
                continue                              # vector unused: leave at 1
            rest = float(A[k] @ s) - A[k, k] * s[k]
            s[k] = min(1.0, max(0.0, (bv[k] - rest) / A[k, k]))
    return s if np.isfinite(s).all() else ones


def _dro_gains(band_stats, band_rows, lam_rel, c_fallback):
    """Half-adversarial band-robust gains (gen003_01): maximise
    (1 - RHO) * mean_g f_g + RHO * min_g f_g, f_g the explained fraction of
    latitude band g, by exponentiated gradient on the adversary's band
    distribution. Returns c, or c_fallback when the bands are too few."""
    keys = sorted(band_stats)
    B = len(keys)
    if B < 3:
        return c_fallback
    Gs = np.stack([band_stats[b][0] / band_stats[b][2] for b in keys])
    rs = np.stack([band_stats[b][1] / band_stats[b][2] for b in keys])
    adv = np.array([band_rows[b] >= MIN_BAND_ROWS for b in keys])
    if adv.sum() < 3:
        return c_fallback
    u = np.full(B, 1.0 / B)
    q = adv / adv.sum()
    q_avg = np.zeros(B)

    def solve_w(w):
        return _solve(np.tensordot(w, Gs, axes=1), w @ rs, lam_rel)

    for _ in range(DRO_ITERS):
        q_avg += q
        c = solve_w((1.0 - RHO) * u + RHO * q)
        f = 2.0 * (rs @ c) - np.einsum("i,gij,j->g", c, Gs, c)
        if not np.isfinite(f).all():
            return c_fallback
        q = np.where(adv, q * np.exp(-DRO_ETA * (f - f[adv].min())), 0.0)
        q /= q.sum()
    c = solve_w((1.0 - RHO) * u + RHO * q_avg / DRO_ITERS)
    return c if np.isfinite(c).all() else c_fallback


# ---- committee of latitude-block experts ------------------------------------

def _committee_lam(p0, E, Vn, kappas):
    """Wiener-style amplitude factors, float64 (len(kappas), n):
    lam = |p0|^2 / (|p0|^2 + kappa * D), D the mean squared deviation of the
    expert predictions (rows of E are gain sets) from their mean. Scalars of
    magnitudes only: rotation-invariant."""
    P = np.stack([_linear(e, Vn) for e in E]).astype(np.float64)   # (m, n, 2)
    D = ((P - P.mean(axis=0, keepdims=True)) ** 2).sum(-1).mean(0)
    S = (p0.astype(np.float64) ** 2).sum(-1)
    k = np.asarray(kappas, dtype=np.float64)[:, None]
    lam = S[None, :] / (S[None, :] + k * D[None, :] + 1e-12)
    return np.where(np.isfinite(lam), lam, 0.0)


def _pick_kappa(blocks, experts, shrink2, V, Ys, WM, row_block, rng):
    """Leave-one-latitude-block-out choice of KAPPA. For each held-out block
    h the central ridge gains and the committee are rebuilt without h and
    lam * p0 is scored on rows of h (weighted error / weight, so every block
    counts equally). Returns 0.0 (committee off) when it cannot be searched
    or when no positive KAPPA beats it."""
    ids = sorted(experts)
    if len(ids) < MIN_EXPERTS:
        return 0.0
    Gt = sum(st[0] for st in blocks.values())
    rt = sum(st[1] for st in blocks.values())
    score = np.zeros(len(KAPPA_GRID), dtype=np.float64)
    used = 0
    for h in ids:
        others = [experts[g] for g in ids if g != h]
        rows = np.flatnonzero(row_block == h)
        if len(others) < 2 or len(rows) == 0:
            continue
        if len(rows) > CV_ROWS:
            rows = np.sort(rng.choice(rows, size=CV_ROWS, replace=False))
        c0 = _solve(Gt - blocks[h][0], rt - blocks[h][1], LAM_REL) * shrink2
        Vn = V[rows]
        p0 = _linear(c0, Vn)
        lam = _committee_lam(p0, others, Vn, KAPPA_GRID)           # (n_kappa, n)
        w = WM[rows].astype(np.float64)
        y = Ys[rows].astype(np.float64)
        sw = float(w.sum())
        if not sw > 0:
            continue
        err = ((lam[:, :, None] * p0[None].astype(np.float64) - y[None]) ** 2
               * w[None]).sum((1, 2)) / sw
        if np.isfinite(err).all():
            score += err
            used += 1
    if used < 2:
        return 0.0
    return float(KAPPA_GRID[int(np.argmin(score))])


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    n = len(X_train)

    f_col = X_train[:, -1].copy()
    band_rank, band_rows = _bands(f_col)
    nb = len(band_rows)

    # ---- linear model on every training row --------------------------------
    # Extended basis for the f0 search: per F0_GRID entry one latitude-
    # attenuated copy of each SWOT vector, plus wind and wind|wind| once.
    V6, q_tr, cen_tr = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    for k in SWOT_VECS:
        V6[:, k] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr
    n_cand = len(F0_GRID)
    fws = [_fw(f_col, f0)[:, None] for f0 in F0_GRID]
    V = np.concatenate(
        [np.stack([V6[:, 0] * w for w in fws], axis=1),
         V6[:, 1:3],
         np.stack([V6[:, 3] * w for w in fws], axis=1),
         np.stack([V6[:, 4] * w for w in fws], axis=1),
         np.stack([V6[:, 5] * w for w in fws], axis=1)], axis=1)
    del V6, f_col, fws
    kx = V.shape[1]
    # One global scale per vector (per-component scaling would break
    # equivariance).
    vscale = np.zeros(kx, dtype=np.float64)
    for k in range(kx):
        vscale[k] = np.sqrt((V[:, k].astype(np.float64) ** 2).mean()) if n else 1.0
    vscale = np.where(np.isfinite(vscale) & (vscale > 1e-8), vscale, 1.0).astype(np.float32)
    V /= vscale[None, :, None]

    Y = np.asarray(Y_train, dtype=np.float32)
    mask = np.isfinite(Y).astype(np.float32)
    Ys = np.nan_to_num(Y, nan=0.0)
    ystd = float(np.sqrt((Ys ** 2 * mask).sum() / max(mask.sum(), 1.0)))
    ystd = ystd if np.isfinite(ystd) and ystd > 1e-6 else 1.0
    Ys = (Ys / ystd).astype(np.float32)
    WM = _group_r2_weights(Ys, mask, band_rank, nb)
    del mask

    rows_sorted = np.argsort(band_rank, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(band_rows)])
    band_stats = {}
    for b in range(nb):
        if band_rows[b] == 0:
            continue
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            band_stats[b] = st
    del rows_sorted

    # Latitude attenuation: the 25-degree prior unless leave-one-latitude-
    # block-out rejects it, then reduce everything to the six-vector basis.
    j_best = _pick_f0(band_stats, nb, n_cand, kx)
    f0 = float(F0_GRID[j_best])
    vec = _vec_index(j_best, n_cand)
    ix = _coef_index(j_best, n_cand, kx)
    sel = np.ix_(ix, ix)
    band_stats = {b: (st[0][sel], st[1][ix], st[2], st[3])
                  for b, st in band_stats.items()}
    V = np.ascontiguousarray(V[:, vec])
    vscale = vscale[vec]

    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(V, Ys, WM, np.arange(n))
    c = _dro_gains(band_stats, band_rows, LAM_REL, _solve(Gt, rt, LAM_REL))
    shrink = _cv_shrink(band_stats, nb)
    shrink2 = np.concatenate([shrink, shrink])
    c = _nz(np.asarray(c, dtype=np.float64) * shrink2).astype(np.float32)

    # ---- committee: one expert per latitude block ----------------------------
    kappa, E = 0.0, None
    if nb >= 4 and band_stats:
        n_blocks = min(N_BLOCKS, nb)
        blk_of_band = (np.arange(nb) * n_blocks) // nb
        blocks = _block_dict(band_stats, nb)
        blk_rows = np.bincount(blk_of_band, weights=band_rows, minlength=n_blocks)
        experts = {}
        for g, st in blocks.items():
            if blk_rows[g] >= MIN_BLOCK_ROWS and st[3] > 0:
                e = _solve(st[0], st[1], LAM_REL) * shrink2
                if np.isfinite(e).all():
                    experts[g] = e
        if len(experts) >= MIN_EXPERTS:
            kappa = _pick_kappa(blocks, experts, shrink2, V, Ys, WM,
                                blk_of_band[band_rank], rng)
            E = [experts[g] for g in sorted(experts)]
    del V, WM, Ys, band_stats

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    step = 100_000
    for i in range(0, len(X_test), step):
        Xc = X_test[i:i + step]
        Vl, q_c, _ = _lin_vectors(Xc)
        # Gate and latitude attenuation on every SWOT-derived vector
        # (same order as in training).
        w_c = _gate(q_c, q_hi) * _fw(Xc[:, -1], f0)
        for k in SWOT_VECS:
            Vl[:, k] *= w_c[:, None]
        Vl /= vscale[None, :, None]
        pred = _linear(c, Vl)
        if E is not None and kappa > 0.0:
            pred = pred * _committee_lam(pred, E, Vl, [kappa])[0][:, None].astype(np.float32)
        out[i:i + step] = pred * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
