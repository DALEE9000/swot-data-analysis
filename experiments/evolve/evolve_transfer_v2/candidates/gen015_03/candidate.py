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

WILDCARD (gen016): TRANSDUCTIVE DOMAIN-CONDITIONED COMPLEX GAINS, NO NETWORK.
The stencil CNN of the lineage is removed. The predictor is closed-form:

    (u, v) = sum_k (a_k(z) + b_k(z) J) V_k,     a_k(z) = a_k + sum_j A_kj z_j

  * V_k: the six row vectors of gen014_03 (9x9-mean geostrophy, wind,
    wind|wind|, mean current, and the square-root-compressed companions of
    the two SWOT vectors), gated by stencil support and latitude attenuated.
  * z: three DOMAIN statistics, constant over all rows of a domain. A domain
    is a 2-degree latitude band crossed with a MDT_BIN-metre bin of the
    local mean dynamic topography (mdt is used ONLY to group rows, never as
    a regressor). The statistics are the log RMS, over the rows of the
    domain, of the gated geostrophic vector, of the mean current and of the
    wind, relative to the global training RMS, with small domains shrunk to
    the global value (N0_DOM pseudo-rows), then standardised with the
    training rows' mean and spread and clipped to +-Z_CLIP.
  * TRANSDUCTIVE: for the test rows the domain statistics are computed from
    X_test itself (inputs only, no targets), so an unseen coast reports its
    own signal strength. Motivation: in-region oracle gains of the mean
    current run from 0.6-1.1 where it is strong to 2.3-4.0 where it is weak,
    and the Gulf of Alaska needs a much smaller geostrophic gain than the
    training coasts; a gain that is a function of regional signal strength
    can express both.
  * Implementation: the gains linear in z are nine interaction vectors
    V_k * z_j (k in g9, mean current, wind; j in the three statistics)
    appended to the basis; everything stays a complex-gain ridge problem,
    fitted with the half-adversarial band-robust objective (gen003_01) and
    shrunk per vector by leave-one-latitude-block-out (gen005_00), which can
    switch any interaction off when it does not transfer across blocks.

Kept from the lineage: 9x9-mean geostrophic vector (gen010_01), support gate
(gen008_03), latitude attenuation as a 25-degree prior shared by all SWOT
vectors (gen011_03 / gen012_02), concave companions (gen014_03).

No gradient training: the run is a handful of passes over the rows.
"""
import math
import warnings

import numpy as np
import torch


FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
KF = 9                     # stencil window stored in data.npz
NC = KF * KF
CI = NC // 2
_OFF = (KF - 3) // 2
I3 = [(_OFF + dy) * KF + (_OFF + dx) for dy in range(3) for dx in range(3)]
iM, iH, iU, iV, iUA, iVA, iWU, iWV = (FEATURES.index(f) * NC for f in (
    "mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered",
    "vgosa_filtered", "era5_u", "era5_v"))
M3 = [iM + c for c in I3]
BAND_DEG = 2.0             # latitude band width
N_BLOCKS = 5               # contiguous latitude blocks of bands
TWO_OMEGA_1E4 = 1.4584     # 2 * Omega * 1e4, so f_1e4 = TWO_OMEGA_1E4 * sin(lat)
# Base row vectors: g9, wind, wind|wind|, mean current, compressed g9,
# compressed mean current.
K_LIN = 6
SWOT_VECS = [0, 3, 4, 5]   # SWOT-derived vectors: gated and latitude attenuated
COMP_E = 0.1               # m/s: below this the compression is linear, above it square-root
# Domain statistics: log RMS of these base vectors over a domain.
STAT_VECS = (0, 3, 1)      # g9, mean current, wind
# Interaction vectors (base vector k, statistic j): gain of k linear in z_j.
PAIRS = [(k, j) for k in (0, 3, 1) for j in range(len(STAT_VECS))]
MDT_BIN = 0.2              # metres: mdt bin width of the domain key
N0_DOM = 500.0             # pseudo-rows shrinking a domain statistic to the global value
Z_CLIP = 2.5               # clip on standardised domain statistics (extrapolation guard)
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
    """Latitude band of every row from the Coriolis column:
    (band integer, band rank 0..nb-1, rows per band)."""
    s = np.clip(np.nan_to_num(np.asarray(f_col, dtype=np.float64), nan=0.0)
                / TWO_OMEGA_1E4, -1.0, 1.0)
    band = np.floor(np.degrees(np.arcsin(s)) / BAND_DEG).astype(np.int64)
    _, inv, counts = np.unique(band, return_inverse=True, return_counts=True)
    return band, inv.reshape(-1), counts


def _domain_key(X, band, chunk=500_000):
    """Unsupervised domain id per row: latitude band x mdt bin (inner 3x3
    mean of the static mean dynamic topography; NaN -> bin 0)."""
    n = len(X)
    key = np.zeros(n, dtype=np.int64)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nanmean(X[i:j][:, M3].astype(np.float64), axis=1)
        mb = np.clip(np.floor(_nz(m) / MDT_BIN), -400, 400).astype(np.int64)
        key[i:j] = (band[i:j] + 100) * 1000 + mb + 500
    return key


def _global_ms(V6):
    """Mean squared magnitude of each STAT_VECS vector over all rows."""
    g = []
    for k in STAT_VECS:
        v = float((V6[:, k].astype(np.float64) ** 2).sum() / max(len(V6), 1))
        g.append(v if np.isfinite(v) and v > 1e-12 else 1e-12)
    return np.asarray(g, dtype=np.float64)


def _domain_stats(V6, key, glob_ms):
    """Raw domain statistics (n, 3): half the log of the domain's mean
    squared magnitude of each STAT_VECS vector relative to glob_ms, shrunk
    to 0 for small domains with N0_DOM pseudo-rows."""
    n = len(V6)
    Z = np.zeros((n, len(STAT_VECS)), dtype=np.float32)
    if n == 0:
        return Z
    _, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv).astype(np.float64)
    for j, k in enumerate(STAT_VECS):
        sq = (V6[:, k].astype(np.float64) ** 2).sum(axis=1)
        s = np.bincount(inv, weights=sq, minlength=len(cnt))
        ms = (s + N0_DOM * glob_ms[j]) / (cnt + N0_DOM)
        Z[:, j] = (0.5 * np.log(np.maximum(ms / glob_ms[j], 1e-12)))[inv]
    return _nz(Z).astype(np.float32)


def _with_interactions(V, Z):
    """Append the interaction vectors V_k * z_j (PAIRS) to the base vectors:
    (n, K_LIN, 2) -> (n, K_LIN + len(PAIRS), 2)."""
    extra = np.stack([V[:, k] * Z[:, j:j + 1] for k, j in PAIRS], axis=1)
    return np.concatenate([V, extra.astype(np.float32)], axis=1)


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


def _combine(a, b, V):
    """sum_k a_k V_k + b_k J V_k, with J (x, y) = (-y, x); a, b broadcast
    against (n, K)."""
    vx, vy = V[..., 0], V[..., 1]
    pu = (a * vx - b * vy).sum(-1)
    pv = (a * vy + b * vx).sum(-1)
    return pu, pv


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


def _band_stats(V, Ys, WM, rows_sorted, bounds, nb):
    """Normal equations per latitude band, {band rank: (G, r, yy, sw)}."""
    stats = {}
    for b in range(nb):
        if bounds[b + 1] == bounds[b]:
            continue
        st = _gram(V, Ys, WM, rows_sorted[bounds[b]:bounds[b + 1]])
        if st[3] > 0 and st[2] > 0:
            stats[b] = st
    return stats


def _solve(G, r, lam_rel):
    d = G.shape[0]
    lam = lam_rel * np.trace(G) / d + 1e-12
    try:
        c = np.linalg.solve(G + lam * np.eye(d), r)
    except np.linalg.LinAlgError:
        c = np.zeros(d)
    return _nz(c)


def _lat_blocks(band_stats, nb):
    """Band normal equations summed into contiguous latitude blocks."""
    n_blocks = min(N_BLOCKS, nb)
    per_block = {}
    for b, st in band_stats.items():
        g = (b * n_blocks) // nb
        per_block[g] = st if g not in per_block else tuple(
            x + y for x, y in zip(per_block[g], st))
    return list(per_block.values())


def _vec_index(j, n_cand):
    """Extended-basis vector indices of f0 candidate j, in the K_LIN order.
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
    blocks = _lat_blocks(band_stats, nb)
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


def _cv_shrink(band_stats, nb, K):
    """Cross-validated per-vector shrinkage (gen005_00). For each latitude
    block g the ridge gains c_g are fitted on the other blocks; the
    multipliers s in [0, 1]^K (s_k scales both gains of vector k) minimise
    the held-out weighted error. Convex box-constrained quadratic, solved by
    projected coordinate descent. Returns ones when the blocks are too few."""
    ones = np.ones(K, dtype=np.float64)
    if nb < 4 or not band_stats:
        return ones
    blocks = _lat_blocks(band_stats, nb)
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


def train_and_predict(X_train, Y_train, X_test, params):
    seed = int(params["seed"])
    torch.manual_seed(seed)        # no stochastic step below; seeded for the contract
    np.random.seed(seed)
    n_test = len(X_test)
    if n_test == 0:
        return np.zeros((0, 2), dtype=np.float32)

    f_col = X_train[:, -1].copy()
    band, band_rank, band_counts = _bands(f_col)
    nb = len(band_counts)
    all_idx = np.arange(len(X_train))

    # ---- base vectors, support gate, domain statistics ---------------------
    V6, q_tr, cen_tr = _lin_vectors(X_train)
    q_hi = 0.0
    if int(cen_tr.sum()) >= GATE_MIN_ROWS:
        q_hi = float(np.quantile(q_tr[cen_tr], GATE_Q))
        q_hi = min(q_hi, GATE_MAX) if np.isfinite(q_hi) else 0.0
    s_tr = _gate(q_tr, q_hi)
    for k in SWOT_VECS:
        V6[:, k] *= s_tr[:, None]
    del q_tr, cen_tr, s_tr

    # Domain statistics on the gated, un-attenuated vectors (inputs only).
    glob_ms = _global_ms(V6)
    Z = _domain_stats(V6, _domain_key(X_train, band), glob_ms)
    z_mu = Z.mean(axis=0, dtype=np.float64)
    z_sd = Z.std(axis=0, dtype=np.float64)
    z_ok = np.isfinite(z_sd) & (z_sd > 1e-6)
    z_sd = np.where(z_ok, z_sd, 1.0)

    def _standardise(Zr):
        Zs = np.clip((Zr - z_mu[None, :]) / z_sd[None, :], -Z_CLIP, Z_CLIP)
        return _nz(Zs * z_ok[None, :]).astype(np.float32)

    Z = _standardise(Z)
    del band

    # ---- latitude attenuation search on the base model (parent machinery) --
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
        vscale[k] = np.sqrt((V[:, k].astype(np.float64) ** 2).mean())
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

    rows_sorted = all_idx[np.argsort(band_rank, kind="stable")]
    band_rows = np.bincount(band_rank, minlength=nb)
    bounds = np.concatenate([[0], np.cumsum(band_rows)])

    j_best = _pick_f0(_band_stats(V, Ys, WM, rows_sorted, bounds, nb), nb, n_cand, kx)
    f0 = float(F0_GRID[j_best])
    vec = _vec_index(j_best, n_cand)
    V = np.ascontiguousarray(V[:, vec])
    vscale = vscale[vec]

    # ---- domain-conditioned gains: base + interaction vectors --------------
    V = _with_interactions(V, Z)
    del Z
    K = V.shape[1]
    band_stats = _band_stats(V, Ys, WM, rows_sorted, bounds, nb)
    del rows_sorted
    if band_stats:
        Gt = sum(st[0] for st in band_stats.values())
        rt = sum(st[1] for st in band_stats.values())
    else:
        Gt, rt, _, _ = _gram(V, Ys, WM, all_idx)
    del V, Ys, WM
    c = _dro_gains(band_stats, band_rows, LAM_REL, _solve(Gt, rt, LAM_REL))
    # Per-vector shrinkage on held-out latitude blocks: an interaction that
    # does not transfer across blocks is scaled toward zero here.
    shrink = _cv_shrink(band_stats, nb, K)
    c = _nz(np.asarray(c, dtype=np.float64) * np.concatenate([shrink, shrink]))
    c = c.astype(np.float32)
    c_a, c_b = c[:K], c[K:]

    # ---- test: transductive domain statistics from X_test itself -----------
    Vl, q_te, _ = _lin_vectors(X_test)
    s_te = _gate(q_te, q_hi)
    for k in SWOT_VECS:
        Vl[:, k] *= s_te[:, None]
    f_te = X_test[:, -1]
    band_te, _, _ = _bands(f_te)
    Z_te = _standardise(_domain_stats(Vl, _domain_key(X_test, band_te), glob_ms))
    w_te = _fw(f_te, f0)
    for k in SWOT_VECS:
        Vl[:, k] *= w_te[:, None]
    Vl /= vscale[None, :, None]
    Vl = _with_interactions(Vl, Z_te)
    pu, pv = _combine(c_a[None, :], c_b[None, :], Vl)
    out = np.stack([pu, pv], axis=1).astype(np.float32) * ystd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
