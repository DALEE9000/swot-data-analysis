"""SWOTxAI evolve candidate: steerable complex ridge + "pass" group (row-order running means beyond the stencil) + polar group + "mean" group + two-channel group shrink + row-local test-support shrink (2026-12-04).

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

THIS CANDIDATE. No network. A complex ridge (closed form, leave-one-latitude-band-out choice of
regressors, weighting mode and ridge)

    u + i v = sum_k a_k z_k,   a_k complex (gain + veering angle), z_k = x_k + i y_k

whose regressors are ROTATION-EQUIVARIANT moments of the stencil image:

    0-3   : total geostrophic velocity averaged over 9x9, 5x5, 3x3, 1x1 (capped)
    4-5   : 10 m wind W and |W| W
    6-7   : Ekman-scaled wind W / sqrt(|f|) and |W| W / sqrt(|f|)
    8-9   : geostrophic ANOMALY (ugosa, vgosa) averaged over 9x9 and 3x3 (capped)
    10-12 : i (g/f) grad(ssha) from plane fits over 9x9, 5x5, 3x3 (capped)        [group "grad"]
    13-15 : (vort/f) z, (div/f) z, (strain/f) conj(z) with z the 5x5 mean velocity and the
            velocity-gradient tensor from a 5x5 plane fit                         [group "tensor"]
    16-18 : q9 z9, q5 z5, c9 z9                                                   [group "coh"]
    19-21 : d^2 conj(z9), d^2 conj(z3), d^2 conj(W)                               [group "aniso"]
    22-24 : T conj(z9), T conj(z3), T conj(W)                                     [group "polar"]
    25-27 : <z9>, <za9>, <W> : location-group means of regressors 0, 8, 4         [group "mean"]
    28-30 : running means in ROW ORDER of z9 (+-15 rows), z9 (+-150 rows) and za9
            (+-150 rows), clipped to a pass segment                               [group "pass"]

Group "coh": q_w = |m|^2 / (|m|^2 + s2) is a Wiener factor from the window-mean velocity m and
the within-window vector variance s2; c9 is the valid-cell fraction of the 9x9 window. Group
"aniso": d^2 = mc^2 / (|mc|^2 + DIR_EPS^2) with mc the 9x9 mean current (total minus anomaly).
Group "polar": T = sum(za^2) / (sum |za|^2 + POL_N0 e0) is the polarisation of the 9x9
geostrophic anomaly za over a location group (fine latitude bin x mdt bin; mdt a grouping key
only), from training inputs on training rows and from the unlabeled test inputs on test rows.
Group "mean": per location group, the mean of the 9x9 total geostrophic velocity, of the 9x9
geostrophic anomaly and of the wind, shrunk by n / (n + MEAN_N0), so the static part of each
field gets its own gain. Groups are admitted greedily, only when they raise the held-out-band
score by MIN_GAIN.

NEW IN THIS GENERATION: GROUP "pass" (label-free, no location key, same-time). Rows are stored
chronologically (train) or by region and then chronologically (test), so consecutive rows
belong to the same SWOT pass over the same patch of coast. A jump of more than SEG_DF in
|f_1e4| between consecutive rows (about 25 km of latitude) starts a new segment. Inside a
segment, the mean of a regressor over the rows within +-win positions, shrunk by
n / (n + PASS_N0), is the flow at a scale wider than the 18 km stencil: the short window is a
neighbourhood mean, the long one the pass-scale (mesoscale) flow. The ridge can then give the
low-noise pass-scale geostrophic flow a different gain from the noisy cell-scale flow, and a
row with a half-empty stencil (swath edge, coast) gets an estimate from its neighbours. It
targets the edge-stencil deficit and the weak component on unseen coasts.

Implementation note: the group statistics need every row before the Gram matrices can be
formed, so the features of all rows are stored (float32, about 1.4 GB for 5.5 M rows) and the
Gram pass runs afterwards on the stored features.

ROW-LEVEL EXTRAPOLATION GUARD (unchanged). With H = E[z z^H] over the selected regressors, each
prediction is scaled by s = min(1, sqrt(tau / d2)), d2 = z^H H^-1 z; tau is a training quantile
of d2 chosen (with "no guard" as a candidate) by leave-one-latitude-band-out.

TWO-CHANNEL GROUP SHRINK (unchanged). Held-out latitude bands are cut into pseudo-regions (fine
latitude bin x mdt bin, pieces of GROUP_MIN..GROUP_MAX subsample rows). In each, p = m + p'
(group mean + fluctuation), SSE = n (s_m m - ybar)^2 + sum (s_f p' - y')^2, and the R2-optimal
scales are closed form. Two meta-regressions map five label-free group statistics to the two
scales; the best of {both, mean only, fluctuation only} is admitted only if, cross-fitted over
alternate bands, it raises the mean floored pseudo-region score by MIN_GAIN.

TEST-SUPPORT SHRINK, LOCAL IN ROW ORDER (unchanged; ungated, label-free, transductive). Each
prediction is multiplied by min(1, n / SUPPORT_N), n the number of test rows within
+-SUPPORT_WIN row positions whose location key lies in the 3x3 key neighbourhood of the row.
"""
import time

import numpy as np

K = 9
NC = K * K
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
WINDOWS = (9, 5, 3, 1)      # widest first: each narrower window falls back on the wider one
ANOM_WINDOWS = (9, 3)
GRAD_WINDOWS = (9, 5, 3)
COH_WINDOWS = (9, 5)        # windows of the coherence factor
GEO_CAP = 1.5               # m/s, isotropic cap on geostrophic speed (coastal SWOT outliers)
F_MIN = 0.2                 # floor on |f_1e4| (about 8 degrees latitude)
G_OVER_DXF = 9.81 / (2000.0 * 1e-4)   # g / (grid spacing * 1e-4): metres per cell / f_1e4 -> m/s
INV_DXF = 1.0 / (2000.0 * 1e-4)       # (m/s per cell) / f_1e4 -> gradient / f, dimensionless
RO_CLIP = 3.0               # clip on vort/f, div/f, strain/f
DIR_EPS = 0.02              # m/s: mean currents weaker than this give no reliable direction
CHUNK = 200_000

M0 = 22                     # regressors computed row by row in _features
M1 = 25                     # M0 + the "polar" group
M2 = 28                     # M1 + the "mean" group
M = 31                      # size of the regressor superset (M2 + the "pass" group)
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
    ("polar", (22, 23, 24)),
    ("mean", (25, 26, 27)),
    ("pass", (28, 29, 30)),
)
MIN_GAIN = 0.002            # held-out gain a new group / the group shrink must show to be admitted

# Group "polar"
POL_ANOM = 8                # regressor whose group polarisation is used (9x9 geostrophic anomaly)
POL_SRC = (0, 2, 4)         # regressors multiplied by T after conjugation: z9, z3, W
POL_N0 = 50.0               # rows of average energy added to the denominator (small groups -> 0)

# Group "mean"
MEAN_SRC = (0, 8, 4)        # regressors whose location-group mean is added: z9, za9, W
MEAN_N0 = 20.0              # rows added to the denominator (means of small groups -> 0)

# Group "pass"
PASS_SRC = ((0, 15), (0, 150), (8, 150))   # (regressor, half-window in rows): z9, z9, za9
PASS_N0 = 3.0               # rows added to the denominator (isolated rows -> 0)
SEG_DF = 0.005              # jump in |f_1e4| between consecutive rows that starts a new segment

BIN = 0.05                  # width of a latitude band in f_1e4 units
NG = 32                     # number of bands (|f_1e4| <= 1.46 everywhere on Earth)
N_MIN = 2000                # rows below which a band is down-weighted and not used as a CV fold
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("pooled", "balanced")

SUB_ROWS = 300_000          # target size of the strided row subsample used to tune the guards
QUANTS = (0.995, 0.99, 0.975, 0.95, 0.90)   # candidate training quantiles of d2 ("none" is added)
DEFAULT_Q = 0.99            # used when too few bands exist to cross-validate the guard
MAHA_EPS = 1e-2             # relative diagonal loading of H (damps the near-collinear directions)

# Location key and learned two-channel group shrink
FINE = 0.0125               # f_1e4 width of a location group (about 1 degree of latitude at 60 N)
N_FINE = 128                # number of fine latitude bins of the location key
N_MDT = 64                  # number of mdt bins of the location key
MDT_BIN = 0.1               # m: mdt width of a location group (mdt is a grouping key ONLY)
GROUP_MIN = 30              # training pseudo-regions need this many subsample rows
GROUP_MAX = 300             # a location's rows are cut into consecutive (chronological) pieces
TEST_GROUP_MIN = 20         # test pieces with fewer rows are left unscaled
W_CAP = 4.0                 # cap on a group's weight in the meta fit (R2 units per unit scale^2)
META_RIDGE = 1e-2           # relative ridge on the meta slopes
STAT_CLIP = 3.0             # clip on the log-ratio statistics

# Test-support shrink (ungated, local in row order)
SUPPORT_N = 500.0           # test rows in a 3x3 key neighbourhood needed for full amplitude
SUPPORT_WIN = 60_000        # rows on either side that may lend support (test is grouped by region)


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


def _absf(X):
    return np.abs(_clean(np.asarray(X[:, -1], dtype=np.float64)))


def _features(X, xs=1.0, ys=1.0):
    """Return (P, Q): real / imaginary parts of the first M0 complex regressors. xs, ys = +-1
    are the orientation of the stencil axes (dx eastward, dy northward when +1)."""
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

    # Group "grad": geostrophy re-derived from the ssha plane fit, u + i v = i (g/f)(h_x + i h_y).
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

    # Group "tensor": velocity-gradient tensor over 5x5, scaled by 1/f, times the 5x5 mean flow.
    ux, uy = _grad(gu, okf, 5, xs, ys)
    vx, vy = _grad(gv, okf, 5, xs, ys)
    k = INV_DXF / fs
    vort = np.clip((vx - uy) * k, -RO_CLIP, RO_CLIP)
    div = np.clip((ux + vy) * k, -RO_CLIP, RO_CLIP)
    sr = np.clip((ux - vy) * k, -RO_CLIP, RO_CLIP)
    si = np.clip((vx + uy) * k, -RO_CLIP, RO_CLIP)
    zu, zv = P[1], Q[1]
    Pt = [vort * zu, div * zu, sr * zu + si * zv]      # strain * conj(z)
    Qt = [vort * zv, div * zv, si * zu - sr * zv]

    # Group "coh": coherence-attenuated window means and coverage-attenuated 9x9 mean.
    e2 = gu * gu + gv * gv
    q9, cnt9 = _coherence(gu, gv, e2, okf, COH_WINDOWS[0])
    q5, _ = _coherence(gu, gv, e2, okf, COH_WINDOWS[1])
    c9 = cnt9 / float(NC)
    Pc = [q9 * P[0], q5 * P[1], c9 * P[0]]
    Qc = [q9 * Q[0], q5 * Q[1], c9 * Q[0]]

    # Group "aniso": d^2 conj(z), d the unit direction of the 9x9 mean current (total - anomaly).
    # (dr + i di)(a - i b) = (dr a + di b) + i (di a - dr b)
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
    return np.clip(_absf(X) / BIN, 0, NG - 1).astype(np.int64)


def _gkey(X):
    """Location-group key: fine latitude bin x mean-dynamic-topography bin. mdt is used here as
    a label that tells coasts apart (a grouping key), never as a regressor."""
    fb = np.clip(_absf(X) / FINE, 0, N_FINE - 1).astype(np.int64)
    m = _block(X, "mdt")
    ok = np.isfinite(m)
    mm = np.where(ok, m, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    mb = np.clip(np.floor((mm + 3.2) / MDT_BIN), 0, N_MDT - 1).astype(np.int64)
    return fb * N_MDT + mb


# ------------------------------------------------------------------------------ group "polar"

def _polar_table(au, av, keys, n_rows):
    """Per location group, the polarisation T = sum(za^2) / (sum |za|^2 + POL_N0 e0) of the
    complex anomaly za = au + i av; e0 is the mean |za|^2 over the n_rows contributing rows.
    Returns (Re T, Im T), each of length N_FINE * N_MDT; |T| <= 1."""
    au = np.asarray(au, dtype=np.float64)
    av = np.asarray(av, dtype=np.float64)
    nk = N_FINE * N_MDT
    e = au * au + av * av
    sr = np.bincount(keys, weights=au * au - av * av, minlength=nk)
    si = np.bincount(keys, weights=2.0 * au * av, minlength=nk)
    se = np.bincount(keys, weights=e, minlength=nk)
    e0 = float(e.sum()) / max(float(n_rows), 1.0)
    den = se + POL_N0 * e0 + 1e-12
    return _clean(sr / den), _clean(si / den)


def _polar_fill(P, Q, keys, tab):
    """Write regressors M0.. in place: T conj(z) = (tr a + ti b) + i (ti a - tr b), z = a + i b."""
    tr, ti = tab[0][keys], tab[1][keys]
    for c, k in enumerate(POL_SRC):
        a = P[:, k].astype(np.float64)
        b = Q[:, k].astype(np.float64)
        P[:, M0 + c] = tr * a + ti * b
        Q[:, M0 + c] = ti * a - tr * b


# ------------------------------------------------------------------------------- group "mean"

def _mean_fill(P, Q, keys, w):
    """Write regressors M1.. in place: the location-group mean of each MEAN_SRC regressor,
    shrunk by n / (n + MEAN_N0). w is 1 on rows that carry features and 0 on rows that were
    never featurised (their features are zero; they must not count in n, and get zeros)."""
    nk = N_FINE * N_MDT
    w = np.asarray(w, dtype=np.float64)
    den = np.bincount(keys, weights=w, minlength=nk) + MEAN_N0
    for c, k in enumerate(MEAN_SRC):
        for A in (P, Q):
            mean = np.bincount(keys, weights=A[:, k].astype(np.float64), minlength=nk) / den
            A[:, M1 + c] = _clean(mean)[keys] * w


# ------------------------------------------------------------------------------- group "pass"

def _pass_fill(P, Q, f, w):
    """Write regressors M2.. in place: for each (regressor, half-window) of PASS_SRC, the mean
    over the rows within +-half-window positions that lie in the same segment, shrunk by
    n / (n + PASS_N0). A segment is a run of consecutive rows without a jump of more than SEG_DF
    in f (|f_1e4|). w is 1 on featurised rows and 0 elsewhere (zero features, not counted)."""
    n = len(f)
    if n == 0:
        return
    f = np.asarray(f, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    brk = np.ones(n, dtype=bool)
    brk[1:] = np.abs(np.diff(f)) > SEG_DF
    starts = np.flatnonzero(brk)
    seg = np.cumsum(brk) - 1
    s0 = starts[seg]
    s1 = np.append(starts[1:], n)[seg]
    pos = np.arange(n)
    cw = np.concatenate([[0.0], np.cumsum(w)])
    for c, (k, win) in enumerate(PASS_SRC):
        lo = np.maximum(pos - win, s0)
        hi = np.minimum(pos + win + 1, s1)
        scale = w / (cw[hi] - cw[lo] + PASS_N0)
        for A in (P, Q):
            cs = np.concatenate([[0.0], np.cumsum(A[:, k], dtype=np.float64)])
            A[:, M2 + c] = _clean((cs[hi] - cs[lo]) * scale)


# ------------------------------------------------------------------------ test-support shrink

def _support_scale(keys, win=SUPPORT_WIN):
    """Per row, min(1, n / SUPPORT_N) with n the number of rows that (a) lie within +-win row
    positions of the row and (b) have a location key in the 3x3 neighbourhood (fine latitude
    bin +-1, mdt bin +-1) of the row's own key. Rows are sorted by (key, position) once; each
    of the nine neighbour keys is then a pair of binary searches."""
    keys = np.asarray(keys, dtype=np.int64)
    nt = len(keys)
    w2 = N_MDT + 2                                   # padded mdt axis: neighbours never wrap
    k2 = (keys // N_MDT + 1) * w2 + (keys % N_MDT + 1)
    pos = np.arange(nt, dtype=np.int64) + win        # offset so pos - win >= 0
    span = nt + 2 * win + 1                          # pos + win < span: stays inside its key
    comp = np.sort(k2 * span + pos)
    n = np.zeros(nt)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            base = (k2 + a * w2 + b) * span + pos
            n += np.searchsorted(comp, base + win, "right") - np.searchsorted(comp, base - win, "left")
    return np.minimum(1.0, n / SUPPORT_N)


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


def _predict(P, Q, theta):
    ar, ai = theta[:M], theta[M:]
    return np.column_stack([P @ ar - Q @ ai, Q @ ar + P @ ai])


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


# ------------------------------------------------------------------------ extrapolation guards

def _hinv(G2, n, j):
    """Inverse of the Hermitian second moment H = E[z z^H] over regressors j, from the Gram
    blocks G2 = (G_u, G_v) summed over bands: G_u = [P,-Q]^T[P,-Q], G_v = [Q,P]^T[Q,P]."""
    Gu, Gv = G2[0], G2[1]
    PP = Gu[:M, :M] + Gv[M:, M:]
    QQ = Gu[M:, M:] + Gv[:M, :M]
    PQ = -Gu[:M, M:] + Gv[M:, :M]                    # P^T Q
    H = ((PP + QQ) + 1j * (PQ.T - PQ))[np.ix_(j, j)] / max(float(n), 1.0)
    dg = np.real(np.diag(H)).copy()
    if not np.all(np.isfinite(dg)) or dg.max() <= 0:
        return None
    H[np.diag_indices_from(H)] += MAHA_EPS * dg + 1e-12 * dg.max()
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    return Hi if np.all(np.isfinite(Hi)) else None


def _d2(P, Q, j, Hi):
    """Rotation-invariant Mahalanobis norm z^H H^-1 z of each row."""
    Z = P[:, j].astype(np.float64) + 1j * Q[:, j].astype(np.float64)
    return np.maximum(np.real(((Z.conj() @ Hi) * Z).sum(1)), 0.0)


def _shrink(d2, tau):
    return np.minimum(1.0, np.sqrt(tau / np.maximum(d2, 1e-12)))


def _fold_setup(S, W, sub, cols, lam, h, j):
    """Model, H^-1 and d2 with band h held out, plus its rows' predictions and targets."""
    P, Q, Y, g = sub
    rows = g == h
    if rows.sum() < 100 or (~rows).sum() < 1000:
        return None
    W2 = W.copy()
    W2[h] = 0.0
    if W2.sum() <= 0:
        return None
    theta = _solve(S, W2, lam, cols)
    keep = np.ones(NG, dtype=bool)
    keep[h] = False
    Hi = _hinv(S["G"][keep].sum(0), S["n"][keep].sum(), j)
    if theta is None or Hi is None:
        return None
    d2 = _d2(P, Q, j, Hi)
    Ph, Qh = P[rows].astype(np.float64), Q[rows].astype(np.float64)
    Yh = Y[rows].astype(np.float64)
    pred = _predict(Ph, Qh, theta)
    comps = []
    for c in range(2):
        m = np.isfinite(Yh[:, c])
        if m.sum() < 50:
            continue
        y = Yh[m, c]
        st = float(((y - y.mean()) ** 2).sum())
        if st > 0:
            comps.append((m, y, st, c))
    if not comps:
        return None
    return rows, d2, pred, comps, theta


def _guard(S, sst, sub, cols, mode, lam, deadline):
    """Row guard: choose the d2 quantile by leave-one-band-out on the subsample; returns
    (Hinv, tau, j, q) or None when no guard is best."""
    P, Q, Y, g = sub
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    W = _weights(S, sst, mode)
    scores = [[] for _ in range(len(QUANTS) + 1)]     # index 0 = no guard
    for h in folds:
        if time.time() > deadline:
            break
        fs = _fold_setup(S, W, sub, cols, lam, h, j)
        if fs is None:
            continue
        rows, d2, pred, comps, _ = fs
        taus = [np.inf] + list(np.quantile(d2[~rows], QUANTS))
        d2h = d2[rows]
        for k, tau in enumerate(taus):
            s = _shrink(d2h, tau)
            r2 = [1.0 - float(((pred[m, c] * s[m] - y) ** 2).sum()) / st for m, y, st, c in comps]
            scores[k].append(max(float(np.mean(r2)), -1.0))

    if len(scores[0]) >= 3:
        means = [float(np.mean(s)) for s in scores]
        best = 0
        for k in range(1, len(means)):
            if means[k] > means[best] + 1e-9:
                best = k
        if best == 0:
            return None
        q = QUANTS[best - 1]
    else:
        q = DEFAULT_Q
    Hi = _hinv(S["G"].sum(0), S["n"].sum(), j)
    if Hi is None:
        return None
    tau = float(np.quantile(_d2(P, Q, j, Hi), q))
    if not np.isfinite(tau) or tau <= 0:
        return None
    return Hi, tau, j, q


# ------------------------------------------------------- learned two-channel group shrink

def _mags(P, Q):
    """|z9|, |q9 z9|, |c9 z9| per row (regressors 0, 16, 18): their ratios give the coherence
    and the coverage of the 9x9 window without recomputing the stencil."""
    return np.column_stack([np.hypot(P[:, k], Q[:, k]) for k in (0, 16, 18)]).astype(np.float64)


def _gstats(d2, p, mg, ref_med, ref_rms):
    """Label-free statistics of a group of rows: log dispersion ratio of the inputs, energy-
    weighted coherence and coverage, log amplitude ratio of the predictions, and the static
    fraction of the prediction energy (group mean squared over mean square)."""
    den = float(mg[:, 0].sum()) + 1e-9
    e = float((p * p).sum())
    a1 = np.log(max(float(np.median(d2)), 1e-12) / ref_med)
    a4 = np.log(max(float(np.sqrt(e / len(p))), 1e-6) / ref_rms)
    a5 = len(p) * float((p.mean(0) ** 2).sum()) / (e + 1e-12)
    return [float(np.clip(a1, -STAT_CLIP, STAT_CLIP)), min(float(mg[:, 1].sum()) / den, 1.0),
            min(float(mg[:, 2].sum()) / den, 1.0), float(np.clip(a4, -STAT_CLIP, STAT_CLIP)),
            min(a5, 1.0)]


def _group_record(p, y):
    """Sufficient statistics of a pseudo-region, split into group mean and fluctuation. Per
    component: n m^2, n m ybar, n ybar^2 (mean channel), sum p'^2, sum p' y' (fluctuation
    channel), centred sum of squares, validity. Then the R2-optimal scale and its curvature
    (the meta-fit weight) for each channel."""
    nm2, nmy, nyy, pp, py = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
    st = np.ones(2)
    ok = np.zeros(2, dtype=bool)
    for c in range(2):
        m = np.isfinite(y[:, c])
        n = int(m.sum())
        if n < 20:
            continue
        yc, pc = y[m, c], p[m, c]
        yb, pb = float(yc.mean()), float(pc.mean())
        s = float(((yc - yb) ** 2).sum())
        if s <= 0:
            continue
        q = pc - pb
        nm2[c], nmy[c], nyy[c] = n * pb * pb, n * pb * yb, n * yb * yb
        pp[c], py[c], st[c], ok[c] = (q * q).sum(), (q * (yc - yb)).sum(), s, True
    if not ok.any():
        return None

    def target(num, den):
        d = float((den[ok] / st[ok]).sum())
        if not np.isfinite(d) or d <= 1e-12:
            return 1.0, 0.0
        return float(np.clip((num[ok] / st[ok]).sum() / d, -1.0, 2.0)), min(d / ok.sum(), W_CAP)

    tm, wm = target(nmy, nm2)
    tf, wf = target(py, pp)
    return (nm2, nmy, nyy, pp, py, st, ok), (tm, wm, tf, wf)


def _gscore(sm, sf, nm2, nmy, nyy, pp, py, st, ok):
    """Mean over pseudo-regions of mean(R2_u, R2_v) with mean scale sm and fluctuation scale
    sf, each floored at -1. SSE = n (sm m - ybar)^2 + sum (sf p' - y')^2."""
    a, b = sm[:, None], sf[:, None]
    sse = a * a * nm2 - 2.0 * a * nmy + nyy + b * b * pp - 2.0 * b * py + st
    r2 = np.where(ok, 1.0 - sse / st, 0.0)
    return float(np.maximum(r2.sum(1) / ok.sum(1), -1.0).mean())


def _meta_fit(A, t, w):
    X = np.column_stack([np.ones(len(A)), A])
    if w.sum() <= 0:
        beta = np.zeros(X.shape[1])
        beta[0] = 1.0                                  # no information: scale 1
        return beta
    G = (X * w[:, None]).T @ X
    lam = np.full(X.shape[1], META_RIDGE * w.sum())
    lam[0] = 1e-9 * w.sum()
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, X.T @ (w * t))


def _meta_apply(beta, A):
    return np.clip(beta[0] + A @ beta[1:], 0.0, 1.0)


def _group_shrink(S, sst, sub, keys, cols, mode, lam, q, deadline):
    """Learn (s_m, s_f) = clip(beta . [1, stats], 0, 1) on pseudo-regions cut from held-out
    latitude bands; admit the best of {both, mean only, fluctuation only} only if, cross-fitted
    over alternate bands, it raises the mean floored pseudo-region score by MIN_GAIN.
    Returns (beta_m or None, beta_f or None) or None."""
    P, Q, Y, g = sub
    j = np.array(list(cols))
    folds = [h for h in range(NG) if S["n"][h].sum() >= N_MIN]
    W = _weights(S, sst, mode)
    MG = _mags(P, Q)
    A, TAB, TW, FD = [], [], [], []
    for fi, h in enumerate(folds):
        if time.time() > deadline:
            break
        fs = _fold_setup(S, W, sub, cols, lam, h, j)
        if fs is None:
            continue
        rows, d2, ph, _, theta = fs
        rest = ~rows
        ref_med = float(np.median(d2[rest]))
        ref_rms = float(np.sqrt((_predict(P[rest], Q[rest], theta) ** 2).sum(1).mean()))
        if not (ref_med > 0 and ref_rms > 0):
            continue
        d2h, mgh, yh, kh = d2[rows], MG[rows], Y[rows].astype(np.float64), keys[rows]
        if q is not None:
            ph = ph * _shrink(d2h, float(np.quantile(d2[rest], q)))[:, None]
        order = np.argsort(kh, kind="stable")           # stable: chronological inside a location
        cuts = np.nonzero(np.diff(kh[order]))[0] + 1
        for run in np.split(order, cuts):
            for s0 in range(0, len(run), GROUP_MAX):
                r = run[s0:s0 + GROUP_MAX]
                if len(r) < GROUP_MIN:
                    continue
                rec = _group_record(ph[r], yh[r])
                if rec is None:
                    continue
                A.append(_gstats(d2h[r], ph[r], mgh[r], ref_med, ref_rms))
                TAB.append(rec[0])
                TW.append(rec[1])
                FD.append(fi)
    if len(TW) < 40:
        return None
    A, TW = np.array(A), np.array(TW)
    tab = tuple(np.array([t[k] for t in TAB]) for k in range(7))
    par = np.array(FD) % 2
    if min((par == 0).sum(), (par == 1).sum()) < 10:
        return None
    n = len(TW)
    one = np.ones(n)
    sm, sf = np.ones(n), np.ones(n)
    for a in (0, 1):
        tr, te = par != a, par == a
        sm[te] = _meta_apply(_meta_fit(A[tr], TW[tr, 0], TW[tr, 1]), A[te])
        sf[te] = _meta_apply(_meta_fit(A[tr], TW[tr, 2], TW[tr, 3]), A[te])
    best, use = _gscore(one, one, *tab) + MIN_GAIN, None
    for um, uf in ((True, True), (True, False), (False, True)):
        sc = _gscore(sm if um else one, sf if uf else one, *tab)
        if sc >= best:
            best, use = sc, (um, uf)
    if use is None:
        return None
    beta_m = _meta_fit(A, TW[:, 0], TW[:, 1]) if use[0] else None
    beta_f = _meta_fit(A, TW[:, 2], TW[:, 3]) if use[1] else None
    for b in (beta_m, beta_f):
        if b is not None and not np.all(np.isfinite(b)):
            return None
    return beta_m, beta_f


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    budget = float(params.get("time_budget_s", 600.0))
    np.random.seed(int(params.get("seed", 0)))     # the fit is deterministic; seeded per contract
    S = {
        "G": np.zeros((NG, 2, 2 * M, 2 * M)),
        "b": np.zeros((NG, 2, 2 * M)),
        "n": np.zeros((NG, 2)),
        "sy": np.zeros((NG, 2)),
        "syy": np.zeros((NG, 2)),
    }
    n = len(X_train)
    stride = max(1, n // SUB_ROWS)
    # Stored features of every training row (float32): the "polar", "mean" and "pass" group
    # statistics need all rows before the Gram matrices can be accumulated.
    PA = np.zeros((n, M), dtype=np.float32)
    QA = np.zeros((n, M), dtype=np.float32)
    KA = np.zeros(n, dtype=np.int64)
    GA = np.zeros(n, dtype=np.int64)
    WA = np.zeros(n, dtype=np.float32)             # 1 on featurised rows
    FA = np.zeros(n, dtype=np.float32)             # |f_1e4|, for the pass segments
    done = []
    xs = ys = None
    # Interleave chunk order so an early stop on the time budget still spans the whole record.
    starts = list(range(0, n, CHUNK))
    for i in starts[::2] + starts[1::2]:
        if time.time() - t0 > 0.55 * budget:
            break
        Xc = X_train[i:i + CHUNK]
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
        j1 = i + len(Xc)
        PA[i:j1, :M0] = P
        QA[i:j1, :M0] = Q
        KA[i:j1] = _gkey(Xc)
        GA[i:j1] = _bands(Xc)
        FA[i:j1] = _absf(Xc)
        WA[i:j1] = 1.0
        done.append(i)
    if xs is None:
        xs = ys = 1.0
    rows = sum(min(CHUNK, n - i) for i in done)

    # Groups "polar", "mean" and "pass": statistics from the training inputs, then the Gram
    # pass on the stored features. Unprocessed rows are all-zero and contribute nothing.
    if done:
        try:
            _polar_fill(PA, QA, KA, _polar_table(PA[:, POL_ANOM], QA[:, POL_ANOM], KA, rows))
        except Exception:
            PA[:, M0:M1] = 0.0                                    # any failure: group stays empty
            QA[:, M0:M1] = 0.0
        try:
            _mean_fill(PA, QA, KA, WA)
        except Exception:
            PA[:, M1:M2] = 0.0
            QA[:, M1:M2] = 0.0
        try:
            _pass_fill(PA, QA, FA, WA)
        except Exception:
            PA[:, M2:] = 0.0
            QA[:, M2:] = 0.0
    del WA, FA
    sub_idx = []
    for i in done:
        j1 = min(i + CHUNK, n)
        Yc = np.asarray(Y_train[i:j1], dtype=np.float64)
        _accumulate(PA[i:j1].astype(np.float64), QA[i:j1].astype(np.float64), GA[i:j1], Yc, S)
        sub_idx.append(np.arange(i, j1, stride))
    rate = (time.time() - t0) / max(rows, 1)
    # Leave room to featurise and predict the test rows before the soft budget.
    deadline = t0 + 0.90 * budget - (1.3 * rate * len(X_test) + 5.0)

    out = np.zeros((len(X_test), 2), dtype=np.float32)
    sst = S["syy"] - S["sy"] ** 2 / np.maximum(S["n"], 1.0)      # centred, as R2 uses
    cols, mode, lam = _select(S, sst, deadline)
    theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        cols, mode, lam = SUBSETS[0][1], MODES[0], RIDGES[0]
        theta = _solve(S, _weights(S, sst, mode), lam, cols)
    if theta is None:
        return out

    j = np.array(list(cols))
    guard = None          # (Hinv, tau, j, q): row-level guard
    meta = None           # (Hinv, training median d2, training prediction rms, beta_m, beta_f)
    sub = None
    ksub = None
    try:
        if done and time.time() < deadline:
            idx = np.concatenate(sub_idx)
            sub = (PA[idx], QA[idx], np.asarray(Y_train[idx], dtype=np.float32), GA[idx])
            ksub = KA[idx]
            guard = _guard(S, sst, sub, cols, mode, lam, deadline)
    except Exception:
        guard = None                                              # any failure: unguarded ridge
    try:
        if sub is not None and ksub is not None and time.time() < deadline:
            betas = _group_shrink(S, sst, sub, ksub, cols, mode, lam,
                                  guard[3] if guard else None, deadline)
            if betas is not None:
                Hi = guard[0] if guard is not None else _hinv(S["G"].sum(0), S["n"].sum(), j)
                if Hi is not None:
                    ref_med = float(np.median(_d2(sub[0], sub[1], j, Hi)))
                    ref_rms = float(np.sqrt((_predict(sub[0], sub[1], theta) ** 2).sum(1).mean()))
                    if ref_med > 0 and ref_rms > 0:
                        meta = (Hi, ref_med, ref_rms, betas[0], betas[1])
    except Exception:
        meta = None                                               # any failure: no group shrink
    del PA, QA, KA, GA, sub, ksub, sub_idx

    # Test rows: features first, then the polarisation, the location-group means and the
    # row-order running means from the unlabeled test inputs themselves, then predictions.
    Hi = guard[0] if guard is not None else (meta[0] if meta is not None else None)
    nt = len(X_test)
    PT = np.zeros((nt, M), dtype=np.float32)
    QT = np.zeros((nt, M), dtype=np.float32)
    keyt = np.zeros(nt, dtype=np.int64)
    ft = np.zeros(nt, dtype=np.float32)
    for i in range(0, nt, CHUNK):
        Xc = X_test[i:i + CHUNK]
        P, Q = _features(Xc, xs, ys)
        PT[i:i + len(Xc), :M0] = P
        QT[i:i + len(Xc), :M0] = Q
        keyt[i:i + len(Xc)] = _gkey(Xc)
        ft[i:i + len(Xc)] = _absf(Xc)
    if nt > 0:
        try:
            _polar_fill(PT, QT, keyt, _polar_table(PT[:, POL_ANOM], QT[:, POL_ANOM], keyt, nt))
        except Exception:
            PT[:, M0:M1] = 0.0
            QT[:, M0:M1] = 0.0
        try:
            _mean_fill(PT, QT, keyt, np.ones(nt))
        except Exception:
            PT[:, M1:M2] = 0.0
            QT[:, M1:M2] = 0.0
        try:
            _pass_fill(PT, QT, ft, np.ones(nt))
        except Exception:
            PT[:, M2:] = 0.0
            QT[:, M2:] = 0.0
    del ft

    d2t = np.zeros(nt) if meta is not None else None
    mgt = np.zeros((nt, 3), dtype=np.float32) if meta is not None else None
    for i in range(0, nt, CHUNK):
        P = PT[i:i + CHUNK].astype(np.float64)
        Q = QT[i:i + CHUNK].astype(np.float64)
        pred = _predict(P, Q, theta)
        if Hi is not None:
            d2 = _d2(P, Q, j, Hi)
            if guard is not None:
                s = _shrink(d2, guard[1])
                if np.all(np.isfinite(s)):
                    pred = pred * s[:, None]
            if meta is not None:
                d2t[i:i + CHUNK] = d2
                mgt[i:i + CHUNK] = _mags(P, Q)
        out[i:i + CHUNK] = pred.astype(np.float32)
    del PT, QT

    if meta is not None:
        try:
            _, ref_med, ref_rms, beta_m, beta_f = meta
            piece = GROUP_MAX * stride      # original rows spanned by one training pseudo-region
            order = np.argsort(keyt, kind="stable")
            cuts = np.nonzero(np.diff(keyt[order]))[0] + 1
            for run in np.split(order, cuts):
                if len(run) < TEST_GROUP_MIN:
                    continue
                for r in np.array_split(run, max(1, -(-len(run) // piece))):
                    if len(r) < TEST_GROUP_MIN:
                        continue
                    p = out[r].astype(np.float64)
                    a = np.array([_gstats(d2t[r], p, mgt[r].astype(np.float64), ref_med, ref_rms)])
                    sm = float(_meta_apply(beta_m, a)[0]) if beta_m is not None else 1.0
                    sf = float(_meta_apply(beta_f, a)[0]) if beta_f is not None else 1.0
                    if np.isfinite(sm) and np.isfinite(sf) and (sm < 1.0 or sf < 1.0):
                        mb = p.mean(0)
                        out[r] = (sm * mb + sf * (p - mb)).astype(np.float32)
        except Exception:
            pass

    # Test-support shrink (ungated, local in row order): thinly sampled patches of coast are
    # pulled toward zero, and cannot borrow support from a region elsewhere in the test set.
    if nt > 0:
        try:
            s = _support_scale(keyt)
            if np.all(np.isfinite(s)):
                out *= s[:, None].astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _demo():
    """Self-checks: the "mean" group, the "pass" group, and the row-local support count."""
    P = np.zeros((6, M), dtype=np.float32)
    Q = np.zeros((6, M), dtype=np.float32)
    P[:, 0] = [1, 3, 0, 10, 10, 10]
    Q[:, 4] = [2, 2, 0, -4, -4, -4]
    keys = np.array([5, 5, 5, 9, 9, 9])
    w = np.array([1, 1, 0, 1, 1, 1], dtype=np.float32)
    _mean_fill(P, Q, keys, w)
    assert abs(P[0, M1] - 4.0 / (2 + MEAN_N0)) < 1e-6 and P[2, M1] == 0.0
    assert abs(P[3, M1] - 30.0 / (3 + MEAN_N0)) < 1e-6
    assert abs(Q[4, M1 + 2] + 12.0 / (3 + MEAN_N0)) < 1e-6 and Q[0, M1 + 1] == 0.0

    # Pass: two segments (f jumps from 1.0 to 1.2 after row 2); row 1 was never featurised.
    P = np.zeros((5, M), dtype=np.float32)
    Q = np.zeros((5, M), dtype=np.float32)
    P[:, 0] = [1, 0, 3, 10, 20]
    Q[:, 8] = [0, 0, 0, 4, 6]
    f = np.array([1.0, 1.001, 1.002, 1.2, 1.201])
    w = np.array([1, 0, 1, 1, 1], dtype=np.float32)
    _pass_fill(P, Q, f, w)
    assert abs(P[0, M2] - 4.0 / (2 + PASS_N0)) < 1e-6      # rows 0 and 2; row 1 is not counted
    assert P[1, M2] == 0.0 and P[1, M2 + 1] == 0.0         # unfeaturised row stays zero
    assert abs(P[3, M2 + 1] - 30.0 / (2 + PASS_N0)) < 1e-6  # second segment only
    assert abs(Q[4, M2 + 2] - 10.0 / (2 + PASS_N0)) < 1e-6 and Q[0, M2 + 2] == 0.0

    # Support: key 70 at rows 0-4 and 20-24 (same key, far in row order), key 71 (mdt
    # neighbour) at row 5, key 3000 (unrelated) in between. Window +-2 rows.
    k = np.array([70] * 5 + [71] + [3000] * 14 + [70] * 5)
    s = _support_scale(k, win=2) * SUPPORT_N
    assert abs(s[0] - 3) < 1e-9          # rows 0, 1, 2
    assert abs(s[4] - 4) < 1e-9          # rows 2, 3, 4 and the neighbour key at row 5
    assert abs(s[22] - 5) < 1e-9         # rows 20-24 only: rows 0-4 are out of the window
    assert abs(_support_scale(k, win=100)[0] * SUPPORT_N - 11) < 1e-9   # wide window: global count


if __name__ == "__main__":
    _demo()
    print("ok")
