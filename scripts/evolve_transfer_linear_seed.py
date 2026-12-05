"""SWOTxAI evolve candidate: the four-coefficient linear control as a seed (2026-12-03).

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

INPUT LAYOUT. data.npz columns are FEATURES x (9 x 9) stencil cells, feature-major, cells
row-major (dy outer, dx inner, centre at index 40), followed by ONE extra column, f_1e4
(Coriolis parameter x 1e4 from the row's latitude). FEATURES = [mdt, ssha_filtered,
ugos_filtered, vgos_filtered, ugosa_filtered, vgosa_filtered, era5_u, era5_v]; the centre
cell of feature i is column 81 * i + 40. ugos/vgos are the altimetric geostrophic velocity,
ugosa/vgosa its anomaly (ugos - ugosa is the mean current from the mean dynamic topography),
era5_u/v the 10 m wind at pass time. mdt and ssha are static or location-keyed: a model that
uses them tends to learn where it is rather than what the current is.

THIS SEED. Ordinary least squares of (u, v) on [1, ugos, vgos, era5_u, era5_v] at the centre
cell, fitted on rows where all four inputs and both targets are finite, applied with missing
inputs set to zero. It is the control the search is measured against; it has no stencil, no
network, no latitude dependence and no handling of swath edges.
"""
import time

import numpy as np

K = 9
NC = K * K
CI = NC // 2
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered", "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
USE = ["ugos_filtered", "vgos_filtered", "era5_u", "era5_v"]
COLS = [FEATURES.index(f) * NC + CI for f in USE]


def _design(X):
    Z = X[:, COLS].astype(np.float64)
    return np.column_stack([np.ones(len(Z)), Z])


def train_and_predict(X_train, Y_train, X_test, params):
    t0 = time.time()
    A = _design(X_train)
    ok = np.isfinite(A).all(1) & np.isfinite(Y_train).all(1)
    coef, *_ = np.linalg.lstsq(A[ok], Y_train[ok].astype(np.float64), rcond=None)
    out = np.empty((len(X_test), 2), dtype=np.float32)
    step = 200_000
    for i in range(0, len(X_test), step):
        B = np.nan_to_num(_design(X_test[i:i + step]))
        out[i:i + step] = (B @ coef).astype(np.float32)
    _ = time.time() - t0   # well inside params["time_budget_s"]
    return np.nan_to_num(out)
