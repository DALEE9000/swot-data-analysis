"""Freeze the hourly-target evolve folds (v3, designed 2026-12-02 12:00, built 2026-12-03).

Same three transfer folds and the same 9x9 stencil rows as evolve_transfer_v2 (cycles 001-016,
experiments/holdout/<rid>_k9_c16.npz), but the target is the detided radar current at ONE hour
offset from the pass instead of the 25 h centred mean: every row draws one offset uniformly from
OFFSETS (-12 .. +12 h every 3 h), so the table has the same number of rows as the daily one and a
candidate must predict the current at a stated hour rather than the day's mean. The detided hourly
current comes from experiments/holdout/<rid>_hourly.npz (scripts/hourly_targets.py: raw hourly
archive minus the harmonic tide fitted on the training year); rows are matched to those cells by
nearest (lat, lon). Extra input columns after the 648 stencil columns (order fixed, documented in
the task text): offset_h, the ERA5 10 m wind at the TARGET hour and at lags 3 .. 48 h before it,
the slab-model inertial current at the target hour (scripts/hourly_eval.py Era5), then f_1e4 LAST
so that programs written for the daily folds (X[:, -1] = f, X[:, :648] = stencil) run unchanged.

    HOLDOUT_K=9 HOLDOUT_CYCLES_END=16 python scripts/evolve_hourly_data.py --name evolve_hourly_v3
Output: experiments/evolve/<name>/folds/<fold>/{data.npz,data_meta.json}; data.npz also carries
test_offset (hours) so the scoring can be split by offset afterwards.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HOLDOUT_K", "9"); os.environ.setdefault("HOLDOUT_CYCLES_END", "16")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import swotxai  # noqa: F401,E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import holdout_eval as H  # noqa: E402
import hourly_eval as HE  # noqa: E402
from evolve_transfer_data import FOLDS, OMEGA  # noqa: E402

OFFSETS = list(range(-12, 13, 3))
EXTRAS = ["offset_h"] + HE.WIND + HE.SLAB          # wind lags are relative to the target hour
TASK = ("HOURLY TRANSFER OBJECTIVE (v3, 2026-12-03). Same three folds as the daily transfer run (us_to_eu, eu_to_us, "
        "mid_to_edge; train on one set of coasts, score on coasts never trained on), but the target is the DETIDED radar "
        "current at one stated hour, offset_h hours from the SWOT pass (offset drawn uniformly from -12 .. +12 h every 3 h, "
        "one offset per row), not the 25 h mean. Fitness = mean over folds of the mean over held-out regions of "
        "max(mean(R2_u, R2_v), -1). INPUT LAYOUT: {n_feat} base fields x {cells} stencil cells ({k}x{k}, feature-major, "
        "row-major, centre at index {ci}) = columns 0..{n_st}; then the extra columns {extras}: offset_h is the target "
        "hour minus the pass hour; w_<c>_lag<h>h is the ERA5 10 m wind component c at h hours BEFORE THE TARGET HOUR "
        "(lag 0 = the wind at the target hour; the stencil era5_u/v columns are the wind at the pass hour); slab_u/v is a "
        "slab-model inertial current (Pollard-Millard, 25 m layer, 4 day damping) integrated from the ERA5 wind up to the "
        "target hour; the LAST column is f x 1e4 (Coriolis). The seed is the daily transfer champion without its "
        "network: it ignores every extra column and predicts the day-mean current at every hour, which is the baseline "
        "to beat. The hourly current carries inertial and wind-driven motion the daily mean averaged away; the wind "
        "history and the slab current are the inputs that can carry it. mdt, ugosa and vgosa are static per cell and "
        "make a model key on location: use them only as the seed does (mean-current direction and magnitude with a "
        "latitude-attenuated gain). The per-fold wall clock is params['time_budget_s'] / 0.9 seconds; a candidate that "
        "exceeds it scores nothing, so closed-form searches must check time.time(). Failed candidates are listed in the "
        "prompt as negative results. MEMORY: X_train is up to {gb:.0f} GB; keep it on CPU and batch to the 4 GB GPU.")


def region_rows(rid: str, rng: np.random.Generator):
    d = H.load_region(rid)
    m = ~H.test_mask(d)
    X, Y25, T, lat, lon = d["X"][m], d["Y"][m], d["time"][m], d["lat"][m], d["lon"][m]
    del d
    h = np.load(H.OUT / f"{rid}_hourly.npz")
    raw, tide, t0 = h["raw"], h["tide"], int(h["t0"])
    cell = cKDTree(np.column_stack([h["cell_lat"], h["cell_lon"]])).query(np.column_stack([lat, lon]))[1]
    off = rng.choice(OFFSETS, size=len(X)).astype(np.int8)
    hi = np.round((T - t0) / 3600).astype(np.int64) + off
    ok = (hi >= 0) & (hi < len(raw))
    y = np.full((len(X), 2), np.nan, np.float32)
    y[ok] = raw[hi[ok], cell[ok]] - tide[hi[ok], cell[ok]]
    fin = np.isfinite(y).any(1)
    X, y, T, lat, lon, off = X[fin], y[fin], T[fin], lat[fin], lon[fin], off[fin]
    era = HE.Era5(rid)
    E = np.empty((len(X), len(EXTRAS)), np.float32)
    for k in OFFSETS:                      # extras depend on the offset, so fill per offset group
        sel = off == k
        if sel.any():
            E[sel] = HE.extras(era, T[sel], lat[sel], lon[sel], k, "ow")[:, :len(EXTRAS)]
    f = (2 * OMEGA * np.sin(np.deg2rad(lat)) * 1e4).astype(np.float32)[:, None]
    H.log(f"  {rid}: {len(X):,} rows with a finite hourly target of {fin.size:,} ({Y25.shape[0]:,} daily)")
    return np.concatenate([X, E, f], axis=1), y, T, off


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="evolve_hourly_v3")
    ap.add_argument("--folds", default=",".join(FOLDS))
    ap.add_argument("--max-fit-rows", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert HE.FEATSETS["ow"][:len(EXTRAS)] == EXTRAS
    cells = H.K * H.K
    for fold in a.folds.split(","):
        train, fit = FOLDS[fold]
        out = REPO / "experiments" / "evolve" / a.name / "folds" / fold; out.mkdir(parents=True, exist_ok=True)
        if (out / "data.npz").exists():
            print(f"{fold}: exists, skipping"); continue
        rng = np.random.default_rng(a.seed)
        H.log(f"{fold}: training rows")
        Xtr, Ytr, Ttr, _ = zip(*(region_rows(r, rng) for r in train))
        Xtr, Ytr, Ttr = (np.concatenate(v) for v in (Xtr, Ytr, Ttr))
        o = np.argsort(Ttr, kind="stable"); Xtr, Ytr = Xtr[o], Ytr[o]; del Ttr, o
        H.log(f"{fold}: fitness rows")
        parts = [region_rows(r, rng) for r in fit]
        stride = max(1, -(-sum(len(X) for X, _, _, _ in parts) // a.max_fit_rows))
        Xte, Yte, Tte, Ote, spans, pos = [], [], [], [], {}, 0
        for rid, (X, Y, T, O) in zip(fit, parts):
            X, Y, T, O = X[::stride], Y[::stride], T[::stride], O[::stride]
            Xte.append(X); Yte.append(Y); Tte.append(T); Ote.append(O); spans[rid] = [[pos, pos + len(X)]]; pos += len(X)
        del parts
        Xte, Yte, Tte, Ote = (np.concatenate(v) for v in (Xte, Yte, Tte, Ote))
        np.savez(out / "data.npz", X_train=Xtr, Y_train=Ytr, X_test=Xte, Y_test=Yte, test_time=Tte, test_offset=Ote)
        gb = Xtr.nbytes / 1e9
        meta = {"pooled": True, "mission": "science", "fold": fold, "target": "detided hourly current at offset_h",
                "offsets": OFFSETS,
                "task": TASK.format(n_feat=len(H.FEATURES), cells=cells, k=H.K, ci=cells // 2, n_st=len(H.FEATURES) * cells - 1,
                                    extras=", ".join(EXTRAS), gb=gb),
                "train_regions": train, "fitness_regions": fit,
                "train_cycles": [1, H.LAST_TRAIN_CYCLE], "fitness_cycles": [1, H.LAST_TRAIN_CYCLE],
                "zeroed_features": [], "features": H.FEATURES, "stencil_k": H.K,
                "extra_columns": EXTRAS + ["f_1e4"], "n_inputs": int(Xtr.shape[1]),
                "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "fitness_row_stride": int(stride),
                "row_order": "train chronological across the training regions; test grouped by region (region_test_slices)",
                "region_test_slices": spans}
        (out / "data_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"{fold}: train {len(Xtr):,} rows ({gb:.1f} GB), fitness {len(Xte):,} rows (stride {stride}), {Xtr.shape[1]} inputs -> {out}")
        del Xtr, Ytr, Xte, Yte, Tte, Ote


if __name__ == "__main__":
    main()
