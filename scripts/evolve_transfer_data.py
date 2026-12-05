"""Freeze the transfer-objective evolve folds (2026-12-02).

A fold is a training set and the held-out regions that score it. Rows come from the frozen
holdout tables (scripts/holdout_eval.py --freeze; HOLDOUT_K / HOLDOUT_CYCLES_END select the
stencil and cycle range of the tables read), cycles 001-016 on both sides, so a candidate
is scored only on coasts it never trained on. All eight inputs are kept (the seed candidate
zeroes the static ones itself) and one column, the Coriolis parameter f x 1e4 from the row's
latitude, is appended after the stencil block. Output per fold:
experiments/evolve/<name>/folds/<fold>/{data.npz,data_meta.json} in the layout
scripts/evolve.py --folds --fitness per_region_buffered --fitness-buffer-days 0 expects.

    HOLDOUT_K=9 HOLDOUT_CYCLES_END=16 python scripts/evolve_transfer_data.py --name evolve_transfer_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import swotxai  # noqa: F401,E402  (torch before numpy)
import numpy as np  # noqa: E402
import holdout_eval as H  # noqa: E402

MID = ["uswc", "usegc", "eu_biscay", "eu_galicia", "eu_wmed", "eu_tirlig"]          # 32-48 N
EDGE = ["prvi", "ushi", "gak", "glna", "eu_norway", "eu_gbight"]                     # 18-21 N and 42-70 N
FOLDS = {"us_to_eu": (H.CONTINENTS["us"], H.CONTINENTS["eu"]),
         "eu_to_us": (H.CONTINENTS["eu"], H.CONTINENTS["us"]),
         "mid_to_edge": (MID, EDGE)}
OMEGA = 7.2921e-5

TASK = ("TRANSFER OBJECTIVE (2026-12-02). Each candidate is trained once per fold and scored on regions it never "
        "trained on: fold us_to_eu (US coasts -> European coasts), eu_to_us (the reverse), mid_to_edge (mid-latitude "
        "coasts, 32-48 N -> tropical and subpolar coasts, 18-21 N and 42-70 N). Fitness = mean over folds of the mean "
        "over held-out regions of mean(R2_u, R2_v). A four-coefficient linear model (calibrated geostrophy + wind) "
        "reaches about 0.1-0.3 on a coast it never saw; the seed reaches that bar; beat it. "
        "INPUT LAYOUT: {n_feat} base fields x {cells} stencil cells ({k}x{k} window around the radar cell, 2 km SWOT "
        "grid, row-major, feature-major), then ONE extra column: the Coriolis parameter f x 1e4 from the row's latitude. "
        "The seed selects the inner 3x3 and ignores f; a wider window (5x5, 7x7, {k}x{k}) and f are yours to try. "
        "KNOWN FROM ABLATIONS: mdt, ugosa_filtered and vgosa_filtered are static per cell (mdt is a fixed map; ugos - "
        "ugosa is the fixed mean current), and a network that sees them keys on location and collapses on an unseen "
        "coast (R2 -0.4 to -1.5). The seed zeroes them; re-admitting them must earn its place on this fitness. "
        "Depth, tide and mixed-layer columns were tried and did not help transfer. "
        "ARCHITECTURE: be bold. Structural changes (CNN over the stencil image, attention over cells, physics-"
        "constrained heads, mixture of experts by flow regime, different losses) are welcome when the leaderboard "
        "shows a direction with large gains; follow large gains, not small refinements. "
        "MEMORY: X_train at the full {k}x{k} stencil is up to {gb:.0f} GB; keep it on CPU, batch to the 4 GB GPU, "
        "and subsample rows or use a narrower window if you build wide intermediate arrays."
        # 2026-12-02 10:40 steer added to the live fold metadata after the plateau at 0.08 (see research log)
        + " STEER (2026-12-02 10:40, after 31 candidates plateaued at fitness 0.08): the single largest lever is the Gulf of Alaska (gak) in the mid_to_edge fold, where every candidate so far scores R2 between -1.2 and -3 (u and v); because the fold fitness is a plain mean over its five regions, that one region alone costs about 0.1 of total fitness, and a candidate that merely predicted near zero there (R2 about 0) would gain more than every improvement since generation 2 combined. A subpolar, narrow, tidal and wind-driven shelf current the net has never seen: shrink amplitude where latitude or local signal strength says the training-coast gains do not apply. Conversely the German Bight, Norway and the Ligurian Sea are shallow tidal shelf seas where altimetric geostrophy carries little of the real current; treat their flat scores as an input ceiling and do not spend candidates chasing them.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="evolve_transfer_v2")
    ap.add_argument("--folds", default=",".join(FOLDS), help="subset of " + ",".join(FOLDS))
    ap.add_argument("--max-fit-rows", type=int, default=1_000_000,
                    help="cap on scoring rows per fold (uniform stride within each region); 5.1M US rows held in RAM "
                         "by the loop and every candidate pushed the machine to 6 GB free on 2026-12-02")
    a = ap.parse_args()
    cells = H.K * H.K

    def rows(rid):
        d = H.load_region(rid); m = ~H.test_mask(d)
        X, lat = d["X"][m], d["lat"][m]
        f = (2 * OMEGA * np.sin(np.deg2rad(lat)) * 1e4).astype(np.float32)[:, None]
        return np.concatenate([X, f], axis=1), d["Y"][m], d["time"][m]

    for fold in a.folds.split(","):
        train, fit = FOLDS[fold]
        out = REPO / "experiments" / "evolve" / a.name / "folds" / fold; out.mkdir(parents=True, exist_ok=True)
        if (out / "data.npz").exists():
            print(f"{fold}: exists, skipping"); continue
        Xtr, Ytr, Ttr = zip(*(rows(r) for r in train))
        Xtr, Ytr, Ttr = (np.concatenate(v) for v in (Xtr, Ytr, Ttr))
        o = np.argsort(Ttr, kind="stable"); Xtr, Ytr = Xtr[o], Ytr[o]; del Ttr, o
        Xte, Yte, Tte, spans, pos = [], [], [], {}, 0
        parts = [rows(r) for r in fit]
        stride = max(1, -(-sum(len(X) for X, _, _ in parts) // a.max_fit_rows))
        for rid, (X, Y, T) in zip(fit, parts):
            X, Y, T = X[::stride], Y[::stride], T[::stride]
            Xte.append(X); Yte.append(Y); Tte.append(T); spans[rid] = [[pos, pos + len(X)]]; pos += len(X)
        del parts
        Xte, Yte, Tte = (np.concatenate(v) for v in (Xte, Yte, Tte))
        np.savez(out / "data.npz", X_train=Xtr, Y_train=Ytr, X_test=Xte, Y_test=Yte, test_time=Tte)
        gb = Xtr.nbytes / 1e9
        meta = {"pooled": True, "mission": "science", "fold": fold,
                "task": TASK.format(n_feat=len(H.FEATURES), cells=cells, k=H.K, gb=gb),
                "train_regions": train, "fitness_regions": fit,
                "train_cycles": [1, H.LAST_TRAIN_CYCLE], "fitness_cycles": [1, H.LAST_TRAIN_CYCLE],
                "zeroed_features": [], "features": H.FEATURES, "stencil_k": H.K,
                "extra_columns": ["f_1e4"], "n_inputs": int(Xtr.shape[1]),
                "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "fitness_row_stride": int(stride),
                "row_order": "train chronological across the training regions; test grouped by region (region_test_slices)",
                "region_test_slices": spans}
        (out / "data_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"{fold}: train {len(Xtr):,} rows ({gb:.1f} GB), fitness {len(Xte):,} rows (stride {stride}), {Xtr.shape[1]} inputs -> {out}")
        del Xtr, Ytr, Xte, Yte, Tte


if __name__ == "__main__":
    main()
