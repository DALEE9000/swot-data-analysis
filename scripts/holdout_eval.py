#!/usr/bin/env python
"""Out-of-time and out-of-region evaluation on SWOT science cycles 017-058.

The AlphaEvolve champion (evolve_all_science_v1 / gen031_00) is a training
recipe, not weights. Here it is retrained on year one (cycles 001-016, the
cycles the search was allowed to see) on several region sets, and every model
is scored once on cycles 017-058, which no decision in the chain ever saw:

    variant     training regions (cycles 001-016)
    us_y1       the six US regions            (scored on US = out-of-time only)
    eu_y1       the six European regions
    au_y1       the seven Australian regions
    all_y1      all nineteen
    not_us_y1   Europe + Australia            (scored on US = out-of-time AND out-of-region)
    not_eu_y1   US + Australia
    not_au_y1   US + Europe

Baselines are fitted per region on the same year-one rows (calibrated SWOT
geostrophy, with and without a fitted wind response; DUACS L4 likewise; the
per-cell climatology; the training mean) and scored on the same held-out rows.
Scoring follows scripts/baselines_eval.py: clean pairing (same grid, |dt| <= 2 h),
SWOT-valid rows (finite centre-cell ugos/vgos/era5), block bootstrap over
(cycle, pass) for the confidence intervals. Rows after the end of the ERA5
record are excluded (the pipeline would give them a stale wind).

Stages (each resumable; run from the repo root in the project env):
    python scripts/holdout_eval.py --freeze glna            # one region -> experiments/holdout/<rid>.npz
    python scripts/holdout_eval.py --freeze all             # every region, one subprocess each
    python scripts/holdout_eval.py --train us_y1,not_us_y1  # retrain the champion recipe (GPU, ~30-55 min each)
    python scripts/holdout_eval.py --train all
    python scripts/holdout_eval.py --train us_y1 --featset fsw --pert   # Phase 2: + Coriolis, season, 8 wind lags; response rows
    python scripts/holdout_eval.py --score                  # results.json / results.md
    python scripts/holdout_eval.py --figures                # docs/figures/holdout/

Everything reads the local mirrors (experiments/<rid>/...); nothing touches S3.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
os.chdir(REPO)

import swotxai  # noqa: F401  (torch-before-numpy DLL ordering)
import numpy as np

ENV = dict(os.environ, PYTHONUTF8="1")   # pipeline log lines carry arrows; Windows consoles default to cp1252

OUT = REPO / "experiments" / "holdout"
FIG = REPO / "docs" / "figures" / "holdout"
RUN = REPO / "experiments" / "evolve" / "evolve_all_science_v1"
CHAMPION = "gen031_00"
CONTINENTS = {
    "us": ["uswc", "usegc", "gak", "glna", "prvi", "ushi"],
    "eu": ["eu_biscay", "eu_galicia", "eu_wmed", "eu_tirlig", "eu_gbight", "eu_norway"],
    "au": ["au_rot", "au_turq", "au_cof", "au_newc", "au_sag", "au_nwa", "au_corl"],
}
REGIONS = [r for c in CONTINENTS.values() for r in c]
CONT_OF = {r: c for c, rs in CONTINENTS.items() for r in rs}
VARIANTS = {
    "us_y1": CONTINENTS["us"], "eu_y1": CONTINENTS["eu"], "au_y1": CONTINENTS["au"],
    "all_y1": REGIONS,
    "not_us_y1": CONTINENTS["eu"] + CONTINENTS["au"],
    "not_eu_y1": CONTINENTS["us"] + CONTINENTS["au"],
    "not_au_y1": CONTINENTS["us"] + CONTINENTS["eu"],
}
# leave-one-region-out within the US: train on the other five, score the held-out one
# (gak and glna have no clean test rows, so holding them out teaches nothing)
LORO = {f"us_wo_{r}_y1": [x for x in CONTINENTS["us"] if x != r] for r in ["uswc", "usegc", "prvi", "ushi"]}
VARIANTS.update(LORO)
# Phase 2 feature sets: extra per-row scalar columns from experiments/holdout/<rid>_p2.npz
# (scripts/phase2_features.py), appended after the 72 stencil columns and routed to the
# dense path by scripts/phase2_candidate.py. Variant folders are named "<variant>+<featset>".
P2_LAGS = [3, 6, 12, 18, 24, 48, 96, 192]
P2_WIND = [f"era5_{c}_lag{h}h" for c in "uv" for h in P2_LAGS]
FEATSETS = {"fs": ["f_1e4", "sin_doy", "cos_doy"], "w": P2_WIND, "fsw": ["f_1e4", "sin_doy", "cos_doy"] + P2_WIND}
# Phase 3 (2026-11-30): the cell's physical environment from radar-free sources, <rid>_p3.npz
# (scripts/phase3_features.py); the transfer experiment asks whether these recover leave-one-region-out skill
P3 = ["depth_m", "slope", "coast_km", "tide_amp_m", "tide_cur_ms", "mld_m", "ek_ms"]
FEATSETS.update({"p3": P3, "p3w": P3 + P2_WIND, "p3fsw": FEATSETS["fsw"] + P3})
PERT_DELTA = 2.0        # m/s added to one wind lag for the response function
PERT_ROWS = 150_000     # clean test rows per perturbation region
PERT_REGIONS = ["uswc", "usegc"]
FEATURES = ["mdt", "ssha_filtered", "ugos_filtered", "vgos_filtered",
            "ugosa_filtered", "vgosa_filtered", "era5_u", "era5_v"]
# 2026-12-01 hedge: --noloc zeroes every stencil column of these inputs, the ones that are static per cell
# (mdt is a coordinate in disguise; ugos - ugosa is the mean geostrophic current, also static), so the
# network cannot identify a cell and must learn a relation that holds on any coast. Folder suffix "~noloc".
NOLOC = ["mdt", "ugosa_filtered", "vgosa_filtered"]
K = int(os.environ.get("HOLDOUT_K", "3"))   # 2026-12-02: HOLDOUT_K=7 freezes/reads <rid>_k7.npz (wider stencil for the transfer evolve run)
LAST_TRAIN_CYCLE = 16
LAST_CYCLE = int(os.environ.get("HOLDOUT_CYCLES_END", "58"))   # 2026-12-02: HOLDOUT_CYCLES_END=16 freezes year one only (<rid>_k9_c16.npz)
MAX_DT_H = 2.0
PY = sys.executable


def _npz(rid: str) -> Path:
    return OUT / (rid + ("" if K == 3 else f"_k{K}") + ("" if LAST_CYCLE == 58 else f"_c{LAST_CYCLE}") + ".npz")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def col(feature: str) -> int:
    return FEATURES.index(feature) * K * K + K * K // 2


# --------------------------------------------------------------------------
# 1. Freeze one region: X, Y and row metadata for every cycle in the pkls
# --------------------------------------------------------------------------

def freeze(rid: str, chunk: int | None = None) -> Path:
    out = _npz(rid)
    if out.exists():
        log(f"{rid}: {out.name} exists, skipping")
        return out
    import pickle

    from swotxai.config import load_config
    from swotxai.pipeline.orchestrator import run_shared_steps
    from swotxai.pipeline.steps_ml import _pair_by_time, pass_time, step_flatten
    from swotxai.presets import config_overrides

    ov = dict(config_overrides(rid, "science"), model="ann", features=FEATURES, stencil_k=K, cycles_end=LAST_CYCLE)
    cfg = replace(load_config("config.yaml"), **ov)
    for p in (cfg.swot_pkl_path, cfg.hfr_pkl_path, cfg.era5_pkl_path):
        local = Path(p.replace("s3://swot-ai-ssv/", ""))
        assert local.exists(), f"{rid}: local mirror missing: {local} (would stream from S3; refusing)"
    with open(Path(cfg.era5_pkl_path.replace("s3://swot-ai-ssv/", "")), "rb") as fh:
        era5_end = np.datetime64(pickle.load(fh)["time"].values.max(), "s")
    cb = lambda step, frac, msg: (frac in (0.0, 1.0)) and log(f"  [{step}] {msg}")  # noqa: E731
    shared = run_shared_steps(cfg, progress_cb=cb, use_cache=True)
    swot, hfr = shared["swot_features"], shared["hfr_interp_data"]
    del shared
    # Flatten in cycle chunks when the whole record does not fit in commit memory (usegc:
    # 60 passes x 58 cycles blew the 72 GB limit). Each chunk gets its own flatten cache
    # name through cycles_start/cycles_end; shared-step caches stay on the full range.
    cycles = sorted(swot)
    groups = [cycles[i:i + chunk] for i in range(0, len(cycles), chunk)] if chunk else [cycles]

    rec = {k: [] for k in ["X", "Y", "cycle", "pass_idx", "time", "hfr_time", "lat", "lon", "grid_ok", "dt_h"]}
    for g in groups:
        fcfg = replace(cfg, cycles_start=int(g[0]), cycles_end=int(g[-1])) if chunk else cfg
        flat = step_flatten(fcfg, {t: hfr[t] for t in g if t in hfr}, {t: swot[t] for t in g}, cb, True)
        for t in flat:
            pairs = [(h, s) for h, s in _pair_by_time(hfr[t], swot[t], lambda *a: None)
                     if h is not None and s is not None]
            assert len(pairs) == len(flat[t]), f"{rid}/{t}: {len(pairs)} pairs vs {len(flat[t])} entries"
            for j, (entry, (h, s)) in enumerate(zip(flat[t], pairs)):
                df = entry["df"]
                yu, yv = entry["y_u"].reindex(df.index), entry["y_v"].reindex(df.index)
                valid = yu.notna().to_numpy() | yv.notna().to_numpy()
                if not valid.any():
                    continue
                m = int(valid.sum())
                st = np.datetime64(pass_time(s), "s")
                ht = np.datetime64(h["time"].values, "s") if "time" in h.coords else np.datetime64("NaT")
                same_grid = h["lat"].shape == s["lat"].shape and \
                    np.allclose(h["lat"].values, s["lat"].values, equal_nan=True) and \
                    np.allclose(h["lon"].values, s["lon"].values, equal_nan=True)
                rec["X"].append(df.to_numpy(np.float32)[valid])
                rec["Y"].append(np.column_stack([yu.to_numpy(np.float32)[valid], yv.to_numpy(np.float32)[valid]]))
                rec["cycle"].append(np.full(m, int(t), np.int16))
                rec["pass_idx"].append(np.full(m, j, np.int16))
                rec["time"].append(np.full(m, st.astype("int64")))
                rec["hfr_time"].append(np.full(m, ht.astype("int64")))
                rec["lat"].append(s["lat"].values.reshape(-1)[df.index.to_numpy()][valid].astype(np.float32))
                rec["lon"].append(s["lon"].values.reshape(-1)[df.index.to_numpy()][valid].astype(np.float32))
                rec["grid_ok"].append(np.full(m, same_grid))
                rec["dt_h"].append(np.full(m, float((ht - st) / np.timedelta64(1, "h")), np.float32))
        del flat
    del swot, hfr
    arr = {k: np.concatenate(v) for k, v in rec.items()}
    arr["era5_ok"] = arr["time"] <= era5_end.astype("int64")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arr)
    cyc = np.unique(arr["cycle"])
    log(f"{rid}: {len(arr['Y']):,} rows, cycles {cyc.min():03d}-{cyc.max():03d} ({len(cyc)}), "
        f"{(arr['cycle'] > LAST_TRAIN_CYCLE).sum():,} rows after cycle {LAST_TRAIN_CYCLE:03d}, "
        f"ERA5 ends {era5_end} -> {out}")
    return out


def load_region(rid: str, featset: str | None = None) -> dict:
    d = np.load(_npz(rid))
    out = {k: d[k] for k in d.files}
    if featset:
        cols = {}
        for tag in ("p2", "p3"):   # 2026-11-30: Phase 3 columns live in <rid>_p3.npz; only the files a set needs are read
            if (OUT / f"{rid}_{tag}.npz").exists() and any(c in FEATSETS[featset] for c in np.load(OUT / f"{rid}_{tag}.npz")["names"]):
                e = np.load(OUT / f"{rid}_{tag}.npz"); names = list(e["names"]); E = e["E"]
                cols.update({c: E[:, names.index(c)] for c in FEATSETS[featset] if c in names})
        missing = [c for c in FEATSETS[featset] if c not in cols]
        assert not missing, f"{rid}: feature columns not built: {missing}"
        out["X"] = np.hstack([out["X"], np.column_stack([cols[c] for c in FEATSETS[featset]])])
    return out


# --------------------------------------------------------------------------
# 2. Retrain the champion recipe on a region set (year one) and predict the rest
# --------------------------------------------------------------------------

def test_mask(d: dict) -> np.ndarray:
    return d["cycle"] > LAST_TRAIN_CYCLE


def _pert_rows(featset: str, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Copies of clean test rows from PERT_REGIONS with +PERT_DELTA on one wind lag (every
    column of the stencil era5_u/v block for lag 0, one extra column otherwise). Returns the
    stacked rows and a meta dict (region, base row index within the region's test rows,
    lag hours, component) so the response function is (pred_pert - pred_base) / PERT_DELTA."""
    cols = FEATSETS[featset]; rows, meta = [], {"region": [], "base_idx": [], "lag_h": [], "comp": [], "n_per_block": []}
    for rid in PERT_REGIONS:
        d = load_region(rid, featset); te = test_mask(d)
        X = d["X"][te]
        clean = (d["grid_ok"] & (np.abs(d["dt_h"]) <= MAX_DT_H) & d["era5_ok"])[te] & np.isfinite(X[:, 72:]).all(1) \
            & np.isfinite(X[:, col("ugos_filtered")]) & np.isfinite(X[:, col("era5_u")])
        idx = rng.choice(np.flatnonzero(clean), size=min(PERT_ROWS, int(clean.sum())), replace=False)
        base = X[idx]
        for comp in "uv":
            for h in [0] + P2_LAGS:
                Xp = base.copy()
                if h == 0:
                    f0 = FEATURES.index(f"era5_{comp}") * K * K
                    Xp[:, f0:f0 + K * K] += PERT_DELTA
                else:
                    Xp[:, 72 + cols.index(f"era5_{comp}_lag{h}h")] += PERT_DELTA
                rows.append(Xp); meta["region"].append(rid); meta["lag_h"].append(h); meta["comp"].append(comp)
                meta["n_per_block"].append(len(idx))
        meta["base_idx"].append(idx.tolist())
    return np.concatenate(rows), meta


def train(variant: str, seed: int = 42, featset: str | None = None, pert: bool = False, learner: str | None = None,
          noloc: bool = False) -> Path:
    """Folder: <variant>[+<featset>][@<learner>]; learner None = the champion recipe, "trees" =
    scripts/phase2_trees_candidate.py (LightGBM). A learner run reuses the champion folder's
    data.npz when it exists."""
    base = (f"{variant}+{featset}" if featset else variant) + ("~noloc" if noloc else "")
    vdir = OUT / (f"{base}@{learner}" if learner else base)
    pred_path = vdir / f"pred_seed{seed}.npz"
    if pred_path.exists():
        log(f"{variant}: {pred_path.name} exists, skipping")
        return pred_path
    vdir.mkdir(parents=True, exist_ok=True)
    data_path = vdir / "data.npz"
    if learner and (OUT / base / "data.npz").exists() and not data_path.exists():
        data_path = OUT / base / "data.npz"
        for f in ("data_meta.json", "pert_meta.json"):
            if (OUT / base / f).exists():
                (vdir / f).write_bytes((OUT / base / f).read_bytes())
    if not data_path.exists():   # build in a child so this process holds no build memory while training runs
        subprocess.run([PY, __file__, "--_build_one", variant, featset or "-", "1" if pert else "0", "1" if noloc else "0"],
                       cwd=REPO, check=True, env=ENV)
    cand = REPO / "scripts" / f"phase2_{learner}_candidate.py" if learner else \
        REPO / "scripts" / "phase2_candidate.py" if featset else RUN / "candidates" / CHAMPION / "candidate.py"
    params = dict(json.loads((RUN / "candidates" / CHAMPION / "params.json").read_text()), seed=seed)
    if featset:
        params["n_stencil_cols"] = len(FEATURES) * K * K
    (vdir / f"params_seed{seed}.json").write_text(json.dumps(params), encoding="utf-8")
    log(f"{vdir.name}: training {learner or CHAMPION} seed {seed} (budget {params['time_budget_s']:.0f} s)...")
    t0 = time.time()
    r = subprocess.run([PY, "-m", "swotxai.evolve.run_candidate", str(cand), str(data_path), str(pred_path),
                        str(vdir / f"meta_seed{seed}.json"), str(vdir / f"params_seed{seed}.json")],
                       cwd=REPO, timeout=params["time_budget_s"] * 2 + 600, check=False, env=ENV)
    if not (vdir / f"meta_seed{seed}.json").exists():
        raise RuntimeError(f"{vdir.name}: training process died without writing meta (exit code {r.returncode})")
    meta = json.loads((vdir / f"meta_seed{seed}.json").read_text())
    if meta.get("status") != "ok":
        raise RuntimeError(f"{variant}: training failed: {meta.get('error')}")
    log(f"{variant}: done in {time.time() - t0:.0f} s (train {meta['train_seconds']:.0f} s) -> {pred_path}")
    return pred_path


def build_data(variant: str, featset: str | None, pert: bool, noloc: bool = False) -> None:
    """Write <vdir>/data.npz (+ data_meta.json, pert_meta.json): the variant's training rows
    and the test rows of every region, with the feature set's extra columns appended."""
    vdir = OUT / ((f"{variant}+{featset}" if featset else variant) + ("~noloc" if noloc else "")); vdir.mkdir(parents=True, exist_ok=True)
    zero_cols = [FEATURES.index(f) * K * K + j for f in NOLOC for j in range(K * K)] if noloc else []
    data_path = vdir / "data.npz"
    if True:
        Xtr, Ytr, Ttr = [], [], []
        for rid in VARIANTS[variant]:
            d = load_region(rid, featset)
            m = ~test_mask(d)
            d["X"][:, zero_cols] = 0.0
            Xtr.append(d["X"][m]); Ytr.append(d["Y"][m]); Ttr.append(d["time"][m])
        Xtr, Ytr, Ttr = (np.concatenate(a) for a in (Xtr, Ytr, Ttr))
        order = np.argsort(Ttr, kind="stable")   # chronological: the recipe validates on its last 10 % of rows
        Xtr, Ytr = Xtr[order], Ytr[order]
        Xte, spans, pos = [], {}, 0
        for rid in REGIONS:                       # every region is scored, in-region or not
            d = load_region(rid, featset)
            m = test_mask(d)
            d["X"][:, zero_cols] = 0.0
            Xte.append(d["X"][m]); spans[rid] = [pos, pos + int(m.sum())]; pos += int(m.sum())
        n_test = pos
        if pert and featset and "w" in featset:   # response-function rows ride along after the test rows
            Xp, pmeta = _pert_rows(featset, np.random.default_rng(0))
            Xte.append(Xp); (vdir / "pert_meta.json").write_text(json.dumps(pmeta), encoding="utf-8")
            log(f"{variant}+{featset}: {len(Xp):,} perturbation rows appended")
        Xte = np.concatenate(Xte)
        np.savez(data_path, X_train=Xtr, Y_train=Ytr, X_test=Xte, Y_test=np.zeros((len(Xte), 2), np.float32))
        (vdir / "data_meta.json").write_text(json.dumps({
            "variant": variant, "featset": featset, "extra_columns": FEATSETS[featset] if featset else [],
            "zeroed_features": NOLOC if noloc else [],
            "train_regions": VARIANTS[variant], "train_cycles": [1, LAST_TRAIN_CYCLE],
            "n_train": int(len(Xtr)), "n_test": int(n_test), "n_pert": int(len(Xte) - n_test), "test_spans": spans,
            "features": FEATURES, "stencil_k": K, "row_order": "chronological"}, indent=2), encoding="utf-8")
        log(f"{variant}: froze {len(Xtr):,} training rows ({len(VARIANTS[variant])} regions), {len(Xte):,} test rows")


# --------------------------------------------------------------------------
# 3. Score
# --------------------------------------------------------------------------

def _variant_preds(rid: str) -> dict[str, np.ndarray]:
    """variant -> list of (n_test_rows_of_region, 2) predictions, one per seed."""
    out = {}
    for vdir in sorted(p.parent for p in OUT.glob("*/data_meta.json")):
        v = vdir.name
        meta = json.load(open(vdir / "data_meta.json"))
        if "variant" not in meta:          # hourly_eval.py folders (hourly_*) share OUT but score elsewhere (2026-12-01)
            continue
        s, e = meta["test_spans"][rid]
        preds = [np.load(p)["pred"][s:e] for p in sorted(vdir.glob("pred_seed*.npz"))]
        if preds:
            out[v] = preds
    return out


def _loro_linear(rid: str, n_per: int = 300_000, seed: int = 0):
    """Calibrated geostrophy + linear wind fitted on the year-one rows of the OTHER US regions: the
    linear control for leave-one-region-out (2026-11-30). A four-coefficient model cannot memorise
    a coast, so if it transfers where the champion does not, the champion learned local statistics;
    if it fails too, the limit is in the inputs. Returns predict(G, W) or None outside the US."""
    if CONT_OF.get(rid) != "us":
        return None
    import baselines_eval as be
    rng = np.random.default_rng(seed); A, Yl = [], []
    for r in CONTINENTS["us"]:
        if r == rid or not (OUT / f"{r}.npz").exists():
            continue
        o = np.load(OUT / f"{r}.npz"); tr = o["cycle"] <= LAST_TRAIN_CYCLE
        Xo = o["X"][:, [col("ugos_filtered"), col("vgos_filtered"), col("era5_u"), col("era5_v")]][tr]; Yo = o["Y"][tr]
        idx = np.flatnonzero(np.isfinite(Xo).all(1) & np.isfinite(Yo).all(1))
        if len(idx) > n_per:
            idx = rng.choice(idx, n_per, replace=False)
        A.append(Xo[idx]); Yl.append(Yo[idx])
    return be.fit_linear(np.concatenate(A), np.concatenate(Yl))[0] if A else None


def score_all(B: int = 1000) -> dict:
    import baselines_eval as be
    be.FEATURES, be.K, be.CENTER = FEATURES, K, K * K // 2
    results = {"champion": f"{RUN.name}/{CHAMPION}", "train_cycles": [1, LAST_TRAIN_CYCLE],
               "test_cycles": [LAST_TRAIN_CYCLE + 1, LAST_CYCLE], "variants": VARIANTS,
               "rows": "clean pairing (same grid, |dt| <= 2 h), finite centre-cell SWOT geostrophy and ERA5, "
                       "inside the ERA5 record", "regions": {}}
    for rid in REGIONS:
        if not _npz(rid).exists():
            log(f"{rid}: not frozen, skipped"); continue
        d = load_region(rid)
        tr, te = ~test_mask(d), test_mask(d)
        X, Y = d["X"], d["Y"]
        ok = (te & d["grid_ok"] & (np.abs(d["dt_h"]) <= MAX_DT_H) & d["era5_ok"]
              & np.isfinite(X[:, col("ugos_filtered")]) & np.isfinite(X[:, col("vgos_filtered")])
              & np.isfinite(X[:, col("era5_u")]) & np.isfinite(X[:, col("era5_v")]))
        if ok.sum() < 200:
            log(f"{rid}: only {int(ok.sum())} scorable rows, skipped"); continue
        Xtr, Ytr = X[tr], Y[tr]
        G = X[:, [col("ugos_filtered"), col("vgos_filtered")]]
        W = X[:, [col("era5_u"), col("era5_v")]]
        models = {}
        models["train_mean"] = np.tile(np.nanmean(Ytr, 0), (len(Y), 1))
        models["cell_mean"] = be.cell_climatology(d["lat"][tr], d["lon"][tr], Ytr, d["lat"], d["lon"])
        models["swot_geos"] = G
        models["geos_calibrated"] = np.column_stack(
            [be.fit_linear(G[tr][:, [c]], Ytr[:, [c]])[0](G[:, [c]])[:, 0] for c in range(2)])
        models["geos_cal+wind_lsq"] = be.fit_linear(np.column_stack([G[tr], W[tr]]), Ytr)[0](np.column_stack([G, W]))
        duacs = be.sample_duacs(rid, d["time"], d["lat"], d["lon"])
        if duacs is not None and np.isfinite(duacs[ok]).all(1).sum() >= 200 and np.isfinite(duacs[tr]).all(1).sum() >= 200:
            models["duacs_calibrated"] = np.column_stack(
                [be.fit_linear(duacs[tr][:, [c]], Ytr[:, [c]])[0](duacs[:, [c]])[:, 0] for c in range(2)])
            models["duacs_cal+wind_lsq"] = be.fit_linear(np.column_stack([duacs[tr], W[tr]]), Ytr)[0](
                np.column_stack([duacs, W]))
        lin = _loro_linear(rid)
        if lin is not None:
            models["geos_cal+wind_lsq_loro"] = lin(np.column_stack([G, W]))
        preds = _variant_preds(rid)
        te_idx = np.flatnonzero(te)
        per_seed = {}
        for v, ps in preds.items():
            full = np.full((len(Y), 2), np.nan, np.float32); full[te_idx] = np.mean(ps, axis=0)
            models[f"champion_{v}"] = full
            if len(ps) > 1:   # R2 of each single seed (no bootstrap): the run-to-run spread
                sst = np.nansum((Y[ok] - np.nanmean(Y[ok], 0)) ** 2, 0)
                r2s = []
                for p1 in ps:
                    f1 = np.full((len(Y), 2), np.nan, np.float32); f1[te_idx] = p1
                    r2s.append((1 - np.nansum((Y[ok] - f1[ok]) ** 2, 0) / sst).round(4).tolist())
                per_seed[f"champion_{v}"] = r2s
        blocks = d["cycle"].astype(np.int64) * 1000 + d["pass_idx"]
        train_end = np.datetime64(int(d["time"][tr].max()), "s")
        reg = {"n_rows": int(ok.sum()), "n_passes": int(len(np.unique(blocks[ok]))),
               "train_end": str(train_end), "continent": CONT_OF[rid],
               "first_test_day": str(np.datetime64(int(d["time"][ok].min()), "s")),
               "last_test_day": str(np.datetime64(int(d["time"][ok].max()), "s")),
               "overall": {}, "per_cycle": {}, "per_seed_r2": per_seed}
        ref = models["geos_calibrated"]
        for name, P in models.items():
            m = {}
            for c, comp in enumerate("uv"):
                s = be.score(Y[ok, c], P[ok, c], blocks[ok], B=B)
                rmse_ref = np.sqrt(np.nanmean((Y[ok, c] - ref[ok, c]) ** 2))
                s["pct_rmse_vs_geos_cal"] = float(100 * (s["rmse"] / rmse_ref - 1))
                m[comp] = s
            reg["overall"][name] = m
        # per-cycle skill (no bootstrap): RMSE over both components, R2 per component
        for cyc in np.unique(d["cycle"][ok]):
            mc = ok & (d["cycle"] == cyc)
            entry = {"n": int(mc.sum()), "date": str(np.datetime64(int(np.median(d["time"][mc])), "s").astype("datetime64[D]")), "models": {}}
            for name, P in models.items():
                e = Y[mc] - P[mc]
                ssq = np.nansum(e ** 2, 0); sst = np.nansum((Y[mc] - np.nanmean(Y[mc], 0)) ** 2, 0)
                entry["models"][name] = {"rmse": float(np.sqrt(np.nanmean(e ** 2))),
                                         "r2_u": float(1 - ssq[0] / sst[0]), "r2_v": float(1 - ssq[1] / sst[1])}
            reg["per_cycle"][f"{cyc:03d}"] = entry
        # per-pass sums of squared error: pooled RMSE over any window is sqrt(sum sse / sum n),
        # and a bootstrap over passes needs nothing else
        bl = blocks[ok]; ub, inv = np.unique(bl, return_inverse=True)
        pp = {"cycle": (ub // 1000).astype(int).tolist(), "models": {}}
        for name, P in models.items():
            e2 = (Y[ok] - P[ok]) ** 2; fin = np.isfinite(e2)
            sse = np.zeros((len(ub), 2)); n = np.zeros((len(ub), 2))
            for c in range(2):
                np.add.at(sse[:, c], inv[fin[:, c]], e2[fin[:, c], c]); np.add.at(n[:, c], inv, fin[:, c])
            pp["models"][name] = {"sse": np.round(sse, 6).tolist(), "n": n.astype(int).tolist()}
        reg["per_pass"] = pp
        results["regions"][rid] = reg
        ch = {k: v for k, v in reg["overall"].items() if k.startswith("champion_")}
        log(f"{rid}: {reg['n_rows']:,} rows, {reg['n_passes']} passes; geos_cal R2 "
            f"{reg['overall']['geos_calibrated']['u']['r2']:.2f}/{reg['overall']['geos_calibrated']['v']['r2']:.2f}; "
            + "; ".join(f"{k[9:]} {v['u']['r2']:.2f}/{v['v']['r2']:.2f}" for k, v in ch.items()))
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_md(results)
    return results


def write_md(res: dict) -> None:
    L = [f"# Out-of-time evaluation: train cycles 001-{LAST_TRAIN_CYCLE:03d}, test {LAST_TRAIN_CYCLE + 1:03d}-{LAST_CYCLE:03d}",
         "", f"Champion recipe `{res['champion']}` retrained on year one per variant; baselines fitted on the same "
         "year-one rows of each region. Rows: " + res["rows"] + ". R² = Nash-Sutcliffe on the held-out rows "
         "[95% block-bootstrap CI over (cycle, pass)]; %ΔRMSE against calibrated SWOT geostrophy fitted on year one.", ""]
    for rid, reg in res["regions"].items():
        L.append(f"## {rid} ({reg['continent']}): n = {reg['n_rows']:,} rows, {reg['n_passes']} passes, "
                 f"{reg['first_test_day'][:10]} to {reg['last_test_day'][:10]}, train end {reg['train_end'][:10]}")
        L.append("")
        L.append("| model | R²_u [95% CI] | R²_v [95% CI] | RMSE_u | RMSE_v | %ΔRMSE_u | %ΔRMSE_v | N_eff u/v |")
        L.append("|---|---|---|---|---|---|---|---|")
        for name, m in reg["overall"].items():
            u, v = m["u"], m["v"]
            L.append(f"| {name} | {u['r2']:.3f} [{u['r2_ci'][0]:.3f}, {u['r2_ci'][1]:.3f}] | "
                     f"{v['r2']:.3f} [{v['r2_ci'][0]:.3f}, {v['r2_ci'][1]:.3f}] | {u['rmse']:.3f} | {v['rmse']:.3f} | "
                     f"{u['pct_rmse_vs_geos_cal']:+.1f} | {v['pct_rmse_vs_geos_cal']:+.1f} | "
                     f"{u['n_eff']:.0f}/{v['n_eff']:.0f} |")
        for name, r2s in reg.get("per_seed_r2", {}).items():
            L.append(f"\n{name}: single-seed R²_u/R²_v = " + ", ".join(f"{a:.3f}/{b:.3f}" for a, b in r2s)
                     + f" (table row is the {len(r2s)}-seed mean prediction)")
        L.append("")
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    log(f"wrote {OUT / 'results.md'}")


# --------------------------------------------------------------------------
# 4. Figures
# --------------------------------------------------------------------------

# Okabe-Ito (colour-blind safe), fixed order by role
C_CHAMP, C_ALL, C_AWAY, C_DUACS, C_GEOS, C_CELL = "#0072B2", "#009E73", "#D55E00", "#E69F00", "#999999", "#CC79A7"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    log(f"wrote {FIG / name}.png/.svg")


def _r2(m: dict) -> float:
    return 0.5 * (m["u"]["r2"] + m["v"]["r2"])


def own(rid: str) -> str:
    return f"champion_{CONT_OF[rid]}_y1"


def away(rid: str) -> str:
    return f"champion_not_{CONT_OF[rid]}_y1"


def _lab(rid: str) -> str:
    return rid.replace("_", r"$\_$")  # cmr10 has no underscore glyph


def fig_time(res: dict) -> None:
    """Per region: % RMSE change vs calibrated geostrophy by cycle, training year shaded."""
    plt = _mpl()
    import matplotlib.dates as mdates
    regs = [r for r in REGIONS if r in res["regions"]]
    ncol = 4; nrow = -(-len(regs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.3 * nrow), sharex=True, sharey=True)
    for ax, rid in zip(axes.flat, regs):
        reg = res["regions"][rid]
        cyc = sorted(reg["per_cycle"])
        dates = np.array([reg["per_cycle"][c]["date"] for c in cyc], dtype="datetime64[s]")
        xs = dates.astype("datetime64[D]").astype(object)
        ci = np.array([int(c) for c in cyc]); gap = np.r_[False, np.diff(ci) > 1]  # first point after a hole
        ref = np.array([reg["per_cycle"][c]["models"]["geos_calibrated"]["rmse"] for c in cyc])
        lines = [(own(rid), C_CHAMP, "champion, own continent", 1.8), ("champion_all_y1", C_ALL, "champion, all regions", 1.2),
                 (away(rid), C_AWAY, "champion, other continents", 1.2),
                 ("duacs_cal+wind_lsq", C_DUACS, "DUACS calibrated + wind", 1.0), ("cell_mean", C_CELL, "cell climatology", 1.0)]
        for name, color, label, lw in lines:
            if name not in reg["overall"]:
                continue
            y = 100 * (np.array([reg["per_cycle"][c]["models"][name]["rmse"] for c in cyc]) / ref - 1)
            y = np.where(gap, np.nan, y)  # a NaN after each gap breaks the line there
            ax.plot(xs, y, color=color, lw=lw, label=label, marker="o", ms=2)
            ax.plot(xs[gap], (100 * (np.array([reg["per_cycle"][c]["models"][name]["rmse"] for c in cyc]) / ref - 1))[gap],
                    color=color, ls="none", marker="o", ms=2)
        ax.axhline(0, color=C_GEOS, lw=0.8, ls="--")
        t_end = np.datetime64(reg["train_end"][:10])  # datetime64 -> datetime.date for the axis calls
        day = lambda t: t.astype("datetime64[D]").astype(object)  # noqa: E731
        ax.axvspan(day(t_end - np.timedelta64(365, "D")), day(t_end), color="0.92", zorder=0)
        ax.set_xlim(day(t_end - np.timedelta64(380, "D")), day(dates.max() + np.timedelta64(30, "D")))
        ax.set_title(_lab(rid), loc="left", fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes.flat[len(regs):]:
        ax.axis("off")
    axes.flat[0].set_ylim(-60, 60)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE change vs\ncalibrated geostrophy (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Skill through time: models trained on cycles 001-{LAST_TRAIN_CYCLE:03d} (shaded), "
                 f"scored per cycle on {LAST_TRAIN_CYCLE + 1:03d}-{LAST_CYCLE:03d}; below zero is better than calibrated SWOT geostrophy",
                 fontsize=10, y=1.01)
    fig.tight_layout()
    _save(fig, "skill_through_time")


def _pooled_pct(sse, n, sse_ref, n_ref, idx, grp, ngrp):
    """% RMSE change of a model against the reference, pooled over the passes `idx`, per group."""
    def rmse(S, N):
        a = np.zeros(ngrp); b = np.zeros(ngrp)
        np.add.at(a, grp[idx], S[idx].sum(1)); np.add.at(b, grp[idx], N[idx].sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sqrt(a / b)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * (rmse(sse, n) / rmse(sse_ref, n_ref) - 1)


def fig_time_quarterly(res: dict, B: int = 500, seed: int = 0) -> None:
    """Per region: % RMSE change vs calibrated geostrophy pooled by quarter with a 95% bootstrap
    interval over passes, the per-cycle values as faint dots, and a row-weighted linear trend
    (slope in % per year with its bootstrap interval) for the own-continent champion, the
    all-regions champion and DUACS + wind."""
    plt = _mpl()
    import matplotlib.dates as mdates
    rng = np.random.default_rng(seed)
    regs = [r for r in REGIONS if r in res["regions"] and "per_pass" in res["regions"][r]]
    ncol = 4; nrow = -(-len(regs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.5 * nrow), sharex=True, sharey=True)
    for ax, rid in zip(axes.flat, regs):
        reg = res["regions"][rid]; pp = reg["per_pass"]
        cyc_of_pass = np.array(pp["cycle"]); npass = len(cyc_of_pass)
        cdate = {int(c): np.datetime64(v["date"]) for c, v in reg["per_cycle"].items()}
        pdate = np.array([cdate[c] for c in cyc_of_pass], dtype="datetime64[D]")
        yr = pdate.astype("datetime64[Y]").astype(int) + 1970; mo = pdate.astype("datetime64[M]").astype(int) % 12
        qid = (yr - 2024) * 4 + mo // 3; uq = np.unique(qid); qgrp = np.searchsorted(uq, qid)
        qmid = np.array([np.datetime64(f"{2024 + q // 4}-{3 * (q % 4) + 2:02d}-15") for q in uq]).astype(object)
        ucy = np.unique(cyc_of_pass); cgrp = np.searchsorted(ucy, cyc_of_pass)
        t_end = np.datetime64(reg["train_end"][:10]); day = lambda t: t.astype("datetime64[D]").astype(object)  # noqa: E731
        tcy = np.array([(cdate[c] - t_end) / np.timedelta64(365, "D") for c in ucy], float)  # years after training
        ref_s = np.array(pp["models"]["geos_calibrated"]["sse"]); ref_n = np.array(pp["models"]["geos_calibrated"]["n"])
        draws = [rng.integers(0, npass, npass) for _ in range(B)]; full = np.arange(npass)
        lines = [(own(rid), C_CHAMP, "champion, own continent", True), ("champion_all_y1", C_ALL, "champion, all regions", True),
                 (away(rid), C_AWAY, "champion, other continents", False),
                 ("duacs_cal+wind_lsq", C_DUACS, "DUACS calibrated + wind", True), ("cell_mean", C_CELL, "cell climatology", False)]
        txt = []
        for name, color, label, trend in lines:
            if name not in pp["models"]:
                continue
            S = np.array(pp["models"][name]["sse"]); N = np.array(pp["models"][name]["n"])
            q0 = _pooled_pct(S, N, ref_s, ref_n, full, qgrp, len(uq))
            qb = np.array([_pooled_pct(S, N, ref_s, ref_n, d, qgrp, len(uq)) for d in draws])
            lo, hi = np.nanpercentile(qb, [2.5, 97.5], axis=0)
            c0 = _pooled_pct(S, N, ref_s, ref_n, full, cgrp, len(ucy))
            ax.plot(np.array([day(cdate[c]) for c in ucy]), c0, ls="none", marker="o", ms=1.8, color=color, alpha=0.3)
            ax.errorbar(qmid, q0, yerr=[q0 - lo, hi - q0], color=color, lw=1.4, marker="o", ms=3.5, capsize=2, label=label)
            if trend:
                w = N.sum(1); wc = np.zeros(len(ucy)); np.add.at(wc, cgrp, w)
                def slope(y, wts):
                    m = np.isfinite(y)
                    if m.sum() < 3:
                        return np.nan
                    return np.polyfit(tcy[m], y[m], 1, w=np.sqrt(wts[m]))[0]
                s0 = slope(c0, wc)
                sb = []
                for d in draws:
                    wd = np.zeros(len(ucy)); np.add.at(wd, cgrp[d], w[d])
                    sb.append(slope(_pooled_pct(S, N, ref_s, ref_n, d, cgrp, len(ucy)), wd))
                slo, shi = np.nanpercentile(sb, [2.5, 97.5])
                m = np.isfinite(c0)
                ax.plot([day(cdate[ucy[m][0]]), day(cdate[ucy[m][-1]])],
                        np.polyval(np.polyfit(tcy[m], c0[m], 1, w=np.sqrt(wc[m])), [tcy[m][0], tcy[m][-1]]),
                        color=color, lw=0.9, ls="--", alpha=0.9)
                txt.append((color, f"{s0:+.1f} [{slo:+.1f}, {shi:+.1f}] %/yr"))
        for k, (color, t) in enumerate(txt):
            ax.text(0.02, 0.04 + 0.09 * k, t, transform=ax.transAxes, fontsize=6.5, color=color, ha="left", va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=1), zorder=6)
        ax.axhline(0, color=C_GEOS, lw=0.8, ls="--")
        ax.axvspan(day(t_end - np.timedelta64(365, "D")), day(t_end), color="0.92", zorder=0)
        ax.set_xlim(day(t_end - np.timedelta64(380, "D")), day(np.datetime64("2026-11-15")))
        ax.set_title(_lab(rid), loc="left", fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes.flat[len(regs):]:
        ax.axis("off")
    axes.flat[0].set_ylim(-60, 60)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE change vs\ncalibrated geostrophy (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Skill through time, pooled by quarter (95% bootstrap interval over passes; dots = single cycles); "
                 "dashed = row-weighted linear trend, slope printed as % per year [95% interval]", fontsize=10, y=1.01)
    fig.tight_layout()
    _save(fig, "skill_through_time_quarterly")


def fig_loro(res: dict) -> None:
    """US regions: R² per component (u left, v right) for the in-training model, the all-regions model,
    the leave-one-region-out model, the other-continents model and DUACS + wind; dots = single seeds."""
    plt = _mpl()
    regs = [r for r in CONTINENTS["us"] if r in res["regions"] and f"champion_us_wo_{r}_y1" in res["regions"][r]["overall"]]
    bars = [("champion_us_y1", C_CHAMP, "US (own continent)"), ("champion_all_y1", C_ALL, "all 19 regions"),
            ("loro", "#56B4E9", "US without this region"), ("champion_not_us_y1", C_AWAY, "other continents"),
            ("duacs_cal+wind_lsq", C_DUACS, "DUACS calibrated + wind")]
    w = 0.16
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for c, (ax, comp) in enumerate(zip(axes, "uv")):
        for k, (name, color, label) in enumerate(bars):
            x = np.arange(len(regs)) + (k - 2) * w
            vals, seeds = [], []
            for rid in regs:
                reg = res["regions"][rid]; nm = f"champion_us_wo_{rid}_y1" if name == "loro" else name
                vals.append(reg["overall"][nm][comp]["r2"] if nm in reg["overall"] else np.nan)
                seeds.append([r2[c] for r2 in reg.get("per_seed_r2", {}).get(nm, [])])
            vals = np.array(vals)
            ax.bar(x, np.clip(vals, -1, None), w, color=color, label=label, zorder=2)
            for xi, v, sd in zip(x, vals, seeds):
                if v < -1:
                    ax.text(xi, -0.98, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5, rotation=90, color="white", zorder=4)
                if sd:
                    ax.plot([xi] * len(sd), np.clip(sd, -1, None), ls="none", marker="o", ms=2.5, mfc="white", mec="k", mew=0.5, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(regs))); ax.set_xticklabels([_lab(r) for r in regs])
        ax.set_title(f"R$^2$, {comp} component", loc="left", fontsize=9)
        ax.set_ylim(-1, 0.6); ax.grid(axis="y", color="0.9", zorder=0)
    axes[0].set_ylabel("R$^2$ on cycles 017-058 (clipped at $-$1)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03), fontsize=8)
    fig.suptitle("Leave-one-region-out within the US: skill of the champion recipe by training set "
                 "(bar = seed-averaged prediction scored once, so it sits above the dots where seeds disagree; dots = single seeds)", fontsize=10, y=1.0)
    fig.tight_layout()
    _save(fig, "loro_us")


def fig_transfer_p3(res: dict) -> None:
    """Phase 3 (2026-11-30): does the physical environment (depth, slope, coast distance, tide, MLD,
    Ekman scale; feature set p3) recover leave-one-region-out skill? Per US region and component:
    in-region champion with and without p3, LORO with and without p3, the other-continents model
    with and without p3, and the two linear controls (fitted in-region, fitted on the other US
    regions). Dots = single seeds."""
    plt = _mpl()
    regs = [r for r in CONTINENTS["us"] if r in res["regions"] and f"champion_us_wo_{r}_y1+p3" in res["regions"][r]["overall"]]
    if not regs:
        raise RuntimeError("no us_wo_<rid>_y1+p3 run scored yet")
    bars = [("champion_us_y1", C_CHAMP, "US, own region in training"), ("champion_us_y1+p3", "#005A8C", "US + environment"),
            ("champion_us_y1~noloc", "#A6D96A", "US, location inputs zeroed"),
            ("champion_us_y1+p3~noloc", "#7FCDBB", "US + environment, location inputs zeroed"),
            ("loro", "#56B4E9", "US without this region"), ("loro+p3", "#1F78B4", "US without this region + environment"),
            ("loro~noloc", "#1A9850", "US without this region, location inputs zeroed"),
            ("loro+p3~noloc", "#0B5345", "US without this region + environment, location inputs zeroed"),
            ("champion_not_us_y1", C_AWAY, "other continents"), ("champion_not_us_y1+p3", "#8C3A00", "other continents + environment"),
            ("geos_cal+wind_lsq", "#BBBBBB", "linear: geostrophy + wind, fitted here"),
            ("geos_cal+wind_lsq_loro", "#555555", "linear, fitted on the other US regions")]
    w = 0.9 / len(bars)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for c, (ax, comp) in enumerate(zip(axes, "uv")):
        for k, (name, color, label) in enumerate(bars):
            x = np.arange(len(regs)) + (k - len(bars) / 2 + 0.5) * w
            vals, seeds = [], []
            for rid in regs:
                reg = res["regions"][rid]
                nm = {"loro": f"champion_us_wo_{rid}_y1", "loro+p3": f"champion_us_wo_{rid}_y1+p3",
                      "loro~noloc": f"champion_us_wo_{rid}_y1~noloc", "loro+p3~noloc": f"champion_us_wo_{rid}_y1+p3~noloc"}.get(name, name)
                vals.append(reg["overall"][nm][comp]["r2"] if nm in reg["overall"] else np.nan)
                seeds.append([r2[c] for r2 in reg.get("per_seed_r2", {}).get(nm, [])])
            vals = np.array(vals)
            ax.bar(x, np.clip(vals, -1, None), w, color=color, label=label, zorder=2)
            for xi, v, sd in zip(x, vals, seeds):
                if v < -1:
                    ax.text(xi, -0.98, f"{v:.1f}", ha="center", va="bottom", fontsize=5, rotation=90, color="white", zorder=4)
                if sd:
                    ax.plot([xi] * len(sd), np.clip(sd, -1, None), ls="none", marker="o", ms=2.2, mfc="white", mec="k", mew=0.4, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(regs))); ax.set_xticklabels([_lab(r) for r in regs])
        ax.set_title(f"R$^2$, {comp} component", loc="left", fontsize=9)
        ax.set_ylim(-1, 0.7); ax.grid(axis="y", color="0.9", zorder=0)
    axes[0].set_ylabel("R$^2$ on cycles 017-058 (clipped at $-$1)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
    fig.suptitle("Transfer experiment: leave-one-region-out skill with and without the cell's physical environment "
                 "(GEBCO depth, slope, coast distance; FES tide amplitude and current; Argo mixed layer; Ekman scale)", fontsize=9.5, y=1.0)
    fig.tight_layout()
    _save(fig, "transfer_p3")


def _r2(res: dict, rid: str, model: str, comp: str) -> float:
    o = res["regions"][rid]["overall"].get(model)
    return o[comp]["r2"] if o else np.nan


def _dots(ax, rows, xmin):
    """Dot plot helper: rows = [(y, label, [(value, color, marker, size)]), ...]; values below xmin are
    drawn at the edge as a hollow triangle with the number printed."""
    for y, label, pts in rows:
        for v, color, marker, size in pts:
            if np.isnan(v):
                continue
            if v < xmin:
                ax.plot(xmin + 0.01, y, marker="<", ms=5, mfc="white", mec=color, mew=1.2, ls="none", zorder=3, clip_on=False)
                ax.text(xmin + 0.045, y, f"{v:.1f}", fontsize=6, va="center", color=color, zorder=4)
            else:
                ax.plot(v, y, marker=marker, ms=size, mfc=color if marker != "|" else color, mec=color, mew=1.8 if marker == "|" else 0.6,
                        ls="none", zorder=3)


def fig_transfer_noloc(res: dict) -> None:
    """2026-12-01 static-input ablation, the paper's transfer figure. Per US region, two rows: the region
    in training ("trained here") and held out ("held out"). A dumbbell from the champion (all inputs) to
    the same recipe with the static per-cell inputs zeroed (mdt, ugosa, vgosa; --noloc); a grey tick for
    the linear control fitted on the same rows (in-region, or the other US regions). R2 on cycles 017-058."""
    plt = _mpl()
    regs = [r for r in CONTINENTS["us"] if r in res["regions"] and f"champion_us_wo_{r}_y1~noloc" in res["regions"][r]["overall"]]
    if not regs:
        raise RuntimeError("no us_wo_<rid>_y1~noloc run scored yet")
    C_FULL, C_NOLOC, C_LIN = C_CHAMP, "#D55E00", "#666666"
    xmin = -0.6
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, comp in zip(axes, "uv"):
        rows, yt, yl = [], [], []
        for i, rid in enumerate(regs):
            for k, (tag, full, noloc, lin) in enumerate([
                    ("trained here", "champion_us_y1", "champion_us_y1~noloc", "geos_cal+wind_lsq"),
                    ("held out", f"champion_us_wo_{rid}_y1", f"champion_us_wo_{rid}_y1~noloc", "geos_cal+wind_lsq_loro")]):
                y = -(i * 2.6 + k)
                a, b, c = (_r2(res, rid, m, comp) for m in (full, noloc, lin))
                ax.plot([max(a, xmin), max(b, xmin)], [y, y], color="0.75", lw=1.4, zorder=2, solid_capstyle="round")
                rows.append((y, tag, [(c, C_LIN, "|", 9), (a, C_FULL, "o", 6), (b, C_NOLOC, "o", 6)]))
                yt.append(y); yl.append(f"{_lab(rid)}, {tag}" if k == 0 else tag)
        _dots(ax, rows, xmin)
        ax.axvline(0, color="k", lw=0.8, zorder=1)
        ax.set_xlim(xmin, 0.6); ax.set_xticks(np.arange(-0.6, 0.61, 0.2))
        ax.grid(axis="x", color="0.92", zorder=0)
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5)
        ax.set_title(f"R$^2$, {comp} component", loc="left", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylim(min(yt) - 0.8, 0.8)
    h = [plt.Line2D([], [], marker="o", color=C_FULL, ls="none", ms=6, label="network, all inputs"),
         plt.Line2D([], [], marker="o", color=C_NOLOC, ls="none", ms=6, label="network, static per-cell inputs zeroed (mdt, mean current)"),
         plt.Line2D([], [], marker="|", color=C_LIN, ls="none", ms=9, mew=1.8, label="linear: calibrated geostrophy + wind, same training rows")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    fig.suptitle("Static per-cell inputs cause the transfer failure: skill on cycles 017-058 with the region in training and held out", fontsize=9.5, y=1.0)
    fig.tight_layout()
    _save(fig, "transfer_noloc")


def fig_transfer_env(res: dict) -> None:
    """2026-12-01: the environment question on its own. Per US region held out: the network trained on
    the other US regions (all inputs), the same plus the environment columns (p3), the same with the
    static inputs zeroed, and the linear control fitted on the other US regions."""
    plt = _mpl()
    regs = [r for r in CONTINENTS["us"] if r in res["regions"] and f"champion_us_wo_{r}_y1+p3~noloc" in res["regions"][r]["overall"]]
    if not regs:
        raise RuntimeError("no us_wo_<rid>_y1+p3~noloc run scored yet")
    series = [("champion_us_wo_{rid}_y1", C_CHAMP, "o", "network"),
              ("champion_us_wo_{rid}_y1+p3", "#009E73", "s", "network + environment"),
              ("champion_us_wo_{rid}_y1+p3~noloc", "#CC79A7", "D", "network + environment, static inputs zeroed"),
              ("geos_cal+wind_lsq_loro", "#666666", "|", "linear, fitted on the other US regions")]
    xmin = -0.6
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6), sharey=True)
    for ax, comp in zip(axes, "uv"):
        rows = []
        for i, rid in enumerate(regs):
            y = -i
            rows.append((y, rid, [(_r2(res, rid, m.format(rid=rid), comp), c, mk, 9 if mk == "|" else 5.5) for m, c, mk, _ in series]))
        _dots(ax, rows, xmin)
        ax.axvline(0, color="k", lw=0.8, zorder=1)
        ax.set_xlim(xmin, 0.6); ax.set_xticks(np.arange(-0.6, 0.61, 0.2))
        ax.grid(axis="x", color="0.92", zorder=0)
        ax.set_yticks([-i for i in range(len(regs))]); ax.set_yticklabels([f"{_lab(r)} held out" for r in regs], fontsize=7.5)
        ax.set_title(f"R$^2$, {comp} component", loc="left", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylim(-len(regs) + 0.4, 0.6)
    h = [plt.Line2D([], [], marker=mk, color=c, ls="none", ms=9 if mk == "|" else 5.5, mew=1.8 if mk == "|" else 0.6, label=l) for _, c, mk, l in series]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.16), fontsize=7.5)
    fig.suptitle("The coast's physical environment (depth, slope, coast distance, tide, mixed layer, Ekman scale) does not recover held-out skill", fontsize=9.5, y=1.0)
    fig.tight_layout()
    _save(fig, "transfer_env")


def fig_wind_gain(res: dict) -> None:
    """Top: the explained-variance ladder on the US regions, u and v: DUACS, SWOT geostrophy,
    + instantaneous wind (linear), the champion (has instantaneous wind), + f and season,
    + wind history, + both. Bottom: all-regions champion with and without the full Phase 2
    set, every scored region (dumbbell, mean of u and v)."""
    plt = _mpl()
    ladder = [("duacs_calibrated", C_DUACS, "DUACS calibrated"), ("geos_calibrated", C_GEOS, "SWOT geostrophy calibrated"),
              ("geos_cal+wind_lsq", "#BBBBBB", "+ wind, linear"), ("champion_us_y1", C_CHAMP, "champion (SWOT + wind)"),
              ("champion_us_y1+fs", "#56B4E9", "+ Coriolis, season"), ("champion_us_y1+w", "#CC79A7", "+ wind history (8 lags)"),
              ("champion_us_y1+fsw", "#D55E00", "+ both"),
              ("champion_us_y1@trees", "none", "trees (SWOT + wind)"), ("champion_us_y1+fsw@trees", "none", "trees + both")]
    regs = [r for r in CONTINENTS["us"] if r in res["regions"]]
    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    w = 0.09
    for c, comp in enumerate("uv"):
        ax = fig.add_subplot(gs[0, c])
        for k, (name, color, label) in enumerate(ladder):
            vals = [res["regions"][r]["overall"].get(name, {}).get(comp, {}).get("r2", np.nan) for r in regs]
            kw = dict(color=color) if color != "none" else dict(color="white", edgecolor="0.3", hatch="///" if "fsw" in name else "...")
            ax.bar(np.arange(len(regs)) + (k - 4) * w, np.clip(vals, -0.05, None), w, label=label, zorder=2, **kw)
        ax.axhline(0, color="k", lw=0.8); ax.grid(axis="y", color="0.9", zorder=0)
        ax.set_xticks(range(len(regs))); ax.set_xticklabels([_lab(r) for r in regs])
        ax.set_title(f"R$^2$, {comp} component (US regions, trained on US year one)", loc="left", fontsize=9)
        ax.set_ylim(-0.05, 0.65)
        if c == 0:
            ax.set_ylabel("R$^2$ on cycles 017-058")
            top_handles = ax.get_legend_handles_labels()
    ax = fig.add_subplot(gs[1, :])
    regs2 = [r for r in REGIONS if r in res["regions"] and "champion_all_y1+fsw" in res["regions"][r]["overall"]]
    a = np.array([_r2(res["regions"][r]["overall"]["champion_all_y1"]) for r in regs2])
    b = np.array([_r2(res["regions"][r]["overall"]["champion_all_y1+fsw"]) for r in regs2])
    x = np.arange(len(regs2))
    for xi, a0, b0 in zip(x, a, b):
        ax.plot([xi, xi], [max(a0, -0.1), max(b0, -0.1)], color="0.6", lw=1.5, zorder=1)
    ax.plot(x, np.maximum(a, -0.1), ls="none", marker="o", color=C_ALL, label="all 19 regions, champion", zorder=2)
    ax.plot(x, np.maximum(b, -0.1), ls="none", marker="o", color="#D55E00", label="all 19 regions + Coriolis, season, wind history", zorder=3)
    for xi, a0, b0 in zip(x, a, b):
        ax.text(xi, max(a0, b0, -0.1) + 0.02, f"{b0 - a0:+.2f}", ha="center", fontsize=6.5, color="0.3")
    ax.axhline(0, color="k", lw=0.8); ax.grid(axis="y", color="0.9", zorder=0)
    ax.set_xticks(x); ax.set_xticklabels([_lab(r) for r in regs2], rotation=40, ha="right")
    ax.set_ylabel("R$^2$ (mean of u, v)"); ax.set_ylim(-0.12, 0.65)
    ax.set_title("Every region: gain from the Phase 2 inputs (label = change in R$^2$)", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle("What each input adds, cycles 017-058 (train cycles 001-016)", fontsize=10)
    fig.legend(*top_handles, fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, "wind_history_gain")


def _response(vname: str) -> dict | None:
    """Finite-difference wind response of a trained variant from its perturbation rows:
    {region: {season: (lags_h, along (nlag,), cross (nlag,), n)}}; along = current change in
    the direction of the wind perturbation, cross = to its left; units m/s per m/s."""
    vdir = OUT / vname
    if not (vdir / "pert_meta.json").exists() or not (vdir / "pred_seed42.npz").exists():
        return None
    meta = json.load(open(vdir / "data_meta.json")); pm = json.load(open(vdir / "pert_meta.json"))
    pred = np.load(vdir / "pred_seed42.npz")["pred"]; n_test = meta["n_test"]
    out, pos, base_i = {}, n_test, 0
    for b in range(len(pm["region"])):
        rid, h, comp, nb = pm["region"][b], pm["lag_h"][b], pm["comp"][b], pm["n_per_block"][b]
        if rid not in out:
            idx = np.array(pm["base_idx"][base_i]); base_i += 1
            d = load_region(rid); t = d["time"][test_mask(d)][idx]
            mo = t.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12 + 1
            s0 = meta["test_spans"][rid][0]
            out[rid] = {"_base": pred[s0 + idx], "_season": np.where(np.isin(mo, [5, 6, 7, 8, 9]), "May-Sep",
                                                                       np.where(np.isin(mo, [11, 12, 1, 2, 3]), "Nov-Mar", "other")),
                        "_acc": {}}
        dP = (pred[pos:pos + nb] - out[rid]["_base"]) / PERT_DELTA; pos += nb
        along, cross = (dP[:, 0], dP[:, 1]) if comp == "u" else (dP[:, 1], -dP[:, 0])
        for season in ("all", "May-Sep", "Nov-Mar"):
            m = np.ones(nb, bool) if season == "all" else out[rid]["_season"] == season
            acc = out[rid]["_acc"].setdefault(season, {})
            a = acc.setdefault(h, [[], [], 0]); a[0].append(along[m].mean()); a[1].append(cross[m].mean()); a[2] = int(m.sum())
    res = {}
    for rid, o in out.items():
        res[rid] = {}
        for season, acc in o["_acc"].items():
            lags = sorted(acc)
            res[rid][season] = (np.array(lags), np.array([np.mean(acc[h][0]) for h in lags]),
                                np.array([np.mean(acc[h][1]) for h in lags]), acc[lags[0]][2])
    return res


def fig_wind_response(res: dict) -> None:
    """Response of the predicted current to +1 m/s of wind at one lag, all other inputs fixed:
    along-wind (top) and cross-wind, positive to the left of the wind (bottom), against lag,
    per region (columns); all-year, May-Sep and Nov-Mar for the US-trained model, all-year for
    the all-regions model. The lag-0 point perturbs the stencil wind, the others one lag column."""
    plt = _mpl()
    R = {v: _response(v) for v in ("us_y1+fsw", "all_y1+fsw")}
    R = {k: v for k, v in R.items() if v}
    if not R:
        log("no perturbation predictions yet, skipping wind_response"); return
    regs = sorted({r for v in R.values() for r in v})
    fig, axes = plt.subplots(2, len(regs), figsize=(4.2 * len(regs), 5.5), sharex=True, sharey="row", squeeze=False)
    styles = {"all": ("k", "-", "all year"), "May-Sep": ("#D55E00", "-", "May-Sep"), "Nov-Mar": ("#0072B2", "-", "Nov-Mar")}
    for j, rid in enumerate(regs):
        for i, (what, ylab) in enumerate([(1, "along-wind response\n(m/s current per m/s wind)"), (2, "cross-wind response, + = left of wind\n(m/s per m/s)")]):
            ax = axes[i, j]
            for v, lsty, lw in (("us_y1+fsw", "-", 1.6), ("all_y1+fsw", "--", 1.1)):
                if v not in R or rid not in R[v]:
                    continue
                for season, (color, _, label) in styles.items():
                    if v == "all_y1+fsw" and season != "all":
                        continue
                    lags, along, cross, n = R[v][rid][season]
                    y = along if what == 1 else cross
                    xs = np.where(lags == 0, 1.5, lags)
                    ax.plot(xs, 100 * y, color=color, ls=lsty, lw=lw, marker="o", ms=3,
                            label=f"{label}, {'US' if v.startswith('us') else 'all-regions'} model" + (f" (n = {n:,})" if season == "all" and v.startswith("us") else ""))
            if i == 0 and "us_y1+fsw" in R and rid in R["us_y1+fsw"]:
                _, al, cr, _ = R["us_y1+fsw"][rid]["all"]
                mag, ang = 100 * np.hypot(al.sum(), cr.sum()), np.degrees(np.arctan2(cr.sum(), al.sum()))
                side = "left" if ang > 0 else "right"
                ax.text(0.98, 0.95, "sum over lags (a steady +1 m/s wind):\n"
                        f"{mag:.2f} % of wind speed, {abs(ang):.0f}$^\\circ$ {side} of the wind",
                        transform=ax.transAxes, ha="right", va="top", fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.8))
            ax.axhline(0, color="0.7", lw=0.8); ax.set_xscale("log")
            ax.set_xticks([1.5, 3, 6, 12, 24, 48, 96, 192]); ax.set_xticklabels(["0", "3", "6", "12", "24", "48", "96", "192"])
            ax.grid(color="0.92")
            if i == 0:
                ax.set_title(_lab(rid), loc="left", fontsize=9)
            if i == 1:
                ax.set_xlabel("lag of the perturbed wind (hours before the SWOT pass)")
            if j == 0:
                ax.set_ylabel(ylab.replace("(m/s current per m/s wind)", "(% of wind speed)").replace("(m/s per m/s)", "(% of wind speed)"))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Wind response function of the trained network: change in predicted surface current per +1 m/s of 10 m wind at one lag, "
                 "everything else held fixed", fontsize=9.5, y=1.0)
    fig.tight_layout()
    _save(fig, "wind_response")


def fig_map(res: dict) -> None:
    """World map: one marker per region, colour = R² (mean of u, v) of the champion trained
    on the other continents (left) and on the region's own continent (right)."""
    plt = _mpl()
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from swotxai.presets import REGION_META
    fig = plt.figure(figsize=(12, 6.2))
    panels = [("trained on the other continents (out-of-region and out-of-time)", away),
              ("trained on the region's own continent (out-of-time only)", own)]
    for i, (title, pick) in enumerate(panels):
        ax = fig.add_subplot(2, 1, i + 1, projection=ccrs.PlateCarree(central_longitude=0))
        ax.set_extent([-170, 170, -50, 72], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="0.93", edgecolor="none")
        ax.coastlines(lw=0.4, color="0.5")
        ax.set_title(title, loc="left", fontsize=9)
        for rid, reg in res["regions"].items():
            name = pick(rid)
            if name not in reg["overall"]:
                continue
            r2 = _r2(reg["overall"][name])
            _, _, sw, ne = REGION_META[rid]
            lon, lat = 0.5 * (sw[0] + ne[0]), 0.5 * (sw[1] + ne[1])
            sc = ax.scatter(lon, lat, c=[max(r2, -0.05)], cmap="Blues", vmin=-0.05, vmax=0.6, s=120,
                            edgecolor="k", lw=0.5, transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label("R$^2$ (mean of u, v), cycles 017-058")
    fig.tight_layout()
    _save(fig, "transfer_map")


def fig_grid(res: dict) -> None:
    """Heat map: test region (rows, by continent) x training set (columns), R² mean of u, v.
    In-continent cells (out-of-time only) are outlined."""
    plt = _mpl()
    regs = [r for r in REGIONS if r in res["regions"]]
    base = [v for v in VARIANTS if v not in LORO]
    cols = base + ["loro", "geos_cal+wind_lsq", "duacs_cal+wind_lsq", "cell_mean"]
    labels = [c.replace("_y1", "").replace("not_", "not ") for c in base] + ["US w/o own region", "geos cal+wind", "DUACS cal+wind", "cell clim."]
    M = np.full((len(regs), len(cols)), np.nan)
    for i, rid in enumerate(regs):
        for j, c in enumerate(cols):
            name = f"champion_{c}" if c in VARIANTS else f"champion_us_wo_{rid}_y1" if c == "loro" else c
            if name in res["regions"][rid]["overall"]:
                M[i, j] = _r2(res["regions"][rid]["overall"][name])
    fig, ax = plt.subplots(figsize=(0.75 * len(cols) + 2.5, 0.32 * len(regs) + 1.5))
    im = ax.imshow(np.clip(M, 0, None), cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
    for i in range(len(regs)):
        for j in range(len(cols)):
            if np.isfinite(M[i, j]):
                txt = f"{M[i, j]:.2f}" if M[i, j] > -1 else "$<$ -1"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.4 else "black")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="0.6")
            if cols[j] in ("all_y1", f"{CONT_OF[regs[i]]}_y1"):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.2, zorder=3))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticks(range(len(regs))); ax.set_yticklabels([f"{_lab(r)}  ({CONT_OF[r]})" for r in regs])
    ax.set_xlabel("training set (champion recipe, cycles 001-016) or baseline (fitted on the region's year one)")
    ax.set_title(f"R$^2$ on cycles {LAST_TRAIN_CYCLE + 1:03d}-{LAST_CYCLE:03d}; outlined = trained on the region's own continent",
                 loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02); cb.set_label("R$^2$ (mean of u, v); negative shown as 0")
    fig.tight_layout()
    _save(fig, "transfer_grid")


def figures() -> None:
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    fig_time(res); fig_time_quarterly(res); fig_grid(res); fig_loro(res); fig_map(res)
    for f in (fig_wind_gain, fig_wind_response, fig_transfer_p3, fig_transfer_noloc, fig_transfer_env):      # Phase 2/3 figures; absent runs are skipped
        try:
            f(res)
        except Exception as exc:  # noqa: BLE001
            log(f"{f.__name__} skipped: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", help="region list or all (each region in its own subprocess)")
    ap.add_argument("--train", help="variant list or all")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--featset", choices=list(FEATSETS), help="train: append this Phase 2/3 feature set (folder <variant>+<featset>)")
    ap.add_argument("--pert", action="store_true", help="train: add wind-perturbation rows to the test set (response function)")
    ap.add_argument("--learner", choices=["trees"], help="train: LightGBM instead of the champion recipe (folder suffix @trees)")
    ap.add_argument("--noloc", action="store_true", help="train: zero the location-identifying stencil columns (mdt, ugosa, vgosa); folder suffix ~noloc")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--chunk", type=int, help="freeze: flatten this many cycles at a time (memory relief for big regions)")
    ap.add_argument("--_freeze_one", help=argparse.SUPPRESS)
    ap.add_argument("--_build_one", nargs=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._freeze_one:
        freeze(a._freeze_one, a.chunk); return
    if a._build_one:
        v, fs, pt, nl = a._build_one
        build_data(v, None if fs == "-" else fs, pt == "1", nl == "1"); return
    if a.freeze:
        for rid in (REGIONS if a.freeze == "all" else a.freeze.split(",")):
            if _npz(rid).exists():
                log(f"{rid}: frozen already"); continue
            subprocess.run([PY, __file__, "--_freeze_one", rid] + (["--chunk", str(a.chunk)] if a.chunk else []),
                           cwd=REPO, check=True, env=ENV)
    if a.train:
        for v in (list(VARIANTS) if a.train == "all" else a.train.split(",")):
            for seed in (int(s) for s in a.seeds.split(",")):
                train(v, seed, a.featset, a.pert, a.learner, a.noloc)
    if a.score:
        score_all(a.bootstrap)
    if a.figures:
        figures()
    log("done.")


if __name__ == "__main__":
    main()
