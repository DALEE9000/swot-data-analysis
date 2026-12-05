"""Final transfer tests of an evolve candidate on coasts and years the search never saw (2026-12-03).

Builds a training set from the 9x9 holdout tables (cycles 001-016 of the chosen regions, the same rows
and f_1e4 column as scripts/evolve_transfer_data.py), a test set from other regions or later cycles
(<rid>_k9.npz, every cycle), trains the candidate once through swotxai.evolve.run_candidate, scores
every test region with the fold protocol (plain and floored at -1) and fits the four-coefficient linear
control on the same training rows for comparison.

Presets (train regions -> test regions, test cycles):
    au_zeroshot  US + EU (001-016)                 -> the seven Australian regions, all cycles
    eu_time      US + EU (001-016)                 -> the six EU regions, cycles 017-058 (time transfer)
    us_loro      other five US + EU (001-016)      -> each US region, cycles 017-058 (one job per region)
    au_loro      US + EU + other six AU (001-016)  -> each AU region, cycles 017-058
Usage:
    python scripts/evolve_champion_transfer.py --preset au_zeroshot [--m-ens 0] [--budget-min 12]
    python scripts/evolve_champion_transfer.py --tag my_test --train uswc,usegc --test au_cof --test-cycles 1-58
Output: experiments/evolve/<run>/champion/<tag>/{data.npz,data_meta.json,pred.npz,scores.json,scores.md}
Needs: experiments/holdout/<rid>_k9_c16.npz (training, exists for the 12 US+EU regions) and <rid>_k9.npz
(SWOT_L3/science/freeze_k9_c58_2026-12-03.sh) for every test region and every AU training region.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import swotxai  # noqa: F401,E402
import numpy as np  # noqa: E402

import holdout_eval as H  # noqa: E402
from evolve_champion_eval import PATCHES  # noqa: E402
from swotxai.evolve.harness import protocol_fitness, score_predictions  # noqa: E402

PY = sys.executable
OMEGA = 7.2921e-5
US, EU, AU = H.CONTINENTS["us"], H.CONTINENTS["eu"], H.CONTINENTS["au"]
PRESETS = {
    "au_zeroshot": [("au_zeroshot", US + EU, AU, (1, 58))],
    "eu_time": [("eu_time", US + EU, EU, (17, 58))],
    "us_loro": [(f"us_loro_{r}", [x for x in US if x != r] + EU, [r], (17, 58)) for r in US],
    "au_loro": [(f"au_loro_{r}", US + EU + [x for x in AU if x != r], [r], (17, 58)) for r in AU],
}
CTRL = ["ugos_filtered", "vgos_filtered", "era5_u", "era5_v"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def table(rid: str, lo: int, hi: int):
    """Rows of <rid> with lo <= cycle <= hi from the 9x9 tables, f_1e4 appended (as the fold builder does)."""
    c16, full = H.OUT / f"{rid}_k9_c16.npz", H.OUT / f"{rid}_k9.npz"
    p = c16 if (hi <= 16 and c16.exists()) else full
    assert p.exists(), f"{rid}: {p.name} missing (run the k9 freeze first)"
    d = np.load(p)
    m = (d["cycle"] >= lo) & (d["cycle"] <= hi)
    X, lat = d["X"][m], d["lat"][m]
    f = (2 * OMEGA * np.sin(np.deg2rad(lat)) * 1e4).astype(np.float32)[:, None]
    return np.concatenate([X, f], axis=1), d["Y"][m], d["time"][m]


def build(out: Path, train: list[str], test: list[str], test_cycles: tuple[int, int], max_test_rows: int) -> dict:
    if (out / "data.npz").exists():
        return json.loads((out / "data_meta.json").read_text(encoding="utf-8"))
    Xtr, Ytr, Ttr = zip(*(table(r, 1, 16) for r in train))
    Xtr, Ytr, Ttr = (np.concatenate(v) for v in (Xtr, Ytr, Ttr))
    o = np.argsort(Ttr, kind="stable"); Xtr, Ytr = Xtr[o], Ytr[o]; del Ttr, o
    parts = [table(r, *test_cycles) for r in test]
    stride = max(1, -(-sum(len(X) for X, _, _ in parts) // max_test_rows))
    Xte, Yte, Tte, spans, pos = [], [], [], {}, 0
    for rid, (X, Y, T) in zip(test, parts):
        X, Y, T = X[::stride], Y[::stride], T[::stride]
        Xte.append(X); Yte.append(Y); Tte.append(T); spans[rid] = [[pos, pos + len(X)]]; pos += len(X)
    del parts
    Xte, Yte, Tte = (np.concatenate(v) for v in (Xte, Yte, Tte))
    np.savez(out / "data.npz", X_train=Xtr, Y_train=Ytr, X_test=Xte, Y_test=Yte, test_time=Tte)
    meta = {"train_regions": train, "train_cycles": [1, 16], "test_regions": test, "test_cycles": list(test_cycles),
            "features": H.FEATURES, "stencil_k": 9, "extra_columns": ["f_1e4"], "n_inputs": int(Xtr.shape[1]),
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "test_row_stride": int(stride),
            "region_test_slices": spans}
    (out / "data_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"{out.name}: train {len(Xtr):,} rows ({Xtr.nbytes / 1e9:.1f} GB), test {len(Xte):,} rows (stride {stride})")
    return meta


def linear_control(data: Path, meta: dict) -> np.ndarray:
    k = meta["stencil_k"]; cols = [meta["features"].index(f) * k * k + k * k // 2 for f in CTRL]
    with np.load(data) as d:
        Xtr = d["X_train"][:, cols]; Ytr = d["Y_train"]; Xte = d["X_test"][:, cols]
    ok = np.isfinite(Xtr).all(1) & np.isfinite(Ytr).all(1)
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), Xtr[ok]]), Ytr[ok].astype(np.float64), rcond=None)
    return (np.column_stack([np.ones(len(Xte)), np.nan_to_num(Xte)]) @ coef).astype(np.float32)


def score(pred, data: Path, meta: dict, floor: float) -> dict:
    with np.load(data) as d:
        Y, X, T = d["Y_test"], d["X_test"], d["test_time"]
    prot = protocol_fitness(pred, Y, X, T, meta, 0.0)
    return {"fitness": prot["fitness"],
            "fitness_floored": float(np.mean([max(s["fitness"], floor) for s in prot["per_region"].values()])),
            "pooled": score_predictions(pred, Y), "per_region": prot["per_region"]}


def run_job(a, tag: str, train: list[str], test: list[str], test_cycles: tuple[int, int]) -> dict | None:
    run = REPO / "experiments" / "evolve" / a.run
    out = run / "champion" / tag; out.mkdir(parents=True, exist_ok=True)
    if (out / "scores.json").exists():
        log(f"{tag}: scores.json exists, skipping"); return json.loads((out / "scores.json").read_text(encoding="utf-8"))
    missing = [r for r in test if not (H.OUT / f"{r}_k9.npz").exists()] + \
              [r for r in train if r in AU and not (H.OUT / f"{r}_k9.npz").exists()]
    if missing:
        log(f"{tag}: tables missing for {missing}, skipping"); return None
    meta = build(out, train, test, test_cycles, a.max_test_rows)
    code = (run / "candidates" / a.candidate / "candidate.py").read_text(encoding="utf-8")
    for anchor, rep in PATCHES:
        assert code.count(anchor) == 1, anchor
        code = code.replace(anchor, rep)
    (out / "candidate.py").write_text(code, encoding="utf-8")
    params = {"seed": a.seed, "device": a.device, "max_epochs": a.max_epochs,
              "time_budget_s": a.budget_min * 60 * 0.9, "m_ens": a.m_ens, "save_path": str(out / "weights.pt")}
    (out / "params.json").write_text(json.dumps(params), encoding="utf-8")
    pred_path, meta_path = out / "pred.npz", out / "run_meta.json"
    if not pred_path.exists():
        log(f"{tag}: training {a.candidate} (budget {params['time_budget_s']:.0f} s, m_ens {a.m_ens})...")
        subprocess.run([PY, "-m", "swotxai.evolve.run_candidate", str(out / "candidate.py"), str(out / "data.npz"),
                        str(pred_path), str(meta_path), str(out / "params.json")],
                       cwd=REPO, check=False, timeout=a.budget_min * 60 * 2 + 600)
        rm = json.loads(meta_path.read_text(encoding="utf-8"))
        if rm.get("status") != "ok":
            log(f"{tag}: FAILED {rm.get('error')}"); return None
    pred = np.load(pred_path)["pred"]
    res = {"tag": tag, "candidate": a.candidate, "m_ens": a.m_ens, "budget_min": a.budget_min, "seed": a.seed,
           "train_regions": train, "test_regions": test, "test_cycles": list(test_cycles),
           "train_seconds": json.loads(meta_path.read_text(encoding="utf-8")).get("train_seconds"),
           "champion": score(pred, out / "data.npz", meta, a.floor),
           "linear": score(linear_control(out / "data.npz", meta), out / "data.npz", meta, a.floor)}
    (out / "scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = [f"# {tag}: {a.candidate} (m_ens {a.m_ens}) vs linear control", "",
             f"train {', '.join(train)} cycles 001-016; test {', '.join(test)} cycles {test_cycles[0]:03d}-{test_cycles[1]:03d}", "",
             "| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |", "|---|---|---|---|---|---|"]
    for rid, s in res["champion"]["per_region"].items():
        l = res["linear"]["per_region"].get(rid, {})
        lines.append(f"| {rid} | {s['n']:,} | {s['r2_u']:.3f} | {s['r2_v']:.3f} | {l.get('r2_u', float('nan')):.3f} | {l.get('r2_v', float('nan')):.3f} |")
    lines += ["", f"fitness: champion {res['champion']['fitness']:.4f} (floored {res['champion']['fitness_floored']:.4f}), "
                  f"linear {res['linear']['fitness']:.4f} (floored {res['linear']['fitness_floored']:.4f})"]
    (out / "scores.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"{tag}: champion {res['champion']['fitness']:.4f} / linear {res['linear']['fitness']:.4f} -> {out / 'scores.md'}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="evolve_transfer_v2")
    ap.add_argument("--candidate", default="gen021_01")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--tag"); ap.add_argument("--train"); ap.add_argument("--test")
    ap.add_argument("--test-cycles", default="17-58")
    ap.add_argument("--m-ens", type=int, default=2); ap.add_argument("--budget-min", type=float, default=12.0)
    ap.add_argument("--max-epochs", type=int, default=60); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max-test-rows", type=int, default=1_000_000)
    ap.add_argument("--floor", type=float, default=-1.0)
    a = ap.parse_args()
    if a.preset:
        jobs = PRESETS[a.preset]
    else:
        lo, hi = (int(v) for v in a.test_cycles.split("-"))
        jobs = [(a.tag, a.train.split(","), a.test.split(","), (lo, hi))]
    for tag, train, test, cyc in jobs:
        run_job(a, tag, train, test, cyc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
