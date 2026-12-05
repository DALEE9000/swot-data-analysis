"""Retrain or ablate an evolve candidate on its frozen folds with a chosen budget, save its weights
and score it with the fold protocol (2026-12-03).

The search scores every candidate once, with a 12 min wall clock per fold and no saved model. This
script re-runs one candidate's train_and_predict on each fold through the same subprocess runner
(swotxai.evolve.run_candidate), with:
    --budget-min / --max-epochs   a larger training budget than the search allowed ("retrain")
    --m-ens 0                     the convolutional ensemble removed, closed-form stage only ("ablation";
                                  the candidate's M_ens constant becomes params["m_ens"])
    --save                        the fitted closed-form gains and network state dicts written next to the
                                  predictions (params["save_path"]; the copy of the candidate gets a hook)
The candidate file itself is never edited: a patched copy lives in the output folder.

Usage:
    python scripts/evolve_champion_eval.py --candidate gen021_01 --tag nocnn --m-ens 0
    python scripts/evolve_champion_eval.py --candidate gen021_01 --tag retrain --budget-min 60 --max-epochs 300 --save
Output: experiments/evolve/<run>/champion/<tag>/{candidate.py, <fold>/pred.npz, <fold>/weights.pt, scores.json}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import swotxai  # noqa: F401,E402  (DLL ordering)
import numpy as np  # noqa: E402

from swotxai.evolve.harness import protocol_fitness, score_predictions  # noqa: E402

PY = sys.executable
FOLDS = ["us_to_eu", "eu_to_us", "mid_to_edge"]

# (anchor, replacement) pairs applied to the candidate copy; each anchor must occur exactly once.
PATCHES = [
    ("    M_ens = 2\n", "    M_ens = int(params.get(\"m_ens\", 2))\n"),
    ("    out = np.zeros((len(X_test), 2), dtype=np.float32)\n",
     "    if params.get(\"save_path\"):\n"
     "        torch.save({\"c_a\": c_a, \"c_b\": c_b, \"vscale\": vscale, \"f0\": f0, \"q_hi\": q_hi, \"sx\": sx, \"sy\": sy,\n"
     "                    \"gs\": gs, \"hs\": hs, \"alpha\": alpha, \"nets\": [n.state_dict() for n in keep]}, params[\"save_path\"])\n"
     "    out = np.zeros((len(X_test), 2), dtype=np.float32)\n"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="evolve_transfer_v2")
    ap.add_argument("--candidate", default="gen021_01")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--folds", default=",".join(FOLDS))
    ap.add_argument("--budget-min", type=float, default=12.0, help="wall clock per fold (the search used 12)")
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--m-ens", type=int, default=2, help="CNN ensemble members; 0 removes the network")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save", action="store_true", help="write weights.pt per fold")
    ap.add_argument("--floor", type=float, default=-1.0, help="also report fitness with per-region R2 floored here")
    a = ap.parse_args()

    run = REPO / "experiments" / "evolve" / a.run
    out = run / "champion" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    code = (run / "candidates" / a.candidate / "candidate.py").read_text(encoding="utf-8")
    for anchor, rep in PATCHES:
        assert code.count(anchor) == 1, f"anchor not unique in {a.candidate}: {anchor!r}"
        code = code.replace(anchor, rep)
    cand = out / "candidate.py"
    cand.write_text(code, encoding="utf-8")

    scores = {"run": a.run, "candidate": a.candidate, "tag": a.tag, "budget_min": a.budget_min,
              "max_epochs": a.max_epochs, "m_ens": a.m_ens, "seed": a.seed, "folds": {}}
    for fold in a.folds.split(","):
        fdir = run / "folds" / fold
        odir = out / fold
        odir.mkdir(exist_ok=True)
        pred_path, meta_path, params_path = odir / "pred.npz", odir / "run_meta.json", odir / "params.json"
        params = {"seed": a.seed, "device": a.device, "max_epochs": a.max_epochs,
                  "time_budget_s": a.budget_min * 60 * 0.9, "m_ens": a.m_ens}
        if a.save:
            params["save_path"] = str(odir / "weights.pt")
        params_path.write_text(json.dumps(params), encoding="utf-8")
        if not pred_path.exists():
            log(f"{a.tag}/{fold}: training (budget {params['time_budget_s']:.0f} s, m_ens {a.m_ens})...")
            t0 = time.time()
            subprocess.run([PY, "-m", "swotxai.evolve.run_candidate", str(cand), str(fdir / "data.npz"),
                            str(pred_path), str(meta_path), str(params_path)],
                           cwd=REPO, check=False, timeout=a.budget_min * 60 * 2 + 600)
            rm = json.loads(meta_path.read_text(encoding="utf-8"))
            if rm.get("status") != "ok":
                log(f"{fold}: FAILED {rm.get('error')}"); return 1
            log(f"{fold}: done in {time.time() - t0:.0f} s")
        meta = json.loads((fdir / "data_meta.json").read_text(encoding="utf-8"))
        with np.load(fdir / "data.npz") as d:
            Y, X, T = d["Y_test"], d["X_test"], d["test_time"]
        pred = np.load(pred_path)["pred"]
        prot = protocol_fitness(pred, Y, X, T, meta, 0.0)
        floored = float(np.mean([max(s["fitness"], a.floor) for s in prot["per_region"].values()]))
        sc = {"fitness": prot["fitness"], "fitness_floored": floored, "pooled": score_predictions(pred, Y),
              "per_region": prot["per_region"],
              "train_seconds": json.loads(meta_path.read_text(encoding="utf-8")).get("train_seconds")}
        scores["folds"][fold] = sc
        log(f"{fold}: fitness {prot['fitness']:.4f} (floored {floored:.4f}) "
            + str({r: (round(s['r2_u'], 2), round(s['r2_v'], 2)) for r, s in prot['per_region'].items()}))
    scores["fitness"] = float(np.mean([f["fitness"] for f in scores["folds"].values()]))
    scores["fitness_floored"] = float(np.mean([f["fitness_floored"] for f in scores["folds"].values()]))
    (out / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    log(f"{a.tag}: fitness {scores['fitness']:.4f} (floored {scores['fitness_floored']:.4f}) -> {out / 'scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
