"""Skill against hours from the SWOT pass for candidates of the hourly-target evolve run (v3), on the
three transfer folds (unseen coasts / latitudes). Uses the predictions the search saved
(experiments/evolve/<run>/candidates/<id>/<fold>/predictions.npz): no training.

Per fold and offset: per-region mean(R2_u, R2_v) on rows with finite centre-cell SWOT geostrophy,
floored at -1 (the search's fitness), averaged over regions; then averaged over folds.

    python scripts/evolve_hourly_offset_skill.py                     # seed, first child, champion
    python scripts/evolve_hourly_offset_skill.py --candidates gen000_00,gen023_02

Writes experiments/evolve/<run>/offset_skill.json and docs/figures/holdout/hourly_offset_skill_transfer.{png,svg}.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from swotxai.evolve.harness import score_predictions  # noqa: E402

FOLDS = ["us_to_eu", "eu_to_us", "mid_to_edge"]
MIN_ROWS = 50


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="evolve_hourly_v3")
    ap.add_argument("--candidates", default="gen000_00,gen001_00,gen023_02")
    ap.add_argument("--labels", default="Daily model (ignores hourly inputs),+ slab current and target-hour wind,Hourly champion")
    ap.add_argument("--floor", type=float, default=-1.0)
    a = ap.parse_args()
    run = REPO / "experiments" / "evolve" / a.run
    cands, labels = a.candidates.split(","), a.labels.split(",")
    res = {c: {} for c in cands}
    for fold in FOLDS:
        meta = json.loads((run / "folds" / fold / "data_meta.json").read_text(encoding="utf-8"))
        k, F = meta["stencil_k"], meta["features"]
        c = lambda f: F.index(f) * k * k + k * k // 2
        with np.load(run / "folds" / fold / "data.npz") as d:
            Y, off = d["Y_test"], d["test_offset"]
            X = d["X_test"]
            ok = np.isfinite(X[:, c("ugos_filtered")]) & np.isfinite(X[:, c("vgos_filtered")])
            del X
        offsets = sorted(int(o) for o in np.unique(off))
        for cid in cands:
            with np.load(run / "candidates" / cid / fold / "predictions.npz") as p:
                pred = p[p.files[0]]
            assert pred.shape == Y.shape, (cid, fold, pred.shape, Y.shape)
            per = {}
            for o in offsets:
                vals, regs = [], {}
                for rid, spans in meta["region_test_slices"].items():
                    idx = np.concatenate([np.arange(s, e) for s, e in spans])
                    idx = idx[ok[idx] & (off[idx] == o)]
                    if len(idx) < MIN_ROWS or not np.isfinite(Y[idx]).any():
                        continue
                    sc = score_predictions(pred[idx], Y[idx])
                    regs[rid] = {"r2_u": sc["r2_u"], "r2_v": sc["r2_v"], "n": int(len(idx))}
                    vals.append(max(sc["fitness"], a.floor))
                per[o] = {"fitness": float(np.mean(vals)), "per_region": regs}
            res[cid][fold] = per
    offsets = sorted(res[cands[0]][FOLDS[0]])
    for cid in cands:
        res[cid]["mean"] = {o: float(np.mean([res[cid][f][o]["fitness"] for f in FOLDS])) for o in offsets}
        print(cid, " ".join(f"{o:+d}h:{res[cid]['mean'][o]:.3f}" for o in offsets))
    (run / "offset_skill.json").write_text(json.dumps({"candidates": cands, "labels": labels, "floor": a.floor, "skill": res}, indent=1), encoding="utf-8")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#8a8f98", "#e07b39", "#2a6fb0"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, key, title in zip(axes, ["mean"] + FOLDS, ["Mean of three tests", "US to Europe", "Europe to US", "Mid-latitude to edges"]):
        for cid, lab, col in zip(cands, labels, colors):
            y = [res[cid][key][o] if key == "mean" else res[cid][key][o]["fitness"] for o in offsets]
            ax.plot(offsets, y, color=col, lw=2, marker="o", ms=5, mec="white", mew=1, label=lab)
        ax.axvline(0, color="#c9ccd1", lw=1, zorder=0); ax.axhline(0, color="#c9ccd1", lw=1, zorder=0)
        ax.set_title(title, fontsize=10, loc="left"); ax.set_xticks(offsets)
        ax.set_xlabel("Hours from SWOT pass"); ax.grid(axis="y", color="#eceef1", lw=0.8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Mean per-region R² (unseen coasts)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower center")
    fig.tight_layout()
    out = REPO / "docs" / "figures" / "holdout"
    for ext in ("png", "svg"):
        fig.savefig(out / f"hourly_offset_skill_transfer.{ext}", dpi=200)
    print("wrote", out / "hourly_offset_skill_transfer.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
