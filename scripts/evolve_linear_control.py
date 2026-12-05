"""Linear control (centre-cell geostrophy + wind, least squares with intercept) scored on the
evolve_transfer_v2 folds with the harness's per-region protocol. Streams X from the npz so the
13 GB tables never sit in RAM while the evolve run is going."""
import json, sys, zipfile
import numpy as np
sys.path.insert(0, r"C:\Users\david\documents\columbiaocean\SWOT-data-analysis\src")
from swotxai.evolve.harness import score_predictions

ROOT = r"C:\Users\david\documents\columbiaocean\SWOT-data-analysis\experiments\evolve\evolve_transfer_v2\folds"
WANT = ["ugos_filtered", "vgos_filtered", "era5_u", "era5_v"]


def stream_cols(npz, member, cols, chunk=200_000):
    with zipfile.ZipFile(npz) as z, z.open(member + ".npy") as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0)
                                 else np.lib.format.read_array_header_2_0(f))
        assert not fortran
        n, m = shape
        out = np.empty((n, len(cols)), np.float64)
        row = 0
        while row < n:
            r = min(chunk, n - row)
            buf = f.read(r * m * dtype.itemsize)
            out[row:row + r] = np.frombuffer(buf, dtype).reshape(r, m)[:, cols]
            row += r
    return out


res = {}
for fold in ("us_to_eu", "eu_to_us", "mid_to_edge"):
    meta = json.load(open(f"{ROOT}/{fold}/data_meta.json"))
    feats, k = meta["features"], meta["stencil_k"]
    cols = [feats.index(f) * k * k + k * k // 2 for f in WANT]
    npz = f"{ROOT}/{fold}/data.npz"
    Xtr = stream_cols(npz, "X_train", cols)
    with np.load(npz) as d:
        Ytr, Yte = d["Y_train"], d["Y_test"]
    ok = np.isfinite(Xtr).all(1) & np.isfinite(Ytr).all(1)
    A = np.column_stack([np.ones(ok.sum()), Xtr[ok]])
    coef, *_ = np.linalg.lstsq(A, Ytr[ok], rcond=None)
    del Xtr, A
    Xte = stream_cols(npz, "X_test", cols)
    pred = np.column_stack([np.ones(len(Xte)), np.nan_to_num(Xte)]) @ coef
    swot_ok = np.isfinite(Xte[:, 0]) & np.isfinite(Xte[:, 1])
    per, vals = {}, []
    for rid, spans in meta["region_test_slices"].items():
        idx = np.concatenate([np.arange(s, e) for s, e in spans])
        idx = idx[swot_ok[idx]]
        if len(idx) < 50 or not np.isfinite(Yte[idx]).any():
            continue
        sc = score_predictions(pred[idx], Yte[idx]); sc["n"] = int(len(idx))
        per[rid] = sc; vals.append(sc["fitness"])
    res[fold] = {"fitness": float(np.mean(vals)), "per_region": per, "coef": coef.tolist()}
    print(fold, round(res[fold]["fitness"], 4), {r: (round(s["r2_u"], 2), round(s["r2_v"], 2)) for r, s in per.items()}, flush=True)
res["fitness"] = float(np.mean([res[f]["fitness"] for f in ("us_to_eu", "eu_to_us", "mid_to_edge")]))
print("linear control fitness", round(res["fitness"], 4))
json.dump(res, open(r"C:\Users\david\documents\columbiaocean\SWOT-data-analysis\experiments\evolve\evolve_transfer_v2\linear_control.json", "w"), indent=1)
