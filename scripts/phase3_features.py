"""Phase 3 features on top of the frozen holdout rows: the physical environment of each cell,
from radar-free sources that exist everywhere (the transfer experiment, 2026-11-30).

For every frozen region (experiments/holdout/<rid>.npz) this writes <rid>_p3.npz with a float32
matrix E (n_rows, 7) and its column names:

    depth_m      water depth, GEBCO 2024 at the nearest 15 arc-second cell (0 on land cells)
    slope        |grad depth| of GEBCO block-averaged to 0.05 deg (about 5 km), dimensionless
    coast_km     distance to the nearest GEBCO land cell, km (Euclidean distance transform)
    tide_amp_m   sqrt(sum of squared FES2022b elevation amplitudes) over M2 S2 N2 K1 O1, m (FES2014b if 2022 absent)
    tide_cur_ms  the same for the FES2014a tidal current amplitudes (u and v), m/s
    mld_m        Holte et al. (2017) Argo mixed-layer depth, monthly climatology, 1 deg, m
    ek_ms        Ekman velocity scale |tau| / (rho_w |f| H): wind stress from the row's ERA5 wind
                 (rho_a Cd |U|^2, Cd = 1.3e-3), H = max(mld_m, 5 m), m/s

NaN in a static field (coastal cells FES or Argo masks) is filled from the nearest finite cell
within a few grid steps, else left NaN (the candidate zero-fills after standardising).

Usage:
    python scripts/phase3_features.py            # every frozen region
    python scripts/phase3_features.py uswc usegc

Reads experiments/static/ (scripts/fetch_static_covariates.py). Nothing is downloaded.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import swotxai  # noqa: F401  (torch-before-numpy DLL ordering)
import numpy as np
import xarray as xr
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from holdout_eval import FEATURES, K, OUT, col  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "experiments" / "static"
NAMES = ["depth_m", "slope", "coast_km", "tide_amp_m", "tide_cur_ms", "mld_m", "ek_ms"]
CONSTITUENTS = ["m2", "s2", "n2", "k1", "o1"]
OMEGA, RHO_A, RHO_W, CD = 7.2921e-5, 1.225, 1025.0, 1.3e-3
PAD = 1.0          # deg around the rows' box for the GEBCO subset (coast distance needs land in view)
COARSE = 12        # GEBCO cells per block for the slope: 12 x 15" = 3 arc-minutes = 0.05 deg


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nearest_idx(grid: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Index of the nearest grid value (grid uniform and ascending)."""
    return np.clip(np.round((x - grid[0]) / (grid[1] - grid[0])).astype(np.int64), 0, len(grid) - 1)


def sample_fill(A: np.ndarray, yi: np.ndarray, xi: np.ndarray, reach: int = 3) -> np.ndarray:
    """A[yi, xi] with NaN hits replaced by the first finite neighbour in rings of growing radius."""
    out = A[yi, xi].astype(np.float32)
    for r in range(1, reach + 1):
        bad = ~np.isfinite(out)
        if not bad.any():
            break
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dy), abs(dx)) != r:
                    continue
                bad = ~np.isfinite(out)
                if not bad.any():
                    break
                yy = np.clip(yi[bad] + dy, 0, A.shape[0] - 1); xx = np.clip(xi[bad] + dx, 0, A.shape[1] - 1)
                v = A[yy, xx]; idx = np.flatnonzero(bad)[np.isfinite(v)]
                out[idx] = v[np.isfinite(v)]
    return out


def gebco_cols(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = xr.open_dataset(STATIC / "gebco" / "GEBCO_2024_CF.nc")
    box = ds["elevation"].sel(lat=slice(lat.min() - PAD, lat.max() + PAD), lon=slice(lon.min() - PAD, lon.max() + PAD)).load()
    glat, glon, elev = box["lat"].values, box["lon"].values, box.values.astype(np.float32)
    yi, xi = nearest_idx(glat, lat), nearest_idx(glon, lon)
    depth = np.maximum(-elev[yi, xi], 0.0)
    # coast distance: EDT over the ocean mask with physical cell sizes (km)
    dlat_km = (glat[1] - glat[0]) * 111.2; dlon_km = (glon[1] - glon[0]) * 111.2 * np.cos(np.deg2rad(glat.mean()))
    dist = distance_transform_edt(elev < 0, sampling=(dlat_km, dlon_km)).astype(np.float32)
    coast = dist[yi, xi]
    # slope on the 0.05 deg block mean
    ny, nx = (elev.shape[0] // COARSE) * COARSE, (elev.shape[1] // COARSE) * COARSE
    h = -elev[:ny, :nx].reshape(ny // COARSE, COARSE, nx // COARSE, COARSE).mean((1, 3))
    gy, gx = np.gradient(h, dlat_km * COARSE * 1e3, dlon_km * COARSE * 1e3)
    slope = np.hypot(gy, gx).astype(np.float32)
    clat = glat[:ny].reshape(-1, COARSE).mean(1); clon = glon[:nx].reshape(-1, COARSE).mean(1)
    return depth, slope[nearest_idx(clat, lat), nearest_idx(clon, lon)], coast


def fes_cols(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon360 = np.mod(lon, 360.0)
    amp2 = np.zeros(len(lat), np.float32); cur2 = np.zeros(len(lat), np.float32)
    elev = STATIC / "fes2022" if (STATIC / "fes2022" / "m2.nc").exists() else STATIC / "fes2014" / "ocean_tide"
    for c in CONSTITUENTS:
        for folder, comps in (("ocean_tide", ("amplitude",)), ("eastward_velocity", ("Ua",)), ("northward_velocity", ("Va",))):
            ds = xr.open_dataset((elev if folder == "ocean_tide" else STATIC / "fes2014" / folder) / f"{c}.nc")
            cands = [v for v in ds.data_vars if ds[v].ndim == 2 and "pha" not in v.lower() and not v.lower().endswith("g")]
            var = comps[0] if comps[0] in ds else next((v for v in cands if "amp" in v.lower() or v.lower().endswith("a")), None)
            assert var is not None, f"{folder}/{c}.nc: no amplitude variable in {list(ds.data_vars)}"
            flat, flon = ds["lat"].values, ds["lon"].values
            box = ds[var].sel(lat=slice(lat.min() - 0.5, lat.max() + 0.5)).load().values.astype(np.float32)
            blat = flat[(flat >= lat.min() - 0.5) & (flat <= lat.max() + 0.5)]
            v = sample_fill(box, nearest_idx(blat, lat), nearest_idx(flon, lon360)) / 100.0   # cm -> m, cm/s -> m/s
            (amp2 if folder == "ocean_tide" else cur2).__iadd__(np.nan_to_num(v) ** 2)
            ds.close()
    return np.sqrt(amp2), np.sqrt(cur2)


def mld_col(lat: np.ndarray, lon: np.ndarray, t: np.ndarray) -> np.ndarray:
    ds = xr.open_dataset(next((STATIC / "argo_mld").glob("Argo_mixedlayers_monthlyclim_*.nc")))
    var = next(v for v in ds.data_vars if v.startswith("mld_da_mean") or v == "mld_da_mean")
    A = ds[var].values.astype(np.float32)                       # (month, lat, lon) or (lat, lon, month)
    mlat = ds["lat"].values if "lat" in ds else ds["latitude"].values
    mlon = ds["lon"].values if "lon" in ds else ds["longitude"].values
    if A.shape[0] != 12:
        A = np.moveaxis(A, -1, 0)
    if mlat.ndim == 2:
        mlat, mlon = mlat[:, 0], mlon[0, :]
    lon_m = np.where(mlon.max() > 180, np.mod(lon, 360.0), lon)
    month = (t.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12)
    yi, xi = nearest_idx(mlat, lat), nearest_idx(mlon, lon_m)
    out = np.full(len(lat), np.nan, np.float32)
    for m in range(12):
        sel = month == m
        if sel.any():
            out[sel] = sample_fill(A[m], yi[sel], xi[sel], reach=2)
    return out


def build(rid: str) -> Path:
    out = OUT / f"{rid}_p3.npz"
    if out.exists():
        log(f"{rid}: {out.name} exists, skipping"); return out
    d = np.load(OUT / f"{rid}.npz")
    lat, lon, t = d["lat"].astype(np.float64), d["lon"].astype(np.float64), d["time"]
    n = len(lat); t0 = time.time()
    depth, slope, coast = gebco_cols(lat, lon); log(f"{rid}: GEBCO done ({time.time() - t0:.0f} s)")
    tide_amp, tide_cur = fes_cols(lat, lon); log(f"{rid}: FES done ({time.time() - t0:.0f} s)")
    mld = mld_col(lat, lon, t); log(f"{rid}: Argo MLD done ({time.time() - t0:.0f} s)")
    X = d["X"]
    U = np.hypot(X[:, col("era5_u")], X[:, col("era5_v")]).astype(np.float32)
    f = np.abs(2 * OMEGA * np.sin(np.deg2rad(lat))).astype(np.float32)
    ek = (RHO_A * CD * U ** 2) / (RHO_W * np.maximum(f, 1e-5) * np.maximum(np.nan_to_num(mld, nan=25.0), 5.0))
    E = np.column_stack([depth, slope, coast, tide_amp, tide_cur, mld, ek]).astype(np.float32)
    np.savez(out, E=E, names=np.array(NAMES))
    q = lambda a: f"{np.nanmedian(a):.3g} [{np.nanpercentile(a, 5):.3g}..{np.nanpercentile(a, 95):.3g}]"
    log(f"{rid}: {n:,} rows -> {out.name}; depth {q(depth)} m, coast {q(coast)} km, tide {q(tide_amp)} m, "
        f"tidal current {q(tide_cur)} m/s, MLD {q(mld)} m (finite {100 * np.isfinite(mld).mean():.1f} %), Ekman {q(ek)} m/s")
    return out


if __name__ == "__main__":
    from holdout_eval import REGIONS
    rids = sys.argv[1:] or [r for r in REGIONS if (OUT / f"{r}.npz").exists()]
    for rid in rids:
        build(rid)
