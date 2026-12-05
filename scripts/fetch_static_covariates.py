"""Static, radar-free covariates for the transfer experiment (Phase 3, 2026-11-30): bathymetry,
tides and a mixed-layer climatology, fetched once into experiments/static/.

    gebco/GEBCO_2024_CF.nc                      GEBCO 2024 global grid, 15 arc-second ice-surface
                                                elevation (BODC via CEDA, open HTTPS, 7.5 GB)
    argo_mld/Argo_mixedlayers_monthlyclim_*.nc  Holte et al. (2017) Argo mixed-layer depth monthly
                                                climatology, 1 degree (UCSD, open HTTPS, 115 MB)
    fes2014/ocean_tide.tar.xz                   FES2014b tidal elevations, 34 constituents, 1/16 deg
    fes2014/{eastward,northward}_velocity.tar.xz FES2014a tidal currents (AVISO FTP, .env credentials)
    fes2014/{ocean_tide,eastward_velocity,northward_velocity}/<const>.nc   the constituents in
                                                CONSTITUENTS extracted from the tarballs
    fes2022/<const>_fes2022.nc.xz -> fes2022/<const>.nc   FES2022b elevations, per-constituent files
                                                (the newer model; phase3_features.py prefers them)

All sources are free; no S3. Resumable: every file downloads to <name>.part with HTTP Range / FTP
REST and is renamed when complete; experiments/static/manifest.jsonl records each finished file
and each extraction, and a rerun skips what is recorded. Retries with capped exponential backoff.

Usage:
    python scripts/fetch_static_covariates.py --estimate     # sizes only, nothing fetched
    python scripts/fetch_static_covariates.py                # fetch + extract (resumable)
    python scripts/fetch_static_covariates.py --only gebco   # one source group (or one file: --only fes2022/m2)
"""
from __future__ import annotations

import argparse
import ftplib
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "experiments" / "static"
MANIFEST = OUT / "manifest.jsonl"
AVISO = "ftp-access.aviso.altimetry.fr"
FES = "/auxiliary/tide_model"
SOURCES = {   # local relative path -> (scheme, url or ftp path)
    "gebco/GEBCO_2024_CF.nc": ("https", "https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2024/ice_surface_elevation/netcdf/GEBCO_2024_CF.nc"),
    "argo_mld/Argo_mixedlayers_monthlyclim_04142022.nc": ("https", "https://mixedlayer.ucsd.edu/data/Argo_mixedlayers_monthlyclim_04142022.nc"),
    "fes2014/ocean_tide.tar.xz": ("ftp", f"{FES}/fes2014_elevations_and_load/fes2014b_elevations/ocean_tide.tar.xz"),
    "fes2014/eastward_velocity.tar.xz": ("ftp", f"{FES}/fes2014a_currents/eastward_velocity.tar.xz"),
    "fes2014/northward_velocity.tar.xz": ("ftp", f"{FES}/fes2014a_currents/northward_velocity.tar.xz"),
    # FES2022b elevations are served per constituent (xz-compressed netCDF), so only the five needed come down;
    # the AVISO FTP gives ~0.1 MB/s per connection, so run these as separate --only processes in parallel
    **{f"fes2022/{c}_fes2022.nc.xz": ("ftp", f"{FES}/fes2022b/ocean_tide_20241025/{c}_fes2022.nc.xz") for c in ["m2", "s2", "n2", "k1", "o1"]},
}
CONSTITUENTS = ["m2", "s2", "n2", "k1", "o1"]   # the five that carry >90 % of the tidal energy at every radar
PROGRESS_S = 120


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_env() -> None:
    for line in (REPO / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def done_set() -> set[str]:
    if not MANIFEST.exists():
        return set()
    return {json.loads(l)["id"] for l in MANIFEST.read_text().splitlines() if l.strip() and json.loads(l)["status"] == "done"}


def mark(id_: str, status: str, **kw) -> None:
    with MANIFEST.open("a") as fh:
        fh.write(json.dumps({"id": id_, "status": status, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}) + "\n")


def ftp_conn() -> ftplib.FTP:
    f = ftplib.FTP(AVISO, timeout=120); f.login(os.environ["AVISO_USER"], os.environ["AVISO_PW"]); f.voidcmd("TYPE I")
    return f


def remote_size(scheme: str, src: str) -> int | None:
    try:
        if scheme == "https":
            req = urllib.request.Request(src, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                n = r.headers.get("Content-Length")
                if n:
                    return int(n)
            req = urllib.request.Request(src, headers={"Range": "bytes=0-0"})   # chunked servers: read the range total
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
                return int(cr.split("/")[-1]) if "/" in cr else None
        f = ftp_conn()
        try:
            return f.size(src)
        finally:
            f.quit()
    except Exception as e:   # noqa: BLE001
        log(f"size {src}: {type(e).__name__}: {e}")
        return None


class Progress:
    def __init__(self, name: str, total: int | None, start: int):
        self.name, self.total, self.n, self.t0, self.last = name, total, start, time.time(), time.time()

    def __call__(self, k: int) -> None:
        self.n += k
        if time.time() - self.last >= PROGRESS_S:
            self.last = time.time(); rate = (self.n - 0) / max(self.last - self.t0, 1e-6)
            eta = f", ETA {(self.total - self.n) / max(rate, 1) / 60:.0f} min" if self.total else ""
            log(f"{self.name}: {self.n / 1e9:.2f} GB{f' of {self.total / 1e9:.2f}' if self.total else ''}, {rate / 1e6:.1f} MB/s{eta}")


def fetch_https(src: str, part: Path, total: int | None) -> None:
    start = part.stat().st_size if part.exists() else 0
    if total and start >= total:
        return
    req = urllib.request.Request(src, headers={"Range": f"bytes={start}-"} if start else {})
    prog = Progress(part.stem, total, start)
    with urllib.request.urlopen(req, timeout=120) as r, part.open("ab" if start else "wb") as fh:
        if start and r.status != 206:
            raise RuntimeError(f"{src}: server ignored Range (status {r.status}); delete the .part and retry")
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            fh.write(chunk); prog(len(chunk))


def fetch_ftp(src: str, part: Path, total: int | None) -> None:
    start = part.stat().st_size if part.exists() else 0
    if total and start >= total:
        return
    f = ftp_conn()
    prog = Progress(part.stem, total, start)
    try:
        with part.open("ab" if start else "wb") as fh:
            def cb(b: bytes) -> None:
                fh.write(b); prog(len(b))
            f.retrbinary(f"RETR {src}", cb, blocksize=1 << 20, rest=start or None)
    finally:
        try:
            f.quit()
        except Exception:   # noqa: BLE001
            pass


def fetch(rel: str, scheme: str, src: str, retries: int = 8) -> Path:
    """retries counts consecutive attempts WITHOUT progress: a server that drops the connection every
    60 MB (CEDA did, 2026-11-30) is resumed indefinitely as long as each attempt adds bytes."""
    out = OUT / rel; part = out.with_name(out.name + ".part"); out.parent.mkdir(parents=True, exist_ok=True)
    if rel in done_set() and out.exists():
        log(f"{rel}: done (manifest)"); return out
    total = remote_size(scheme, src)
    attempt, drops = 0, 0
    while attempt < retries:
        before = part.stat().st_size if part.exists() else 0
        try:
            (fetch_https if scheme == "https" else fetch_ftp)(src, part, total)
            got = part.stat().st_size
            if total and got != total:
                raise RuntimeError(f"{rel}: {got} of {total} bytes")
            part.replace(out); mark(rel, "done", bytes=got, src=src, drops=drops)
            log(f"{rel}: complete, {got / 1e9:.2f} GB ({drops} dropped connections resumed)"); return out
        except Exception as e:   # noqa: BLE001
            after = part.stat().st_size if part.exists() else 0
            if after > before:
                drops += 1; attempt = 0; wait = 3 + 3 * random.random()
                if drops % 10 == 1:
                    log(f"{rel}: connection dropped at {after / 1e9:.2f} GB ({drops} so far), resuming")
            else:
                attempt += 1; wait = min(600, 15 * 2 ** attempt) * (0.5 + random.random())
                log(f"{rel}: attempt {attempt}/{retries} without progress: {type(e).__name__}: {str(e)[:120]}; retry in {wait:.0f} s")
            time.sleep(wait)
    mark(rel, "failed", src=src); raise SystemExit(f"{rel}: gave up after {retries} attempts without progress")


def extract(tar_rel: str) -> None:
    """Pull only CONSTITUENTS out of a FES tarball into a folder named after it (idempotent)."""
    tar = OUT / tar_rel; dest = tar.with_name(tar.name.split(".")[0]); dest.mkdir(exist_ok=True)
    id_ = f"extract:{tar_rel}"
    if id_ in done_set() and all((dest / f"{c}.nc").exists() for c in CONSTITUENTS):
        log(f"{tar_rel}: extracted (manifest)"); return
    log(f"{tar_rel}: extracting {CONSTITUENTS} (xz stream, several minutes)")
    want = {c: f"{c}.nc" for c in CONSTITUENTS}; found = []
    with tarfile.open(tar, "r:xz") as tf:
        for m in tf:
            base = Path(m.name).name.lower()
            for c, fn in want.items():
                if base == fn and m.isfile():
                    with tf.extractfile(m) as src, (dest / f"{c}.nc.part").open("wb") as dst:
                        while True:
                            b = src.read(1 << 22)
                            if not b:
                                break
                            dst.write(b)
                    (dest / f"{c}.nc.part").replace(dest / f"{c}.nc"); found.append(c)
    missing = [c for c in CONSTITUENTS if c not in found]
    if missing:
        mark(id_, "failed", missing=missing); raise SystemExit(f"{tar_rel}: constituents not in tarball: {missing}")
    mark(id_, "done", files=found); log(f"{tar_rel}: {found} -> {dest.relative_to(REPO)}")


def decompress_xz(rel: str) -> None:
    import lzma
    src = OUT / rel; dst = src.with_name(src.name.split("_")[0] + ".nc"); id_ = f"xz:{rel}"
    if id_ in done_set() and dst.exists():
        return
    with lzma.open(src, "rb") as fi, dst.with_name(dst.name + ".part").open("wb") as fo:
        while True:
            b = fi.read(1 << 22)
            if not b:
                break
            fo.write(b)
    dst.with_name(dst.name + ".part").replace(dst); mark(id_, "done"); log(f"{rel} -> {dst.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimate", action="store_true", help="print remote sizes and exit")
    ap.add_argument("--only", default="", help="source group prefix: gebco, argo_mld or fes2014")
    a = ap.parse_args()
    load_env(); OUT.mkdir(parents=True, exist_ok=True)
    srcs = {k: v for k, v in SOURCES.items() if k.startswith(a.only)}
    sizes = {k: remote_size(*v) for k, v in srcs.items()}
    tot = sum(s or 0 for s in sizes.values())
    for k, s in sizes.items():
        log(f"  {k}: {s / 1e9:.2f} GB" if s else f"  {k}: size unknown")
    log(f"total {tot / 1e9:.1f} GB from open HTTPS and the AVISO FTP account, $0 (no S3)")
    if a.estimate:
        return
    for rel, (scheme, src) in srcs.items():
        fetch(rel, scheme, src)
    for rel in srcs:
        if rel.endswith(".tar.xz"):
            extract(rel)
        elif rel.endswith(".nc.xz"):
            decompress_xz(rel)
    log("STATIC DONE")


if __name__ == "__main__":
    main()
