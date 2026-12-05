# Replicating this research

Written 2026-10-31 against commit `7b4baa3`. Three levels, from "check the
paper's numbers" to "rerun the search". Each level says what it needs, what
command does it, and where it can diverge from what we got. The task list at
the end is kept current as the research moves (project rule in CLAUDE.md).

## Level 1: regenerate every number and figure from the repository

Needs: a clone, Python, matplotlib. No data download, no GPU, about ten minutes.

Everything the figures read is tracked: `results.json` and `results.md` under
`experiments/evolve/evolve_all_science_v1/baselines/` (science, 21-day orbit)
and `experiments/evolve/evolve_uswc_v1/baselines/` (calval, 1-day orbit), the
solo-versus-pooled `comparison.json`, and per-seed `meta.json`/`params.json`.

```bash
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu126
pip install -e .
python scripts/baselines_figures.py --run evolve_all_science_v1   # Phase-1 figure set -> docs/figures/science/
python scripts/poster_figures.py    --run evolve_all_science_v1   # fitness scatter, architecture -> docs/figures/poster/
```

What to read alongside: `docs/research-log.md` (every protocol decision, in
order, with the reason), `docs/figures/science/README.md` (what each model
regresses against what, per figure), `docs/glossary.md`.

## Level 2: rebuild the data, retrain the champion and the baselines

Needs: free AVISO+ and Copernicus Marine accounts, about 100 GB of disk, a GPU
with 4 GB or more, a few days of wall time (mostly downloads). Costs nothing
in cloud fees if you work from local disk; the project's own S3 bucket is
private and billed to us, so do not point scripts at it.

### 2.1 Environment

`requirements-lock.txt` is the exact `pip list` of the environment behind the
results (Python 3.13.1, torch 2.13.0+cu126). `pyproject.toml` carries the loose
ranges if the lock does not resolve on your platform.

### 2.2 Inputs and where they come from

BibTeX entries for every input below are in `docs/data-sources.bib` (one entry per dataset or service, plus the reference paper where one exists; two DOIs are marked "verify").

| Input | Source | Account | Script | Lands in |
|---|---|---|---|---|
| SWOT L3 LR SSH Expert v3 (science cycles 1-16; calval 474-578) | AVISO+ SFTP `swot_products/l3_karin_nadir/l3_lr_ssh/v3_0/Expert/reproc` | free AVISO+ login, exported as `AVISO_USER`, `AVISO_PW` | `scripts/build_science_colocations.py` | `experiments/{region}/swot_cycles/` |
| Pass selection | orbit shapefiles, tracked in `orbit_data/` | none | same script (`find_swaths`) | |
| HF radar hourly surface currents | NOAA NCEI HF radar RTV archive (HFRNet THREDDS at Scripps retired 2026), see 2.3 | none | `scripts/aggregate_hfr.py`, `scripts/build_hfr_multires.py`, colocation script | `experiments/{region}/hfr_target/` |
| HF radar, European node (10 networks, 6 regions `eu_*`) | `thredds.hfrnode.eu` NCSS, totals v3 (v2.2 fallback) | none | `scripts/fetch_hfr_eu.py` | `HFR_DATA_ROOT/eu_<net>_hourly/` |
| HF radar, IMOS ACORN (8 sites, regions `au_*`) | `thredds.aodn.org.au` fileServer, `gridded_1h-avg-current-map_QC` | none | `scripts/fetch_hfr_imos.py` | `HFR_DATA_ROOT/imos_<site>_hourly/` |
| ERA5 10-m winds | NCAR mirror `s3://nsf-ncar-era5` (anonymous; lags ~2 months) | none | `scripts/build_era5_winds.py` (append mode with `--months`) | `experiments/{region}/era5/`, science Jul 2023 to Aug 2026 for all 19 regions |
| GOES-16/18 SST (calval runs only) | `s3://noaa-goes16`, `s3://noaa-goes18` (anonymous) | none | `scripts/build_goes_sst.py` | `experiments/{region}/goes/` |
| DUACS L4 daily geostrophy (baseline only) | Copernicus Marine `SEALEVEL_GLO_PHY_L4_MY_008_047` | free, via `copernicusmarine login` | `scripts/duacs_pull.py` | `experiments/{region}/duacs/` |

Regions: `uswc`, `usegc`, `prvi`, `ushi` carry the science results; `gak` and
`glna` have no SWOT coverage at their radar cells and are dropped from the
fitness; calval exists for `uswc`, `usegc`, `ushi` only. Bounding boxes and
default radar resolution per region: `src/swotxai/presets.py`.

### 2.3 HF radar: the one hop without a one-line script

Our hourly files were handed over as per-hour and per-chunk NetCDFs under
`HFR/Code/Data/<region>_<res>_Resolution_hourly/` and were screened at HDOP 1.0.
The public route is HFRNet's THREDDS server, whose "best" hourly RTV
aggregations are screened at HDOP 1.25, so expect slightly more cells than we
had. Pull one region and resolution per year with xarray over OPeNDAP, drop the
files into a folder named like ours, then run the two project scripts:

```python
# pull_hfrnet.py (illustrative; check the exact dataset name in the catalog at
# https://hfrnet-tds.ucsd.edu/thredds/catalog.html -> HFR/<REGION>/<res>/hourly/RTV/)
import xarray as xr, pathlib
region, res, code, name = "uswc", "6km", "USWC", "US_West_Coast"
url = (f"https://hfrnet-tds.ucsd.edu/thredds/dodsC/HFR/{code}/{res}/hourly/RTV/"
       f"HFRADAR_{name}_{res}_Resolution_Hourly_RTV_best.ncd")
out = pathlib.Path("HFR/Code/Data") / f"{region}_{res}_Resolution_hourly"; out.mkdir(parents=True, exist_ok=True)
ds = xr.open_dataset(url)[["u", "v"]]
for year in range(2012, 2025):
    ds.sel(time=str(year)).to_netcdf(out / f"{region}_{res}_{year}.nc4")
```

```bash
# where the raw folders live (default is our machine's path)
export HFR_DATA_ROOT=/path/to/HFR/Code/Data
# full-period aggregate per (region, resolution); --phase build skips the S3 upload
python scripts/aggregate_hfr.py --targets uswc_6km --phase build --keep-local
# 25-h running-mean colocation targets at every resolution for the held-out rows
python scripts/build_hfr_multires.py --targets uswc_6km
```

The colocation script reads the default-resolution aggregate for each region
from the `HFR_SOURCES` dict at the top of `scripts/build_science_colocations.py`;
point those entries at your aggregates. We can also share our aggregates on
request (tens of GB), which removes the HDOP difference.

### 2.4 Build the colocations and features

```bash
export AVISO_USER=... AVISO_PW=...
python scripts/build_science_colocations.py --regions uswc,usegc,prvi,ushi --mission science --keep-local
python scripts/build_science_colocations.py --regions uswc,usegc,ushi        --mission calval  --keep-local
python scripts/build_era5_winds.py
python scripts/build_goes_sst.py          # calval only
python scripts/duacs_pull.py              # science window
python scripts/duacs_pull.py --regions uswc,usegc,ushi --start 2023-03-01T00:00:00 --end 2023-08-31T23:59:59
```

Phases inside the colocation script are resume-safe; skip its upload phase
(`--phase`, see the docstring). Everything downstream (regridding, 25-hour
detiding of the radar, 3x3 stencil flattening, the temporal 80/20 split with
the 30-day buffer) is deterministic code in `src/swotxai/`.

### 2.5 Retrain the champion without rerunning the search

The champion is ordinary tracked code: `candidates/gen031_00/candidate.py` and
`params.json` (science, pooled over four regions, 72 input columns) and
`candidates/gen020_02/` (calval `uswc`, 81 columns including SST). The frozen
train/test arrays `data.npz` are not tracked (1.5 GB and 0.43 GB). Either take
them from the data archive in 2.7, or rebuild them: `scripts/evolve.py` writes
`data.npz` as its first step before any candidate runs.

```bash
python scripts/solo_vs_pooled.py --run evolve_all_science_v1 --seeds 42,43,44   # retrain per region, 3 seeds
python scripts/baselines_eval.py --run evolve_all_science_v1 --bootstrap 1000  # full table, science
python scripts/baselines_eval.py --run evolve_uswc_v1 --buffer-days 7          # calval table
python scripts/baselines_figures.py --run evolve_all_science_v1
```

Expected headline (25-h target, SWOT-valid rows, 30-day buffer, per-region R²
u/v): `usegc` champion 0.57/0.64 against 0.37/0.55 for per-cell climatology and
0.54/0.59 for ridge-72; `uswc` all models tie near 0.2/0.1. Calval `uswc`:
0.43/0.56 against 0.38/0.36 per-cell linear. Seed-to-seed spread is a few
hundredths; bootstrap intervals are in `results.json`.

### 2.6 Where Level 2 can diverge

- HDOP screening 1.25 versus 1.0 changes which radar cells exist.
- A rebuilt `data.npz` can differ by a handful of rows if a granule is missing
  or a radar outage edge lands differently; the archive in 2.7 removes this.
- GPU nondeterminism in torch gives seed-level jitter of order 0.01 in R².

### 2.7 Data archive (DOI pending)

To be deposited on Zenodo under the paper's title. Files, sizes and SHA-256 as
of 2026-10-31 (paths relative to `experiments/evolve/`):

| File | Size | SHA-256 |
|---|---|---|
| `evolve_all_science_v1/data.npz` | 1,510,770,794 | `d9c59d2b56e5a87c4d5041dde3a460b40ba8211444742368aa8d33ce74f0dc3c` |
| `evolve_all_science_v1/data_meta.json` | 7,001 | `b1acaf4f2d2e1da85a55b1d7962de1fc9ce20bf6b82ab4cfcdfad312b7c3995d` |
| `evolve_all_science_v1/candidates/gen031_00/candidate.py` | 24,967 | `e610df7998b6bb6753f3d0d8a117ab0cdd9d781e9bd453c8904e75a4a9b44d6e` |
| `evolve_all_science_v1/candidates/gen031_00/params.json` | 73 | `19f8d794cffa1e72aae4932b352d6868953d9289f2dedf2c44213b2efdb58203` |
| `evolve_all_science_v1/candidates/gen031_00/predictions.npz` | 9,436,001 | `120457f2b769dd464085ae857f9d5ab38fa6fc6ff70ddc3cc3f59bc3f14d1a48` |
| `evolve_uswc_v1/data.npz` | 428,779,334 | `e9fe74f2b54ba89ed06afa4a76128f61ef219d6a3e23160da413e29563845a91` |
| `evolve_uswc_v1/data_meta.json` | (small) | `2e30a4a48cb579bdec11c37865cf87f1e95011522488ee7ab30cf6e6e846f56c` |
| `evolve_uswc_v1/candidates/gen020_02/candidate.py` | 38,841 | `3aedac4b499d42a0b422cf91b64f8a05c4270f3970f63ade41d7ffdd39adda1d` |
| `evolve_uswc_v1/candidates/gen020_02/params.json` | 73 | `4db48b316c212272ec0494df23026d152ab1bcac9e234a8d67a12370ba0a95aa` |
| `evolve_uswc_v1/candidates/gen020_02/predictions.npz` | 1,969,214 | `3ca0e0004b57b89a9eb3f805537846fe075c437f347343cbe170b7cacfc73834` |

About 1.95 GB in total, well under Zenodo's 50 GB per record. `data.npz` keys:
`X_train, Y_train, X_test, Y_test, test_time`; `data_meta.json` names the
features, stencil, regions, row spans and per-region training end dates.
Deposit steps (manual, needs the account holder): create the record, upload
these ten files, add `requirements-lock.txt` and the commit hash to the
description, reserve the DOI, then write the DOI here and in the README. Verify
each upload with `sha256sum` against this table.

## Level 3: rerun the evolutionary search

Not replicable in the strict sense, and the paper says so. The mutator is a
large language model (`--mutator claude-cli`, Claude Code CLI), the search is
stochastic, and a second run yields a different champion with a different
architecture and fitness. What is replicable is the procedure and the claim:
LLM-guided search over the training code with the buffered per-region fitness
finds a model that beats the linear ladder by the margins in the tables.

```bash
python scripts/evolve.py --name my_run --pooled science --regions uswc,usegc,prvi,ushi \
    --fitness per_region_buffered --fitness-buffer-days 30 --mutator claude-cli
```

Audit trail of our run: `experiments/evolve/evolve_all_science_v1/database.jsonl`
holds every candidate (idea, metrics, parent), `state.json` the loop state,
`full_run.log` the run log, and every `candidate.py` is tracked. The champion's
lineage can be followed even though the search cannot be replayed. Note that
`evolve_all_science_v1` itself was run with the earlier pooled-R² fitness; the
buffered per-region protocol was adopted on 2026-10-29 for evaluation and for
future searches (research log, that date).

## Where the data lives (C: working copy, Z: backup)

From 2026-11-29 the system disk C: is a 4 TB NVMe SSD and holds every dataset
at its original repository path, with no junctions. The WD Elements drive Z:
holds the mirror under `Z:\data_repository\columbia_oceanography\`
(`SWOT-data-analysis\` mirrors the repository data folders, `HFR\Code\Data`
the raw radar archives) and is the backup; after a big run, mirror new
artefacts back with `robocopy <C: folder> <Z: twin> /E /XO /COPY:DAT /MT:16`.
Between 2026-11-11 and 2026-11-29 the Z: copies were the live data, reached
through junctions, because the earlier 1 TB C: was full and then failed.

| Repository path | Lives on | Contents |
|---|---|---|
| `experiments/<rid>/swot_cycles/` | C: (Z: mirror) | SWOT L3 segments per region, cycles 001-058 |
| `experiments/<rid>/flattened/` | C: (Z: mirror) | flatten caches (stencil feature frames), regenerable |
| `experiments/holdout/` | C: (Z: mirror) | frozen rows per region, retrain inputs and predictions, results |
| `docs/figures/hfr_animations/<name>/` | C: (Z: mirror) | movies, one folder per region or continent since 2026-11-30 (Z: still holds the old flat copies beside the folders; not deleted) |
| `HFR_DATA_ROOT` = `C:\Users\david\Documents\columbiaocean\HFR\Code\Data` | C: (Z: mirror) | raw hourly radar archives (NCEI, EU node, IMOS) |
| `HFR_ANIM_ROOT` = `archive/hfr_anim/` | C: (Z: mirror) | daily-mean caches and frames for the animations |
| `experiments/<rid>/{hfr_target,era5,duacs,goes}/` | C: | colocation targets and forcing pkls (the `_6km` twins are hard links) |
| `cache/` | C: (Z: mirror) | interp_sources and other step pickles, regenerable |
| `experiments/<rid>/{ann,rf}/`, `experiments/evolve/` | C: (Z: mirror) | model weights, search records |

## Replication task list (keep current)

| Task | Status | Note |
|---|---|---|
| Pinned environment | done 2026-10-31; re-checked 2026-11-30 | `requirements-lock.txt`. The environment rebuilt after the 2026-11-29 disk swap came with conda-forge `scipy 1.18.1` (mkl 2026.2.1 shims) and crashed in `scipy.linalg.solve` (`0xc06d007f`); restored to the lock with `pip install --no-deps --force-reinstall numpy==2.2.2 scipy==1.15.1 scikit-learn==1.6.1`. Install the lock's pip wheels for these three, not the conda-forge builds |
| HFRNet to aggregate recipe | done 2026-10-31 | section 2.3; `HFR_DATA_ROOT` override in the two HFR scripts |
| Data archive with DOI | manifest ready; deposit pending | section 2.7, needs the Zenodo account holder |
| This document | done 2026-10-31 | update when protocols, runs or data change |
| Calval tables for `usegc`, `ushi` | done 2026-11-01 | `baselines_eval.py --run evolve_uswc_v1 --regions uswc,usegc,ushi --buffer-days 7`; figures in `docs/figures/calval/` |
| Post-run tests of the v2 champion gen021_01: (1) retrain with the full budget on each fold and save weights; (2) network ablation, same candidate with the CNN removed, on the frozen folds; (3) build 9x9 tables for cycles 017-058 of uswc, usegc, ushi, prvi and the Australian regions and run the reserved Australia and US leave-one-region-out tests and the EU 017-058 time-transfer test; (4) compare with the in-region champion and the linear control | DONE 2026-12-04: (1) retrain 0.1629 vs 0.1635 in search; (2) no-CNN 0.1567; (3) champion vs centre-cell linear control (rescored 2026-12-04 08:45 after a stencil_k bug, stale tables in `champion/<tag>/stale_k3/`): Australia zero-shot 0.067 vs 0.042, EU cycles 017-058 0.278 vs 0.182, US LORO uswc 0.186 vs 0.129, usegc 0.432 vs 0.323, prvi 0.100 vs -0.124, ushi 0.073 vs -0.061, gak -0.480 vs -1.787, glna no scorable rows (`experiments/evolve/evolve_transfer_v2/champion/<tag>/scores.md`). History: (2) DONE, no-CNN fitness 0.1567 vs 0.1635 (`experiments/evolve/evolve_transfer_v2/champion/nocnn/scores.json`); (3) table build running (`SWOT_L3/science/freeze_k9_c58_2026-12-03.log`, writes `<rid>_k9.npz` for 6 US + 7 AU regions); (1) retrain and then the au_zeroshot, eu_time and us_loro presets of `scripts/evolve_champion_transfer.py` run unattended from `SWOT_L3/science/post_v2r_2026-12-03.sh` once the replication search ends (log `post_v2r_2026-12-03.log`); EU 017-058 tables from `freeze_k9_c58_eu_2026-12-03.sh` (waits for the US+AU chain) | `python scripts/evolve_champion_eval.py --candidate gen021_01 --tag nocnn --m-ens 0 --save`; retrain: same with `--tag retrain --budget-min 60 --max-epochs 300`; tables via `bash SWOT_L3/science/freeze_k9_c58_2026-12-03.sh` = `HOLDOUT_K=9 scripts/holdout_eval.py --freeze <regions>` with the cycle range extended |
| Unsteered replication of the transfer search (evolve_transfer_v2r, 2026-12-03): same folds (hard-linked tables, steer text removed from the task), seed = four-coefficient linear control (`scripts/evolve_transfer_linear_seed.py`), fitness floored at -1 per region, per-region tables of champion and parent and the last 6 failures in every prompt (`--fitness-floor`, `--show-regions`, `--show-failures`, all default-off), 25 x 4 candidates, no human intervention. Question: does the search rediscover the coverage gate, latitude prior and shrinkage of the v2 champion without the hint? | DONE 2026-12-04 04:43: best gen025_01 0.1223 (floored), v2 steered champion 0.1635; last two children lost to the subscription usage limit; seed fitness 0.032 (floored); log `SWOT_L3/science/evolve_transfer_v2r_2026-12-03.log`, database `experiments/evolve/evolve_transfer_v2r/database.jsonl` | `bash SWOT_L3/science/evolve_transfer_v2r_2026-12-03.sh` (resumable) |
| Hourly-target AlphaEvolve (v3, planned 2026-12-02): detided hourly radar current at several lags from the pass as the target (five to seven hours per pass, subsampled), rows carry the 9x9 stencil, the lag in hours and a short ERA5 wind history; fitness = per-region R² floored at -1, scored at a few lags and averaged so persistence away from the pass is rewarded; same three transfer folds; seed = the winner of the v2 transfer run after its final tests | DONE 2026-12-05 03:18 (per-offset skill on unseen coasts: `python scripts/evolve_hourly_offset_skill.py`, daily model 0.20 at the pass and 0.14 at 12 h, with slab current and target-hour wind flat at 0.21-0.24): best gen023_02 0.1798 (seed 0.1043; gen001_00 slab current + target-hour wind 0.1677), `experiments/evolve/evolve_hourly_v3/database.jsonl`. Ran from 2026-12-04 after a seed fix (first start 07:01 failed on the seed's 649-column assertion; seed now drops the hourly extras; relaunched by `SWOT_L3/science/evolve_hourly_v3_resume_2026-12-04.sh`, failed state in `experiments/evolve/evolve_hourly_v3/failed_seed_2026-12-04/`; mutator on Opus 5.5 from here, v2/v2r used Fable 5.1). Originally queued 2026-12-03 (`SWOT_L3/science/evolve_hourly_v3_2026-12-03.sh` waits for the replication run and both 9x9 freezes, builds the folds with `scripts/evolve_hourly_data.py`, then runs 25 x 4 from `scripts/evolve_hourly_seed.py`; builder dry-run passed on gak: 3,073 of 3,128 rows have a finite hourly target, 674 inputs). Design change from the plan: one offset per row (uniform over nine offsets) instead of all offsets per row, so the tables stay the size of the daily ones; `test_offset` saved for per-offset scoring | `bash SWOT_L3/science/evolve_hourly_v3_2026-12-03.sh` (resumable); log `evolve_hourly_v3_2026-12-03.log` |
| Rerun search under the buffered fitness | not started | Phase 2 of `docs/research-plan.md` |
| Rotary-spectrum figure on real radar data | done 2026-11-02 | `scripts/hfr_rotary_spectrum.py --regions usegc,uswc --start 2024-03-01 --end 2024-06-30` (needs Z: or `HFR_DATA_ROOT`) |
| New radar networks: Europe (6 regions) and Australia (7 regions), science orbit | done 2026-11-11: SWOT, radar, DUACS, ERA5 (Jul 2023 to Aug 2026) and 25-h radar targets for cycles 001-058 in all 19 regions | `fetch_hfr_eu.py`, `fetch_hfr_imos.py`, `build_science_colocations.py --phase download/pkl`, `build_hfr_multires.py` (append mode; README block) |
| Hourly experiment (25 rows per pass): detided hourly radar target at −12..+12 h from the pass, wind lags and slab current at the target hour, champion copy on uswc+usegc year one, scored by offset | done 2026-11-15: `o`, `ow`, `ofsw --pert` and the raw control, seeds 42-44 for `ow` and `ofsw`, scored as seed ensembles (`scripts/hourly_targets.py`, `scripts/hourly_eval.py`; logs `SWOT_L3/science/hourly_*.log`; chains `SWOT_L3/science/hourly_{retry,night}.sh`); results `experiments/holdout/hourly_results.{json,md}`, daily comparison `hourly_daily.{json,md}` (`--daily`, daily reference also a seed ensemble), figures `docs/figures/holdout/hourly_*`; findings in research log 2026-11-14 22:10, 22:40, 23:40 and 2026-11-15 03:13, 03:30; write-up `papers/manuscript/briefing.tex`. Six-network rerun done 2026-11-17 (`--regions us6`, `hourly_results_us6.md`, `hourly_daily_us6.md`: midlatitude numbers reproduce the two-network run within 0.01; prvi/ushi weak for every model). Slab depth H = 10/50 m scored 2026-11-17 (`hourly_ow_us6_H10/H50`): R² identical to H = 25 m, a degenerate test (slab current ∝ 1/H under fixed damping, removed by standardisation); damping time r = 1/(1 d), 1/(10 d) run instead 2026-11-17 (`--slab-r`, `SWOT_L3/science/hourly_queue3.sh`, rows `champion_ow_r1d`/`champion_ow_r10d` in `hourly_results_us6.md`): within 0.02 of the default, slab settled (research log 2026-11-17 20:55). All 25 offsets (`--offsets all`) were stopped by a corrupt `experiments/prvi/era5/era5wind_science_prvi_10m.pkl`, rebuilt offline 2026-11-17 09:00 (`archive/repairs/salvage_prvi_era5_2026-11-17.py`, verified against the Z: July copy); rerun chain `SWOT_L3/science/hourly_queue2.sh` done 2026-11-17 18:22: `hourly_results_us6_all25.{json,md}`, `hourly_daily_us6_all25.{json,md}`, figures `hourly_*_us6_all25.*`; same curve and same daily gain as nine offsets (research log 2026-11-17 18:30). The other 13 networks: hourly targets building 2026-11-17 (`hourly_targets_euau.sh`), then `--regions eu6` / `--regions au7` trainings (`hourly_queue4.sh` added the `eu_y1` / `au_y1` seeds 43/44 2026-11-17 21:08; its trainings died on two regions with no detided rows, `eu_gbight` (948-hour record) and `au_cof` (six valid training hours per cell), now skipped by `hourly_eval.py`; rerun `hourly_queue5.sh` done 2026-11-30 03:14 after the move to C: (stopped for the disk 17 Nov; a daily-comparison guard for build-skipped regions and the environment repair of 2026-11-30 were needed), artefacts `hourly_results_eu6/au7.*`, `hourly_daily_eu6/au7.*`, figures `hourly_skill_offset_{eu6,au7}`, `hourly_tide_effect_{eu6,au7}`; Europe reproduces the midlatitude result with a 0.03-0.05 margin over linear wind and a daily gain in four of five networks, Australia readable only at au_turq; research log 2026-11-30 03:20) |
| Wind-history experiment (Phase 2): Coriolis, season and 8 wind lags as extra columns on the frozen rows, champion and LightGBM retrains, response function from perturbation rows | done 2026-11-13 (chain logs `SWOT_L3/science/phase2_train.log`, `phase2_trees.log`); negative on skill, response function 1.2 % at 30-40° right; results in the same `experiments/holdout/results.{md,json}` under names `champion_<variant>+<featset>[@trees]`, figures `wind_history_gain`, `wind_response` | `phase2_features.py` (90 s), `holdout_eval.py --train us_y1 --featset fsw --pert`, `... --featset fs`, `... --featset w`, `--train not_us_y1 --featset fs`, `--train us_wo_uswc_y1 --featset fs`, `--train all_y1 --featset fsw --pert`, `--train us_y1 --learner trees`, `--train us_y1 --featset fsw --learner trees`, then `--score --figures`; about 3 h GPU plus 1 h CPU |
| Out-of-time and out-of-region evaluation on cycles 017-058 (Phase 1b) | done 2026-11-12: seven continent sets, four US leave-one-region-out sets, seeds 42-44 for us/all/not_us; results `experiments/holdout/results.{md,json}` (on Z: via junction), figures `docs/figures/holdout/` | `holdout_eval.py --freeze all` (`--chunk 10` for usegc, uswc), `--train all`, `--train us_y1,all_y1,not_us_y1 --seeds 43,44`, `--score --figures`; about 3.5 h of freezes and 8 h of GPU |
| Record extension 2026-11-30: SWOT cycle 058 completed and 059 (in progress to 3 Dec) added to every region's pickle (`--refresh-cycles`), US radar Sep-Oct 2026 fetched from NCEI, 25-h targets appended for cycles 055-059 (`build_hfr_multires.py --refresh-cycles 055,056,057,058,059`); ERA5 Sep-Nov 2026 pending approval, so holdout rows still end 31 Aug | done 2026-11-30 06:33 (ERA5 and the hourly targets pending) | `SWOT_L3/science/extend{,2,3}_2026-11-30.log`; two zero-filled target pickles (eu_norway, au_turq) restored from their twins; research log 2026-11-30 03:45-06:35 |
| Full-byte zero-run scan of every pickle and holdout `.npz` after the disk event: 118 flags, 110 structural, 8 real (seven `cache/swot_features_science_*_1_58.pkl` renamed `.corrupt-2026-11-30`, uswc ERA5 `era5_v` zero for 2024-10-24 02:00 to 10-30 20:00); all 19 target twins made hard links; `build_hfr_multires.py` links the twin, `build_era5_winds.py --refresh-months` added | done 2026-11-30 09:05; uswc ERA5 refetched and verified 09:13 (`SWOT_L3/science/era5_fix_ext_2026-11-30.log`); the Sep-Nov 2026 extension cannot run yet, the NCAR mirror ends at 2026-08 (retry weekly); uswc wind features rebuild folds into the next holdout re-freeze | `SWOT_L3/science/zero_scan_2026-11-30.log`, `zero_diag_2026-11-30.log`; research log 2026-11-30 09:05 |
| Data back on C: after the SSD replacement (4 TB): `experiments/`, radar archive, `cache/`, `archive/`, `SWOT_L3/`, movies copied from Z: at their original paths, no junctions | done 2026-11-30 02:18 | `archive/logs_z_to_c_2026-11-29/` (robocopy logs, 720 GB, zero failures); Z: is the backup from now on, refresh with `robocopy /E /XO` after big runs; see "Where the data lives" |
| Animation refresh after the record extension (per-region `--redo-from` at the first changed day, continents, since-2023 cuts; cache and frames on C:; `assemble()` pads frames whose pixel size drifted between matplotlib builds) | done 2026-11-30 17:59 (44 movies, frames through 2026-11-27) | `SWOT_L3/science/anim_refresh_2026-11-30.{sh,log}`; research log 2026-11-30 09:50, 18:00 |
| Transfer-objective AlphaEvolve v2: three folds (US→EU, EU→US, mid-latitude→tropics+subpolar) on 9x9 year-one tables, fitness = mean over folds of per-region transfer R²; seed = gen031_00 with the inner 3x3 and the static inputs zeroed; Australia and the US leave-one-region-out folds reserved as final tests on cycles 017-058 | DONE 2026-12-03 11:28 (36 h): 100 candidates, 95 scored, 6 timeouts; champion gen021_01 fitness 0.1635 (us_to_eu 0.271, eu_to_us 0.259, mid_to_edge -0.039), linear control -0.103 (`linear_control.json`); flat table `experiments/evolve/evolve_transfer_v2/leaderboard.csv`; research log 2026-12-03 11:50. Ran from 2026-12-02 01:21 after two restarts (freeze MemoryError at 00:40, memory pressure at 01:20; `SWOT_L3/science/evolve_transfer_v2_2026-12-02.log`): 25 × 4 candidates at 3-32 min each (end about 2026-12-03 04:00); stopped 10:58 and resumed 11:01 after a steer was appended to the proposer task text (research log 2026-12-02 10:40): candidates 33+ saw the Gulf of Alaska / shelf-sea note, 0-32 did not; database `experiments/evolve/evolve_transfer_v2/database.jsonl`. v1 (one fold, 3x3) stopped 2026-12-01 23:20 unscored | `bash SWOT_L3/science/evolve_transfer_v2_2026-12-02.sh` (resumable); stages: `HOLDOUT_K=9 HOLDOUT_CYCLES_END=16 scripts/holdout_eval.py --freeze <12 regions> --chunk 8`, `scripts/evolve_transfer_data.py`, `scripts/evolve.py --folds ... --seed-candidate scripts/evolve_transfer_seed.py` |
| Hedge: location-agnostic network (mdt, ugosa, vgosa stencil columns zeroed, `--noloc`), leave-one-region-out x4 + pooled US, with and without the environment columns, against the linear control | done 2026-12-01 (with environment 15:03, `SWOT_L3/science/hedge_noloc_2026-12-01.log`; without 18:23, `hedge_noloc_b_2026-12-01.log`), seed 42: in-region skill drops 0.02-0.04; held-out skill recovers to the linear control or above without the environment columns (uswc -0.36 to -0.03 u, usegc -0.43 to +0.25 u); with them uswc collapses (-1.46). Folders `experiments/holdout/<variant>~noloc` and `<variant>+p3~noloc`; figure `docs/figures/holdout/transfer_p3` | `scripts/holdout_eval.py --train us_wo_uswc_y1,us_wo_usegc_y1,us_wo_prvi_y1,us_wo_ushi_y1,us_y1 --noloc` (add `--featset p3` for the environment variant), then `--score --figures` |
| Phase 3 transfer experiment: leave-one-region-out with radar-free environment inputs (GEBCO depth/slope/coast distance, FES2022b tide amplitude, FES2014a tidal current, Argo MLD, Ekman scale) and a linear control fitted on the other US regions | done 2026-12-01 05:53, seed 42 (`SWOT_L3/science/phase3_chain_2026-11-30.log`, `phase3_score_2026-12-01.log`): environment columns move held-out R² by 0.1 (usegc u by 0.5) but skill stays near zero; the linear control fitted on the other US regions transfers better than the network in every case; results in `experiments/holdout/results.{json,md}`, figure `docs/figures/holdout/transfer_p3`; static inputs in `experiments/static/` (14 GB, not mirrored to Z: yet) | `scripts/fetch_static_covariates.py`, `scripts/phase3_features.py`, `scripts/holdout_eval.py --train <variant> --featset p3`, then `--score --figures` |
| Re-render of the 44 `_hfr_swot` movies in cmocean `dense` (`--cmap`), land-side passes dropped from the pass index | done 2026-12-02 02:04 (north_america resumed after a transient `NetCDF: HDF error`, `anim_dense_na_resume_2026-12-02.{sh,log}`); mirror to Z: pending | `SWOT_L3/science/anim_dense_2026-11-30.{sh,log}`; research log 2026-11-30 19:30 |
| Daily-mean animations of every radar region (19 regions, full archives) | done 2026-11-05 | `scripts/animate_hfr_regions.py`; MP4s gitignored, regenerate from the hourly archives on Z: |
| Full radar records for Europe (2019-present) and Australia (2009-present), US HFRNet gaps and 2025-2026 tail | done 2026-11-08 (EU node, IMOS, NCEI for the US; the Scripps HFRNet server is retired) | README "Full radar records" block: `fetch_hfr_eu.py`, `fetch_hfr_imos.py`, `hfr_convert_networks.py --start 2009-01 --end 2026-10`, `fetch_hfrnet.py --go` |
| SWOT science cycles 017-058 (forward stream from 033) for all 19 regions | done 2026-11-08 (segments on Z: via the `experiments/<rid>/swot_cycles` junctions; appended to all 19 pkls) | `build_science_colocations.py --phase download --cycles ... --manifest-tag ...`, then `--phase pkl --cycles 001-058` (append mode, existing cycles kept) |
| HFR and SWOT side-by-side animations, per region and per continent | done 2026-11-10: 22 full-record movies plus 22 `_since2023` cuts on Z: (`docs/figures/hfr_animations` junction) | `scripts/animate_hfr_swot.py` (README block); daily cache and frames on Z: under `archive/hfr_anim/` |
| Calval truth tiers (raw, 18-h, 48-h) for `uswc`, `usegc`, `ushi` | done 2026-11-02 | `hfr_tiers.py --run evolve_uswc_v1 --regions ushi,uswc,usegc`, then the calval `baselines_eval.py` line above |
