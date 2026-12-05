## 2026-12-05

### 10:15 — Reboot check; hourly-target search (v3) finished before it

David: "status update, i had to restart just now did i break anything". The machine rebooted at 10:03. Nothing
was running: v3 ended at 03:18. The only processes the reboot ended were two FES2014 tidal-current downloads
left over from 2026-11-30, whose files were already complete and extracted on 2026-12-01 (manifest), so
nothing was lost.

- **v3 result.** 101 candidates, 0 failed. Best gen023_02 at 0.1798 (us_to_eu 0.235, eu_to_us 0.257,
  mid_to_edge 0.048), up from the seed's 0.1043. This is the first run where mid_to_edge is positive; the
  Gulf of Alaska v component went from -0.23 to +0.09 (u still -0.84).
- **Where the gain came from.** Almost all of it in the first child (gen001_00, 0.1677): two new complex-gain
  vectors, the Pollard-Millard slab current integrated from ERA5 up to the target hour and the wind at the
  target hour, instead of the wind at the pass hour. The remaining 24 generations added 0.012, mostly by
  reintroducing a CNN residual with its shrink set per stencil-coverage bin. So the hourly target is where
  wind physics finally pays: on the 25-hour-mean target (November Phase 2) wind history added nothing, because
  the daily mean averages out the inertial and diurnal response that the slab model describes.
- **Not comparable with the daily 0.1635** (different target), and the mutator was Opus 5.5 for this run.
  The next comparison that means something is per-offset skill (test_offset saved in the folds): how fast
  skill decays from the pass hour to plus or minus 12 h.

### 11:30 — Skill against hours from the pass on unseen coasts (hourly run v3)

David, after I described the per-offset curve for the v3 champion on unseen coasts as the one new piece
beyond the November in-region version: "ok i love that experiment. go for it". The search had saved
predictions for every candidate, so nothing was retrained. New script `scripts/evolve_hourly_offset_skill.py`
groups the test rows of each transfer fold by their hour offset (-12 to +12 h, step 3) and computes the
search's fitness (per-region mean of R2_u and R2_v on rows with centre-cell geostrophy, floored at -1) per
offset. Figure `docs/figures/holdout/hourly_offset_skill_transfer.png`, numbers in
`experiments/evolve/evolve_hourly_v3/offset_skill.json`.

- **Daily model (seed, ignores the hourly inputs):** skill peaks near the pass and falls away on both sides.
  Mean of three folds: 0.200 at 0 h, 0.134 at -12 h, 0.142 at +12 h. In US to Europe the fall is steepest,
  0.22 at the pass to 0.10 at 12 h either side. One SWOT pass alone loses a third to a half of its skill
  within half a day.
- **With the slab current and the wind at the target hour (gen001_00):** the curve is flat, 0.21 to 0.24 at
  every offset. The gain is about +0.07 at 12 h and only +0.014 at the pass hour. So the wind terms do not
  improve the snapshot; they carry it through the day. This is the November in-region result (wind history
  makes one pass good for a day) reproduced on coasts the model never saw.
- **Champion (gen023_02):** indistinguishable from gen001_00 in US to Europe and mid to edge; about +0.02 at
  every offset in Europe to US (the CNN residual).
- **Odd feature:** skill is slightly higher after the pass (+6 to +9 h, 0.235 to 0.247) than at it (0.217).
  Not understood; candidates are a time-stamp convention in the pass time or the hourly radar averaging
  window, or sampling noise between offsets (each offset has a ninth of the rows). Worth a check before the
  figure goes in the paper.

### 13:00 — Literature review (five threads) and a catalogue of repeatable processes

David: "is it time to do the OSSE experiment with LLC4320?" then "and can you do the full lit review". Five
parallel literature threads (SWOT velocity validation and radar as truth; machine learning for surface
currents; wind-driven current physics; transfer and model-ocean experiments; LLM program search) wrote notes
to `papers/research_notes/SWOT surface current ML literature/`, synthesised in
`papers/reports/SWOT surface current ML literature.md` (about 7,800 words, every claim tagged by how far it
was verified; a table lists references to check before citing).

- **Appears novel (to our knowledge):** scoring SWOT against radar on several continents; radar as the
  training target; leave-coast-out and leave-latitude-band-out evaluation on real velocity truth; a linear
  versus deep comparison under that split; LLM program search in observational physical oceanography.
- **Confirmations:** wind coefficient about 1 % at 30-40 degrees right is inside published radar and
  top-metre drifter ranges (Ardhuin 2009, Poulain 2009); wind history adding nothing on a 25-hour mean and the
  slab plus target-hour wind result both match Ubelmann et al. 2025 (memory pays only in the near-inertial
  band; response is slab-like after 12 h with a zero-lag downwind peak).
- **Needs a source:** the low-latitude weight f^2/(f^2+f0^2) has no citation; operational products blend
  into beta-plane geostrophy instead (Lagerloef 1999, OSCAR v2).
- **Nearest competitor:** Yaradoddi et al. (arXiv 2611.04270): noise-free LLC4320 ceiling in one region, R2
  about 0.95 from SSH, wind stress and SST; an untuned U-Net only ties geostrophy on held-out time.
- **For the OSSE design:** frame it as a ceiling and attribution test; LLC4320 has about 4x too much
  semidiurnal and 3x too little near-inertial energy against drifters (Yu 2019) and six-hourly wind forcing,
  so the hourly flat-skill result cannot be tested in it; report on the 25-hour mean and by frequency band;
  same leave-coast-out folds; keep the OSSE score out of the search loop; PO.DAAC cloud copies fall under
  the S3 cost rule.

Same afternoon David asked for a catalogue of his repeated processes as candidate skills (14 found from about
330 requests over 31 working days) and then for a tested skill pack of twelve of them (all but the backup-drive
and group share-out items); the skills live in `~/.claude/skills/`, outside the repository.

## 2026-12-04

### 08:50 — Overnight results: replication run ended at 0.122, post-run transfer tests rescored after a stencil-size bug, v3 seed fixed and relaunched

David asked "ok what are we doing now". Reading the logs showed all three chains had run overnight, one with a
scoring bug and one with a crash.

- **Unsteered replication run (evolve_transfer_v2r) finished 04:43.** Best gen025_01 at 0.1223 (pooled r2_u
  0.278, r2_v 0.345), up from 0.1201 at gen010. The last two children of generation 25 were never proposed:
  the mutator hit the Claude subscription usage limit at 04:43. So without a human steer and with the
  per-region floor, the search from a plain linear seed reached 0.122, against 0.1635 for the steered v2
  champion scored the same way (floored retrain 0.1629). The steer and the v2 lineage are worth about 0.04;
  the harness fixes alone got the unsteered search to three quarters of the way.
- **Retrain of the v2 champion reproduces the search number:** 0.1629 (us_to_eu 0.271, eu_to_us 0.259,
  mid_to_edge -0.041) against 0.1635 during the search. The champion is not a lucky draw.
- **Bug in the post-run transfer tests.** `evolve_champion_transfer.py` wrote `stencil_k` from the holdout
  module default, which is 3 unless HOLDOUT_K=9 is set, and the post chain did not set it. Two effects: the
  linear control read the wrong centre columns (mdt cells instead of geostrophy and wind), giving R2 of -5
  to -50, and the protocol mask (rows with finite centre-cell geostrophy) also used mdt cells, so the champion
  was scored on rows without SWOT geostrophy at the centre. The predictions (pred.npz) do not depend on the
  field, so the fix was to write stencil_k 9 literally, correct the eight data_meta.json files, move the
  stale scores into `stale_k3/` and rescore (08:41-08:45, no retraining). Found by computing the linear
  prediction by hand on Biscay (R2_u 0.27) and diffing it against the script's (-0.25).
- **Corrected results, v2 champion (gen021_01, trained on US+EU cycles 1-16) against the centre-cell linear
  control (geostrophy + wind, least squares on the same rows):**
  - Australia zero-shot, cycles 1-58, no Australian rows in training: champion 0.067, linear 0.042. Best
    regions South Australian Gulf (0.33/0.43) and Newcastle (0.14/0.38); Turquoise Coast, the only region
    that was readable in November, is negative for both (-0.13/-0.02 champion). Coral Sea u is -0.64. The
    champion beats the linear control in u on four of seven regions; Australia transfer is weak.
  - EU forward in time, cycles 17-58: champion 0.278, linear 0.182. Gains mostly in v (Norway 0.31 vs
    -0.31, Biscay 0.08 vs -0.08); u is level with linear except Biscay (0.40 vs 0.32).
  - US leave-one-region-out (LORO), each US region held out, cycles 17-58: US east and Gulf coast 0.432 vs
    0.323, US west coast 0.186 vs 0.129, Puerto Rico 0.100 vs -0.124, Hawaii 0.073 vs -0.061, Gulf of
    Alaska -0.480 vs -1.787. Great Lakes (glna) has no scorable test rows.
  - Pattern: the champion's margin over the linear control is consistent (+0.06 to +0.22 per test) and is
    largest where the linear control goes negative, which is the shrinkage and coverage gate doing their job.
- **v3 hourly seed crashed at 07:01** on its own assertion that X has 649 columns; v3 tables carry 674
  (offset, 22 wind lags, slab current). The seed header said it ignored the extras but the code did not.
  Patched to drop them at entry, archived the failed state to `failed_seed_2026-12-04/`, relaunched from
  the existing folds after the rescore (chain `evolve_hourly_v3_resume_2026-12-04.sh`). The mutator now runs
  on the default Claude Code model, which David switched to Opus 5.5 this morning; v2 and v2r used Fable 5.1.
- **v3 restarted 08:46.** Seed (daily backbone, hourly extras ignored) scores 0.1043 on the hourly target;
  the first child gen001_00 reaches 0.1677 at 08:52, so the extra hourly columns carry signal the daily
  model cannot use. Hourly fitness is not comparable with the daily 0.1635 (different target). ETA about
  10 h at 6 min per candidate.

## 2026-12-03

### 00:40

Hourly status. 76 scored, 6 failed, best unchanged at gen014_03 (0.160). The Ekman question that ate six candidates closed itself: on the seventh attempt gen019_00 (child of gen014_02) fitted the 1/sqrt(|f|) latitude scaling of the wind gain inside the wall clock (1741 s over three folds) and scored 0.159 against its parent's 0.159, so the scaling is a tested null, the second time after gen013_01. The per-fold pattern is the one the theory predicts in sign but not in size: eu_to_us rose 0.258 to 0.261 (the tropical US regions want a slightly stronger wind response) and mid_to_edge fell 0.044 to 0.048, so the two latitude extremes cancel. For the paper: the wind-driven part of the 25 h mean current on these shelves does not follow the open-ocean Ekman latitude law closely enough to matter at this skill level, which is consistent with the shelf currents being set by local bathymetry and friction rather than by rotation alone. No steer needed; the 23:40 proposal is withdrawn. The other two candidates of the hour, gen019_01 (support gate and f-attenuation grafted into the gain-scheduled mixture lineage) 0.138 and the wildcard gen019_02 (heteroscedastic rotation-invariant gain network on the linear plumbing) 0.141, are below the backbone. 24 remain; run ends around Thursday 08:30. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

# Research Log

Dated notes on findings, experiments, and decisions for the SWOTxAI project.
Convention: newest entry first; one `##` section per date; record *why* alongside
*what*. Machine-readable experiment details live in `experiments/registry/` and
`experiments/evolve/*/database.jsonl` — this log is for the human narrative.

---

### 01:40

Hourly status. 79 scored, 6 failed. New best by a hair: gen019_03 at 0.1605 (us_to_eu 0.268, eu_to_us 0.256, mid_to_edge -0.042), child of gen014_03 (0.1599), inside the noise of the fold means but a coherent idea for the edge-stencil rows. On a full 9x9 stencil the mean geostrophic vector sits on the radar cell; at a swath edge or coast the valid cells lie to one side, so the mean describes the flow at their centroid, up to 8 km from the cell being scored. The candidate adds a seventh row vector, d = -(J c), with J the masked plane-fit velocity gradient over the valid cells and c the centroid offset, so g9 + d is the plane fit evaluated at the radar cell. It is exactly zero on full stencils, rotation-equivariant, and gets its own gain and shrinkage multiplier. The run time (1911 s over three folds) shows this lineage is now within about 80 s of the per-fold wall clock, so the next additive child is likely to time out. Its two children this hour did not help: gen020_00 (poleward out-of-support amplitude shrink at test time) 0.078, the worst scored candidate since generation 2, because it shrank Norway along with the Gulf of Alaska (us_to_eu fell 0.268 to 0.169); gen020_01 (wildcard, flow-aligned gradient-boosted residual trees) 0.155. The negative result from gen020_00 is worth keeping: poleward shrinkage of amplitude is wrong in general, because Norway is a strong, well-predicted current at 60-70 N and the Gulf of Alaska rows fail for a reason (an unresolved regional mean) that latitude does not index. 21 remain; run ends around Thursday 08:30. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

### 02:40

Hourly status. 80 scored, 6 failed, best unchanged at gen019_03 (0.1605). One candidate finished this hour, gen020_02 at 0.051 (us_to_eu 0.122, mid_to_edge -0.227), a poleward extrapolation guard that fades the whole prediction beyond the 99.9 % latitude quantile of the training rows; the same mistake as gen020_00 an hour earlier, from the same steer sentence about the Gulf of Alaska, and twice as costly because it also faded Norway in us_to_eu. Two consecutive children of the champion lineage have now spent 1900 s each to confirm that latitude-indexed shrinkage is wrong on these folds, which is the second repeated-idea sink of the run after the Ekman wind scaling. The steer text that was right at 10:40 (shrink amplitude where latitude says the gains do not apply) has been superseded by the data since (the Gulf of Alaska loss is an unresolved regional mean, Norway is a strong current the model predicts well), and the proposer keeps reading the old sentence. Lesson for the harness: a steer should carry a date and be retired or revised by the operator when the diagnosis changes, or the proposer should be shown a per-region table of the current best so that its own diagnostics override the steer. gen020_03 is in training (proposed about 02:03). 20 remain; at the current pace of 25-30 min each the run ends between Thursday 10:00 and 12:00. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.


### 03:27 Mutator measurements for the gen019_03 child (generation 22): the backbone sits at the in-region linear ceiling; what is left is the regional mean current

Prompt: the evolve loop asked for the next child of gen019_03 (fitness 0.1605), with gen021_01 as inspiration and the 10:40 steer on the Gulf of Alaska (gak) still attached. Before writing code I measured, on the saved gen019_03 predictions and the held-out slices of the fold tables (local reads only, no S3), where the remaining error is.

What I did and found. (1) For every held-out region I fitted an oracle: the same complex-gain linear model (9x9 mean geostrophic vector, wind, wind|wind|, mean current) fitted on the region's own scored rows. The transferred gen019_03 is already close to that oracle: prvi 0.132 against 0.148, ushi 0.201 against 0.265, usegc 0.471 against 0.502, uswc 0.251 against 0.316, eu_norway 0.348 against 0.501. So the gains transfer; little is left for a better gain model, and the stencil network adds almost nothing over the linear part. (2) Replacing the predicted regional mean with the true regional mean (an oracle no candidate can use) lifts eu_norway to 0.418, uswc to 0.332, eu_gbight from -0.013 to 0.044 and gak from -0.879 to +0.227. The remaining transfer loss is a standing regional mean current that none of the inputs carries. (3) gak again (confirms the 2026-12-02 21:43 entry): 108 scored rows from 33 passes, all at the swath edge (valid-cell fraction at most 0.37), true mean (-0.066, +0.151) m/s against a standard deviation of (0.075, 0.120). Predicting zero there scores -1.18, worse than gen019_03's -0.88, so the steer's premise (zero would score about 0) is wrong and amplitude shrinkage cannot recover that region; only the right mean can. The SWOT geostrophic vector on those rows is uncorrelated with the radar (r about 0.1, standard deviation 0.24 m/s in v against 0.12 observed), the wind explains the variability (r = 0.57 in v). (4) Tried to carry the mean through a time-mean wind vector in a linear leave-coast-out proxy (ten regions, no gak). Averaging the wind over rows that share the exact radar cell (Coriolis value and centre MDT, 1.5 to 8 passes per cell) raised proxy fitness 0.2151 to 0.2205, consistent in sign in all three folds (+0.009, +0.005, +0.003). Averaging over coarser groups (0.25 degree by 2 cm MDT, 1 degree, whole region) helped uswc and Norway but cost prvi 0.03 (trade winds: a strong mean wind with no matching mean current), net zero or negative. So the per-cell version is a low-frequency wind proxy, not a climatology, and that is what the child carries.

What the child changes: grafts the half-adversarial held-out shrinkage of gen021_01 and adds one row vector, the per-cell mean wind (mean of the ERA5 wind over the rows sharing the radar cell, computed from inputs only, on the test table as well), with its own complex gain and shrinkage multiplier. Expected gain is small (about +0.005). For the paper and for the steer: the fitness is now limited by regional mean currents and by a 108-row region; I recommend either scoring anomaly skill (per-region demeaned R2) alongside the present fitness, or dropping gak from mid_to_edge as too small to score.

### 03:40

Hourly status. 83 scored, 6 failed. New best gen021_01 at 0.1635 (us_to_eu 0.271, eu_to_us 0.259, mid_to_edge -0.039), the largest step since gen014_03 and the first idea in four attempts to act on the Gulf of Alaska sentence of the steer without hurting the coasts that do transfer. The change is in how the per-vector shrinkage multipliers are chosen. The parent picks them to minimise the summed held-out error over the leave-one-latitude-block-out folds, so a vector whose gain helps four blocks and badly hurts the fifth (the mean current and the quadratic wind are the suspects) keeps nearly full amplitude. The child minimises a mixture of the mean block error and the worst block error, each measured relative to predicting zero, solved by exponentiated gradient over the block weights with the same coordinate descent inside. Because every block's error relative to zero is zero when the multipliers are zero, the worst-block term encodes the rule "never be worse than predicting zero on a coast you did not fit", which is exactly the Gulf of Alaska failure mode, and it does so without any latitude index. Distributionally robust optimisation in one line, and it moved every fold, including Norway v to 0.31. The two other finished candidates were nulls: gen020_03 (agreement shrink between latitude-block gain sets on the final prediction) 0.1605, identical to its parent to four decimals, and the wildcard gen021_00 (gated mixture of complex-gain experts on seven row vectors) 0.146. The lineage runs at 1924 s over three folds, so the per-fold wall clock remains the binding constraint for the remaining 17 candidates. Run ends around Thursday 11:00. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

### 04:40

Hourly status. 85 scored, 6 failed, best unchanged at gen021_01 (0.1635). Two finished: gen021_02 at 0.1616 and the wildcard gen021_03 (flow-aligned gradient-boosted residual trees on the gen021_01 plumbing) at 0.155. gen021_02 needs a flag for the final audit. Its diagnosis is the clearest statement yet of where the lineage stands (the parent is within 0.02-0.03 of the in-region oracle linear fit everywhere, prvi 0.13 against 0.15, usegc 0.47 against 0.50, and what remains is a regional mean offset: debiasing would lift Norway 0.35 to 0.42 and uswc 0.25 to 0.33), but its remedy is an eighth row vector, the per-cell mean wind: ERA5 wind averaged over every row that shares the radar cell, with the cell identified by its Coriolis value and centre MDT, computed on the training table and separately on the test table. That is a whole-record wind climatology at each location, built transductively from the test set's own inputs, and it functions as a location key in the same way the static inputs did in Phase 1b, which is exactly what this run removed from the seed. It is not target leakage and it uses observations only, so it does not break the input rule as written, but it would weaken the claim that the model transfers from inputs alone rather than from a per-cell fingerprint. It scored below its parent, so nothing hangs on it now; if any descendant that keeps the per-cell mean wind becomes champion, the retrain and the Australia and US tests must be run with that vector removed as well as with it, and the paper must say which one is reported. The lineage's run time (1931 s) is unchanged. 15 remain; run ends around Thursday 11:00. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

### 05:40

Hourly status. 88 scored, 6 failed, best unchanged at gen021_01 (0.1635) for the third hour. Three finished, none above the parent: gen022_00 at 0.1626 is the eighth Ekman attempt (wind times sqrt(f_ref/|f|) as a row vector, Ralph-Niiler scaling) and the third to finish at a null, so the latitude scaling of the wind gain is now a closed question for this dataset with three independent implementations agreeing (gen013_01, gen019_00, gen022_00); gen022_01 at 0.1535 bounded the eight row vectors before they enter the complex gains (so that out-of-range geostrophic noise, mean current or storm wind cannot be extrapolated linearly) and lost 0.025 on eu_to_us, which says the strong-current rows the clipping tamed are rows where the linear extrapolation was right, consistent with the earlier finding that the Gulf of Alaska loss is a mean offset rather than an amplitude blow-up; the wildcard gen022_02 (eight-expert gated mixture of complex gains on 18 rotation-invariant scalars) scored 0.1435. The last three generations have drawn 10 candidates from the gen021_01 and gen019_03 lineages and the only move was +0.003, so the search has converged on this fitness surface; the remaining 12 candidates are unlikely to change the champion. Run ends around Thursday 10:30. C: 2.1 TB free, 26 GB RAM free, Z: unplugged.

### 06:40

Hourly status. 89 scored, 6 failed, best unchanged at gen021_01 (0.1635). One candidate finished, gen022_03 at 0.075: a third poleward amplitude fade (whole prediction times 1/(1 + (d/L)^2) with d the latitude distance beyond the training range), the same mistake as gen020_00 and gen020_02, with the same signature (us_to_eu fell 0.271 to 0.158 because Norway was faded along with the Gulf of Alaska). Three candidates and about 95 minutes of compute have now gone to a steer sentence the data had already refuted at 11:30 yesterday, which is the cleanest example in this run of why a steer needs a retirement date. gen023_00 is in training; 11 remain, run ends around Thursday 10:30. C: 2.1 TB free, 26 GB RAM free, Z: unplugged.

### 07:45

Hourly status. 92 scored, 6 failed, best unchanged at gen021_01 (0.1635), with gen023_02 tied at 0.1634 (us_to_eu 0.272, eu_to_us 0.260, mid_to_edge -0.041, each fold the best seen but the mean a hair under). gen023_02 is the one physically motivated attempt at the regional-mean deficit: measured on the parent's saved predictions, the Gulf of Alaska correlation is fine (v 0.60) but the mean is missed (target (-0.09, +0.11) m/s, predicted (0.00, +0.01)), and the missing mean in gak, Norway and the US West Coast lies along the axis of the static mean current (the isobath direction) with the sign of the along-axis wind, which is a wind-driven coastal jet whose gain per unit wind exceeds the isotropic Ekman gain. The new row vector is the wind projected on the mean-current axis, A = (w.m) m/(|m|^2 + m0^2), axial in m, rotation-equivariant, zero without a SWOT mean current, carrying only the direction of the static field so that it cannot key on location by magnitude; it is a cleaner idea than gen021_02's per-cell mean wind because the amplitude comes from the time-varying wind. It did not move the mean (0.1634 against 0.1635), so the along-isobath wind projection is a null at this skill level, but a useful one: it says the standing mean the inputs miss is not a wind-driven jet either, leaving an unresolved mean current (a buoyancy-driven or remotely forced shelf flow that neither SWOT nor ERA5 carries) as the explanation. gen023_00 (anisotropic wind response along the coast orientation, child of the per-cell-mean-wind candidate) 0.153 and the wildcard gen023_01 (rotation-equivariant attention over the 81 cells) 0.156 are below the champion. 8 remain; run ends around Thursday 10:30. C: 2.1 TB free, 26 GB RAM free, Z: unplugged.

### 08:45

Hourly status. 94 scored, 6 failed, best unchanged at gen021_01 (0.1635) for the sixth hour. Two finished: gen023_03 at 0.143 (repair of the gen020_00 poleward shrink, now pulling toward the parent's prediction instead of zero; it recovered 0.065 of its parent's loss but stays below the lineage it branched from) and the wildcard gen024_00 at 0.157, which removed the CNN entirely and replaced it with a small gain-modulation network on rotation-invariant scalars, 185 s instead of 1900 s, and lost 0.007, almost all on eu_to_us. That is the closest thing yet to the network ablation proposed to David at 08:00: a champion-lineage model without the convolution costs under 0.01 of fitness and runs ten times faster, though this candidate also replaced the free residual with a gain modulation, so it is not the clean ablation. David has not yet said whether to steer; with six candidates left (about two hours) the window for a steer inside this run is closing, and the ablation can equally be run after the fact on the frozen folds as part of the champion retrain. In the conversation this hour David asked how good the progress has been and whether other steers exist; the answers (seed -0.088 and linear control -0.103 to champion 0.1635, converged; the only steer worth a restart is the network ablation) are recorded in the 08:00 exchange and summarised here so the log is self-contained. C: 2.1 TB free, 37 GB RAM free, Z: unplugged.

### 09:45

Hourly status. 97 scored, 6 failed, best unchanged at gen021_01 (0.1635); the final generation (gen025, four candidates) is being proposed. Generation 24 closed with three candidates inside 0.012 of the champion and none above it: gen024_01 at 0.1631 added coast-normal projections of wind and geostrophy, with the coast normal measured on the unseen coast itself as the offset of the valid-cell centroid from the stencil centre (land fills the missing cells, so the offset points offshore); gen024_02 at 0.1615 polarised the geostrophic gain along and across that axis on the argument that real shelf currents follow the isobaths while SWOT noise is isotropic; the wildcard gen024_03 at 0.152 was a ninth gated mixture of complex gains. The coast-normal pair is a good idea that did not pay, and it closes the last obvious direction-dependent lever: with the along-isobath wind (gen023_02), the coast-normal projections (gen024_01) and the polarised gain (gen024_02) all null, the model's remaining error is not a direction the inputs can supply. For the retrain, the champion remains gen021_01; gen023_02 and gen024_01 are equivalent within noise and would be the choices if a simpler or a coast-aware variant were wanted. Four candidates remain, about 100 minutes at the measured pace, so the run ends around 11:30. C: 2.1 TB free, 42 GB RAM free, Z: unplugged.

### 10:45

Hourly status. 99 of 100 candidates scored (plus the seed), 6 failed, best unchanged at gen021_01 (0.1635). gen025_00 at 0.1485 let the closed-form linear stage also fit on the latitude block the CNN holds out for early stopping, on the argument that one more coast in the fit is worth more than the check it provides; it lost 0.015, the clearest evidence in the run that the held-out latitude block is doing real work as a transfer check inside the fit and is not a wasted sixth of the data. gen025_01 at 0.153 grafted the half-adversarial shrinkage into the polar-head lineage and gained 0.001 over that lineage's parent, so the shrinkage rule is lineage-specific in size although positive in sign both times. gen025_02 is in training and gen025_03 follows; the run should write EVOLVE DONE around 11:30. Post-run plan, unchanged from yesterday: retrain gen021_01 with the full budget on each fold, run the clean network ablation (same candidate, CNN removed) on the frozen folds, then the Australia and US leave-one-region-out tests on cycles 017-058 once the 9x9 tables for those cycles are built, and the EU 017-058 time-transfer test; mirror the folds, database and candidates to Z: when David plugs it in. C: 2.1 TB free, 37 GB RAM free, Z: unplugged.

### 11:50

EVOLVE v2 DONE at 11:28:46 (log line: "DONE. Best: gen021_01 fitness 0.1635 (r2_u 0.2810, r2_v 0.3550); API spent $0.00"). 101 rows in the database (seed plus 100 candidates), 95 scored, 6 timeouts, no crashes, 36 h wall clock including the two restarts and the steer. The last two candidates: the wildcard gen025_02 (rotation-equivariant attention readout over the 81 cells, the tenth and last architecture tried against the backbone) 0.155, and gen025_03 (half-adversarial shrinkage grafted into the generation-2 wide-path lineage) 0.039, which shows the shrinkage rule does not rescue a lineage whose gains were never robust to begin with.

Final leaderboard: gen021_01 0.1635 (us_to_eu 0.271, eu_to_us 0.259, mid_to_edge -0.039; pooled r2_u 0.281, r2_v 0.355), then gen023_02 0.1634, gen024_01 0.1631, gen022_00 0.1626, gen024_02 0.1615, gen019_03 0.1605, gen020_03 0.1605, gen014_03 0.1599. Trajectory: seed -0.088; gen001_02 -0.051 (rotation-equivariant vector basis); gen003_01 0.060 (per-row amplitude); gen004_02 0.077 (C4-equivariant CNN over the 9x9); gen005_00 0.083 (latitude-blocked validation shrink), plateau through gen008_02; steer; gen008_03 0.137 (swath-coverage gate); gen010_01 0.137 (18 km box mean); gen011_03 0.148 (latitude attenuation as a prior); gen012_02 0.153 (attenuation on the mean current); gen014_03 0.160 (square-root amplitude compression); gen019_03 0.1605 (plane-fit centring of off-centre stencils); gen021_01 0.1635 (half-adversarial shrinkage over latitude blocks). Linear control on the same folds -0.103. Candidates 0-32 unsteered, 33-100 steered (one intervention, 2026-12-02 10:40/11:01). A flat table with fold scores, parent, train time, steer flag and first sentence of each idea is at experiments/evolve/evolve_transfer_v2/leaderboard.csv.

What the run established, in the form the paper needs. First, with the static inputs removed and transfer as the objective, a learned model beats the four-coefficient linear control on every fold, which reverses the Phase 1b verdict. Second, the model that does so is itself closed-form: seven row vectors (18 km mean geostrophy, its square-root companion, the MDT mean current and its companion, wind, wind times speed, the plane-fit centring correction), each with a complex gain fitted robustly, gated by swath coverage, attenuated by f^2/(f^2 + f0^2) with f0 = 25 degrees as a prior, and shrunk per vector by a rule that refuses to be worse than zero on any held-out latitude block; the C4-equivariant CNN on top explains under one percent of the prediction variance and ten alternative architectures (trees twice, attention four times, gated mixtures four times) all scored below it. Third, the remaining error is a standing regional mean current that neither SWOT nor ERA5 carries: three attempts to recover it from wind direction relative to the coast or the mean-current axis were null, three latitude-indexed amplitude shrinks were harmful, and eight Ekman latitude scalings of the wind gain were null or timed out. Fourth, the Gulf of Alaska score (-1.02/-0.72 at the end) is a floor set by 108 swath-edge rows with an unresolved mean of (-0.09, +0.11) m/s and should be reported as a data limit, with the fitness excluding it (about 0.22 against the linear control's 0.10) given alongside.

Harness lessons recorded for the next run: floor the per-region R2 at -1 or pool within a fold; show the proposer the per-region table of the current best; feed timeouts back as negative results; date the steer and retire it when the diagnosis changes; cap the closed-form stage with the same deadline as the network.

Next: retrain gen021_01 with the full budget on each fold and save weights; run the clean network ablation (gen021_01 with the CNN removed) on the frozen folds; build the 9x9 tables for cycles 017-058 of the Australian and US regions (step-5 caches must be rebuilt, hours) and run the reserved Australia and US leave-one-region-out tests plus the EU 017-058 time-transfer test; compare with the in-region champion and the linear control; mirror folds (34 GB), candidates (1.4 GB) and the database to Z: when it is plugged in. Hourly status updates end with the run. C: 2.1 TB free.

### 13:30

David: "Should we keep alpha evolve going" and, after the answer (converged; spend compute on tests, an unsteered replication and the hourly run instead), "Proceed with all of this then". Three things launched, in the order the paper needs them.

(1) The 9x9 tables over every science cycle for the six US and seven Australian regions (`SWOT_L3/science/freeze_k9_c58_2026-12-03.sh`, `HOLDOUT_K=9 scripts/holdout_eval.py --freeze ... --chunk 1`, writes `experiments/holdout/<rid>_k9.npz`), which the reserved Australia and US leave-one-region-out tests of the champion on cycles 017-058 need. Nine small regions were frozen in six minutes from cached shared steps (prvi 708k rows, au_turq 684k, au_corl 409k); ushi, au_cof, uswc and usegc have step-5 caches marked corrupt since 2026-11-30 and recompute the shared steps, so they run last and take hours. The k9 flatten caches are deleted when the tables exist.

(2) The network ablation of the champion, through a new script `scripts/evolve_champion_eval.py` that re-runs a candidate on its frozen folds with a chosen budget through the same subprocess runner, with the CNN ensemble optionally removed (the candidate copy's M_ens constant becomes params["m_ens"]) and the fitted gains and network weights saved. Result: gen021_01 without the network scores 0.1567 against 0.1635 with it ({'us_to_eu': 0.2695, 'eu_to_us': 0.2438, 'mid_to_edge': -0.0431}), so the convolutional correction is worth 0.007 of fitness, about four percent of the skill, concentrated in eu_to_us ({'uswc': (0.08, 0.41), 'usegc': (0.38, 0.52), 'prvi': (0.1, 0.13), 'ushi': (0.23, 0.09)}). That is more than the "under one percent of prediction variance" the proposer measured, because a small correction on the right rows moves R2 more than its variance share suggests, but it is also small enough that the closed-form model is the one to write down in the methods; the network is a second-order term and will be reported as such. The closed-form stage runs in about a minute per fold.

(3) The unsteered replication run evolve_transfer_v2r (`SWOT_L3/science/evolve_transfer_v2r_2026-12-03.sh`). Same three folds with the tables hard-linked, the steer sentence removed from the task text and a dated harness note added in its place (wall clock, timeouts as negative results, floored fitness); seed = the four-coefficient linear control as a candidate program (`scripts/evolve_transfer_linear_seed.py`, seed fitness 0.032 under the floored score); three additive, default-off harness options: `--fitness-floor -1` (each region's fitness clipped before the fold mean, so the Gulf of Alaska cannot dominate), `--show-regions` (per-region (r2_u, r2_v, rows) table of the champion and the parent in every prompt) and `--show-failures 6` (the last six timeouts or errors listed with their idea, so a dead idea is not re-proposed). Twenty-five generations of four, wildcards every third slot, no human steer. The question it answers is the attribution question from yesterday: whether a search that starts from the control and sees the per-region table finds the coverage gate, the latitude prior and the shrinkage rule on its own. Candidates should take three to five minutes without a network, so the run ends tonight.

The full-budget retrain of gen021_01 (`--tag retrain --budget-min 60 --max-epochs 300 --save`) is queued behind the replication run because the three jobs together would exceed the 64 GB of RAM once the freeze reaches usegc (its 1-58 shared cache is 21 GB). Hourly status updates ended with the v2 run; the next notes come at milestones.

### 14:00

Final-test machinery written and queued. `scripts/evolve_champion_transfer.py` builds a training set from the 9x9 tables exactly as the fold builder did (cycles 001-016 of the chosen regions, f x 1e4 appended, chronological order) and a test set from other regions or later cycles (the new `<rid>_k9.npz` tables, thinned to one million rows), trains the candidate once through the sandbox runner, scores each test region with the fold protocol (plain and floored at -1) and fits the four-coefficient linear control on the same training rows, so every table in the paper has its control beside it. Presets: au_zeroshot (train the twelve US and EU regions, test the seven Australian regions over every cycle: the true held-out continent), eu_time (test the EU regions on cycles 017-058: time transfer of the transfer model), us_loro and au_loro (leave one region out, test it on 017-058). The six EU regions need their own 9x9 tables over all cycles, so a second freeze chain waits for the US+AU one; a sequencing script (`post_v2r_2026-12-03.sh`) waits for the replication search to end, retrains gen021_01 with a 60 min budget per fold and saved weights, then runs au_zeroshot, eu_time and us_loro as their tables appear. Nothing in this runs concurrently with another 13 GB training set. The replication run's first child scored 0.078 against the seed's 0.032 in four minutes, so that run ends around 21:00. The freeze did not need to recompute the shared steps for ushi and au_cof after all (the files marked corrupt were not the ones the pipeline reads); uswc and usegc remain.

### 14:30

Hourly-target run (v3) built and queued, completing the third item of "Proceed with all of this then". The fold builder `scripts/evolve_hourly_data.py` reuses the 9x9 daily tables (cycles 001-016, the same rows as v2) and the hourly files from the November experiment (`<rid>_hourly.npz`: raw hourly archive and training-year harmonic tide per radar cell), matching rows to cells by nearest latitude and longitude with a k-d tree, so nothing had to be rebuilt against the wider stencil. One design change from the 2026-12-02 12:00 plan: instead of stacking every offset for every row (nine times the rows, 27 GB tables), each row draws ONE offset uniformly from -12 to +12 h in 3 h steps, so the hourly table has the daily table's size and a candidate is asked, row by row, for the current at a stated hour; the offset is saved with the test rows so skill can be split by offset afterwards. Extra inputs follow the 648 stencil columns in a fixed order: offset_h, the ERA5 wind at the target hour and at lags 3 to 48 h before it (eleven lags, two components), the slab-model inertial current at the target hour (the Pollard-Millard integration from hourly_eval.py, a deterministic transform of the reanalysis wind, allowed under the observational-inputs rule like the harmonic tide), and f x 1e4 last, so that any program written for the daily layout (stencil in X[:, :648], f in X[:, -1]) runs unchanged. The seed is exactly that: gen021_01 with its network removed (`scripts/evolve_hourly_seed.py`, daily fitness 0.1567), which ignores the hourly columns and predicts the day mean at every hour, the baseline the hourly search must beat by using the wind history. Fitness floored at -1 per region, per-region tables and failures in the prompt, no steer. The builder passed a dry run on the Gulf of Alaska (3,073 of 3,128 rows have a finite hourly target, all extra columns finite, offsets uniform). The chain waits for the replication run and both freezes before building, and for the post-run tests before training, so the GPU and RAM are never shared. Expected order of events: replication run ends about 21:00; retrain to about 00:30; Australia zero-shot and EU time transfer as their tables finish; US leave-one-region-out after the uswc and usegc tables; the hourly search starts after that and runs about a day.


### 17:36 Mutator call, replication run v2r, generation 9 (child of gen007_03): mean-current gain group instead of a fifth attack on the Gulf of Alaska

Prompt: the evolve loop asked for the next child of gen007_03 (fitness 0.1120, identical to gen007_00, gen008_00, gen008_01 and gen008_02), with gen007_00 as inspiration. What I did: no new experiment and no data read; I re-read the 03:27 and generation-14 entries of the v2 run before writing code. Motivation: five candidates of this replication lineage attacked the Gulf of Alaska (gak) with guards and shrinkage and none moved a single region score. The v2 measurements explain why: on the 108 scored gak rows a prediction of zero scores about -1.2, because the observed regional mean is as large as the standard deviation, so no amplitude guard can lift that region above the -1 floor. The same entries showed that the geostrophic-anomaly gain is stable across coasts while the oracle mean-current gain falls with the strength of the mean current (0.6 to 1.1 on the US West and East coasts, 1.1 to 2.1 in Europe, 2.3 to 4.0 in Puerto Rico and Hawaii). The child therefore leaves gak and both guards untouched and adds one steerable group, "mcgain": the 9x9 mean current mc (total minus anomaly) with three amplitude laws, mc, mc / sqrt(|mc| + 0.005) and mc / (|mc| + 0.05), so the ridge can give weak mean currents a larger gain than strong ones. The group is rotation equivariant, is tried last, and is admitted only on a leave-one-latitude-band-out gain of 0.002, so the child reduces to the parent when it does not help. Result: pending the harness score.

### 18:56 — Check-in after the monitor timer was killed: cycles 1-58 tables done, unsteered replication at 0.120

David asked whether no work had been done since 13:37. The background chains kept running; only my
timer had been stopped by Claude Code for low system memory. State read from the logs:

- **Cycles 1-58 stencil tables (`<rid>_k9.npz`) are complete.** US+AU chain DONE 14:59 (uswc 24.8 GB,
  usegc 23.2 GB, 8.8 M rows for usegc of which 6.5 M after cycle 16); EU chain DONE 15:11 (eu_wmed 2.8 GB
  largest). Flatten caches removed. All 19 tables now exist for the post-run transfer tests.
- **Unsteered replication run (evolve_transfer_v2r)** from the linear seed, no human steer, with the
  harness fixes (fitness floor -1, per-region tables, failures fed back). 42 candidates scored, 0 failed,
  4.2 min each on average. Seed scored 0.0321 (same OLS as the -0.103 linear control; the difference is
  the -1 floor on gak, which is what the floor was for). Trajectory: gen001_00 0.078, gen002_03 0.092,
  gen004_03 0.107, gen005_02 0.112, gen007_00 0.112, gen010_00 0.113, **gen010_01 0.1201** (us_to_eu
  0.201, eu_to_us 0.258, mid_to_edge -0.099). Best idea: split the per-group shrink into two closed-form
  scales, one for the group-mean part of the prediction (the fitted MDT mean-current gain, unreliable on
  an unseen coast) and one for the fluctuation part, with label-free group statistics mapped to each by
  meta-regression and a cross-fitted admission test. Gains are in eu_to_us; gak is still -1.14/-2.05 and
  generations 10-11 are spending every child on it (floored, worth 0.067 of fitness). None of the 42
  ideas uses the transductive per-cell mean wind. ETA for 25 generations about 02:45 on Dec 4.
- Comparison with the steered v2 run at the same point (42 candidates): v2 was at 0.083 and plateaued
  until the steer; v2r is at 0.120 unsteered with the floor. Not like-for-like (floor changes the number),
  so the fair comparison is the v2 champion rescored with floor -1 (the post chain's retrain does that).
- Post chain (retrain, AU zero-shot, EU time, US LORO) and v3 hourly chain are waiting on the
  EVOLVE-V2R DONE marker as designed. RAM 43 GB free, C: 1.99 TB free.

## 2026-12-02 — Transfer-objective AlphaEvolve, second design: three folds, 9x9 tables, inputs chosen by the search

### 21:43 Mutator measurements for the gen016_02 child: the Gulf of Alaska error is a mean-current bias on 108 rows; Ekman latitude scaling of the wind gain does not transfer

Prompt: the evolve mutator call for generation 17 ("Propose the next candidate", parent gen016_02, the invariant attention pooling, fitness 0.1554, inspiration gen014_03).

What I did. Read-only diagnostics on the saved predictions of gen016_02 and the local fold tables (no S3). (1) The Gulf of Alaska (gak) is scored on 108 rows only (the rows with a valid centre cell out of 3,128), and gen016_02 and gen014_03 score it identically (R2 -1.04 u, -0.72 v), so neither the attention net nor the stencil CNN contributes there. The target mean on those rows is (-0.066, +0.151) m/s against a standard deviation of (0.075, 0.120): the error is a regional mean current that the inputs do not carry (9x9 geostrophy there averages -0.19 m/s in v, the opposite sign, with a median valid-cell fraction of 0.25). Predicting zero scores -0.78 / -1.58, worse than the parent, so the 10:40 steer's premise (zero would give R2 about 0) does not hold; removing the prediction's mean error would give +0.04 / +0.41. One region of 108 rows carries one fifteenth of the fitness, which is a harness weighting question (a minimum row count per region) and not something a candidate can fix. (2) Norway is under-predicted in amplitude (prediction standard deviation 0.10 against 0.21 for the target) and biased in v (0.129 against 0.200); with the mean error removed v would go from 0.255 to 0.383. (3) Negative result: scaling the wind vectors by (sin 40 / sin latitude)^p, Ekman's empirical surface-drift law at p = 0.5, in a plain complex-gain ridge model on the eu_to_us fold moved the fold mean from 0.0465 (p = 0) to 0.0435 (p = 0.5) and 0.007 (p = 1); Puerto Rico got worse. Not pursued.

Why the candidate is what it is. The measured regional differences are differences of gain (amplitude at Norway, the mean-current gain reported in generation 14), and the attention net of gen016_02 has only global gains on re-weighted geostrophy. The child adds context-conditioned complex gains on the six row vectors, driven by rotation-invariant stencil context, zero-initialised and shrunk by the same held-out-latitude alpha.

### 19:05 Mutator measurements for the gen013_00 child: the Gulf of Alaska cannot be fixed by shrinking amplitude; a concave amplitude response of the SWOT vectors transfers better

Prompt: the evolve mutator call for generation 14 ("Propose the next candidate", parent gen013_00, fitness 0.1520, inspiration gen012_02), with the 10:40 steer that the Gulf of Alaska (gak) is the largest lever.

What I did. Before writing the child I scored the parent's saved predictions per region on the rows the harness scores (centre ugos and vgos finite). Three findings.

First, the steer does not hold for this parent. On the 108 scored gak rows a prediction of exactly zero gives R^2 = (-0.78, -1.58), worse than the parent's (-1.03, -0.72). The observed mean there is (-0.09, +0.11) m/s against a standard deviation of 0.12-0.13 m/s, so the squared mean bias alone is 1.1 times the variance in both components. No gate, shrinkage or latitude rule that moves the prediction toward zero can lift gak above about -1; it is an input ceiling like the German Bight, and it costs about 0.06 of fitness whatever the candidate does. The stencil valid-cell fraction does not separate it either: skill relative to zero is flat across valid-fraction bins in every other region.

Second, in-region oracle complex gains (four vectors, fitted on each held-out region's own labels, diagnosis only) show that the geostrophic-anomaly gain is stable across coasts (0.47-0.90, angle near zero), while the mean-current gain is not: 0.6-1.1 on the US West and East coasts where the mean current is strong, 1.1-2.1 on the European coasts, 2.3-4.0 in Puerto Rico and Hawaii where it is weak. One linear gain cannot serve both. The pattern is what a smoothed mean dynamic topography would produce: weak, narrow coastal mean currents are underestimated more than strong broad ones.

Third, a compact-vector emulation (band-weighted ridge on the eu_to_us fold file, trained in each direction and scored on the other side; Europe scored by 2-degree latitude band because training rows carry no region label) of one structural change: add, for each SWOT-derived vector x, a second vector x (|x|^2 + e^2)^(-1/4), a direction-preserving square-root compression. With e = 0.1 m/s on both the geostrophic and the mean-current vector the emulated score rises from 0.238 to 0.250 (Europe to US; US East Coast 0.40 to 0.47, US West Coast and Puerto Rico down 0.01 and 0.004) and from 0.230 to 0.257 (US to Europe; the 60 N band 0.23 to 0.30). The mean-current vector alone gives +0.012 and +0.014. Results are flat for e between 0.05 and 0.2 m/s.

Caveats. The emulation has no adversarial band weighting, no cross-validated shrinkage and no CNN, the mid_to_edge fold was not emulated, and e was chosen on these same held-out rows (the flat response is the reason I do not expect it to be a tuned artefact). The child (K_LIN 4 to 6, everything else as the parent) was not run here.

### 16:30 Mutator measurements for the gen011_03 child: the Gulf of Alaska mean is not in the inputs; the mean-current vector needs the same latitude attenuation as geostrophy

Prompt: the evolve mutator call for generation 13, parent gen011_03 (fitness 0.1480), inspiration gen012_01, with the standing steer to attack the Gulf of Alaska.

What I did. Before writing the candidate I measured on the parent's saved predictions and the fold tables (local files only, no S3). (1) Gulf of Alaska in mid_to_edge: 108 scored rows at 54.2 N over 33 passes, 1 to 30 valid stencil cells of 81. The radar mean is (-0.066, +0.151) m/s against a standard deviation of (0.075, 0.120); the prediction mean is (+0.012, +0.023). The 9x9 geostrophic mean there is (+0.013, -0.190) m/s, opposite in sign to the observed northward flow, the MDT mean current is (+0.021, -0.014), and adding either at any positive gain lowers R^2 (geostrophy at gain 0.3: -1.19 / -2.25). Only the wind correlates (0.17 / 0.57). The regional mean is therefore not predictable from any column the candidate receives, which confirms the 15:16 reading; I did not spend the candidate on it. (2) Per-region oracle fits of the four-vector linear model (fitted on the region itself) against the parent: Norway 0.50 against 0.26, US East Coast 0.50 against 0.41, Hawaii 0.27 against 0.20, US West Coast 0.32 against 0.25, German Bight 0.10 against -0.02, others within 0.03. Norway is the largest headroom and counts in two folds. Its oracle gains are 0.73 on the geostrophic anomaly and 1.64 on the mean current; the mean-current gain by region runs from 0.40 (US West Coast) and 0.63 (US East Coast) to 1.6-2.2 (Norway, Hawaii, German Bight). (3) An emulator of the three folds on compact row vectors (band-weighted ridge, no robust mixture, no CNN, Gulf of Alaska fixed at -0.875) reproduces the parent at 0.131 against 0.148. In it: attenuating the mean-current vector by the same w(f) = f^2 / (f^2 + f0^2) as the geostrophic vector lifts fitness from 0.131 to 0.140 at f0 = 25 degrees and from 0.135 to 0.146 at 40 degrees (Norway 0.21 to 0.25, US East Coast 0.39 to 0.44, Hawaii and Puerto Rico -0.005 or less). Rejected in the same emulator: a compressive mean-current vector (+0.007 to +0.012 but only alongside the plain one), wind scaled by 1/sqrt(f) (-0.002), dropping the mean current (-0.011), anomaly-only geostrophy (-0.013).

Why. The mean current is (g/f) times the MDT gradient, so it carries the same 1/f noise amplification as the anomaly velocity, yet the parent attenuated only the geostrophic vector and left the mean-current vector with one gain at every latitude. The candidate (gen013 child of gen011_03) ties the two: each f0 candidate now carries its own attenuated copy of both vectors. Emulator numbers are directional only, since the emulator omits the robust band mixture and the per-vector shrinkage.

### 15:16 Mutator measurements for the gen010_01 child: the model is effectively its four linear gains; a larger mean-current gain collapses on the Gulf Stream; a fixed latitude attenuation of geostrophy gains a little

Prompt: the evolve mutator call "Propose the next candidate" with parent gen010_01 (fitness 0.1369) and inspiration gen011_02.

I measured three things on the parent's saved predictions and the fold tables (local reads of `experiments/evolve/evolve_transfer_v2`, no S3) before choosing the change, on the rows the harness scores (centre-cell geostrophy finite).

1. The convolutional correction is nearly inert. Regressing the parent's prediction on its own four row vectors (9x9 geostrophy, wind, wind|wind|, mean current) leaves 0.3 to 0.9 % of the prediction variance unexplained in every held-out region. The implied gains are the same on every coast of a fold (geostrophy 0.32, mean current 0.27 in mid_to_edge; 0.26 to 0.31 in us_to_eu), so the latitude-attenuation search chose "none" in those two folds; only eu_to_us shows a latitude-dependent gain (0.15 at Puerto Rico, 0.44 on the US West Coast). What the search has been tuning for eleven generations is a four-gain linear model.

2. The per-region best geostrophic gain (an in-sample fit on each held-out region, so an upper bound and not a fair score) rises with latitude: Puerto Rico 0.18, Hawaii 0.34, the mid-latitude European coasts 0.40 to 0.52, Norway 0.73. The form f^2 / (f^2 + f0^2) with f0 at 40 degrees and unit gain reproduces those numbers well (0.19, 0.24, 0.5, 0.65), which is what regression dilution predicts if the noise of an altimetric velocity grows as 1/f. The two US mainland coasts sit lower (0.31 to 0.33) than that curve.

3. Two post-hoc modifications of the parent's prediction. (a) Adding extra gain d on the gated mean-current vector: Norway rises from 0.20 to 0.36 at d = 1 (its v bias shrinks; the radar mean is 0.20 m/s north, the prediction 0.08), but the US East Coast falls from 0.41 to -0.98, because the mean dynamic topography puts the full Gulf Stream under radar cells that do not measure it at that strength. Total fitness 0.137 at d = 0 and 0.25, 0.117 at 0.5, 0.016 at 1. Negative result: a larger mean-current gain does not transfer. (b) Replacing the geostrophic term by 0.32 x w(f; f0) / w(40 N; f0) x geostrophy: total fitness 0.143 with no attenuation (my reconstruction of the parent, which differs from the true 0.137 because I used one gain for all folds), 0.147 at f0 = 25 degrees, 0.145 at 40, 0.144 at 55. With the gain also raised by a quarter the figures are 0.139 / 0.157 / 0.155 / 0.154, so some of what is available is amplitude that the ridge, the robust objective and the shrinkage remove, and I did not find a principled way to hand that back. Norway gains 0.04 to 0.09, Puerto Rico 0.04, Hawaii loses 0.04 to 0.08.

The Gulf of Alaska finding of 13:13 stands: on its 108 scored rows the parent's geostrophic and mean-current terms are already gated to zero, the prediction is the wind term alone, and the whole deficit is the unpredicted regional mean (R^2 0.05 / 0.41 once the mean error is removed; a zero prediction scores -0.78 / -1.58, worse than the parent in v). The steer's premise that predicting near zero would score about 0 there does not hold.

Candidate written from this: the latitude attenuation becomes a prior instead of an option. The candidate list is reordered to 25 degrees, 40 degrees, 15 degrees, none, and the tolerance raised from 0.002 to 0.004, so the leave-one-latitude-block-out search keeps f0 = 25 degrees unless another value beats it by more than the tolerance. The motivation is that a fold whose training coasts span 32 to 48 N cannot identify f0 from its own data (the weight changes only from 0.61 to 0.76 across that range), and the old tie-break then fell to "none", which is the worst choice for the tropical and subpolar coasts that fold is scored on. Expected gain from measurement (b) is small, about 0.004 to 0.008.

### 13:13 Mutator measurements for the gen008_03 child: the 9x9 mean of geostrophy transfers better than the 3x3 mean; the Gulf of Alaska mean is not in the mean-current vector; a Coriolis-scaled wind gain hurts

Prompt: the evolve mutator call "Propose the next candidate" with parent gen008_03 (fitness 0.1365) and inspiration gen010_00.

Before writing the candidate I ran three small checks on the saved fold tables (local reads of `experiments/evolve/evolve_transfer_v2/folds/*/data.npz`, no S3), because the last two children of this parent (gen009_01, gen010_00) did not improve it and I did not want to guess a third time.

1. Gulf of Alaska (mid_to_edge, 108 scored rows, 21 distinct latitudes). The radar mean there is (-0.066, +0.151) m/s against a standard deviation of (0.075, 0.120). I asked whether the static mean-current vector (ugos - ugosa), which is clean even at the swath edge because the pass noise cancels in the difference, carries that mean. It does not: its 9x9 mean over those rows is (+0.021, -0.014) m/s, the opposite sign, and adding it to the parent's prediction lowers R^2 at every gain tried (u -1.02 to -1.33 at gain 0.5). Rescaling the parent's prediction trades u against v (scale 0: u -0.78, v -1.58; scale 2: u -1.98, v -0.44). Nothing in the inputs carries this region's mean, so I stopped spending the candidate on it. Negative result.

2. Wind gain scaled by (1/f)^p (Ekman reasoning: a stronger response at low latitude), four-vector unweighted least squares, eu_to_us: mean regional fitness 0.103 (p = 0), 0.094 (p = 0.5), 0.048 (p = 1); Puerto Rico falls from -0.28 to -0.45. Negative result.

3. Averaging window of the geostrophic vector in a three-vector linear model (geostrophy with the 25-degree latitude attenuation, wind, wind|wind|; 600 000 training rows; scored like the harness, centre-valid rows per region). Mean regional fitness, 3x3 / 5x5 / 7x7 / 9x9 mean: eu_to_us 0.218 / 0.224 / 0.232 / 0.241; us_to_eu 0.214 / 0.221 / 0.227 / 0.233. The gain is monotone in the window and positive in every region except the German Bight (flat). The 9x9 median is worse than the 9x9 mean (0.234, 0.228), and adding the 3x3 mean beside the 9x9 mean adds nothing. The plain 9x9 linear model reaches 0.233 on us_to_eu, the same as the parent with its stencil network (0.232), so the network is not recovering the wider average on its own.

Reasoning: the radar target is a 25-hour mean on a roughly 6 km cell, and the 2 km SWOT geostrophic velocity is noisy cell by cell, so an 18 km average is the better-matched regressor. The candidate therefore changes one thing: the geostrophic row vector of the linear model is the 9x9 mean instead of the 3x3 mean. Its score is not yet known.

### 11:10 Gulf of Alaska in the mid_to_edge fold: 108 scored rows, lost on a regional mean current, not on amplitude (mutator diagnosis for the gen005_00 child)

**Prompt.** The evolve loop asked for the next candidate with gen005_00 as the parent,
under the 10:40 steer: "the single largest lever is the Gulf of Alaska (gak) ... a
candidate that merely predicted near zero there (R2 about 0) would gain more than every
improvement since generation 2 combined."

**What I did.** Before writing code I read the parent's saved predictions
(`experiments/evolve/evolve_transfer_v2/candidates/gen005_00/mid_to_edge/predictions.npz`)
against `folds/mid_to_edge/data.npz` (local reads only, no S3).

**Findings.**
- The harness scores only rows whose centre ssha is finite. In the Gulf of Alaska that is
  108 of 3,128 rows (the centre cell is missing in 96.5 % of rows), so the region's score,
  which carries one fifth of the fold, rests on 108 rows. The Great Lakes region has no
  scored rows at all, which is why the fold averages five regions.
- Predicting zero there does not give R2 = 0. The radar mean over those rows is
  (-0.066, +0.151) m/s against standard deviations of (0.075, 0.120), so a zero prediction
  scores R2 = (-0.78, -1.58), mean -1.18. The steer's premise was wrong by that amount.
- The parent's -1.48 splits into a bias cost of (1.48, 1.86) in R2 units and a demeaned
  skill of (+0.07, +0.32). The anomalies are predicted with positive skill; the region is
  lost on a mean current (the Alaska Coastal Current) that no input carries. The mean
  current from the MDT at those cells is (0.018, -0.02) m/s, the wrong direction.
- All 108 rows have between 1 and 28 valid SWOT cells in the 81-cell stencil. The 1 %
  quantile of the training rows with a valid centre is about 37 cells, so every scored
  Gulf of Alaska row is outside the training support. The 3x3 "mean" geostrophic velocity
  there is one or two swath-edge cells (up to 2 m/s) and its gain against the radar is
  negative (-0.15 to -0.27). The parent's wind terms alone score -0.87.
- Norway has the same kind of loss on a smaller scale: bias cost 0.33 in v (radar mean
  0.20 m/s, predicted 0.085). Across all folds the per-region geostrophic gain follows
  latitude closely (0.15 at Puerto Rico, 0.29 Hawaii, 0.32 to 0.53 at mid-latitudes, 0.61
  Norway), about 0.9 f^2 / (f^2 + f0^2) with f0 at 40 degrees, which is the noise-grows-as-1/f
  argument; in mid_to_edge the parent used a flat gain near 0.2 because the 32-48 N training
  range cannot identify f0.

**Candidate proposed.** A sparse-stencil support gate: geostrophy, the mean-current vector
and the CNN correction are multiplied by a ramp in the valid-cell fraction that is 1 above
the 1 % training quantile and 0 below three quarters of it; the wind terms are untouched,
so below the training support the predictor is its wind-only part. Smoke test on one
twelfth of the mid_to_edge training rows with a 150 s budget: Gulf of Alaska -0.84
(parent -1.48 at full size), fold fitness -0.076 (parent -0.198). That is a subsample
smoke test, not the harness score.

**Why this matters for the paper.** The Gulf of Alaska number is a 108-row statistic
dominated by an unobserved regional mean. The honest ceiling there without a mean-current
input is about R2 = -1 by this metric. Options for David: a minimum scored-row count per
region, an anomaly (demeaned) R2 alongside the plain one, or dropping the region from the
fold mean. I did not change the harness.

### 00:05 The 23:13 run stopped before scoring; v2 launched 23:35 on David's four requirements

David, after the launch entry of 23:13: "wait i want to clarify some attributes here: 1) 150 generations, each with 4 children 2) be as flexible as possible in changing up the model architecture, follow directions that produce large gains in skill. 3) experiment with expanding the stencil, like 5x5, 7x7 even, etc 4) experiment with choosing inputs, but use the insights from what we've developed (like mdt screwing things up) to guide your choices"; then "is it possible to optimize for numerous pairwise continents and regions and optimizing at the same time, with multiple configs for region holdouts?", "i think we need variation in latitudes in the config", "ooof that's a lot. i think we settle at 25 generations for now?", "i mean we can experiment with larger like k = 9 or 11". The 23:13 run (`evolve_transfer_v1`, one fold, 3x3, static inputs zeroed in the data) was killed at 23:20 during its seed training, nothing scored; its folder stays as a record.

Design of v2. Three folds, each a training set and the held-out regions that score it, all on cycles 001-016: `us_to_eu` (six US regions train, six European score), `eu_to_us` (the reverse), `mid_to_edge` (uswc, usegc, Biscay, Galicia, western Mediterranean, Ligurian train; Puerto Rico, Hawaii, Gulf of Alaska, Great Lakes, Norway, German Bight score: latitude extrapolation in both directions inside one training). A candidate is trained three times, and its fitness is the mean over folds of the per-region mean of (R²u + R²v)/2 on the fold's held-out regions. Australia is in no fold and stays the final test on a basin and hemisphere the search never saw, with the US leave-one-region-out folds as the second final test, both on cycles 017-058 once a winner exists. The stencil: new 9x9 tables of year one for the twelve US and European regions (`HOLDOUT_K=9 HOLDOUT_CYCLES_END=16`, files `<rid>_k9_c16.npz`, 648 columns; a 9x9 window on the 2 km SWOT grid is 18 km, and its inner 7x7, 5x5 and 3x3 blocks serve the smaller sizes, so one freeze covers all; 11x11 was considered and dropped because a candidate using the full window would need about 60 GB for its intermediate arrays). Year one only, so the US tables build from the intact `_1_16` step caches, and only the three European regions whose cycle 1-58 caches the disk event destroyed (Galicia, Ligurian, western Mediterranean) rerun the pipeline, for sixteen cycles rather than fifty-eight. Inputs: all eight fields are kept in the data, plus one appended column, the Coriolis parameter f × 1e4 from the row's latitude (a smooth physical scalar, not a cell fingerprint; Phase 2 found it useless in-region, where the network already knows where it is, but for latitude transfer it is the one quantity physics says the scaling depends on). The seed program (`scripts/evolve_transfer_seed.py`) is the champion with a selection prelude: inner 3x3, mdt/ugosa/vgosa zeroed, f ignored, so generation zero is tonight's control recipe exactly, and the knobs `STENCIL`, `DROP`, `USE_CORIOLIS` are documented in the program and in the task text the proposer sees. The task text also carries the ablation findings (static inputs collapse transfer; environment columns did not help) and David's instruction to follow large gains with structural changes; every third candidate is a structural wildcard.

Mechanics, all additive. `scripts/holdout_eval.py`: `HOLDOUT_K` and `HOLDOUT_CYCLES_END` environment switches select the stencil and the cycle range of the frozen tables (defaults unchanged, file name `<rid>[_k<K>][_c<END>].npz`). `src/swotxai/evolve/loop.py`: `evaluate_candidate_folds` and `EvolveSettings.folds`; `scripts/evolve.py`: `--folds dir,dir,...` and the earlier `--seed-candidate`. `scripts/evolve_transfer_data.py` rewritten for folds and the Coriolis column. Checks before launch: the fold loop ran end to end with the mock mutator on synthetic two-fold data (per-fold and per-region scores recorded, fitness the mean), and the 9x9 year-one freeze of the Great Lakes reproduced the 302 rows of the 3x3 table. Chain `SWOT_L3/science/evolve_transfer_v2_2026-12-02.sh` (log `.log`; markers FREEZE/FOLDS/EVOLVE START/DONE/FAILED), launched 23:35: freeze twelve regions, build three folds (about 30 GB), then `evolve.py --generations 25 --children 4 --timeout-min 12` (12 minutes per fold per candidate, so about 40 minutes per candidate and three days for 100 candidates; the winner is retrained with the full 54-minute budget for the final tests). Resumable by re-running the script.

### 00:40 Freeze died of MemoryError on usegc; chunk size one and cache cleanup

The 9x9 freeze fails on the US East and Gulf Coast table: the pipeline flatten step keeps every grid cell of a chunk of cycles in RAM (not only the radar-matched rows), and at 648 columns an eight-cycle chunk of usegc is about 100 GB. Chain restarted with `--chunk 1` (one cycle at a time, about 12 GB) and a `rm -f experiments/*/flattened/*_k9_*.pkl*` after the freeze, since the 9x9 flatten caches (about 300 GB in total for twelve regions) have no use once the holdout tables exist; the 3x3 caches are untouched. Also noted: the European presets ignore `cycles_end`, so the European `_k9_c16` tables carry all 58 cycles (the fold builder masks to cycles 001-016 itself, so this is harmless and the tables double as the European 017-058 test set later).

### 01:21 Memory pressure during the seed training; fitness rows capped at one million per fold; run reset and relaunched

Ten minutes into the seed's first fold the machine was at 6 GB free (64 GB installed): the evolve parent held every fold's scoring rows at once (the Europe-to-US fold alone scored on all 5.1 million US year-one rows, 13 GB), the candidate subprocess had 25 GB, the north_america re-render 5.5 GB. The run was killed before anything was scored. `scripts/evolve_transfer_data.py` gained `--max-fit-rows` (default 1,000,000): when a fold's scoring rows exceed the cap, every region is thinned by one uniform stride (recorded as `fitness_row_stride` in `data_meta.json`), so the per-region R² estimates lose nothing that matters at these sample sizes while the parent drops from 16 GB to about 5. Only `eu_to_us` was over the cap (stride 6, 849,432 rows); the other two folds are unchanged. The fold was rebuilt, `database.jsonl`, `state.json` and `candidates/` removed, and the chain relaunched at 01:21.

### 02:25 Seed and first child scored: the mid-latitude-to-edge fold is dominated by the Gulf of Alaska; north_america re-render done

Seed (`gen000_00`, the champion recipe on the inner 3x3 with the static inputs zeroed, no Coriolis column): fitness -0.088, from per-fold fitness +0.146 (US to Europe), +0.068 (Europe to US), -0.478 (mid-latitude to edge). First child `gen001_00` (the proposer removed the forward-in-time selection machinery: early stopping, exponential moving average versus raw, recency weighting) scored -0.085, within noise of the seed. Per region the two folds that transfer between continents look like the hedge control: Galicia 0.51/0.43, usegc 0.40/0.37, uswc 0.08/0.33, Puerto Rico negative, Norway and the German Bight mixed. The third fold is a different story: the Gulf of Alaska scores R² -1.7 (u) and -3.1 (v), so a net trained on mid-latitude coasts predicts currents there with several times the variance of the truth, and since the fold fitness is a plain mean over its five regions this one region sets the fold's number and, through the mean over folds, most of the run's fitness. That is the latitude-extrapolation failure the fold was built to expose, but as a fitness it rewards shrinking the Gulf of Alaska predictions towards zero (R² 0) more than any genuine gain elsewhere. Left as is for now and flagged to David: the alternative is to floor per-region R² at -1 (or score the fold on the pooled rows) so that one region cannot dominate; changing the fitness means restarting from the seed (about 45 minutes lost at this point). Timing: 22 minutes per candidate (19 minutes of training over three folds plus the proposer call), far under the 36-minute cap, so the 100 candidates finish around 2026-12-03 15:00 rather than Friday. The north_america dense re-render finished at 02:04 (`DENSE-NA DONE`): all 22 folders of `docs/figures/hfr_animations/` are now in `dense`; mirror to Z: pending (drive unplugged).

### 10:40 Plateau at fitness 0.08 after 31 candidates; the Gulf of Alaska costs 0.1 by itself; a steer added to the proposer's task text (note for the paper)

Trajectory of the run so far (fitness = mean over three folds of the per-region mean of (R²u + R²v)/2 on held-out coasts): seed -0.088; generation 1 reached -0.003 through a wildcard that replaced the free-form residual networks with a rotation-equivariant head predicting the current as a weighted sum of locally observed vectors; generation 3 reached 0.060 by fitting the prediction amplitude per row from local signal strength instead of one pooled ridge gain (Europe-to-US fold 0.10 to 0.20); generation 4 reached 0.077 with a second wildcard, a small convolution over the full 9x9 stencil image flipped to a canonical orientation, so the network sees shear, curvature and front shape between neighbours; generation 5 reached 0.083 by shrinking amplitude where a blocked-latitude validation split says the training-coast gains do not survive. Since 06:03 (generations 5-8, fifteen candidates) nothing has beaten 0.083; children cluster within 0.01 below it. The best program (`gen005_00`) uses everything the design offered: the full 9x9 window, the Coriolis column (for the latitude-blocked validation split and a latitude-dependent attenuation of the static mean current), ssha, ugos, vgos and wind kept, ugosa and vgosa dropped, mdt only through the attenuated mean current.

David: "Any chance for a higher jump?" The per-region table says where the headroom is, and it is almost all one place. The mid-latitude-to-edge fold scores -0.20 because four of its five regions sit between 0.0 and +0.2 and the Gulf of Alaska sits at R² -1.4 (u) and -1.5 (v) (seed: -1.7 and -3.1). Because the fold fitness is a plain mean over regions, that one coast costs about 0.1 of the total; a candidate that merely predicted near zero there would move the total from 0.08 to about 0.18, more than every gain since generation 2 combined. The US-to-Europe fold has been flat at 0.20 since generation 3 because the German Bight (-0.06/0.09), Norway (0.29/-0.06) and the Ligurian Sea (0.08/0.26) do not move: shallow, tidal, wind-driven shelf seas where altimetric geostrophy carries little of the real current, which reads as a ceiling set by the inputs rather than by the search. Galicia (0.48/0.41), Biscay (0.28/0.19), usegc (0.45/0.39), uswc v (0.41), Puerto Rico (0.11/0.15, from -0.2/-0.57 at the seed) and Hawaii (0.25/0.11) already transfer.

Intervention (David: "Proceed, seems like we need to make a note for the paper"). Two sentences were appended to the task text the proposer reads before every mutation (`task` in each fold's `data_meta.json`, and the same text in `scripts/evolve_transfer_data.py` so a rebuild reproduces it): that the Gulf of Alaska alone costs about 0.1 of fitness and a near-zero prediction there would gain more than any other change, with the hint that amplitude should shrink where latitude or local signal strength says the training-coast gains do not apply; and that the German Bight, Norway and the Ligurian Sea are shelf seas to be treated as an input ceiling, not chased. Fitness, folds, data and protocol are untouched. The chain was stopped at 10:58 (the candidate in progress, `gen008_02`, had already scored 0.080, so nothing was lost) and relaunched at 11:01; it resumed at `gen008_03` with the 32 scored candidates kept. For the paper this is a human-in-the-loop step and must be reported as one: the search found the rotation-equivariant head, the stencil convolution and the amplitude shrinkage on its own, but the diagnosis that one subpolar region dominated the fitness, and that three shelf seas were a ceiling, came from reading the per-region table by hand and was handed to the proposer in words. Any gain after candidate 32 is therefore the search plus that one hint. The same table also argues that a plain mean over regions was a weak fitness design, since it lets one unbounded negative R² outweigh five modest gains; a floor at -1 or a pooled-row score per fold would be the fix in a future run, and was not applied here so that the run stays comparable with its first 32 candidates.

### 11:30 First steered candidate diagnoses the Gulf of Alaska: 108 swath-edge rows with sparse stencils

The first proposal written with the steer (`gen008_03`, training now) opens with a measurement made on the parent's saved mid-latitude-to-edge predictions: the Gulf of Alaska score rests on 108 rows whose 9x9 stencil holds only 1 to 28 valid SWOT cells of 81, sparser than 99 % of training rows with a valid centre (the 1 % quantile is about 37 cells). On those rows the 3x3 mean geostrophic velocity is one or two swath-edge cells, up to 2 m/s, with the wrong sign against the radar; the parent's wind terms alone would score -0.87 there. The candidate's one change is a per-row support gate that multiplies every SWOT-derived term by a smooth function of the number of valid cells, so predictions fall back to the wind terms where the swath barely covers the stencil. Two things for the paper follow. First, the Gulf of Alaska has 3,128 fitness rows in that fold, 0.8 % of the fold's rows, yet as one of five regions in a plain mean it carries 20 % of the fold fitness, and within those rows a hundred swath-edge samples set the sign: the fitness has been dominated by a data-quality corner, not by a physics failure of latitude extrapolation. Second, the earlier conclusion stands in a weaker form: the mid-latitude network does over-predict at the edge of the swath on an unseen subpolar coast, and the right behaviour there is to trust the altimetry less, which the steer asked for in general terms and the search located precisely. Region row counts per fold (fitness rows): US-to-Europe Biscay 125,294, Galicia 330,594, western Mediterranean 225,156, Ligurian 68,081, German Bight 5,731, Norway 103,217; Europe-to-US (stride 6) uswc 420,160, usegc 381,282, Gulf of Alaska 522, Great Lakes 51, Puerto Rico 39,555, Hawaii 7,862; mid-latitude-to-edge Puerto Rico 237,330, Hawaii 47,168, Gulf of Alaska 3,128, Great Lakes 302, Norway 103,217, German Bight 5,731. The Great Lakes fall under the harness's minimum-row threshold and never enter the per-region mean, which is why they are absent from every table above.

### 11:45 First steered candidate is the new best, 0.137 from 0.083: the swath-coverage gate; what it means and how to report it

`gen008_03` scored fitness 0.137 (US-to-Europe 0.232, Europe-to-US 0.251, mid-latitude-to-edge -0.073), the largest single step of the run, with one change: every SWOT-derived term is multiplied by a smooth per-row gate on the number of valid cells in the 9x9 stencil, so where the swath barely covers the window the prediction falls back to the wind terms. Per region in the edge fold: Gulf of Alaska -1.02/-0.72 (from -1.41/-1.54), Hawaii 0.30/0.15, Norway 0.37/0.03 (v positive for the first time in the run), Puerto Rico 0.09/0.06, German Bight -0.08/0.09.

Why this counts as skill and not as a scoring trick (David: "So big win"): every fold improved, including the two in which the Gulf of Alaska plays no part. US-to-Europe moved from 0.20 to 0.23 after five generations flat, because swath edges exist on every coast; wherever the window is mostly empty the earlier networks treated one or two edge cells of geostrophic velocity as a full field, and the gate tells them to trust the altimetry in proportion to how much of it is there. That is a robustness property an operational model should have had from the start, and it should help in-region skill as well, which the final tests on cycles 017-058 will show.

How to report it in the paper (David: "Make a note of that"). The attribution must be stated as it happened. The search found the gate, and measured on its own that the Gulf of Alaska score rested on 108 rows with 1 to 28 valid cells of 81; but it looked there because a human read the per-region table, saw that one region of 3,128 rows carried a tenth of the fitness, and said so in the task text at 10:40. Fifteen candidates over four hours without that hint did not find it. This is a legitimate result for a human-in-the-loop evolutionary search, and arguably the more informative one: it shows what the proposer sees and does not see from the diagnostics it is given. It saw amplitude, flow regime and architecture, because those appear in the pooled diagnostics; it did not see that one small region had a sign problem on a handful of swath-edge rows, because nothing it was shown was broken out by region or by stencil coverage. Two design changes for the next run follow directly: a per-region floor on R² (or a pooled score per fold) so one unbounded negative cannot dominate a mean, and per-region, per-coverage diagnostics in the proposer's view so it can find such corners unaided. Candidates 0-32 of this run are the unsteered search, 33 onward the steered one; both numbers should appear in the paper's account of the run.

### 12:00 Future experiment recorded: an hourly-target evolve run (v3)

David: "In a future run of alphaevolve what if we predicted on EVERY hour and not just rolling mean?" then "Ok add that to future experiments." Recorded in the replication task list. Design as discussed: the target is the detided hourly current (the five-constituent least-squares fit of `scripts/hourly_targets.py`), not the raw current, because the tide is a deterministic function of time that no height snapshot can see and scoring against it would collapse R² for a reason unrelated to the satellite; a tide prediction could be admitted as an input later (harmonic constants are fitted to observations, so the observational-inputs rule allows it) but it would blur the comparison with the 25-hour work. Rows carry the 9x9 stencil, the lag in hours from the pass and a short ERA5 wind history, since the November hourly experiment showed wind history is what carries the hourly skill and that it decays to the baseline about a day from the pass; the search then decides how to use the lag, which is the architectural question (a response function of current to wind, and a decorrelation of the geostrophic field with distance from the pass). Fitness: per-region R² with a floor at -1 (the lesson of 10:40), scored at a few lags and averaged, so a program that keeps skill twelve hours from the pass is worth more than one slightly better at hour zero. Twenty-five rows per pass would make 125 million US training rows, so hours are subsampled (five to seven per pass across the window). Hourly targets exist for the US, European and Australian regions on the 3x3 tables and must be rebuilt against the 9x9 tables, a few hours of radar reprocessing and no downloads. Why: the hourly current is what search and rescue, spill tracking and navigation need, the 25-hour mean is the altimetry community's convenience; and it is a harder transfer test, because wind response is coast-specific, so it asks whether the network learns a physical wind response or a local one. Run it after the v2 winner has passed the final tests, seeded with that winner.

### 15:55 The linear control on the same folds scores -0.10; the network's 0.137 is a real margin, and the Gulf of Alaska breaks the linear model too

David: "So how good of a number is this." The missing reference was the four-coefficient linear control (centre-cell geostrophic u, v and ERA5 wind u, v, least squares with intercept, the model that beat the champion on transfer in Phase 1b) scored exactly as the search is scored: fitted on each fold's training rows, per-region mean of (R²u + R²v)/2 on the fold's held-out regions, mean over folds. `scripts/evolve_linear_control.py` (streams the 13 GB tables column by column so it could run beside the search) gives fitness -0.103: US-to-Europe 0.187, Europe-to-US 0.106, mid-latitude-to-edge -0.603. The network's best (`gen010_01`, 0.137) is therefore 0.24 above the control on the fitness, and above it on every fold: 0.231 against 0.187, 0.249 against 0.106, -0.069 against -0.603. Leaving the Gulf of Alaska out of both, the network averages about 0.20 and the control about 0.10, so the network has roughly twice the transferred skill of the linear model on the ordinary coasts. Per region the margin is concentrated where it should be: the linear model is still harmful on Puerto Rico (-0.11/-0.51 against the network's 0.12/0.16), near zero on Hawaii v (-0.02 against 0.16) and Norway v (-0.21 against 0.02), and weaker on Biscay (0.24/0.14 against 0.30/0.23); it ties or edges the network on Galicia u (0.50 both), usegc v (0.43 against 0.37) and Norway u (0.44 against 0.37). Two readings for the paper. First, the linear control collapses on the Gulf of Alaska as well (-1.51/-4.55, worse than any network), which confirms the morning's diagnosis that the swath-edge rows there corrupt the geostrophic input itself rather than exposing a network failure; any model that trusts the centre-cell velocity on those rows fails, and the gate the search found is the right kind of fix for both. Second, the comparison settles the question Phase 1b opened: with the static inputs removed and the search run against transfer, the network is no longer the model that loses to four coefficients on an unseen coast; it is ahead on the mean, on every fold, and most on the coasts where the linear model is useless. Result file `experiments/evolve/evolve_transfer_v2/linear_control.json`.

### 16:35

Hourly status (David's standing request). 47 candidates scored, none failed. New best gen011_03 at fitness 0.148 (us_to_eu 0.251, eu_to_us 0.249, mid_to_edge -0.056), child of gen010_01. Its own diagnosis, measured on the parent's saved predictions, is the most useful statement of the run so far: the C4-equivariant CNN explains under 1 % of the prediction variance, so the champion is effectively four linear gains on 18 km mean geostrophy and wind, gated by swath coverage. The per-region best geostrophic gain rises with latitude (Puerto Rico 0.18, Hawaii 0.34, mid-latitude Europe 0.40-0.52, Norway 0.73), which is what regression dilution predicts when altimetric velocity noise grows as 1/f, so the candidate turns the latitude attenuation w = f^2/(f^2 + f0^2) from an option the validation search kept rejecting into a prior (f0 = 25 deg unless another value beats it by a tolerance). It also showed that the remaining Gulf of Alaska deficit on the 108 scored rows is an unpredicted regional mean (R2 0.05/0.41 once the mean error is removed), which amplitude shrinkage cannot fix. gen012_01 (0.147) grafted the same change into the gen011_02 lineage, so the gain reproduces. Pace since the 11:01 restart is about 19 min per candidate; 53 remain, so the run ends around Thursday 09:00. C: 2.1 TB free, 43 GB RAM free, Z: still unplugged.

### 17:35

Hourly status. 49 scored, none failed. New best gen012_02 at 0.153 (us_to_eu 0.257, eu_to_us 0.252, mid_to_edge -0.051). One change: the mean-current vector (ugos minus ugosa, the (g/f) gradient of the mean dynamic topography) now receives the same latitude attenuation w(f) = f^2/(f^2 + f0^2) as the anomaly geostrophy, because it has the same 1/f noise amplification and its per-region best gain ran from 0.4-0.6 on the US coasts to 1.6-2.2 in Norway, Hawaii and the German Bight. Norway v rose to 0.17-0.19. The candidate also closed the Gulf of Alaska question: its 108 scored rows have an observed mean of (-0.07, +0.15) m/s that no input carries (stencil geostrophy points the other way, v = -0.19 m/s; the MDT mean current is 0.02 m/s), so the remaining -1.03/-0.72 there is a floor for any model built on these inputs. The wildcard gen012_03 (gradient-boosted trees in a wind-aligned frame, replacing the CNN) scored 0.150, within noise of the linear champion, which supports the 16:35 reading that the problem is now about gains and priors rather than architecture. Pace 19-20 min per candidate; 51 remain; run ends around Thursday 10:00. C: 2.1 TB free, 37 GB RAM free, Z: unplugged.

### 18:35

Hourly status. 53 scored, none failed, best unchanged at gen012_02 (0.153). Generation 13 was a plateau that is informative in itself: gen013_00 added the gradient-boosted trees as a second residual expert beside the CNN and scored 0.152, gen013_01 gave the wind gain an Ekman 1/sqrt(|f|) latitude scaling and also scored 0.152, the wildcard gen013_02 (gated mixture of complex-gain experts, inside the linear family) scored 0.147, and gen013_03 scored 0.138. The proposer itself now writes that every gain since generation 10 came from the closed-form linear backbone and that the nonlinear parts add nothing measurable, which is the Phase 1b "four coefficients" conclusion rediscovered from the other side. The Ekman scaling not helping is a small negative result worth keeping: the wind gain fitted at 32-48 N does not need to grow at 19 N, or the tropical radar rows are too few and noisy to show it. Remaining lever on the table is Norway (in-region oracle 0.50 against 0.26 transferred). Pace steady at about 19 min per candidate; 47 remain; run ends around Thursday 09:30. C: 2.1 TB free, 43 GB RAM free, Z: unplugged.

### 19:35

Hourly status. 55 scored, none failed, best unchanged at gen012_02 (0.153). Slow hour: gen014_00 (gen012_02 linear stage grafted under the flow-aligned kernel network) 0.148 and the wildcard gen014_01 (scalar-gated vector attention over the 81 cells) 0.144; gen014_02 was proposed at 19:06, finished its us_to_eu fold at 19:17 and is training the other two folds now (python at 16.8 GB resident), so nothing is stuck, but two candidates per hour instead of three. Two more architectures tried and beaten by the plain linear backbone, consistent with the 18:35 reading. 45 remain; at 20-25 min each the run ends between Thursday 11:00 and 14:00. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

### 20:35

Hourly status. 59 scored, first failure of the run (gen015_01 exceeded the 720 s wall-clock on us_to_eu; a coverage-dependent gain idea, the harness recorded it and moved on). New best gen014_03 at 0.160 (us_to_eu 0.266, eu_to_us 0.258, mid_to_edge -0.044), reached in two steps: gen014_02 (0.159) found that the in-region oracle gain on geostrophic anomaly is stable (0.47-0.90) but weak currents want a larger gain than strong ones, so gen014_03 grafted only that part: every SWOT-derived row vector x gains a companion x (|x|^2 + e^2)^(-1/4), e = 0.1 m/s, a direction-preserving, rotation-equivariant square-root compression that lets the closed-form model give weak currents more gain than strong ones. The biggest movers are Norway v (0.19 to 0.29 in both folds) and usegc v (0.43 to 0.52). The wildcard gen015_00 (rotation-equivariant gated mixture of complex gains) scored 0.153, again below the linear backbone. The physical reading for the paper: the altimetric velocity is overconfident when it is large (a strong geostrophic estimate over a shelf is partly noise and partly ageostrophic), so a concave amplitude response transfers better than a fixed gain. 41 remain at about 20 min each; run ends around Thursday 10:30. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

### 21:35

Hourly status. 64 scored, 3 failed, best unchanged at gen014_03 (0.160). All three failures are the same idea: an Ekman latitude scaling of the wind gain (V0 proportional to W / sqrt(sin|lat|), a seventh row vector), proposed three times (gen015_01, gen015_02, gen016_01) and three times over the 720 s per-fold wall clock on us_to_eu. The proposer reads the steer's latitude language and keeps reaching for the wind term, while the one Ekman variant that did finish (gen013_01) gained nothing, so this is a wasted lineage; the search has no memory of timeouts as negative results, which is a harness lesson for the next run (record timeouts in the proposer's context as "too slow" rather than letting them vanish). Scored this hour: gen015_03 (wildcard: transductive domain-conditioned gains in latitude x MDT bins) 0.106, a clear loss that confirms per-domain gains do not transfer; gen016_00 (cross-validated latitude-extrapolation shrink on the final prediction) 0.152; gen016_02 (wildcard: rotation-invariant attention pooling over the 81 cells as a learned smoothing kernel replacing the 18 km box mean) 0.155, the strongest architectural alternative so far but still below the backbone. 36 remain; at about 20 min each the run ends around Thursday 09:30. C: 2.1 TB free, 36 GB RAM free, Z: unplugged.

### 22:35

Hourly status. 68 scored, 3 failed, best unchanged at gen014_03 (0.160) for the fourth hour. Four finished candidates, none above 0.153: gen016_03 (support gate grafted into the cell-kernel lineage) 0.117, gen017_00 (amplitude at high latitude; its diagnostics confirm Norway is under-predicted in amplitude, prediction standard deviation 0.10 m/s against 0.21 for the target) 0.150, the wildcard gen017_01 (multiplicative polar head, a learned speed gain and turning angle on the SWOT and wind parts) 0.152, and gen017_02 (context-conditioned complex gains in the attention lineage) 0.152. The plateau is now the same shape as the one before the steer: four lineages converge on 0.15 to 0.16 with the linear backbone doing the work, and the proposer's own diagnostics keep naming Norway amplitude and the Gulf of Alaska regional mean as the remaining gaps, neither of which the inputs can close. 32 remain, run ends around Thursday 09:00. No second steer planned: the current best already holds the paper's result, and the rest of the budget is a fair test of whether unsteered search finds more. C: 2.1 TB free, 27 GB RAM free, Z: unplugged.

### 23:40

Hourly status. 73 scored, 6 failed, best unchanged at gen014_03 (0.160) for the fifth hour. The failure count doubled this hour and every failure is still the same idea: an Ekman 1/sqrt(f) latitude scaling of the wind gain, proposed for the sixth time (gen015_01, 015_02, 016_01, 017_03, 018_01, 018_02), always as a child of gen014_02 or gen014_03, always over the 720 s per-fold wall clock on us_to_eu. The proposer can see the earlier timeouts (gen018_02's note says "which gen017_03 and gen018_01 tried and timed out on" and promises a version "nearly free in wall clock") and still loses the candidate, because the cause is not the idea: gen014_03 itself takes 1634 s over three folds, so its largest fold already sits near 600 s of the 720 s limit, and only the network part of the candidate watches a deadline. The closed-form stage (band-robust fit, 200 coordinate-descent sweeps of the per-vector shrinkage, leave-one-latitude-block-out f0 search) has no clock, and a seventh row vector pushes it over. Children of the same parents that did not touch the closed-form stage (gen016_02 at 385 s, gen017_01 at 420 s) finished. The two finished candidates of the hour were wildcards, both closed-form committees over latitude blocks (gen018_00 steerable-moment dictionary plus jackknife committee 0.124, gen018_03 disagreement-shrunk committee 0.125), both well below the backbone. Six of the hundred-candidate budget are now spent on one untestable idea; 27 remain, and at the current rate perhaps four or five more will go the same way. A second steer (tell the proposer the lineage is at the wall clock and that any closed-form addition must be paid for by cutting sweeps or epochs, and that the Ekman wind scaling is closed) would need a chain restart, costs the candidate in flight, and would be a second human intervention to attribute in the paper, so it waits for David's word rather than being applied overnight. Run ends around Thursday 09:00 either way. C: 2.1 TB free, 38 GB RAM free, Z: unplugged.


## 2026-12-01 — Phase 3 result: the environment columns do not recover transfer; a four-coefficient linear model transfers better than the network

### 06:05 Phase 3 scored

Overnight continuation of David's "ok, let's include those three data sources that you mentioned. i'm curious to see the results." The FES2014 current tarballs landed at 01:24 (0.1 MB/s per connection, two in parallel), the seven environment columns were built for all 19 regions in two minutes (01:31-01:33), and the seven trainings ran 01:35-05:07 with early stopping (15-40 min each, under the 54 min budget). Scoring failed twice on things unrelated to the experiment and was fixed in place: pandas 3.1.1 in the rebuilt environment returns a read-only array from `DataFrame.to_numpy`, which `cell_climatology` in `scripts/baselines_eval.py` writes into (`copy=True` added), and the scorer's variant scan picked up the hourly experiment's folders (`hourly_*`, different row sets, no `variant` key), which it now skips. Scoring and figures ran 05:14-05:53 (`SWOT_L3/science/phase3_score_2026-12-01.log`). Results in `experiments/holdout/results.{json,md}`, figure `docs/figures/holdout/transfer_p3.{png,svg}`. One seed (42) for the `+p3` variants; the per-pass block bootstrap gives R² confidence intervals of about ±0.05 on the two big regions.

The leave-one-region-out (LORO) table, R² for u/v on the held-out region's test rows (cycles 017-058):

| held out | champion, other US regions | same + environment | linear, fitted on other US regions | champion, own region in training | in-region linear |
|---|---|---|---|---|---|
| uswc | -0.36 / +0.01 | -0.25 / +0.13 | -0.03 / +0.35 | +0.29 / +0.41 | +0.26 / +0.38 |
| usegc | -0.43 / +0.35 | +0.08 / +0.35 | +0.15 / +0.35 | +0.46 / +0.53 | +0.36 / +0.48 |
| prvi | +0.12 / +0.00 | +0.09 / +0.06 | -0.04 / -0.17 | +0.18 / +0.07 | +0.13 / +0.07 |
| ushi | -0.01 / +0.03 | +0.05 / -0.20 | +0.16 / -0.20 | +0.20 / +0.06 | +0.17 / -0.01 |

Three readings. First, the environment columns help the held-out skill but do not recover it: the largest move is usegc u, -0.43 to +0.08 (well outside the interval), uswc moves by about 0.1 in both components, and prvi and ushi move within noise. Held-out skill with the environment stays near zero against 0.3-0.5 in-region, so the answer to the question the experiment asked ("does the model fail across coasts because it lacks a physical description of the coast?") is mostly no. Second, and this is the finding that was not expected: the linear control, calibrated geostrophy plus a linear wind regression fitted on the other US regions, transfers better than the network in every case where there is skill to transfer (uswc -0.03/+0.35 against -0.25/+0.13 for the network with the environment; usegc +0.15/+0.35 against +0.08/+0.35). A model with four coefficients per component cannot memorise a coast, and it carries about half the in-region linear skill to a coast it never saw, while the network with or without the environment carries none or less than none. That locates the transfer failure in the network, not in the inputs: the champion learns local statistics that do not move, and adding columns that describe the coast reduces the damage without changing the behaviour. Third, the in-region linear model captures most of the in-region champion skill (uswc 0.26/0.38 against 0.29/0.41; usegc 0.36/0.48 against 0.46/0.53), so what the network adds within a region is a few hundredths of R², and that increment is the part that does not transfer.

The other cells of the experiment are consistent. Within a region the environment adds nothing (us_y1+p3 equals us_y1 to two decimals on all four regions), as expected when the network already knows where it is from the mean dynamic topography and the stencil pattern. Trained on the other two continents and applied to the US, the environment moves uswc u from -1.50 to -0.48 and leaves usegc at zero, no recovery. Trained on all 19 regions, the environment columns raise several European and Australian regions by 0.03-0.06 (galicia, wmed, au_rot, au_sag), which is the within-training identification effect the plan said not to count. One data flaw, no effect on the result: the Great Lakes region (glna, 626 rows) gets zero depth, zero coast distance and no mixed layer, because GEBCO lake floors sit above sea level and Argo has no lake floats.

What this means for the paper. The LORO section now has three bars per region instead of two, and the third bar changes the story from "the model does not transfer" to "the model does not transfer, the information to transfer is only partly in the coast's physical description, and a linear model transfers better than the network". The experiment that follows from that is the hedge David and I discussed on 2026-11-30: strip the location-identifying inputs (the mean dynamic topography column, possibly the stencil) and train the network on the inputs the linear model uses plus the environment, to see whether a network forced to be location-agnostic transfers as well as the linear control or better. Four LORO trainings, about 2.5 h on the GPU. Not launched; David's call.

### 11:47 Hedge launched: the location-agnostic network

David, after the Phase 3 result and an explanation of what the hedge tests: "Yes let's do the hedge. I still dont really get mdt tho" (the mean dynamic topography explanation went into the conversation; the short form is below). He also asked "Should i rerun alphaevolve?"; the answer was not yet: the evolve loop optimised in-region skill on one coast, which the linear control now shows is mostly four coefficients, and a rerun only makes sense with a leave-one-region-out fitness and a final test on the other continents, which is worth doing only if the hedge shows the network has transferable headroom above the linear model.

The hedge removes the inputs that let the network identify a cell. The mean dynamic topography is a fixed map, the same value at a cell on every pass, so its nine stencil values are a fingerprint of the location; the difference between the total geostrophic velocity (ugos, vgos) and the anomaly velocity (ugosa, vgosa) is the mean geostrophic current, also fixed per cell, so the pair leaks the same map. `--noloc` in `scripts/holdout_eval.py` zeroes all 27 stencil columns of mdt, ugosa_filtered and vgosa_filtered in the frozen data (zeros, not NaN, so the candidate's missingness channel is untouched; the standardiser maps a constant column to zero; the feature-engineering layout stays at eight features so the flow-regime block still computes from ugos, vgos and the wind), keeps the total geostrophic velocity, the sea level anomaly, the wind, the stencil and the seven environment columns, and names the folder `<variant>+p3~noloc`. Verified on the first build: mdt and anomaly blocks all zero, ssha block intact, 79 columns. Five trainings (us_wo_uswc, us_wo_usegc, us_wo_prvi, us_wo_ushi, us_y1; seed 42) then `--score --figures`; chain `SWOT_L3/science/hedge_noloc_2026-12-01.sh`, log `.log`, about three hours. `fig_transfer_p3` gains two bars (in-region and leave-one-region-out with the location inputs zeroed).

What the result will say. If the location-agnostic network reaches or beats the linear control fitted on the other US regions (uswc -0.03/+0.35, usegc +0.15/+0.35), the network's nonlinearity carries across coasts once memorising is closed off, and a transfer-objective evolve run has something to find. If it equals the linear control, the transferable relation on these inputs is linear and the paper says so with this ablation as the proof. If it falls below, the network overfits without location too, which points at capacity and regularisation. The drop in the in-region score of `us_y1+p3~noloc` against `us_y1+p3` (0.29/0.40 uswc, 0.46/0.52 usegc) measures how much of the champion's in-region skill was location memory.

### 15:10 Hedge scored: zeroing the location inputs leaves in-region skill untouched; held-out skill moves both ways; control without the environment columns launched

Chain finished 15:03 (five trainings of 19-34 min, rescore, figure). R² u/v, seed 42:

| held out | LORO + environment | same, location inputs zeroed | linear, fitted on other US | in-region + environment | same, location inputs zeroed |
|---|---|---|---|---|---|
| uswc | -0.25 / +0.13 | -1.46 / -0.11 | -0.03 / +0.35 | +0.29 / +0.40 | +0.28 / +0.40 |
| usegc | +0.08 / +0.35 | +0.20 / +0.34 | +0.15 / +0.35 | +0.46 / +0.52 | +0.45 / +0.51 |
| prvi | +0.09 / +0.06 | +0.06 / -0.29 | -0.04 / -0.17 | +0.18 / +0.09 | +0.17 / +0.09 |
| ushi | +0.05 / -0.20 | +0.12 / -0.13 | +0.16 / -0.20 | +0.20 / +0.11 | +0.17 / +0.03 |

The prediction written at 11:47, that in-region skill would fall once the mean dynamic topography fingerprint was removed, was wrong: the in-region scores are unchanged to within 0.01 on the two big regions. Either the champion's in-region skill was never a lookup on the mean dynamic topography, or the lookup moved to the seven environment columns, which are also static per cell and identify it nearly as well. The held-out numbers point to the second: with the location inputs zeroed, the east coast improves (u +0.08 to +0.20, now above the linear control's +0.15; v unchanged) while the west coast collapses (u -0.25 to -1.46). The west coast is the one region whose environment is outside the training range, deep water (median depth 1.7 km, coast 64 km) against the shelf regions it was trained on (usegc median depth 62 m), so a network that has started to key on depth and coast distance extrapolates off the end of its table there. Puerto Rico and Hawaii lose on v and gain a little on u, within noise for their size. Single seed throughout; the usegc u gain is outside the ±0.05 interval, the rest is not.

The control that separates the two readings is the same zeroing without the environment columns: the network then sees only the sea level anomaly, the total geostrophic velocity and the wind, each in its stencil, and has no static input at all. Launched 15:10 (`SWOT_L3/science/hedge_noloc_b_2026-12-01.sh`, folders `<variant>~noloc`, champion candidate since there is no feature set), five trainings and a rescore, about three hours. If in-region skill holds even then, the champion's skill is the physics plus whatever the sea level anomaly stencil carries, and the memorisation story is wrong. If it falls, the environment columns were the new key, and the Phase 3 "partial recovery" is partly that key working inside the training distribution.

### 18:35 Control scored: a network with no static inputs transfers to an unseen US coast as well as the linear control or better, and loses 0.02-0.04 R² in-region

Chain finished 18:23 (five trainings of 32-34 min, rescore 17:36-18:23). The control is the `--noloc` zeroing without the environment columns: the network sees the sea level anomaly, the total geostrophic velocity and the wind in their 3x3 stencils and nothing that is fixed per cell. R² u/v, seed 42, test cycles 017-058 of the named region:

| held out | champion (own region trained) | same, location inputs zeroed | in-region linear | LORO | LORO, location inputs zeroed | LORO + environment, zeroed | linear, fitted on other US |
|---|---|---|---|---|---|---|---|
| uswc | +0.29 / +0.41 | +0.25 / +0.39 | +0.26 / +0.38 | -0.36 / +0.01 | -0.03 / +0.28 | -1.46 / -0.11 | -0.03 / +0.35 |
| usegc | +0.46 / +0.53 | +0.43 / +0.51 | +0.36 / +0.48 | -0.43 / +0.35 | +0.25 / +0.36 | +0.20 / +0.34 | +0.15 / +0.35 |
| prvi | +0.18 / +0.07 | +0.11 / +0.05 | +0.13 / +0.07 | +0.12 / +0.00 | +0.08 / -0.02 | +0.06 / -0.29 | -0.04 / -0.17 |
| ushi | +0.20 / +0.06 | +0.18 / -0.12 | +0.17 / -0.01 | -0.01 / +0.03 | +0.17 / -0.17 | +0.12 / -0.13 | +0.16 / -0.20 |

Two answers. First, the question the control was launched to settle: in-region skill holds without any static input. The pooled US network with the location inputs zeroed is 0.02-0.04 below the champion on the two big regions (uswc 0.25/0.39 against 0.29/0.41, usegc 0.43/0.51 against 0.46/0.53) and still above the in-region linear model on the east coast (0.36/0.48). So the champion's in-region skill was never a lookup on the cell's identity, with or without the environment columns; the static inputs are worth a few hundredths of R² within a region, which is the increment that failed to transfer. The 15:10 reading, that the lookup had moved to the environment columns, is not supported: zeroing the location inputs costs the same 0.02-0.04 with or without them.

Second, the result that was not expected and matters more: the leave-one-region-out collapse was caused by the static inputs, and removing them recovers transfer. The west coast goes from -0.36/+0.01 to -0.03/+0.28, which equals the linear control on u (-0.03) and is 0.07 below it on v; the east coast goes from -0.43/+0.35 to +0.25/+0.36, which is 0.10 above the linear control on u (+0.15) and is the best transfer number the project has produced; Puerto Rico and Hawaii end at or above the linear control. The environment columns on top of this hurt the west coast (-1.46 on u) because they put it outside the training distribution (deep water against shelf), and they add nothing on the east coast once the location inputs are gone (+0.20 against +0.25). The mechanism is therefore extrapolation, not memorisation in the usual sense: on a coast it has not seen, the network receives mean dynamic topography and mean-current values it never trained on, and whatever it learned to do with those values is wrong there. Take them away and the network falls back on the relation between the sea level anomaly, the geostrophic velocity, the wind and the radar current, which is the same relation the linear control fits and which does carry across coasts.

What this does to the paper. The spine becomes: SWOT geostrophy against radar is a weak but real predictor (in-region linear 0.26-0.36 on u); a network adds a few hundredths within a region; the network's gain fails on an unseen coast, and ablations locate the failure in the static per-cell inputs, not in the learner's capacity and not in the absence of a physical description of the coast; a network trained without static inputs transfers to an unseen US coast as well as a four-coefficient linear model or better, with an in-region cost of 0.02-0.04. The 11:47 note said that if the location-agnostic network reaches or beats the linear control, a transfer-objective evolve run has something to find; the control reaches it on uswc and beats it on usegc, so that condition is now met for the no-environment variant. Single seed throughout; the usegc u gain over the linear control (+0.10) is at the edge of the ±0.05 interval and needs a second seed before it is claimed. Figure `docs/figures/holdout/transfer_p3.{png,svg}` regenerated with two more bars (`fig_transfer_p3` in `scripts/holdout_eval.py`: `champion_us_y1~noloc`, `loro~noloc`); folders `experiments/holdout/<variant>~noloc`, mirrored to Z: after this entry. Next, pending David: seed 43 on `us_wo_uswc_y1~noloc`, `us_wo_usegc_y1~noloc`, `us_y1~noloc` (about 1.7 h), then the two-continent and 18-region versions of the same zeroing (`not_us_y1~noloc`, `all_wo_<rid>~noloc`), which test whether the recovered transfer survives the ocean-basin change that the original cross-continent test failed.

### 22:35 Transfer figure split in two

David on the twelve-bar `transfer_p3`: "yes it's hard to read and unaesthetic". Two figures added to `scripts/holdout_eval.py` (`fig_transfer_noloc`, `fig_transfer_env`; `transfer_p3` kept as the complete-table check figure), both horizontal dot plots with R² on the x axis clipped at -0.6 (clipped values drawn as a hollow triangle at the edge with the number). `transfer_noloc` is the paper's transfer figure: two rows per US region, trained here and held out, a dumbbell from the champion with all inputs to the same recipe with the static per-cell inputs zeroed, and a grey tick for the linear control fitted on the same rows, so the in-region cost and the held-out recovery read as the length and direction of the dumbbell against the tick. `transfer_env` asks the environment question alone on the held-out rows: network, network plus environment, network plus environment with the static inputs zeroed, linear control. Colours Okabe-Ito, single axis, no bars.

### 23:13 Transfer-objective AlphaEvolve run launched

David: "i want to dedicate resources to rerunning alpha evolve", then "so whats the optimization goal of alphaevolve here". The condition set at 11:47 (the location-agnostic network reaches or beats the linear control on an unseen coast) was met by the 18:23 control, so the search now has a transferable objective to climb. Design: each candidate trains on the six US regions, cycles 001-016, with the static per-cell inputs zeroed (same columns as `--noloc`), and is scored on the six European regions over the same cycles, coasts it never trained on; fitness is the mean over regions of the per-region mean of R² for u and v (`per_region_buffered` with a zero buffer, since the held-out rows are separated in space, not time). The previous run optimised in-region skill on the training coast, which rewarded local statistics; this one cannot. Generation zero is the current champion (`gen031_00`), so the search starts from the network that already matches the linear control. Final tests are kept out of the search: the Australian regions (a different basin never seen during selection) and the US leave-one-region-out folds, both on cycles 017-058 through `holdout_eval.py` once a winner exists; Europe on 017-058 is then the time-transfer test of the evolved recipe.

Mechanics: `scripts/evolve_transfer_data.py` freezes `experiments/evolve/evolve_transfer_v1/data.npz` (5,096,574 train rows, 858,073 fitness rows, 72 inputs, zeroed block verified all zero) with a `task` paragraph in `data_meta.json` that the mutator prompt shows the proposer. `scripts/evolve.py` gains `--seed-candidate` (threaded through `EvolveSettings.seed_candidate` to the loop's generation zero). Run: `--mutator claude-cli` (subscription, no API cost), 25 generations × 4 children, 45 min per candidate, chain `SWOT_L3/science/evolve_transfer_2026-12-01.sh`, log `.log`, markers EVOLVE START/DONE/FAILED; about two days on the GPU; resumable by re-running the script. Launched 23:13; the dense radar re-render (CPU) continues alongside.

## 2026-11-30 — Pipeline back on C:; records extended; the disk event's last zeroed files found

### 02:20 Copy finished: 720 GB on C:, nothing failed; what the five and a half hours taught about the external drive

`CHAIN DONE` at 02:18, 5 h 31 min after launch. Per robocopy summary: `experiments` 491 GB copied (22 GB already present), 1,964 files; radar archive 139 GB copied (87 GB already present), 1.17 M files; `cache` 0.3 GB; `archive` 29.4 GB; `SWOT_L3` 6.7 GB; movies 3.2 GB. Zero failed, zero mismatched in every log. C: went from 3,185 GB free to 2,465 GB. `experiments/holdout`, every `swot_cycles/`, `SWOT_L3/science/` and the chain scripts in it are now ordinary folders on C:.

The slow part was the external drive, not the SSD: Z: never read faster than 41 MB/s whether sixteen threads streamed multi-gigabyte pickles or two threads walked hourly netCDF files (where it fell to 14 MB/s, latency bound), and the restart at 32 threads only brought the small-file phase back to the same ceiling. 40 MB/s is the practical ceiling of a USB 2.0 link, so the WD Elements is probably on a USB 2.0 port or hub; worth moving to a USB 3 port before the next large mirror back to Z:. Two in-flight partial files from the stopped two-thread run were deleted before the restart because robocopy stamps a partial with the current time and `/XO` would then have kept it over the Z: original. Chain scripts and logs: `archive/logs_z_to_c_2026-11-29/run_chain{,2,3}.ps1`, `chain{,2,3}.log`, one robocopy log per folder.

Next: timed rescore of the six-network hourly set from C: as the smoke test, then `hourly_queue5.sh` resumes (EU score, AU trainings and score), then the record extension (new SWOT cycles, radar months, ERA5) as David asked at 23:50: "when copying is all done, you will continue where we left off in assembling HFR targets and colocating SWOT, as well as any other data pipeline tasks."

### 02:30 Record extension launched: SWOT cycle 059, US radar Sep-Oct 2026, IMOS check; ERA5 waits for approval

David at 23:50: "when copying is all done, you will continue where we left off in assembling HFR targets and colocating SWOT, as well as any other data pipeline tasks." Where the records stood on disk after the copy: SWOT L3 through cycle 058 (ends 31 August 2026); US 6 km radar through 31 August 2026 (`fetch_hfrnet.py` plan: NCEI now holds June 2006 to October 2026, so uswc and usegc have September and October to fetch, plus old gap months for gak, glna, prvi and ushi); European node through 31 October 2026 (November is still being written, left for later); IMOS Australia through 30 June 2026 (au_sag through March); ERA5 winds through 31 August 2026 in every region's pickle. AVISO's forward folder lists one new cycle, `cycle_059` (1-21 September 2026); the reprocessed folder is unchanged.

Launched, all free HTTP/SFTP, all resumable, logs in `SWOT_L3/science/`: `fetch_hfrnet.py --go` in two region streams (`fetch_hfrnet_{A,B}_2026-11-30.log`); `fetch_hfr_imos.py --start 2026-04-01 --end 2026-11-29` for the seven sites (`fetch_hfr_imos_ext_2026-11-30.log`; the first site reports nothing new through October, so IMOS may simply not have published past June); two AVISO download workers for cycle 059 (`--phase download --cycles 059`, manifest tags `_ext13` US and `_ext14` EU/AU, 107 and 77 passes, about 65 s per granule, `download_ext13_us.log`, `download_ext14_euau.log`). Still to run once these land: `hfr_convert_networks.py` for any new IMOS months, `build_science_colocations.py --phase pkl --cycles 001-059` per region, `build_hfr_multires.py` to append the 25-h targets, `hourly_targets.py` for the hourly ones, and the animation refresh. ERA5 for September-October 2026 comes from the NCAR mirror on S3 (`s3://nsf-ncar-era5`, anonymous Open Data bucket, no egress billed to us, about 2 min per month per region, 19 regions x 2 months); not launched, the S3 rule wants David's approval even at $0.

### 02:35 Smoke test passed from C:; hourly chain resumed

`hourly_eval.py --regions us6 --score` ran end to end from the copied folders in 741 s with no junction anywhere (uswc, usegc, prvi, ushi scored; gak and glna skipped for too few rows as before) and wrote a `hourly_results_us6.md` identical, number for number, to the copy on Z:. Most of those twelve minutes are the block bootstrap, not the disk, so this is a correctness check more than a speed one; the load phases of the chains are where the NVMe will show. `hourly_queue5.sh` relaunched 02:32: the seven EU trainings are skipped as already done, so it goes straight to the EU score, then the seven AU trainings and the AU score (`SWOT_L3/science/hourly_queue5.log`, `QUEUE5 DONE` at the end).

### 02:50 Chain died twice: a skipped region in the daily comparison, and a rebuilt conda environment whose scipy crashes in LAPACK

`hourly_queue5.sh` reported `QUEUE5 DONE` at 02:40, eight minutes after launch, with every AU training and both daily comparisons failed. Two separate causes.

First, the EU score step scored and drew every region, then `--daily` raised `KeyError: 'eu_gbight'`: `daily_from_hourly` looks each region up in the variants' `test_spans`, and the regions skipped at build time (no detided rows: `eu_gbight`, `au_cof`) are not there. One guard added in `scripts/hourly_eval.py`: a region absent from the daily reference's or any variant's `test_spans` is logged and skipped in the daily comparison, as the scorer already does.

Second, every AU training "died without meta (exit 3228369023)" fourteen seconds after launch, the child printing nothing. Run by hand with the fault handler: `Windows fatal exception: code 0xc06d007f` (a delay-loaded DLL procedure not found) inside `scipy.linalg.solve`, reached from the candidate's ridge fit; a bare `scipy.linalg.solve` on a 4x4 matrix crashes the same way in any import order, so this was the environment, not the data. The conda environments were recreated on 29 November at 19:10 after the disk swap (every env folder under `anaconda3\envs` is dated that evening), and `swotopentoolkit` came back with conda-forge `scipy 1.18.1` built against `liblapack 3.11.0 / mkl 2026.2.1` plus a pip `numpy 2.2.6`, while `requirements-lock.txt` pins `numpy 2.2.2`, `scipy 1.15.1`, `scikit-learn 1.6.1`; that conda-forge scipy build and the MKL shim do not agree on a LAPACK entry point. Fix: `pip install --no-deps --force-reinstall numpy==2.2.2 scipy==1.15.1 scikit-learn==1.6.1` (the pip wheels carry their own OpenBLAS, so they do not depend on the conda BLAS shims); the solve, a `Ridge` fit and CUDA all verified afterwards. The lock file is unchanged because the environment is now back on it; the EU trainings of 17 November ran under the old environment and stand. `hourly_queue5.sh` relaunched 02:49: EU score and daily rerun (five minutes), then the seven AU trainings and the AU score.

### 03:20 The hourly experiment on the other continents: Europe reproduces the midlatitude result with a smaller margin over linear wind; Australia is too thin to read except Perth

`QUEUE5 DONE` 03:14. Tables `experiments/holdout/hourly_results_eu6.md`, `hourly_daily_eu6.md`, `hourly_results_au7.md`, `hourly_daily_au7.md`; figures `docs/figures/holdout/hourly_skill_offset_{eu6,au7}`, `hourly_tide_effect_{eu6,au7}`. The response figure is skipped for both sets because the perturbation rows are built for the two US regions only (`PERT_REGIONS`); extending it to a European region is a one-line change if the latitude rotation is wanted. Each continent's models were trained on that continent's year one (1.2 M rows in Europe, 0.4 M in Australia, against 7.1 M in the US), three seeds for `ow` and `ofsw`, seed spread ±0.01 in Europe and up to ±0.1 on the thin Australian networks.

**Europe (five scorable networks, 41-62°N; eu_gbight has no detided rows).** The offset-only model is flatter in Europe than on the US West Coast to begin with (eu_wmed 0.16-0.22 u, eu_biscay 0.15-0.21), and the wind lags lift it at every offset: eu_biscay 0.21-0.28 / 0.07-0.25 against 0.15-0.21 / -0.10-0.15 (v is poor there, as on the daily target), eu_galicia 0.23-0.30 / 0.15-0.27 against 0.15-0.25 / 0.10-0.20, eu_wmed 0.22-0.26 / 0.26-0.31 against 0.14-0.22 / 0.16-0.25, eu_tirlig 0.11-0.19 / 0.29-0.33 against 0.08-0.14 / 0.20-0.32, eu_norway 0.24-0.29 / 0.34-0.39 against 0.19-0.27 / 0.31-0.36. With the wind the curves are flat across ±12 h within about 0.03 (eu_galicia has a bump of 0.05 at the pass hour in u; eu_biscay and eu_tirlig rise slightly toward +12 h), so the "one pass is good for a day" reading holds at 41-62°N. The margin over the linear wind baseline (calibrated geostrophy plus instantaneous wind, five parameters) is smaller than in the US: 0.03-0.05 in eu_biscay, eu_galicia, eu_wmed and eu_norway and a tie in eu_tirlig, against 0.05-0.10 on uswc. f and season (`ofsw` against `ow`) add 0.00-0.03, inside what the seed ensemble gives. The daily comparison (`eu_y1` three-seed ensemble on the same base rows; block-bootstrap intervals over passes are in the JSON) is a gain in the point estimate in four of five networks, but every one of those gains sits inside overlapping intervals, the western Mediterranean the closest to apart (u 0.491 [0.430, 0.538] against 0.440 [0.387, 0.483]; eu_galicia u 0.536 [0.445, 0.607] against 0.484 [0.385, 0.554]; eu_biscay v 0.253 [0.111, 0.350] against 0.094 [-0.107, 0.248]): eu_biscay 0.434 / 0.253 against 0.371 / 0.094 (`avg9_ow`, 5,136 bases, the v gain is large because the daily champion has almost none), eu_galicia 0.536 / 0.509 against 0.484 / 0.487 (`avg9_ofsw`, 24,154 bases), eu_wmed 0.491 / 0.529 against 0.440 / 0.475 (`avg9_ow`, 24,185 bases), eu_tirlig 0.318 / 0.500 against 0.280 / 0.390 (`avg9_ofsw`, 4,332 bases), and a tie in eu_norway 0.518 / 0.564 against 0.510 / 0.591 (`avg9_ow`; `avg9_ofsw` 0.499 / 0.600). The Norway tie fits the inertial reading: at 60°N the inertial period is 13.9 h, so the 25-hour mean already averages two inertial cycles out of the daily target and the hourly route has less to add; at 41-45°N (17.5-18.5 h) it adds what it adds in the US. The single pass-hour prediction scored as a daily product is poor everywhere (eu_biscay `pass_hour_ow` 0.18 / -0.31), as it should be: an hourly current is not a daily mean.

**Australia (au_cof and au_newc have no detided rows; au_rot, au_sag, au_nwa and au_corl are thin).** Only au_turq (Turquoise Coast, 31°S, 474 k test rows, 33 passes) is readable: offset-only 0.14-0.24 / 0.00-0.11 decaying from the pass hour, wind lags 0.15-0.26 / 0.01-0.18 with the same decay (0.26 at the pass hour to 0.17-0.19 at ±12 h), the linear wind baseline 0.13-0.22 / 0.01-0.17, so the network is level with linear wind and the wind does not flatten the curve there; v is near zero for every model as it is on the daily target. Daily comparison on 4,510 bases: `avg9_ow` 0.381 / 0.355 against `au_y1` 0.334 / 0.349, a gain of 0.05 in u and a tie in v, the US pattern. The rest is noise with the wrong sign of evidence in places: au_rot (5 k test rows) swings between -0.4 and +0.6 across offsets with seed spreads of 0.1; au_sag (25 k rows) has a regional constant at -0.4 to -0.9, a distribution shift between the training year and the test years, and the linear wind baseline (0.5-0.64 u) beats every network there; au_nwa (20°S, 28 k rows) has negative u for every network while calibrated geostrophy alone explains 0.2-0.5 of v; au_corl (30°S, 144 k rows) is near zero for everything. The Australian hourly result is therefore: one midlatitude network behaves like the US ones, and the continent cannot support the experiment at 0.4 M training rows spread over sites with a few passes each. The daily table holds only au_turq because no other site has bases with all nine offsets.

What this changes: the midlatitude claim (flat ±12 h, hourly route at least ties the daily champion, wind history carries the gain) now rests on seven networks on two continents (uswc, usegc, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, au_turq) with eu_norway as the high-latitude tie and prvi/ushi as the low-latitude floor. The nonlinear margin over a five-parameter wind model is 0.03-0.05 in Europe, which keeps "linear is nearly enough" on the table as the honest summary of the European hourly result. Briefing updated (paragraph before "Caveats on the record"), replication table and memory updated. The European daily gains are consistent in sign across four networks but none clears its bootstrap interval on its own (the US West Coast gain did), so the European statement is "never loses, gains in the point estimate", not "beats"; au_turq's daily gain (u 0.381 [0.153, 0.520] against 0.334 [0.142, 0.443] on 33 passes) is likewise inside the interval. The European response figure is the one loose end.

### 03:45 Cycle calendar corrected: 058 was still in progress when fetched, 059 is in progress now; refill launched

The EU/AU worker finished cycle 059 at 03:39 with 57 granules, 20 short of the 77 passes it expected, and the granule names explained why: cycle 059 runs from 12 November to 3 December 2026, not 1 to 21 September as assumed from the holdout tables (those end on 31 August because of the ERA5 record, not the SWOT record). Counting granules per cycle folder: cycle 058 (23 October to 12 November) is incomplete on disk for every region because it was still in progress when the 7-10 November campaign fetched it (uswc 21 of 29 passes, usegc 42 of 60, eu_galicia 4 of 8, au_turq 5 of 6), and 059 is being filled as it happens. Two more download workers launched 03:42 for cycle 058 (manifest tags `_ext15` US, `_ext16` EU/AU; the manifest skips granules already on disk); cycle 059 will need one more pass after 3 December.

A consequence for the pickles: the append mode of `build_science_colocations.py --phase pkl` regrids only cycles the pickle lacks, so a cycle first appended while in progress would never be completed. Added `--refresh-cycles 058,059` (the named cycles are dropped from the loaded pickle and regridded from the granule folder; additive, default empty). The EU/AU pickle append for 001-059 that started 03:40 therefore has to be rerun with the refresh once the 058/059 downloads land; the US pickles get the same after their worker finishes. The 25-h targets (`build_hfr_multires.py` append) can then be built for cycles 056-058 on the US and European networks, whose radar now reaches 31 October; Australia's radar ends 30 June, so no Australian target past cycle 052 until IMOS publishes. The evaluation rows stay capped at 31 August by ERA5 until the winds are extended; that now means September through November 2026 (three months, 19 regions) from the NCAR mirror, still waiting for David's go under the S3 rule ($0, Open Data bucket).

### 04:16 Extension chain queued behind the downloads; the 25-h target builder gets the same refresh option

`build_hfr_multires.py` has the same append rule as the pickle phase (a cycle already in the target pickle is never rebuilt), and cycles 055-059 were first colocated on 11 November when the radar record ended on 31 August, so their September-November passes hold no target. Added `--refresh-cycles` there too (additive, default empty; the named cycles are dropped from the loaded target pickle and colocated again from the archive). `SWOT_L3/science/extend_2026-11-30.sh` waits for the three download workers (cycle 059 US, cycle 058 refills) and then runs the pickle refresh for 058 and 059 on both continents, followed by the 25-h targets for all 19 networks with `--refresh-cycles 055,056,057,058,059` (log `extend_2026-11-30.log`, `EXTEND DONE` at the end). Australia's targets come back empty for those cycles until IMOS publishes past June. A procedural note for the record: a `Stop-Process` that matched the chain's name also matched the Git Bash shell issuing it, which killed the tool shell twice and left the first chain copy dead; the chain was finally started as a detached process from PowerShell, and only one copy is running.

### 06:35 Extension done: cycles 058-059 regridded everywhere, 25-h targets through 31 October; two more zero-filled pickles found and restored from their twins

`EXTEND DONE` 06:21 for the pickles and the first twelve targets, the rest by 06:33 after two interruptions. Pickles: cycle 058 is now complete in every region and 059 holds its first 21 of 29 uswc passes, 44 of 60 usegc, and so on (usegc's SWOT pickle 12.7 GB, 104 passes regridded in 56 min; uswc 5.3 GB, 19 min; the other seventeen regions a few minutes each). Targets: cycles 055-057 colocated in full on the US and European networks (uswc 29 passes per cycle, eu_norway 13), cycle 058 to where the radar ends on 31 October (uswc 14 of 29, eu_norway 7 of 13), cycle 059 none; the seven Australian targets come back empty for all five cycles, as expected with IMOS at 30 June.

The two interruptions were the same fault. `hfr_science_eu_norway_norway_5km.pkl` and `hfr_science_au_turq_turq_6km.pkl` fail to unpickle with `invalid load key, ' '`: a 262,148-byte run of zeros at byte 196,870,144 of the Norway file, the signature of the 17 November disk event (the prvi ERA5 pickle died the same way). Each has an identical twin (`hfr_science_<rid>.pkl`, the resolution-less name the pipeline reads), written at the same minute on 11 November as an NTFS hard link on the old disk; the twins are intact, so the two were restored by copying the twin over (byte-compared) and the builds rerun. On the new disk the twins are separate files, not hard links; the hard-link rule in CLAUDE.md is to be reapplied when the next big target build writes them. A chunked scan of every pickle under `experiments/` and `cache/` and every holdout `.npz` for zero runs of 64 KB or more is running (`SWOT_L3/science/zero_scan_2026-11-30.log`); the earlier head-only check (first bytes plus bytes 4,096-8,192) would not have caught either file, which is why the scan reads every byte. Note that the Z: mirror never held `hfr_target/`, so these two files had no backup; the twins were the backup.

Not done, deliberately: the hourly targets (`hourly_targets.py`) and the holdout rows are not extended because every evaluation row is still capped at 31 August by the ERA5 record. The extension of the winds to November is the one step waiting on David. Mirror of today's artefacts back to Z: launched next.

### 09:05 Full-byte scan verdict: 118 flags, 8 real; a week of zero wind in the uswc ERA5 pickle, seven dead feature caches, and the target twins made hard links again

The scan (`zero_scan_2026-11-30.log`, 563 files, every byte) flagged 118 files, so each flag was classified before anything was called corrupt (`zero_diag_2026-11-30.log`, script in the session scratchpad): for a `.npz` the zip member holding the zero run was located and loaded, for a pickle the file was unpickled. 110 flags are structure, not damage. Every holdout `data.npz` carries an all-zero `Y_test` array (the targets live in the `rows_*.npz` files; the 128,201,816-byte run is 16,025,227 x 2 float32, identical across every daily set because the test rows are the same), and every `rows_*.npz` has a half-zero int8 `offset` column because the year-one training rows all sit at offset 0; the same run length recurs in every variant that shares base rows, which is what structure looks like and what corruption cannot. The `.npz` artefacts, including the all-25 ones the earlier scorer loaded on 17 November, are sound.

**Eight real hits, all written on the old disk on 10-11 November.** Seven pipeline caches `cache/swot_features_science_<rid>_1_58.pkl` (au_cof, eu_galicia, eu_tirlig, eu_wmed, usegc, ushi, uswc; 34 GB together) fail to unpickle with `invalid load key, '\x00'`, five of them with the zero run starting on a 4,096-byte boundary. They are step-5 caches (ERA5 and SST interpolated onto the SWOT grid for cycles 1-58) that `holdout_eval.py` reads through `run_shared_steps(use_cache=True)`; the next holdout build will be for cycles 1-59 and so would have written `_1_59` caches anyway, but a rerun of any 1-58 build would have crashed on them, so they are renamed `.pkl.corrupt-2026-11-30` (the pipeline rebuilds a missing cache from the `cycle_data` and `swot_regridded` caches, which passed the scan). The twelve other regions' caches are intact. The eighth hit matters more: `experiments/uswc/era5/era5wind_science_uswc_10m.pkl` unpickles cleanly, but 2,310,144 bytes (564 clusters) inside the `era5_v` block are zero, which is `era5_v` = 0 over the whole uswc box for 163 hours, 2024-10-24 02:00 to 2024-10-30 20:00, with `era5_u` untouched. Every other ERA5 pickle (23 files, both missions) was checked slice by slice and is clean. The Z: copy is byte-identical (it was mirrored from the already damaged file), no other copy exists on C:, and the calval pickle covers 2023 only, so the week has to be refetched. Consequences for results: that week is in uswc's test year two; uswc rows in it (about 1 % of the uswc test rows) were scored with a zero meridional wind in every wind-using model, daily (`+w`, `+fsw`) and hourly (`ow`, `ofsw`, whose lags reach 11 h either side). The effect on an R² over two years of rows is below the seed spread, but the artefacts are not clean until the week is refetched and the uswc wind features rebuilt; noted as a loose end on the hourly and Phase 2 rows.

**Why the repair needs an approval.** `build_era5_winds.py` appends months that are missing from a pickle's time axis, and October 2024 is present, zeros and all. A `--refresh-months 2024-10` option was added (same pattern as `--refresh-cycles`): the named months are dropped from the existing record before the fetched month is concatenated, and `need` treats them as missing. The fetch is two global monthly files of about 1.5 GB from the anonymous NCAR Open Data bucket (`s3://nsf-ncar-era5`; egress is paid by the sponsor, $0 to us), subset locally. Together with the pending extension (September-November 2026 for all 19 regions, the same two files per month shared across regions, about 3 GB per month) that is roughly 12 GB from the open bucket at no charge; not launched, the S3 rule wants the word first. Command when approved: `python scripts/build_era5_winds.py --mission science --months 2024-10 2024-10 --regions uswc --refresh-months 2024-10`, then `--months 2024-08 2026-11 --regions all`.

**Hard links restored.** All 19 `hfr_science_<rid>.pkl` twins compared byte-equal to their resolution-named file after the morning's rebuilds, so each twin was replaced by an NTFS hard link (`fsutil hardlink list` shows both names on one file; 21 GB freed). `build_hfr_multires.py` used to write the twin as a second `_save`, which would have split the link again at the next build; it now unlinks and `os.link`s the resolution file instead. C: has 2.5 TB free; the mirror back to Z: is complete (07:04, 0 failed), so Z: now also holds `hfr_target/` for the first time. Z:'s copies of the seven dead caches and of the uswc ERA5 pickle are the same bytes as the renamed and damaged files here; they get refreshed by the next `/XO` mirror after the repair.

### 09:12 Animations refreshing; ERA5 repair and extension approved and launched

David at 09:10: "yes do the repair and data fetch" (the two NCAR fetches itemised in the 09:05 entry, about 12 GB from the anonymous Open Data bucket, $0). `SWOT_L3/science/era5_fix_ext_2026-11-30.sh` (log `era5_fix_ext_2026-11-30.log`) keeps the damaged uswc pickle as `.pkl.corrupt-2026-11-30`, refetches October 2024 for uswc with `--refresh-months 2024-10`, then appends September-November 2026 to all 19 regions in append mode (the mirror usually lags about two months, so November may not exist yet; the script fetches what is there). After it lands: uswc's wind features are rebuilt (the renamed `swot_features` cache is regenerated by the next holdout build), the holdout rows and hourly targets are extended past 31 August, and the wind-using uswc results carry a note until they are rescored.

The animation refresh started at 09:08 (`anim_refresh_2026-11-30.sh`, log `anim_refresh_2026-11-30.log`). The daily radar cache and frames live on C: now (`archive/hfr_anim`, the script's default `HFR_ANIM_ROOT`), so the Z: exports in the README recipe are gone. Each region is re-rendered from the first day whose input changed: US West and East Coasts from 1 September 2026 (new radar months), gak from August 2025, glna from September 2024, ushi from March 2022, prvi from August 2010 (the NCEI gap months fetched this morning), Europe from 1 September 2026, Australia from 23 October 2026 (cycle 058 onward, no new radar), then the three continent movies and the since-2023 cuts. prvi and North America back to 2010 are the slow part; several hours. One harness note for the log: from PowerShell, `bash.exe` resolves to the WindowsApps WSL stub, so detached chains must be started with the full Git Bash path (`C:\Program Files\Git\bin\bash.exe`); the first launch of the animation chain failed silently for that reason.

### 09:20 uswc ERA5 repaired and verified in two minutes; the extension relaunched with the regions named

`REPAIR DONE` 09:13: October 2024 came down from the NCAR mirror in about 90 s (two files, one region). Verification against the damaged copy: 27,792 hours, unique and monotone; no zero slice left in either component; every hour outside October 2024 byte-identical to the old file in both components; and the refetched October `era5_u`, which the disk event had not touched, equals the old `era5_u` element for element. That last check is the useful one: it shows the fetch, the subsetting and the longitude handling reproduce the pipeline's own numbers exactly, so the new `era5_v` for the zeroed week is the value the file would have held all along. The damaged file stays as `.pkl.corrupt-2026-11-30`.

The extension needed one restart. `--regions all` in `build_era5_winds.py` means every box in its table, and the table has a twentieth entry, akns (Alaska North Slope, never built, no pickle), so the first run began a 28-month build for akns from August 2024 instead of the three months approved; it was stopped after one month (about 3 GB, $0) and relaunched at 09:16 with the 19 radar regions listed (`era5_ext2_2026-11-30.sh`, same log). The README line says never to pass `all` to this script.

### 09:25 The NCAR mirror ends at August 2026: no ERA5 extension possible yet

The relaunched extension failed at 09:17 with `FileNotFoundError: nsf-ncar-era5/e5.oper.an.sfc/202609`: the mirror's newest month is August 2026, which every pickle already holds, so there was nothing to append and no pickle was touched (only uswc changed today, at 09:13). The mirror's lag is therefore at least three months, not the two the README assumed. Consequence for the record: the holdout rows and the hourly targets stay at 31 August 2026 until September 2026 appears on the mirror; the SWOT and radar records run to late November and October respectively and wait. The check is one command and should be retried weekly: `python scripts/build_era5_winds.py --mission science --months 2026-09 2026-11 --regions <19 regions>` (append mode, fails fast on a missing month, $0). The re-freeze of the holdout rows to cycle 059 (or 060) should wait for the mirror as well as for the end of cycle 059 on 3 December, so that the test record is extended once, not twice.

### 09:50 Animation chain restarted: frames from the rebuilt environment are one pixel row taller on usegc

The uswc movie assembled at 09:34 (5,444 frames). usegc died in `assemble()` with `ValueError: All images in a movie should have same size`: its 5,114 old frames are 2400 x 911 pixels and the 331 rendered today are 2400 x 912, a bounding-box rounding difference between the matplotlib of the old environment and the one rebuilt on 29 November (uswc's frames came out 2400 x 1920 in both). Also visible in the counts: every 2026 frame was rendered today for both regions, so the 10 November movies ended with 2025 and the new radar months were not the only thing missing. Fix in `animate_hfr_regions.py` `assemble()`, which both animation scripts share: frames whose pixel size differs from the first frame are cropped or padded with white to its size, so a one-row drift between environments never stops a movie again. The chain was restarted at 09:50 from the usegc step (uswc's line dropped from the script since its movie exists).

### 18:00 Animations refreshed: 44 movies, every frame through 27 November 2026; evening mirror to Z:

`ANIM DONE` 17:59, nine hours after the first launch. All 22 full movies (19 regions, three continents) and the 22 since-2023 cuts in `docs/figures/hfr_animations/` are dated today, 3.3 GB together. What changed in the frames: the 2026 days that the 10 November build never had (the old movies ended with 2025), the September-October 2026 radar months on the US coasts, the NCEI gap months for gak (from August 2025), glna (from September 2024), ushi (from March 2022) and prvi (from August 2010, 5,959 frames), and SWOT passes through cycle 059 (last frame 27 November 2026) everywhere. Render speed on C: was 0.35 s per frame for a small region (prvi) to 2.4 s for the North America continent frame at the end of the record, when all six networks have coverage; the continent pass from 2010 took 4 h 15 min of the nine. Frame counts: uswc 5,444, usegc 5,445, prvi 6,145, ushi 5,966, au_turq 6,454, north_america 6,149, europe 3,768, australia 6,455.

The evening mirror to Z: started 17:59 (`archive/logs_z_to_c_2026-11-29/mirror_2026-11-30_evening.ps1`, per-folder logs `mirror_eve_*.log`): movies, the daily cache and frames under `archive/hfr_anim`, `experiments` (the repaired uswc ERA5 pickle and today's target twins; the hard links arrive on Z: as ordinary second copies, robocopy does not preserve links), `SWOT_L3` (today's chain scripts and logs) and `cache`, with the `.corrupt-2026-11-30` files excluded. Z: had 16.6 TB free before it started.

Where the record stands tonight: SWOT L3 through cycle 059 (partial, ends 3 December), US radar through October 2026, EU through October, IMOS through June, ERA5 through August 2026 in all 19 regions (uswc repaired), 25-hour targets through 31 October for US and EU, holdout rows and hourly targets through 31 August (frozen at cycle 058). Open items, in order: the NCAR mirror check for September 2026 (weekly), cycle 059 re-download after 3 December, then one re-freeze of the holdout rows (`LAST_CYCLE` in `holdout_eval.py`) and the hourly targets with the extended ERA5, which also rebuilds uswc's wind features and rescores the wind-using uswc results.

### 18:12 Evening mirror done

`MIRROR DONE` 18:11, twelve minutes, zero failed or mismatched in every log: movies 44 files, 2.9 GB; `archive/hfr_anim` 16,501 new frames and cache files, 4.6 GB; `experiments` one file, the repaired uswc ERA5 pickle (754 MB; the hard-linked target twins kept their timestamps, so `/XO` left Z:'s morning copies alone); `SWOT_L3` seven scripts and logs; `cache` 20 files, 16.5 GB, the `.corrupt-2026-11-30` renames excluded. Z: is current with C: as of 18:11.

### 19:10 Animation folder reorganised: one folder per region and continent

David: "for starters, can we organize the hfr_animations directory into folders with each region". The 63 movies in `docs/figures/hfr_animations/` (three per region: `_daily`, `_hfr_swot`, `_hfr_swot_since2023`; two per continent) now sit in 22 folders named after the region or continent, file names unchanged, so `uswc/uswc_hfr_swot.mp4` rather than `uswc_hfr_swot.mp4`. Both writers (`animate_hfr_regions.py`, `animate_hfr_swot.py`) create the folder and write into it, the group-deck builder reads the continent cuts from the new paths, and the README, the figures README and the replication guide name the new layout. The flat copies on Z: stay beside the folders after the next mirror because nothing is deleted from Z: before the project ends; a later `/MIR` of this one folder, with David's word, would tidy that.

### 19:30 Colormap flag; the movies re-render in cmocean `dense`; land-side passes no longer count as a pass

David: "i don't like the yellow-green color scheme on the animations. how much work to change the colors, and what are my choices", then "let's do dense then. and make that 1 pass this day change." The colour is baked into the PNG frames, so the change itself is one line (both animation scripts take `--cmap <name>`, any cmocean or matplotlib colormap, both panels and the colorbar) and the cost is a full re-render. To choose, one uswc day (2024-06-15) was rendered under nine maps (`speed`, `thermal`, `matter`, `dense`, `amp`, `tempo`, `deep_r`, `magma`, `turbo`): the dark-at-zero maps blacken the whole radar footprint because most speeds are 0.1-0.3 m/s and hide the black arrows; the light-at-zero ones keep calm water pale; turbo has the most contrast and the HFRNet look but is not perceptually uniform. David chose `dense` (pale blue to violet).

The sample frame also showed a title of "1 pass this day" over an empty SWOT panel, in the production frame too. Not a data fault: that swath runs over land (longitude 120 W to 112 W) with 89 ocean cells, and 133 of uswc's 1,141 pass days are swaths with no finite ocean cell at all. `swot_index` now drops passes with no finite `ugos_filtered`, so those days fall back to the most recent real pass within ten days, as a day without a pass does.

Chain `SWOT_L3/science/anim_dense_2026-11-30.sh` (log `anim_dense_2026-11-30.log`) launched at 19:30: every frame of the 22 names again (`--redo-from 2000-01-01`), both movies per name, uswc first so the result can be checked within the hour, North America last. Roughly 85,000 frames; today's partial refresh did about 25,000 in nine hours, so expect a day to a day and a half. The 19 `_daily` HFR-only movies from 6 November keep the old colours: their frames were on the dead disk and re-rendering them means reading every hourly archive again; the left panel of `_hfr_swot` shows the same field.

### 20:30 Phase 3 launched: can the physical environment of a cell make the model transfer between coasts?

David, after a discussion of what the paper's contribution is: "this feels like a very minor and incremental result, nothing worth a paper", then, on the leave-one-region-out failure and the experiment that could turn it into a finding, "ok, let's include those three data sources that you mentioned. i'm curious to see the results." He set one rule for the inputs: "i just want the inputs to be purely observational ... nothing from a purely numerical model". Free-running ocean or atmosphere model output is therefore out; observation-constrained products (ERA5, the FES tide model, which the SWOT L3 anomaly already contains as its tide correction) are in and will be described as such in the methods.

The hypothesis: the champion fails on a coast it has not seen (negative R² in every leave-one-region-out and leave-one-continent-out case, Phase 1b) because the raw stencil forces it to learn each region's identity, and inputs that describe the coast in physical terms would let the mapping learned on five regions hold on the sixth. The inputs, all radar-free and existing everywhere: water depth and its gradient from GEBCO 2024 (measured where ships have been, gravity-inferred elsewhere); distance to the coast from GEBCO's land mask by distance transform; tidal elevation amplitude and tidal current amplitude over M2, S2, N2, K1 and O1 from FES2014 (hydrodynamic model assimilating 25 years of altimetry and tide gauges); the Holte et al. Argo mixed-layer climatology for the row's month; and an Ekman velocity scale, wind stress over rho f H with H the mixed-layer depth. A Rossby number from the SWOT vorticity was planned and dropped: the stencil is in swath coordinates (along- and cross-track pixels), so a vorticity needs each pass's heading, which the frozen rows do not carry.

Three outcomes are readable. Held-out skill rising to near the in-region 0.3-0.6: transfer recovered, the paper's story becomes what information a model needs to generalise across coasts. A partial rise: the environment explains some of the gap and the rest is local information the altimeter does not carry. No change: at 6 km and a day the SWOT fields plus wind do not contain what distinguishes one coast's currents from another's, and the in-region skill is climatology the model memorised. The control that makes the third reading convincing is new in the scorer: `geos_cal+wind_lsq_loro`, calibrated geostrophy plus a linear wind regression fitted on 300,000 year-one rows from each of the other US regions and applied to the held-out one. A four-coefficient model cannot memorise a coast, so if it transfers while the champion does not, the champion learned local statistics; if it fails too, the limit is in the inputs.

Plumbing, all additive: `scripts/fetch_static_covariates.py` (resumable, `--estimate`, 13.9 GB from CEDA, UCSD and the AVISO FTP account, $0, running from 20:22 in two chains since the CEDA server gives 1.3 MB/s and GEBCO alone is 90 minutes), `scripts/phase3_features.py` (writes `<rid>_p3.npz`, seven columns), feature sets `p3`, `p3w`, `p3fsw` in `holdout_eval.py` with `load_region` reading both `_p2` and `_p3` files, and the linear control in `score_all`. The plan once the data lands: build the seven columns for all 19 regions, then train `us_wo_<rid>_y1+p3` for the four US regions with test rows, `us_y1+p3`, `all_y1+p3` and `not_us_y1+p3`, seed 42 first, then rescore. The dense re-render of the animations continues on the CPU meanwhile; the trainings use the GPU.

Fetch notes, 20:40-21:05. The CEDA server dropped the GEBCO connection every 60 MB or so; the fetcher now resumes indefinitely as long as each attempt adds bytes, and the rate then swung between 1 and 11 MB/s. The AVISO FTP throttles each connection to about 0.08 MB/s, so the 1.9 GB FES2014 elevation tarball was abandoned for the FES2022b elevations, which the server holds as one xz-compressed netCDF per constituent (1/30 degree, amplitude in cm, NaN on land): five files, 150 MB each, pulled in parallel in 20 minutes. FES2022 is also the tide correction inside the current SWOT L3 product, so the covariate and the input share one model. The tidal currents still come from the two FES2014a tarballs (4.4 GB, in parallel, overnight). `scripts/phase3_features.py` prefers the FES2022 elevations when present. The unattended chain `SWOT_L3/science/phase3_chain_2026-11-30.sh` (launched 21:05) waits for GEBCO and the currents, builds the seven columns for every frozen region, trains the seven `+p3` variants at seed 42, rescores and draws `docs/figures/holdout/transfer_p3`, a new figure beside `loro_us` with the in-region, leave-one-region-out and other-continent champions with and without the environment columns and both linear controls.

## 2026-11-29 — New 4 TB system disk; every dataset copied back from Z:

### 20:50 Decision and copy launched

David, after the SSD replacement: "the ssd has been replaced. it is now 4 TB so we can house all of our raw data on here. i believe we should move it all over here for the duration of the project; we can move it back to the xternal drive later. do you agree" and then "proceed with the plan". State found before the copy: C: is now a Samsung 990 PRO 3.64 TB with 540 GB used; the external drive had come back as D: and then Z: again; the repository on C: had none of the junctions that used to point into Z:, so `experiments/holdout`, every `swot_cycles/` and `flattened/` and the movies folder were absent on C: and two scripts (`hfr_tiers.py`, `hourly_targets.py`) still defaulted to a `Z:` radar path. The pipeline was therefore broken on C: whatever the decision, and the copy repairs it.

Agreed, with two conditions: copy rather than move, so Z: stays the backup (the disk that just died was 18 months old and the new one has no track record), and put everything back at its original path with no junctions. Launched one sequential, resumable robocopy chain (`archive/logs_z_to_c_2026-11-29/run_chain.ps1`, logs beside it): `experiments` (513 GB, of which holdout 279, usegc 129, uswc 67), `HFR\Code\Data` to `C:\Users\david\Documents\columbiaocean\HFR\Code\Data` (225 GB, over a 54 GB partial local copy), then `cache` (17 GB), `archive` (29 GB, includes `hfr_anim`, the `HFR_ANIM_ROOT` default), `SWOT_L3` (7 GB) and `docs/figures/hfr_animations`. Flags `/E /XO /COPY:DAT /MT:16`: merge, never delete, and keep the C: version where it is newer (the repository on C: has artefacts written after the Z: mirror). About 800 GB in all, expected to take about two hours over USB.

Doc side done while it ran: the two `Z:` script defaults now point at the C: radar path (the eleven other scripts already did), the README comment on `hfr_tiers.py` likewise, the CLAUDE.md disk rule rewritten (C: is the working copy, Z: the backup to be refreshed with `robocopy /E /XO` after big runs, never `/MIR` toward Z: without David), and the "Where the data lives" table of `docs/replication.md` rewritten with the history (Z: was the live copy through junctions from 2026-11-11 to 2026-11-29). Once the chain finishes: byte-count check per folder, then a smoke test (`hourly_eval.py --score` on an existing set) to confirm the code reads C: without the junctions.

## 2026-11-19 — Group-meeting deck: the project from the summer to now

### 23:30 Slide deck for the research group

Prompt: "make a quick powerpoint slidedeck, very informal, to share with my research group tomorrow. have some animations too if possible. make the narrative as clear as possible, mapping out the state of the research over the summer and showing the progress to now." Built `papers/slides/swotxai-group-meeting-2026-11-20.pptx` (17 slides, 16:9, 51 MB) from `papers/slides/build_group_deck_2026-11-20.py` (python-pptx; pptxgenjs was unavailable because npm on this machine is broken, possibly another casualty of the disk). The arc: the question; July (AlphaEvolve champion, 141 candidates, and the leaky random split); October (temporal protocol, the baselines ladder, the truth tiers); November data (19 networks, 58 cycles, 11 M rows) with the radar-beside-SWOT movies for the three continents embedded as playable video; experiment 1 (time transfer holds, space transfer fails); experiment 2 (wind history null, physical response); the boxcar-null explanation with the rotary spectrum; experiment 3 design and the three results (flat ±12 h, hourly route beats the daily number, inertial rotation of the response); this week's checks (six networks, all 25 offsets, slab constants, detiding, the EU/AU runs paused by the disk); rules and next steps. Click-to-appear fade animations were injected as raw `p:timing` XML on the three result slides and the closing slide; every figure is an existing file under `docs/figures/`. No PowerPoint or LibreOffice on the machine, so the file was checked with the OOXML validator (passes) and a text-fit estimate per box rather than a render; David should flip through it once in PowerPoint before the meeting. Copies on Z: under `c_drive_rescue_2026-11-17/slides/`.

### 23:55 PDF twin of the deck

Prompt: "can you make a pdf version of that too". With no PowerPoint or LibreOffice to export from, the build script now draws every slide a second time with matplotlib (`papers/slides/pdfdeck.py`: same inch coordinates, text laid out word by word with measured widths so the per-run bold and colour and the wrapping match, posters in place of the movies, animations shown in their final state) and writes `swotxai-group-meeting-2026-11-20.pdf` (17 pages, 2 MB) beside the pptx. The PDF doubled as the visual check the pptx could not get: every page inspected, nothing clipped or overlapping.

## 2026-11-17 — Six-network hourly result in; slab-depth and all-25 runs stopped by a corrupt ERA5 pickle

### 08:45 Where the night ended

David: "status report". The six-network chain (`SWOT_L3/science/hourly_us6.sh`) finished at 04:20: four new hourly target files (prvi, ushi, gak, glna), seven trainings on 7.4 M rows (49-58 min each), score, daily comparison and figures. Results in `experiments/holdout/hourly_results_us6.md` and `hourly_daily_us6.md`, figures `docs/figures/holdout/hourly_*_us6`. The queue (`hourly_queue.sh`) then trained the two slab-depth variants (`hourly_ow_us6_H10`, `hourly_ow_us6_H50`, 2924 s and 2874 s) but the rescore that would have put them in the table died at 06:48 reading prvi's ERA5 pickle, and every one of the seven all-25-offset builds died at the same line, so part B trained nothing and the queue closed at 08:00 with `FAILED` on every step after A's trainings.

**The result with matched training sets.** On the two midlatitude networks the six-network models reproduce the two-network ones to within 0.01 R² at every offset: uswc `champion_o` 0.14-0.18 u / 0.23-0.32 v decaying away from the pass, `champion_ow` 0.27-0.31 / 0.36-0.38 and `champion_ofsw` 0.28-0.32 / 0.37-0.39 flat; usegc `champion_o` 0.42-0.51 / 0.34-0.44, `champion_ow` 0.50-0.53 / 0.42-0.45, `champion_ofsw` 0.51-0.54 / 0.42-0.46. The daily comparison is now like for like in the strict sense (same six training networks as `us_y1`): uswc `avg9_ofsw` 0.388 / 0.557 against `us_y1` 0.346 / 0.522 (the two-network run gave 0.391 / 0.557), usegc 0.696 / 0.646 against 0.694 / 0.612. So the wind-history gain was not an artefact of the smaller training set; the 14 Nov numbers stand unchanged.

**The two tropical networks are a different regime.** prvi (17.5°N, 7,154 scorable bases, 88 passes) and ushi (21°N, 6,481 bases, 137 passes) are weak for every model: calibrated geostrophy explains 0.06-0.10 of u and nothing of v; the offset-only champion reaches 0.09-0.13 / 0.02-0.06 (prvi) and 0.16-0.20 / 0.00-0.08 (ushi); the wind history adds 0.02-0.04 to u at the pass hour in prvi and decays to nothing by ±12 h, and adds nothing in ushi; f and season add 0.02-0.05 to v in both, which with seed spreads of ±0.03 on v (three single-seed values listed under each table) is at the edge of noise. The daily comparison gives a tie in prvi (0.181 / 0.062 against 0.178 / 0.056) and +0.05 on both components in ushi (0.270 / 0.132 against 0.222 / 0.080) on 6.5 k bases, interval not yet computed. Reading: at 17-21°N the inertial period is 33-39 h, so the near-inertial response that the lags capture at 30-45°N is slower than the 25 h averaging window and its energy sits at the long end of the 48 h lag span; the trade-wind forcing is steady rather than impulsive, so the slab response has little variance to explain; and small f makes the geostrophic estimate from SWOT noisy (u_g scales as 1/f), which is why even the calibrated baseline is near zero. This belongs in the discussion as the latitude limit of the wind-history result, not as a failure of the method, and it is the first concrete motivation for the drifter comparison in the open ocean at those latitudes. gak (226 scorable rows) and glna (0) are skipped by the scorer as expected.

**The failure.** `_pickle.UnpicklingError: invalid load key, '\x00'.` from `experiments/prvi/era5/era5wind_science_prvi_10m.pkl`: bytes 4,095 to 450,560 of the 93 MB file are now zeros. The same file loaded correctly at 04:33 and 05:36 (the H10 and H50 builds logged prvi rows) and failed at 06:48 with its modification time unchanged (10 Nov 02:10), so the content was lost under the file system without a write: the System log shows a Volsnap error at 04:31 (shadow-copy storage limit on C:) and nothing from Ntfs or disk, so the cause is unknown; a `chkdsk C: /scan` is worth running. ushi, uswc and usegc pickles load. Recovery path: the Z: archive holds the July copy (2023-07 to 2024-07, 32 MB); `scripts/build_era5_winds.py --months 2024-08 2026-08 --regions prvi` in append mode would fetch the 25 missing months from the public NCAR mirror (`s3://nsf-ncar-era5`, anonymous Open Data bucket, no egress charge to us; about 2 min per month). Not launched: the S3 rule wants David's approval first, even at $0.

**Also fixed.** `fig_tide` crashed on the six-network run (`axes[0].legend` on a 2-D axes array after the `squeeze=False` change of 16 Nov); one-line fix to `axes[0, 0]`, figures regenerated 08:36-08:40 (`hourly_skill_offset_us6`, `hourly_tide_effect_us6`, `hourly_wind_response_us6`).

**Open after this:** rebuild prvi's ERA5 pickle; rescore us6 so H10/H50 join the table (`--regions us6 --score --figures`); rerun queue part B (all 25 offsets, seven trainings of about 70 min each, 8-9 h); put the us6 numbers and the tropical paragraph into the briefing and the memo.

### 08:50 prvi ERA5 pickle rebuilt offline; failed queue steps relaunched

David: "ok finish the 25-offset builds today, if you don't hear from me when you do then proceed with the next phases of the project". Rather than refetch from the NCAR mirror (an S3 read, even at $0, needs approval under the cost rule), the file was rebuilt from what survived. The pickle layout, mapped on the intact ushi file with `pickletools`, is a 2 KB header frame, the time index as one 222 KB byte string, an attribute frame for `era5_u`, its 46.5 MB float32 block, the same for `era5_v`, and a coordinate frame at the end. The zeroed bytes 4,095-450,560 destroyed the time index, the `era5_u` attribute frame and the first 135 hours of `era5_u`; `era5_v` and `era5_u` from 2023-07-06 15:00 on were untouched. Both blocks were read straight out of the file by offset (the `era5_v` block from its surviving `BINBYTES` opcode, the `era5_u` block as the 46,468,224 bytes ending at the `era5_v` frame) and compared element by element with the Z: archive's July 2026 copy of the same file (2023-07 to 2024-07): 100 % equal on both components over the 13 overlapping months, which pins the offsets and the (time, latitude, longitude) order beyond doubt. The 135 missing hours of `era5_u` came from the Z: copy, the time axis from ushi's (identical month span, 27,792 hours, checked), latitude/longitude and attributes from the Z: copy. Saved with the pipeline's `_save`; the corrupt file is kept beside it as `.pkl.corrupt-2026-11-17`; the repair script is `archive/repairs/salvage_prvi_era5_2026-11-17.py`. `SWOT_L3/science/hourly_queue2.sh` (log `hourly_queue2.log`) now reruns what died: rescore of us6 with the two slab-depth runs, then the seven all-25-offset trainings and their score, figures and daily comparison. Expected: rescore done about 09:20, part B about 18:30.

### 09:05 Six-network result written into the briefing, memo and bibliography

While the rerun trains: `briefing.tex` caveats paragraph now closes the training-set caveat with the six-network numbers and adds the tropical-latitude paragraph (prvi/ushi weak for every model, wind history at most +0.04 at the pass hour, inertial period 33-39 h, steady trade winds, noisy geostrophy at small f; drifters at those latitudes as the remaining test). The memo's insight 3 gets the same check in two sentences; its open items drop the two-network daily control (superseded by the six-network rerun) and name the per-region folder map that the thirteen EU/AU networks need. `refs.bib`: Ubelmann et al. author list completed from the PDF title page (Ubelmann, Farrar, Chapron, Gaultier, Gomez-Navarro, Rio, Dibarboure); `dasaro1985inertial` and `alford2016nearinertial` added for the slab-model paragraph. The briefing compiles clean to 15 pages under a scratch job name, but `briefing.pdf` is still held open by a viewer so the real build fails with `I can't write on file briefing.pdf`; rerun `bash papers/manuscript/build.sh briefing` after closing it. Figure check: `hourly_skill_offset_us6` shows the four scored networks in one row; on prvi and ushi every model's bootstrap band overlaps every other's, which is the picture behind "weak for every model".

### 09:30 Slab depth: a degenerate experiment, answered by inspection

The rescore put `champion_ow_H10` and `champion_ow_H50` into `hourly_results_us6.md` and they are identical to each other at every cell in every region and within 0.01 of the H = 25 m run. That is not a null result but a degenerate one: the Pollard-Millard slab with a fixed damping rate is linear in the forcing, and H enters only as the factor 1/(rho H) on the stress, so the slab current at H = 10 m is exactly five times the current at H = 50 m at every hour and grid point (checked on `data.npz`: columns 95 and 96 differ by a ratio of 5.0000 everywhere) and the champion's per-column standardisation removes that factor before the network sees it. Same seed, same standardised inputs, same model: the predictions differ by at most 0.003 m/s (float round-off). Hypothesis A of 16 Nov ("if skill does not move, the slab column is a convenience") is therefore not tested by this pair; the lesson for the paper is that in the linear slab the mixed-layer depth is an amplitude the network already fits, and the physical content of the column is its filter shape, set by the damping time r (memory, inertial ringing, phase) and the latitude. The variant that can matter is r. `scripts/hourly_eval.py` gained `--slab-r <days>` (default 4; suffix `_r<days>d`; the scorer names the runs `champion_ow_r1d` / `champion_ow_r10d` and the subprocess passes it through); `SWOT_L3/science/hourly_queue3.sh` waits for `QUEUE2 DONE` and trains `ow` with r = 1/(1 d) (heavily damped, little ringing) and r = 1/(10 d) (near-undamped, D'Asaro's upper range), then rescores us6. Hypothesis: if skill is unchanged again, the eleven raw wind lags already carry whatever the slab filter supplies and the column can be dropped from the paper's method as redundant; if 1 d or 10 d wins, the fitted damping is a physical number worth reporting against the Pollard-Millard and D'Asaro values. Documents updated: memo open items, replication row, README run line.

### 09:30 Hourly targets for the thirteen EU/AU networks launched beside the training chain

The open item since 16 Nov was that `hourly_targets.py` hardcoded `<rid>_6km_Resolution_hourly` while the EU and IMOS archives are kept at their native resolution (`eu_biscay_5km_...`, `au_cof_1km_...`, `eu_gbight_2km_...`). Listing `HFR_DATA_ROOT` shows exactly one `<rid>_<res>_Resolution_hourly` folder per EU/AU network (the `<rid>_hourly` folders beside them are the raw downloads), so the fix is a resolver, `archive_folder(rid)`: the 6 km folder where it exists, otherwise the single match, an assertion if there are several. Those archives are monthly chunk files (90-125 per network), not per-hour files, so the reads are quick; the holdout rows (`experiments/holdout/<rid>.npz`) were colocated on the same native grids, so nearest-cell indexing is consistent with the daily targets. `SWOT_L3/science/hourly_targets_euau.sh` (log `hourly_targets_euau.log`) builds all thirteen, smallest first, while the GPU chain trains: the builder is CPU and Z: I/O only and holds under a few GB (33 GB free beside the training process). eu_gbight is cycles 1-3 only (5,731 rows) and will be skipped by the scorer as gak is. Next phase once the targets exist and the GPU frees (after `QUEUE3 DONE`): `hourly_eval.py` region sets `eu6` and `au7` with the daily references `eu_y1` and `au_y1`, the same seven trainings per continent, so the wind-history result is tested on the two continents where the daily champions were weakest and the latitude span is widest (Norway 60°N to the Coral Sea 20°S).

### 09:40 The hourly experiment queued for Europe and Australia

`scripts/hourly_eval.py` now knows the region sets `eu6` and `au7` (the continents of `holdout_eval.py`), each with its own daily reference (`eu_y1`, `au_y1`; `set_regions` sets `DAILY_REF` and the build subprocess receives the set's key instead of a us2/us6 guess). `SWOT_L3/science/hourly_queue4.sh` waits for `QUEUE3 DONE` and `TARGETS DONE`, then: seeds 43 and 44 of `eu_y1` and `au_y1` through `holdout_eval.py --train eu_y1,au_y1 --seeds 43,44` (the EU and AU daily champions had seed 42 only, and the daily comparison is meant to be three seeds on both sides as it is for the US); then per continent the same seven hourly trainings as the US and the score, figures and daily comparison, artefacts suffixed `_eu6` and `_au7`. The EU daily champion trained on 858,073 rows against 7.4 M for us6, so these trainings should be short; expected finish early 18 November. What it tests: whether the wind-history gain and the flat offset curve hold where the daily champions were weakest (AU) and over the widest latitude range (Norway 60°N to the Coral Sea 20°S), which with the US tropical result would give the latitude dependence of the gain from six latitude bands.

### 18:30 All 25 offsets: the nine-offset curve was not hiding anything

Prompt (David, morning): "ok finish the 25-offset builds today, if you don't hear from me when you do then proceed with the next phases of the project". `hourly_queue2.sh` finished at 18:22: the seven trainings at all 25 offsets (`--regions us6 --offsets all --budget-scale 1.25`, one base row in sixteen drawn per offset, 56 to 70 minutes each) and the score, figures and daily comparison, artefacts `experiments/holdout/hourly_results_us6_all25.{json,md}`, `hourly_daily_us6_all25.{json,md}`, `docs/figures/holdout/hourly_{skill_offset,tide_effect,wind_response}_us6_all25.*`.

Against the two hypotheses written this morning. The finer curve: every entry at an offset the nine-offset run also had agrees within 0.01 (uswc `champion_ofsw` −12/0/+12 h: 0.30/0.38, 0.28/0.37, 0.30/0.39 in both runs; usegc 0.53/0.46, 0.52/0.45, 0.53/0.45 against 0.52/0.45, 0.51/0.45, 0.51/0.44), and the sixteen new hours between them lie on a smooth line with no structure the three-hour sampling had missed. The offset-only control ages with the same symmetric arch; the wind-lag models stay flat; the tropical panels stay inside their bootstrap bands at every hour. The daily gain: none further. The 25-hour average of the `ofsw` ensemble scores 0.388 / 0.564 against the daily champion's 0.347 / 0.529 on uswc and 0.710 / 0.667 against 0.704 / 0.621 on usegc, the same +0.04 / +0.035 and +0.01 / +0.045 as the nine-hour average gave (0.388 / 0.557 against 0.346 / 0.522; 0.696 / 0.646 against 0.694 / 0.612). The base sets differ (139,301 against 303,685 uswc bases, because the comparison keeps only bases with every offset present and 25 is the stricter condition), which is why the reference itself moves by 0.007, but the gap does not. So the extra sixteen rows per pass, at 1.25 times the budget, buy nothing: the three-hour grid already resolved the curve and the daily average is converged at nine samples. The nine-offset design stays the reported one and this run is its check.

One feature the finer grid makes visible that is worth recording rather than explaining: on uswc the wind-lag models' $u$ skill is lowest at the pass hour and the two hours after it (0.27) and highest eight to nine hours before (0.32), a shallow dip of 0.05 that all three seeds reproduce (pass hour 0.264 to 0.276 against 0.290 to 0.294 at −12 h) and that the linear wind baseline shows as well (0.18 against 0.21), so it is in the data, not the network. The $v$ component has no dip. Not pursued today.

### 20:55 Slab damping time: a factor of ten either way moves nothing the wind lags do not already carry

`hourly_queue3.sh` finished at 20:47: the wind-lag model (`ow`, seed 42) retrained with the slab damping time at 1 day and at 10 days instead of 4 (`--slab-r 1` / `--slab-r 10`, runs `hourly_ow_us6_r1d` / `hourly_ow_us6_r10d`, 42 and 44 minutes), then the six-network rescore so the three sit in one table (`experiments/holdout/hourly_results_us6.md`, rows `champion_ow_r1d`, `champion_ow_r10d`; figures `hourly_*_us6.*` regenerated with the two extra lines). The fair comparison is against the single seeds of the default run, not the three-seed ensemble row.

Result: on usegc all three damping times agree within 0.01 at every offset (pass hour 0.50 / 0.44 for each). On uswc the 10-day slab sits 0.01 below the default's single seeds and the 1-day slab 0.02 below (pass hour $u$ 0.25 and 0.26 against 0.268 to 0.276; −12 h 0.27 against 0.285), a deficit the size of the seed spread. On prvi the 1-day slab loses 0.03 in $u$ at the far offsets (0.06 against 0.08 to 0.10) and the 10-day slab nothing; ushi is unchanged. So the hypothesis written at 09:30 resolves on the first branch: changing the slab's memory by a factor of ten in either direction leaves the skill where it was, which means the network recovers whatever inertial filter it needs from the 22 wind-lag columns and the slab column adds a convenience, not information. There is no fitted damping time to report, because the design cannot resolve one; the default 4 days is as good as any and the one slight preference against 1 day (a slab that forgets faster than the two-day lag window) is at noise level. Consequence for the design: the slab column could be dropped without loss; it stays because it costs nothing and the ablation is now on record. Together with the depth degeneracy of this morning, the slab is settled: neither of its two constants is a knob worth turning in this formulation.

`hourly_queue4.sh` started at 20:47 (seeds 43/44 of `eu_y1` and `au_y1` first, then the eu6 and au7 hourly trainings); expected done the morning of 18 November.

### 21:50 EU/AU hourly chain: fourteen trainings killed by two regions with no rows; guard added, relaunched

`hourly_queue4.sh` reported `QUEUE4 DONE` at 21:37 but every hourly training had failed in under a minute. The daily seeds went through (`eu_y1` and `au_y1` seeds 43 and 44, 10 and 15 minutes each; `experiments/holdout/{eu,au}_y1/pred_seed4{3,4}.npz`). The builds died at the fifth EU region and the third AU region with `ZeroDivisionError: division by zero`: the log line that prints rows per base row divides by the number of distinct base rows, and `eu_gbight` and `au_cof` have none. The scorer already skips regions with fewer than 1,000 scorable rows; the builder had no such guard because every US region had rows. Why these two have none is the detiding threshold: the harmonic fit needs 2,000 valid hours per cell inside the training year, and `eu_gbight`'s hourly record is 948 hours long (27 July to 5 September 2023, no cell reaches 542 fitted hours), while `au_cof` starts on 11 January 2024 and its cells have at most six valid hours in the training year (the thin record noted when the region was added), so no cell is fitted, no detided target exists, and no row is built. Both regions drop out of the hourly experiment for want of radar hours, not for any model reason; they were also the two thinnest daily regions.

Fix: `build_data` in `scripts/hourly_eval.py` now logs `no rows, skipped` and continues when a region returns nothing (the one added branch). The daily seeds are kept and the fourteen trainings plus the two score steps relaunched as `SWOT_L3/science/hourly_queue5.sh` at 21:46 (`QUEUE5 DONE` when finished; the eu6 builds ran past the gap on the first try). The empty `hourly_results_eu6/au7` artefacts and figures written by queue4's score steps (only the daily reference row for `au_turq`) will be overwritten. Expected finish the morning of 18 November: the EU set has about 1.2 M training rows and the AU set about 0.6 M, against 7.1 M for the US, so each training should take well under the 54-minute budget.

### 23:08 EU/AU chain stopped on request (disk trouble)

Prompt: "stop this job when convenient, we have some hard drive issues that could be serious we need to resolve". The chain shell of `hourly_queue5.sh` was killed at 23:07 so no further training starts; the training in flight (eu6 `ow` seed 44, started 22:58, about 12 minutes) was left to finish and write its prediction file. State at the stop: eu6 has `o`, `ofsw --pert`, `ow`, `ow` seed 43, `ofsw` seed 43 and `ofsw` seed 44 done, `ow` seed 44 finishing; nothing of au7 trained; neither continent scored. To resume: `hourly_eval.py` skips trainings whose prediction file exists, so rerunning `bash SWOT_L3/science/hourly_queue5.sh` picks up where it stopped. The morning's ERA5 pickle corruption (zeros written into a file whose modification time did not change, with a Volsnap error in the System log) is the likely first symptom of the same disk problem.

## 2026-11-16 — Six-network hourly rerun launched; method diagrams

### 20:29 Hourly experiment on the daily champion's full training set launched

David: "do that" (the six-network option over the two-network daily control, after asking why hourly targets existed for only two networks: a 14 November scoping choice, plus gak and glna having no clean test rows). `scripts/hourly_eval.py` gained `--regions us2|us6` with artefacts suffixed `_us6` (run dirs, `hourly_results_us6.{json,md}`, `hourly_daily_us6.{json,md}`, figures), scoring and the daily comparison skip regions with fewer than 1000 scorable rows, and the figures take one column per scored region; the 14 November `us2` artefacts and the default behaviour are untouched. Chain `SWOT_L3/science/hourly_us6.sh`: hourly targets for prvi, ushi, gak, glna (`scripts/hourly_targets.py`, archive read on Z:), then `o` (seed 42), `ofsw --pert`, `ow`, seeds 43 and 44 for both wind models, then `--score --figures --daily`; log `SWOT_L3/science/hourly_us6.log`. Expected about eight hours. The point: the hourly models then share the daily champion's training set exactly, so the daily comparison needs no control model, and prvi (17.5°N) and ushi (21°N) add a latitude contrast where the inertial period is 33 to 39 hours.

### 21:01 Method diagrams

David: "i feel like i need diagrams created of each of these methods, can you make them with a clear readme explaining each of them?" `scripts/methods_diagrams.py` draws six schematics into `docs/figures/methods/` (one training row; the daily-target model and the boxcar null; wind history on the daily target; the hourly target with its per-row wind window, slab model and detiding inset; the hourly route scored as a daily product with the pass-hour check; the holdout protocol in time and space), from the methods' constants, no data read. `docs/figures/methods/README.md` explains each in prose; the figures index and the scripts index carry the rows. Two rounds of layout fixes (overflowing boxes, crowded lag ticks, an inset covering the axis) checked by eye. David asked that the eleven-lag structure be made clear on the figure: the hourly-target diagram now labels the lags (0, 3, ..., 24, 36, 48 h) on the pass-hour row and states that the window ends at the target hour, with the spacing's reasoning (six samples per inertial period; the slab's four-day memory) in the caption and README.

### 22:13 Nine offsets against eleven lags, noted

David asked "nine vs eleven offsets?" and, once the distinction was clear, "can we make a note of that somewhere". Nine is the number of target hours per pass (offsets −12 to +12 h every 3 h, one row each; 25 in the full design, item 4 of the plan); eleven is the number of wind lags inside each row (0, 3, ..., 24, 36, 48 h before that row's own target hour, two columns each). Noted in `docs/figures/methods/README.md` under the hourly-target figure and in insight 2 of `docs/updates/research-update-2026-11-15.md`; the figure itself already labels both.

### 22:17 Ubelmann et al. 2025 checked against the PDF: hourly drifter residuals, not averaged targets

David asked whether the Ubelmann result "was done on hourly snapshots rather than averaged targets". Read from `papers/Ubelmann et. al. - 2025 - ...pdf` (Ocean Science 21, 2915-2928, doi 10.5194/os-21-2915-2025; the refs.bib entry had the journal wrong and is corrected): the observations are hourly velocities of drogued Global Drifter Program drifters (15 m depth, 10 years, GPS-dominated after 2015), the target is the drifter velocity minus the colocated altimetric geostrophic current (the ageostrophic residual), unaveraged, and the response function is a linear convolution of ERA5 wind stress over an 8-day window with latitude and annual-cycle dependence, fitted by least squares with conjugate gradient. Validation is explained variance on independent drifters, including the inertial band in rotary spectra, where the convolution recovers the near-inertial oscillations with roughly correct phase and attenuated amplitude. So yes: their wind-history gain was measured on hourly, unaveraged residuals, which is exactly the regime our Experiment 3 moved to, and the reason Phase 2 on the 25-hour mean could not reproduce it. Two differences remain for the discussion: 15 m drogue depth against the radar's top metre, and their global open-ocean drifters against our shelf radars.

### 22:41 Yaradoddi, Wang and Serghine (arXiv 2611.04270, 4 Nov 2026) read and placed

David: "i have a new paper from yaradoddi et al, it uses LLC4320 as training inputs which i don't really like" and, after the text extraction was declined, "can you eval it otherwise" (pages rasterised and read). What it is: a U-Net trained and tested entirely inside the LLC4320 Cape Basin extraction (11.8-15.8°E, 41-45°S, 256 x 384 km, six 128 km tiles, hourly, Sep 2011 to Nov 2012), inputs SSH or SSH gradients plus SST and wind stress, target the 53 m velocity (and the surface velocity in one section), temporal block split with 48 h gaps, three seeds. Headline: speed RMSE 0.049 m/s, 29 % below geostrophy; vorticity correlation 0.93 against 0.75 for geostrophy; divergence correlation 0.66 where geostrophy gives zero by construction. Ablations: SSH gradients beat raw SSH as input; wind stress is the most useful covariate; SST helps seasonally; predicting the departure from geostrophy with rotation and crop augmentation and vorticity/divergence penalties is what makes a U-Net beat geostrophy on a held-out period at all.

Placement for our paper. It is an observing-system simulation experiment with no observations anywhere, one region, one model year, and the SWOT instrument is not emulated (no swath geometry, no KaRIn noise, full-field SSH with the simulation's own internal tide). What it establishes is identifiability: that the hourly velocity, including its divergent part, is recoverable from a snapshot of SSH plus wind and SST in a simulation where the closure is known. What it cannot establish is that the mapping transfers to the real ocean, which is the question our radar validation answers. Three of its findings corroborate ours independently: wind stress is the most useful covariate (our hourly result); the departure-from-geostrophy framing (our calibrated-geostrophy baseline and residual R²); temporal block splits and three seeds as the minimum protocol. Cite in the introduction's second paragraph (OSSE-based learning, with Sinha and Abernathey 2021) and in the discussion's whole-ocean item, where LLC4320 is our planned scoring truth, not a training input. Two cheap tests it suggests on our real data: SSH gradients of the stencil as explicit inputs (the engineered block has them in part), and vorticity and divergence of the radar field as an evaluation metric beside R². Added `yaradoddi2026ssh` to `refs.bib`.

### 23:07 Slab depth and all-25-offset experiments queued behind the six-network chain

David: "estimated time to completion? i dont need to take you to work, so you can run everything without interruption". `scripts/hourly_eval.py` gained `--slab-h` (mixed-layer depth of the slab column; non-default values suffix `_H<depth>`), `--offsets nine|all` (every hour from −12 to +12 on 1/16 of the base rows, suffix `_all25`; 2.5 times the base rows against 2 times for nine on 1/8) and `--budget-scale` (the champion's 54-minute training budget, scaled 1.25 for the larger all-25 epochs so the comparison is not handicapped by fewer passes over the data). The scorer now scores only runs on its own offset grid and names slab variants `champion_ow_H10` / `champion_ow_H50` so the three depths share one table and figure. `SWOT_L3/science/hourly_queue.sh` waits for `US6 DONE`, then A: `ow` at H = 10 and 50 m (seed 42) and a rescore of us6; B: all 25 offsets on us6, `o`, `ofsw --pert`, `ow`, seeds 43/44 for the wind models, then score, figures and the daily comparison. Hypotheses written down before the runs: A, if skill does not move the slab column is a convenience and the lags carry the phase (the paper drops a tuned constant); if one depth wins, the mixed-layer climatology is the upgrade. B, a small further gain on the daily number from averaging 25 hours instead of nine, and a finer offset curve that should stay flat; if it dips at particular phases the nine-offset flatness was undersampling. Expected timing: us6 chain done about 04:30, A about 07:30, B about 15:30 on 17 November.

## 2026-11-15 — Seeds in: the hourly result holds; the daily comparison made like for like

### 03:13 Night chain done: seeds 43 and 44 for both hourly wind models, rescored as three-seed ensembles

David's brief before leaving: "proceed through phase 2 throughout the night ... keep a log of what was done and store key insights from these experiments somewhere." The chain `SWOT_L3/science/hourly_night.sh` trained `hourly_ow` seeds 43 and 44 (48 and 46 min) and `hourly_ofsw` seeds 43 and 44 (49 and 49 min), then rescored (`--score --figures --daily`, 30 min). No failures, no memory kills; the four runs each stayed inside the 54-minute budget. The scorer now averages every `pred_seed*.npz` it finds and keeps the single-seed R² alongside, so the tables in `experiments/holdout/hourly_results.md` are three-seed ensembles for `ow` and `ofsw` and unchanged for everything else.

**Seed spread is ±0.005 on the hourly target, half the daily-target figure.** Single-seed R² in u at the pass hour: `ow` 0.269 to 0.275 on uswc, 0.499 to 0.500 on usegc; `ofsw` 0.273 to 0.284 on uswc, 0.508 to 0.515 on usegc. The three-seed mean prediction gains 0.005 to 0.01 over any one seed (uswc `ow` at 0 h: 0.276 against 0.269 to 0.275; usegc `ofsw` at −6 h: 0.540 against 0.52 to 0.53), the usual ensembling gain. Two consequences. The headline does not move: `ow` stays flat at 0.28 to 0.30 / 0.36 to 0.38 across ±12 h on uswc and 0.50 to 0.53 / 0.43 to 0.45 on usegc, against the offset-only model's decay to 0.14 / 0.23 and 0.43 / 0.34 at +12 h. And the +0.01 of Coriolis and season over the wind lags, which survived the ensembling (`ofsw` 0.284 [0.258, 0.312] / 0.370 against `ow` 0.276 [0.249, 0.305] / 0.360 on uswc at 0 h; 0.515 / 0.450 against 0.502 / 0.442 on usegc), is the same size as the ensembling gain itself and remains a null result for the paper: inside every interval, on both targets, with and without seeds.

The three figures were redrawn from the ensembles (`hourly_skill_offset`, `hourly_tide_effect`; `hourly_wind_response` is unchanged because the perturbation rows exist only for seed 42, which is the one seed trained with `--pert`). The raw-target control (`ofsw_raw`) stays one seed.

### 03:30 Daily reference turned into a seed ensemble too; the hourly route now beats the daily champion on both coasts

The 22:40 daily comparison had measured three-seed hourly ensembles against a one-seed daily champion, which is not like for like. `us_y1` has seeds 42 to 44 from Phase 1b, so `daily_from_hourly` now averages every `pred_seed*.npz` of the daily reference as well (one line in `scripts/hourly_eval.py`; rerun `--daily`, 12 min). The daily champion gained 0.002 to 0.009 from its own ensembling (uswc 0.346 [0.321, 0.368] / 0.522 [0.490, 0.551]; usegc 0.694 [0.660, 0.724] / 0.612 [0.570, 0.650]), which is the fair reference from here on.

Against it, averaging the nine hourly predictions of the full-feature model (`avg9_ofsw`) scores 0.391 [0.366, 0.413] / 0.557 [0.525, 0.586] on uswc and 0.701 [0.669, 0.729] / 0.648 [0.613, 0.679] on usegc. On the West Coast that is +0.045 in u with the intervals apart and +0.035 in v with the intervals touching; on the East and Gulf it ties in u and gains +0.036 in v, intervals overlapping. The wind-lag model without f and season (`avg9_ow`, 0.378 / 0.543 and 0.689 / 0.638) carries most of it. The offset-only average (`avg9_o`, 0.349 / 0.518 and 0.688 / 0.646) ties the champion in u on both coasts and already gives the usegc v gain, so on the East and Gulf the v gain comes from the hourly framing itself (nine looks at the day instead of one), not from the wind. No cell is a loss.

The check row keeps its meaning but splits the coasts. The pass-hour prediction alone of the wind-lag model predicts the daily mean at 0.135 / 0.416 on uswc and 0.635 / 0.566 on usegc. On the West Coast the hourly model is predicting sub-daily motion that largely cancels over the day; on the East and Gulf, where the rotary spectrum of 13 November put less of the variance in the inertial band and more in the slow flow, the pass-hour prediction is already most of the daily answer. That difference is itself a regional statement about how much of the surface current lives at sub-daily periods, and it should appear in the paper next to the spectra.

Written up: `papers/manuscript/briefing.tex` Tables 3 and 4 and their captions now carry the ensembles (rebuilt), `docs/updates/research-update-2026-11-15.md` insights 3 and 7, `docs/replication.md` task row, README run line for extra seeds. Nothing committed; David decides in the morning.

### 20:45 Paper scaffold reduced to an outline

David, on reading `papers/manuscript/main.pdf`: "there's too much of your writing in the main.pdf. put everything in red brackets as bullet points." Every drafted sentence in `main.tex` (key points, abstract, introduction claims, holdout and model paragraphs, the hourly-target methods, results, discussion) is now a red bracketed bullet (`notes` environment, `\nb{...}`) carrying the facts, numbers and citations the paragraph should contain, with no prose; the three equations (response Jacobian, harmonic detiding, slab model and its exact hourly step) stay as black displayed maths inside the bullets. The single-sourced methods body from `docs/methods-equations` is no longer `\input`; the line is commented out with a bullet saying how to restore it once the wording is David's. The hourly results bullets carry the three-seed numbers of 03:30. Rebuilt: 10 pages, no errors. The briefing is unchanged; it is the record, the paper is David's text.

### 23:46 Z: taken offline; session paused

David: "unmount Z drive. we will resume later." No job was using the drive (the night chain and the daily rerun had finished). The shell "Eject" verb did nothing for the WD Elements, so the disk was taken offline with an elevated `Set-Disk -Number 1 -IsOffline $true` (UAC prompt). Z: is gone; the junctions into it (`experiments/holdout/`, `experiments/<rid>/swot_cycles/`, `experiments/<rid>/flattened/`, `HFR_DATA_ROOT`, `HFR_ANIM_ROOT`, `docs/figures/hfr_animations/`) dangle until the drive is remounted with an elevated `Set-Disk -Number 1 -IsOffline $false`. Nothing committed; the working tree holds the hourly scripts, the manuscript folder, the figures and the docs changes of 14/15 November.

## 2026-11-14 — Figure fix pending remount; Z: ejected

### 00:30 `wind_history_gain` legend collided with the bars; Z: taken offline

David: "the legend in the wind history gain collides with the bars". The nine-entry legend sat inside the u panel at upper right and overlapped the usegc bars (R² up to 0.45 against a 0.65 axis). Fix in `fig_wind_gain` (`scripts/holdout_eval.py`): the legend is now a figure-level strip of five columns under the suptitle, spanning both top panels, with `tight_layout(rect=(0, 0, 1, 0.91))` reserving the band. Not regenerated yet: `experiments/holdout/` is a junction to Z:, and Z: was taken offline at David's request (`Set-Disk -Number 1 -IsOffline $true`, elevated; the shell "Eject" verb did nothing) because he was leaving the house, so `results.json` is unreachable until the drive is remounted with `Set-Disk -Number 1 -IsOffline $false`. The committed PNG/SVG still show the old legend. Rerun `holdout_eval.py --figures` after remount.

### 01:10 Why wind history helps drifters but not our radar target: four candidate reasons and the test that separates them

David asked why lagged winds are "not as fruitful" for the radar surface current as for pointwise drifter data (Ubelmann et al. 2025 and the drifter slip literature). Candidate explanations, in the order I weight them, recorded here so the hourly-target experiment below has its motivation on file.

1. **Averaging.** The holdout target is the 25-hour centred mean of the radar current (`build_science_colocations.py`, `build_hfr_multires.py`: `rolling(time=25, center=True)`), chosen to suppress tides. The part of the current that carries wind history is above all the inertial response, a damped oscillation at the inertial period (18 to 21 h at US latitudes, Pollard and Millard 1970 slab model) that decays over a day or two. A 25-hour window removes it almost entirely by construction, so the lagged-wind columns were asked to explain a signal the target no longer contains. Drifter studies use hourly positions in which the inertial loops are visible. The weak bumps at 12 and 24 h in `wind_response` are consistent with a residue leaking through the window edge.
2. **Depth.** Radar at 5 to 25 MHz samples the top 0.5 to 2 m; a drogued drifter samples 15 m. The surface skin follows the instantaneous stress and sea state within an hour; 15 m down the velocity is the time integral of the stress over an inertial period or more. Three quarters of our response at lag 0 is what a skin measurement should give.
3. **The SWOT stencil already holds wind history.** Sustained wind drives Ekman transport, which against a coast sets up a sea-level slope that appears as geostrophic current in the input. That slope integrates the wind over preceding days. Drifter studies paired with gridded altimetry work from a far smoother SSH field, leaving more wind-driven signal for the lags to explain.
4. **Shelf friction.** On a shallow shelf bottom friction spins the wind-driven flow down in a day or less, so memory is short; offshore inertial currents persist for days. Our response is essentially zero beyond 48 h. Minor: ERA5 at 0.25° smooths the coastal wind, so its lags are collinear with lag 0 and carry little independent information.

**Separating test (cheap, decisive).** Rebuild the holdout targets from the hourly radar at the pass time instead of the 25-hour mean, keep everything else identical, rerun the `fs`, `w`, `fsw` feature sets. If the 12 to 24 h lags then matter, the paper's statement becomes "wind history predicts the instantaneous surface current but not the daily mean", which reconciles our negative with the drifter literature instead of contradicting it. Costs: the hourly target carries the tide, so either the tidal constituents go in as inputs (the rotary spectrum work already identifies M2, S2, K1, O1 per region) or the target is detided by harmonic analysis first; and the per-row noise rises, so R² will fall even if the lags help, which is why the comparison must be between feature sets on the same hourly target, not against the 25-hour numbers.

**Drifters as a second target (David's question).** Feasible as additional training rows with the same inputs (SWOT stencil at the drifter position and time, ERA5 wind and lags) and a depth flag, because the model only needs inputs to predict and the loss already masks missing components. Public sources: the Global Drifter Program hourly dataset (NOAA AOML, 15 m drogued and undrogued flagged) and the CMEMS drifter product. Two cautions: the target would then mix two depths and two averaging kernels (radar cell mean over 25 h versus a Lagrangian point over 1 h), so the depth flag is mandatory and the scoring must stay per-instrument; and drifters are sparse near the coast, so they would mostly add open-ocean rows, which is useful for the off-radar trust question but does not strengthen the shelf result. Not started; a scoping pass on drifter counts inside SWOT swaths for 2023 to 2026 comes first.

### 01:40 Questions and answers from tonight, kept as plain-language notes for the paper

David asked for his questions and my answers recorded "intuitively but succinctly". Near-verbatim questions, condensed answers.

**"What does perturbing mean?"** Take a real input row, add a small known amount (2 m/s) to one wind column, run the trained model on both the original and the altered row, subtract the two predictions, divide by the 2 m/s. That is the model's sensitivity to that input, a finite-difference slope. Average it over 150,000 real rows and you have the response function. Nothing is retrained; the model is treated as a fixed function and probed. Because the champion saves no weights, the perturbed copies were appended to the test matrix before training so real and perturbed rows were predicted in the same pass.

**"Is the perturbation done through regression?"** No. The perturbation is pure inference on nudged inputs. Regression appears twice elsewhere: the model being probed was fitted by least squares in the first place, and a separate ordinary linear regression of radar current on wind (with geostrophy as a covariate) was run as an independent check. The two agree (perturbation: 1.2 % of wind speed at 28 to 41° right; linear fit: 0.9 to 1.1 % at 37 to 40° right). The perturbation is preferred because it resolves the response lag by lag and averages over whatever nonlinearity the network learned; the regression assumes one fixed coefficient.

**"So I could input an entire field map and do inference?"** Yes; that is how the pipeline already works. A map is just every grid cell of a pass flattened to one row each, predicted, and reshaped back. The holdout test matrix is two years of such maps for 19 regions, so each variant's predictions are already maps. This also enables map-level counterfactuals: the same pass with the wind zeroed gives the geostrophic-only map, the difference is the wind-driven current for that day.

**"With MITgcm LLC4320, feed in simulated data, infer, measure against truth?"** This is an observing system simulation experiment (OSSE) and LLC4320 (1/48°, hourly, Sep 2011 to Nov 2012) is the SWOT community's standard testbed for it. Truth exists at every cell, hour and depth. It answers three things real data cannot: whether the regional transfer failure is physics or observation noise (train and test inside the simulation with no radar or SWOT noise); how skill decays with depth (score against model velocity at 5, 10, 20, 50 m); and which wavelengths SWOT geostrophy resolves. Caveats: a free-running model's eddies on a date are not the real eddies, so the model's own velocity is the only truth, never the radar; 2 km is coarse for the inner shelf and the run has excess internal tide energy; real-trained and sim-trained models live on different distributions. Data: PO.DAAC regional one-year cuts, tens of GB per region, free egress but still subject to the volume-estimate rule. Suggested as its own phase after the preprint.

**"So it can infer in places where we had no inputs originally?"** Yes, anywhere SWOT and ERA5 exist, which is the whole ocean; radar is needed only to train and score. The catch from Phase 1b is that the inference is trustworthy only near the training regions in dynamical terms, and there is no truth off-radar to measure that distance. The OSSE is what would map where off-radar inference holds.

**"Right now we train per region; what if we trained on the whole world at once?"** Already done: `all_y1` is the champion trained on year one of all 19 regions. It matches the regional specialists wherever it has seen the region (uswc 0.28/0.41 against 0.29/0.41), so one global model is the right operational choice. It does not generalise to an unseen region: leave-one-region-out fails just as badly, and adding f and season did not rescue it. More regions make the model good in more places, not in new places, at least at 19.

**"Why are lagged winds less fruitful for radar than for drifters?"** See the 01:10 entry: the 25-hour target averages away the inertial response that carries wind history; radar samples the top metre, which follows the instantaneous stress, where a 15 m drogue sees the integrated response; the SWOT stencil already holds the coastal set-up that integrates past wind; shelf friction shortens the memory. Separating test: hourly targets.

**"Can we include drifters? And train on hourly steps without averaging?"** Drifters: yes, as extra rows with the same inputs and a depth flag, scored per instrument; mostly open-ocean rows, thousands not millions. Hourly: the experiment to run first; keep the inputs, swap the target to the current at the pass hour, detide or add tidal phase, tighten the wind-to-pass tolerance to 30 min, compare feature sets on the same hourly target because the noisier target lowers every R².

**"SWOT is not hourly, so how reliable is this?"** The repeat rate does not enter. Each row is one instant: height, wind and current at the pass time, paired exactly by the satellite clock; the 21-day revisit only sets the row count, which is the same for either target. The snapshot is sufficient because sea-surface height is a slow field and captures the geostrophic current; the fast parts (inertial, tidal) are not in the height anyway and come from inputs that carry their memory (wind lags, tidal phase). The real cost is measurement noise: an hourly radar vector carries 5 to 10 cm/s random error, which the 25-hour mean divides by about five, so the radar error estimate must be reported as the noise floor. For the whole-ocean goal the model is a snapshot estimator: a current wherever and whenever SWOT looks; a continuous-in-time map is a separate merging step, as DUACS does for height.

**Decisions.** David wants a model of the whole ocean. Plan when Z: is back: scope drifter counts inside swaths, build hourly targets, rerun the feature sets.

### 02:05 Design for the hourly experiment: 25 rows per pass, and the physical issues with it

David: "is there a way to have an input function that takes in 25 time steps correlated to the one SWOT snapshot? ... more high dimensional than averaging". Then: "are there any physical issues with doing the 25 rows per pass".

**Design.** Instead of one row per pass with the 25-hour mean as target, 25 rows per pass: same SWOT stencil, wind history up to that hour, one extra input "hours since the pass" (−12 to +12), target = radar current at that hour. Nothing is averaged. It yields the wind-driven and inertial current at every hour, the decay of the snapshot's information with offset (skill against offset), and a step toward filling the gap between passes. On the input side the raw lags already let the network form any combination; the addition worth making is a physics-shaped summary: integrate the Pollard and Millard (1970) slab model (damped oscillator at the local inertial frequency, forced by wind stress) over the preceding 48 h and feed its u and v as two columns, so the Coriolis parameter enters through the oscillation frequency rather than as a bare input. A learned 1-D convolution over the sequence is the data-driven version, later, if the slab feature works.

**Issues that must be handled in the design.**
1. *Tide.* Hourly radar current is dominated by tidal flow in usegc, the European shelf seas and Australia (20 to 50 cm/s against 5 to 10 wind-driven), and no input knows the tidal phase (the barotropic tide is removed from SWOT height by model correction; ERA5 knows nothing). Detide the radar target by harmonic analysis on the training period and use the residual, or add sine and cosine of each main constituent's phase as inputs. Detiding is cleaner for this question. Caveat: at 30° latitude the inertial period equals the diurnal period, so around ushi and prvi the harmonic fit cannot separate the two and removes part of the inertial response; uswc and usegc (35 to 45°) are clear.
2. *Dependence.* The 25 rows from one pass share a snapshot and have strongly autocorrelated targets; effective sample size grows far less than 25-fold. Training is fine; evaluation must split and bootstrap by pass, never by row. The block bootstrap already keys on cycle*1000+pass; the candidate's early-stopping split (last 10 % of rows in time order) must be checked to fall on a pass boundary.

**Issues to be aware of.** The snapshot ages (eddies move 1 to 2 km in 12 h, shelf features faster), so the model leans on wind at large offsets; the skill-against-offset curve is one of the results, read with that in mind. Negative offsets use a height field from the target's future: fine for a reanalysis product, not for real time; the paper must say which. Hourly radar has more gaps than the 25-hour mean (which filled with `min_periods=1`), so rows per pass will be fewer than 25 and the masked loss carries more missing components. Near-inertial waves generated elsewhere are real and unpredictable from local wind, a floor on skill. The radar's Bragg measurement includes a wave-driven contribution that depends on recent wind, so part of the hourly lag response may be wave-related rather than Ekman; still real surface velocity, but to be said when interpreting. Row count rises about 25-fold toward the memory ceiling, so the first run subsamples hours (every 3 h) or regions.

**Plan when Z: is back.** Detide hourly radar on the training period; ±12 h offset input; slab-model columns alongside raw lags; split and bootstrap by pass; start with uswc and usegc; compare feature sets on the same hourly target. Then scope drifters.

### 12:30 Z: remounted; `wind_history_gain` regenerated; ORAS5 and GLORYS as truth?

Z: was still Offline after replugging (my earlier `Set-Disk` flag persists), brought online with the elevated `Set-Disk -Number 1 -IsOffline $false`. `holdout_eval.py --figures` rerun; the legend now sits in a five-column strip under the title and no longer covers the usegc bars.

David: "does ORAS5 have a reanalysis product for global SSV? how reliable is that for this". ORAS5 (ECMWF Ocean ReAnalysis System 5): NEMO at 0.25°, 75 levels, assimilates SST, altimeter sea level and T/S profiles; monthly means public on Copernicus, daily in ECMWF's archive. It is a global velocity field at every depth with real eddies on real dates, which LLC4320 lacks. Limits for us: 25 km does not resolve the shelf we predict at 2 to 6 km; velocity is never assimilated, so currents are geostrophy plus the model's own wind layer, no tide, no inertial motion at monthly resolution; shelf comparisons against radar give correlations of roughly 0.5 to 0.7, where our baselines sit, so training toward it would teach its biases. GLORYS12 (Mercator, 1/12°, daily, already in the glossary as Martin et al. 2025's OSSE truth) is the better product of the family, resolving the outer shelf and mesoscale, still without tides or assimilated velocity. Role for the whole-ocean goal: a consistency check on off-radar inference (our model against GLORYS at the same open-ocean cells) and a competitor to report against, alongside the Copernicus global total surface current (geostrophy plus Ekman, 0.25°) and the WOC product; not a label. Open-ocean truth remains drifters (measurements) and LLC4320 (complete fields).

### 14:40 Hourly experiment started: targets script, evaluation script, plan committed to the docs

David: "Z is back. commit and push what we have first, then proceed with our plan. tell me first the plan, and each stage you will execute". Phase 2 committed and pushed as 231aefa. Six stages were stated (hourly detided targets; shifted wind inputs with a slab-model current; data build and three feature-set trainings on uswc + usegc year one; scoring and figures by offset; documentation; drifter scoping).

Two new scripts, both additive. `scripts/hourly_targets.py` reads the raw 6 km hourly archive on Z: (`HFR_DATA_ROOT/<rid>_6km_Resolution_hourly`, a mix of hourly singles and multi-week RTV_best chunks; uswc 17,759 files on a 367 × 234 grid, usegc 14,131 files on 460 × 701) only at the radar cells the frozen holdout rows touch, on a regular hourly axis spanning the holdout rows, fits the five main constituents plus a mean per cell by masked least squares on the training year (cycles 001-016, at least 2000 valid hours), and writes raw and tidal series plus a row-to-cell index to `experiments/holdout/<rid>_hourly.npz`. The mean is kept in the residual (the mean current is signal); only the harmonics are subtracted. `scripts/hourly_eval.py` builds 25-rows-per-pass data (offsets −12..+12 h every 3 h; all rows at offset 0, a fixed one-eighth of rows at the other offsets so the same rows appear at every offset and the total is about twice the base count), recomputes the wind inputs at the target hour (lags 0, 3, 6, 9, 12, 15, 18, 21, 24, 36, 48 h, finer than Phase 2 because the inertial period at these latitudes is 18 to 21 h), integrates the Pollard and Millard slab model on the ERA5 grid with an exact hourly step (mixed layer 25 m, damping 4 days, drag 1.2e-3) and samples its u and v, adds the offset, f and season, trains the Phase 2 champion copy through `run_candidate` with `n_stencil_cols` = 72, scores by offset with the block bootstrap over (cycle, pass), and draws skill against offset, the tide effect, and an hourly wind response. Rows are ordered chronologically by pass time so the recipe's last-10 % validation falls at or inside a single pass boundary; the scorer's bootstrap is by pass as before. Scorable rows use the same cleanliness mask as the holdout.

First dry run of the archive read was silent for twenty minutes; rerunning step by step with timings before launching the full build.

### 14:55 Drifter scoping: the hourly GDP product ends before SWOT; the 6-hourly one reaches June 2025

While the hourly radar targets build (uswc 11,669 cells, usegc 18,040 cells; the archive read runs at about 1,000 files a minute after switching from xarray's vectorised `isel`, 123 s per multi-week chunk file, to a full read plus numpy pointwise indexing, 1 s), stage 6 was scoped with count-only queries against NOAA's ERDDAP servers (a few kilobytes, nothing else downloaded).

**Finding.** The Global Drifter Program (GDP) hourly quality-controlled product (`drifter_hourly_qc`, v2.01, DOI 10.25921/x46c-3620) ends on 2022-10-31 on both the OSMC and the AOML ERDDAP servers, before SWOT launched (December 2022) and nine months before the science orbit began (July 2023). Its summary says updates are quarterly but delayed. So the dataset the drifter wind-response literature is built on has no overlap with our SWOT rows. The 6-hourly interpolated product (`drifter_6hour_qc`) is current to 2025-06-18 (modified 2026-03-31). Counts since 2023-07-01: uswc box (30-50°N, 130-116°W) 150 drifters, 44,304 six-hourly fixes; usegc box (22-46°N, 82-60°W) 165 drifters, 94,988 fixes; global 2,662 drifters, 3.56 million fixes. A SWOT swath images roughly a sixth of the ocean per day, so a fix within ±3 h of a pass over it happens for about 4 % of fixes: order 140,000 matched drifter rows globally over two years, about 2,000 in uswc and 4,000 in usegc. Useful for scoring the open-ocean inference and as a few extra training rows, far too few to train on alone, and at 6-hour resolution useless for the inertial question. Options for hourly drifter velocities in the SWOT era: derive them ourselves from the raw GPS fixes of Iridium drifters in the real-time GTS feed (`OSMC_RealTime`), which is what the GDP product does with a filter, or the Copernicus Marine in-situ near-real-time current product (INSITU_GLO_PHY_UV_DISCRETE_NRT_013_048), which carries GDP drifter velocities through Coriolis and is updated daily; its cadence and drogue handling are in its user manual (issue 2.5, Nov 2024), not yet read.

**Volume if pulled.** The full 6-hourly product for 2023-07 to 2025-06, all variables, is a few hundred megabytes as netCDF from a free NOAA server (no S3, no egress charge). Not downloaded; waiting for David's go and the choice between the 6-hourly product and an hourly derivation.

### 16:20 Hourly targets built; first model (offset only) shows the snapshot ageing symmetrically

Targets: uswc 11,669 cells, 58 % of cell-hours present, tides fitted on 7,822 training hours for 8,614 cells, median M2 u-amplitude 2 cm/s, tide 2 to 4 % of the hourly variance; usegc 18,040 cells, 32 % present, fitted for 8,973 cells (the rest lack 2,000 training hours and drop out of the detided target), median M2 4 cm/s, tide 7 to 8 % of the hourly variance. The 25-hour mean of the new series reproduces the frozen target (correlation 0.987 and 0.991, median difference 6 mm/s; the frozen target was interpolated onto the SWOT grid, this one is the nearest radar cell). The hourly standard deviation is 0.151 m/s on uswc against 0.114 for the daily mean, so a third of the hourly variance there is sub-daily and almost none of it is tide; on usegc the two are equal (0.25 m/s), the Gulf Stream dominates and sub-daily motion is a small part. The inertial question will therefore be decided on uswc. Rows: 7.07 million training (uswc 4.12, usegc 2.94), 16.3 million test, two per base row as designed.

A premature chain start on a partially written usegc file was caught and killed (np.savez creates the file before it is complete; the chain now waits for the builders' exit lines). Training `hourly_o` took 45 min.

**Offset-only model, detided hourly target, cycles 017-058, R² u / v (calibrated geostrophy in brackets, flat across offsets):**

| offset | uswc | usegc |
|---|---|---|
| −12 h | 0.139 / 0.246 [0.065 / 0.117] | 0.462 / 0.388 [0.312 / 0.321] |
| −6 h | 0.174 / 0.294 | 0.494 / 0.430 |
| 0 h | 0.189 / 0.322 [0.064 / 0.115] | 0.492 / 0.440 [0.271 / 0.321] |
| +6 h | 0.168 / 0.284 | 0.489 / 0.410 |
| +12 h | 0.136 / 0.228 [0.061 / 0.116] | 0.429 / 0.342 [0.268 / 0.302] |

At the pass hour the hourly R² is below the 25-hour-mean R² (uswc 0.19 / 0.32 against 0.29 / 0.41) because the hourly target carries noise and sub-daily motion the model has no input for; the two numbers are not comparable and the comparison that matters is between feature sets on this target. The decay with offset is symmetric in sign, which is what a snapshot that simply ages should give; on uswc a quarter of u skill and a third of v skill are gone twelve hours either side, on usegc u barely decays and v loses a fifth. This model's only wind is the pass-time wind in the stencil, so part of the decay is stale wind rather than stale height; `hourly_ow`, which carries the wind at the target hour and its history, separates the two.

### 22:10 Hourly experiment scored: wind at the target hour removes the ageing of the snapshot entirely

The chain finished at 18:37 (log `SWOT_L3/science/hourly_chain.log`). Three of the four trainings ran: offset only (`hourly_o`), offset plus wind lags and slab current (`hourly_ow`), and the full feature set on the undetided target (`hourly_ofsw_raw`, the control). The full feature set on the detided target with perturbation rows (`hourly_ofsw`) built its 12 GB data file but the training subprocess died the moment it started, at 17:23:36, exit code 3221225794 (`STATUS_DLL_INIT_FAILED`), the same minute the machine ran out of commit charge and the harness reaped three background shells; the 26 GB build process and the 13 GB early-comparison script were resident together. Nothing was restarted; the data file is there, so the rerun is the 45-minute training plus 15 minutes of scoring. The wind-response figure on the hourly target waits on it. The scorer's tide figure failed on first run because it listed the detided models (which include `champion_o`) for the raw target too; it now plots only models scored on both targets, and the offset figure's legend moved above the panels, where it had covered the geostrophy line. Results: `experiments/holdout/hourly_results.{json,md}`, figures `docs/figures/holdout/hourly_skill_offset`, `hourly_tide_effect`.

**The finding.** On the 25-hour-mean target (Phase 2, 2026-11-13) wind history added nothing. On the hourly target it is the largest single gain we have measured. R² u / v on uswc, detided hourly target, cycles 017-058:

| model | −12 h | −6 h | 0 h | +6 h | +12 h |
|---|---|---|---|---|---|
| calibrated geostrophy | 0.06 / 0.12 | 0.07 / 0.12 | 0.06 / 0.12 | 0.07 / 0.13 | 0.06 / 0.12 |
| geostrophy + wind at that hour, linear | 0.18 / 0.32 | 0.20 / 0.30 | 0.18 / 0.30 | 0.18 / 0.32 | 0.18 / 0.32 |
| champion + offset only | 0.14 / 0.25 | 0.17 / 0.29 | 0.19 / 0.32 | 0.17 / 0.28 | 0.14 / 0.23 |
| champion + wind lags + slab | 0.29 / 0.37 | 0.30 / 0.36 | 0.27 / 0.36 | 0.29 / 0.38 | 0.29 / 0.38 |

Usegc: offset-only 0.49 / 0.44 at the pass hour falling to 0.43 / 0.34 at +12 h; with wind lags 0.50 to 0.53 / 0.42 to 0.44 at every offset; calibrated geostrophy 0.27 to 0.31 / 0.30 to 0.34; linear wind on top of it 0.37 to 0.40 / 0.38 to 0.41.

Three things follow. First, the offset-only curve ages symmetrically, as a snapshot should, but the model with the wind at the target hour and its two-day history is flat across the whole day on both coasts, in both components, within the bootstrap bands. The decay of the offset-only model was therefore not the height field going stale; it was the wind input going stale. The SWOT height field is as useful twelve hours from the pass as at the pass, once the wind is current. Second, even at the pass hour itself the wind history lifts uswc from 0.19 / 0.32 to 0.27 / 0.36, a gain that the 25-hour-mean target could not show because the mean had already removed the motion the wind explains; this is the averaging hypothesis of the 01:10 entry confirmed, and the other three candidate reasons (skin depth, coastal setup, shelf friction) are now second order at most. Third, a linear regression on the wind at the target hour alone, added to calibrated geostrophy, is also flat and reaches 0.18 / 0.31 on uswc; it captures the flatness but not the level, so the extra ten points of u skill in the champion are the nonlinear and lagged part (the slab current and the lag columns), which the perturbation blocks of the pending `hourly_ofsw` run will apportion.

**Tide control.** On uswc, where the harmonic fit was 2 to 4 % of the hourly variance, raw and detided targets score alike (full feature set, raw, 0.26 to 0.30 / 0.33 to 0.36 against 0.27 to 0.31 / 0.36 to 0.38 detided with the `ow` set). On usegc, where the tide held 7 to 8 %, the raw-target u skill is a tenth lower (0.38 to 0.43 against 0.50 to 0.53), with v unchanged; the comparison is confounded by the feature set (the detided `ofsw` run is the one that died), but a ten-point loss in u only, on the coast with the larger tide, is the size the variance fraction predicts and says the model does not learn the tide from inputs that do not carry its phase. Detiding the target is the right choice for the paper.

**Caveats.** The hourly R² at the pass hour is below the 25-hour-mean R² of the same model (0.27 / 0.36 against 0.29 / 0.41 on uswc) because the hourly target carries noise the mean had removed; the two are not comparable, the comparison that matters is between feature sets on the same target. One seed; the Phase 2 seed spread was ±0.01 in-training. Offsets ±3 to ±12 h have about 420,000 test rows each on uswc, the pass hour 3.4 million (the base rows), hence the wider bands away from zero. Both regions are above 30°N, so the inertial period (18 to 24 h) is clear of the diurnal tide; the degeneracy caveat of the 02:05 entry did not bite.

**What it means for the whole-ocean model.** A model that takes the SWOT snapshot plus the wind history at any hour of the day predicts the hourly surface current at that hour with no loss of skill out to half a day either side of the pass, on two very different coasts. That is a 25-fold increase in the number of hours each pass informs, and it is the mechanism by which sparse SWOT passes become a continuous product. The hourly wind response function and the three-seed spread are the next two numbers to put on it.

### 22:40 Does the hourly route improve the daily number? Averaged hourly predictions against the daily champion

David asked whether "using the 25 hours individually improves R²". The hourly and daily R² are not comparable directly (different targets, different variance), so the fair test is to average each pass's hourly predictions over the nine offsets (every 3 h, −12 to +12) and score that average against the frozen 25-hour-mean target, on the same rows, next to the daily champion. Added as `python scripts/hourly_eval.py --daily` (results `experiments/holdout/hourly_daily.{json,md}`, log `SWOT_L3/science/hourly_daily.log`). The daily reference is `us_y1`, the Phase 1b champion trained on the six US networks in year one; no daily model trained on uswc + usegc alone exists, so the reference has seen four more networks than the hourly models. The rows are the base rows that carry all nine offsets with a finite detided target, a finite daily target and a finite daily prediction: 303,685 on uswc (630 passes) and 150,180 on usegc (942 passes), one eighth of the test rows by the subsampling design. These are cells with radar coverage through the whole day, an easier subset than the full test set, which is why every number here is above the headline table; only the comparison within a row set means anything.

**R² against the 25-hour-mean target, u / v, with block-bootstrap 95 % intervals:**

| model | uswc | usegc |
|---|---|---|
| daily champion `us_y1` | 0.342 [0.317, 0.363] / 0.520 [0.488, 0.549] | 0.691 [0.654, 0.721] / 0.603 [0.558, 0.644] |
| mean of 9 hourly, offset only | 0.349 [0.326, 0.370] / 0.518 [0.485, 0.547] | 0.688 [0.653, 0.718] / 0.646 [0.607, 0.680] |
| mean of 9 hourly, wind lags + slab | 0.380 [0.355, 0.404] / 0.543 [0.512, 0.572] | 0.688 [0.655, 0.715] / 0.636 [0.598, 0.669] |
| hourly wind-lag prediction at the pass hour alone | 0.107 / 0.400 | 0.624 / 0.553 |

Scoring against the mean of the nine hourly targets instead of the frozen 25-hour mean moves every entry down by 0.01 to 0.02 and changes no ordering.

**Reading.** On uswc the averaged hourly model with wind beats the daily champion in u by 0.04 with non-overlapping intervals, and in v by 0.02 inside the intervals. On usegc the two tie in u and the hourly route gains 0.03 to 0.04 in v, at the edge of the intervals. The offset-only hourly model, averaged, ties the daily champion everywhere (and gains in usegc v), which says the hourly framing costs nothing on the daily number even before the wind is added. So the answer to the question is: yes on the coast where the inertial and wind-driven motion matters (uswc, u), a tie elsewhere, and never a loss. The last row is a check on what the hourly model is doing: its prediction at the pass hour alone is a poor predictor of the daily mean on uswc (u 0.11 against 0.38 for the average), which means the wind-lag model is predicting real sub-daily motion that cancels over the day, exactly the inertial signal the 25-hour mean had removed. A model that only learned the daily mean plus noise would not lose skill this way.

**Caveats.** The daily reference saw six networks in training, the hourly models two; a daily model trained on uswc + usegc alone would be the exact control and would likely score a little lower, making the hourly gain slightly larger than shown. Nine samples at 3-hour spacing average down the inertial cycle (18 to 24 h at these latitudes) imperfectly; the full 25 offsets would average it out better. One seed. The subset is the well-covered cells, so the gains are for the places where the radar gives a full day of truth.

### 23:05 Overnight plan armed; paper scaffold and the fortnight's briefing written in LaTeX

David: "proceed through phase 2 throughout the night. i will return in the morning. as always, keep a log of what was done and store key insights from these experiments somewhere. i would also like you to scaffold the layout of this paper, and have a briefing of all the experiments we have done in the last two weeks or so, their scientific principles, notate this all in latex with any math you need too."

**Compute.** The `hourly_ofsw --pert` retry (`SWOT_L3/science/hourly_retry.sh`) has been training since 22:13 and rescored with figures when it ends. Behind it, `SWOT_L3/science/hourly_night.sh` waits for the retry's `RETRY DONE` line and then trains seeds 43 and 44 for `hourly_ow` and `hourly_ofsw` (the data files exist, so each is a 45 to 54 minute training), then runs `--score --figures --daily`. For that the scorer now averages every `pred_seed*.npz` in a variant folder (the same ensemble convention as the daily tables) and records the single-seed R² per offset as `per_seed_r2`, printed under each table at −12, 0 and +12 h; the daily comparison inherits the ensemble through the shared alignment helper. What remains of Phase 2 after tonight is listed in the 15 November research update. Expected finish about 04:00.

**Writing.** `papers/manuscript/` (inside the existing `papers/` folder, so no new top-level folder): `main.tex`, the paper scaffold on the JGR Oceans section plan with three key points, a structured abstract, an introduction in six numbered claims, data and methods sections, result subsections mapped to the figures that exist, a discussion list, and every open decision marked in red; `briefing.tex`, the fortnight's experiments with their principles and mathematics (pooled R² and the block bootstrap from per-pass sums, the variance identity that explains why hourly and daily R² are not comparable, the harmonic detiding fit and its masked normal equations, the slab model and its exact hourly step, the finite-difference Jacobian behind the response function, the tables of Experiments 1 to 3 and the daily comparison, the drifter scoping, the plan changes and the reading list); `refs.bib` with the literature cited (entries written from memory are marked "verify"); `build.sh`, which extracts the body of `docs/methods-equations/methods-equations.tex` between its markers so the ladder equations stay single-sourced, copies `docs/data-sources.bib` without its comment lines (BibTeX reads a stray `@` in a comment as an entry) and runs pdflatex and bibtex. Both PDFs build with no errors (main 9 pages, briefing 14). README gained the folder and the build command. `docs/updates/research-update-2026-11-15.md` holds the eight key insights of the fortnight in plain prose with the open items, which is the "somewhere" for the insights beside this log and the briefing.

### 23:40 Full feature set scored on the hourly target; the hourly wind response resolves the inertial oscillation

The retried `hourly_ofsw --pert` trained in 58 minutes and scored at 23:30 (the response figure then failed on an off-by-one block index, `base` being block 0 of the perturbation meta, fixed and redrawn at 23:33; the offset figure's first attempt hit a transient file-lock `OSError` and redrew cleanly). Three results.

**Coriolis and season add nothing on the hourly target either.** `ofsw` against `ow`, R² u / v with intervals: uswc at 0 h 0.284 [0.257, 0.311] / 0.367 [0.333, 0.403] against 0.274 [0.245, 0.303] / 0.357 [0.321, 0.396]; at ±12 h the same +0.01; usegc 0.508 / 0.441 against 0.499 / 0.438 at 0 h. A consistent +0.01 inside every interval, the same answer Phase 2 gave on the daily target: the wind history is the input that matters, not f or the season.

**Tide control, now a clean comparison.** The same feature set on the raw and the detided target at the pass hour: uswc 0.259 / 0.349 raw against 0.284 / 0.367 detided; usegc 0.394 / 0.410 against 0.508 / 0.441. The loss is 0.02 on the coast where the fit removed 2 to 4 % of the variance and 0.11 in u on the coast where it removed 7 to 8 %, concentrated in the cross-shelf component where the tidal current lives. The model cannot learn the tide from these inputs, and the paper's target is the detided one.

**The hourly wind response** (`docs/figures/holdout/hourly_wind_response`, from 150,000 perturbed base rows per region at offset 0, +2 m/s on one lag at a time, lags 0, 3, ..., 24, 36, 48 h). At lag 0 the response is 0.76 % of the wind speed along the wind and 0.45 % to the right on uswc (0.93 % and 0.13 % on usegc). Summed over lags, the steady response is 1.31 % at 25° right of the wind on uswc and 1.53 % at 18° right on usegc, against 1.23 % at 41° and 1.20 % at 28° from the daily-target model of 13 November: stronger and less rotated, as expected once the inertial transient is in the target rather than averaged out. The lag structure is the new result. The cross-wind response is to the right at lags 0 and 3 h, crosses zero near 9 h, peaks to the left at 15 h (uswc) and 18 h (usegc), and returns to the right by 21 to 24 h; the along-wind response dips negative at 6 to 9 h and recovers at 15 to 21 h. A response vector that rotates clockwise with lag and completes a turn in 18 to 21 hours is a damped inertial oscillation at the local inertial period (18.6 h at 40°N, 20.9 h at 35°N), which is what the slab model (eq. of 14:40) predicts and what Phase 2's eight coarse lags could only hint at. Beyond 24 h the response is near zero except an along-wind uptick at 48 h on uswc (0.22 %), which sits on the last and least constrained lag and is likely the collinearity artefact noted on 13 November rather than physics.

Figures redrawn: `hourly_skill_offset` now carries the `ofsw` line (indistinguishable from `ow`), `hourly_tide_effect`, `hourly_wind_response`. Night chain running: `hourly_ow` seed 43 since 23:31.

## 2026-11-13 — Phase 2 scored: the wind-history experiment is a clean negative with a physical response function

### 01:50 All Phase 2 runs scored; figures `wind_history_gain` and `wind_response` final

Everything ran (the two apparent failures were the parent `holdout_eval.py` process dying while its training child ran to completion, see the 02:00 correction below), so `results.{json,md}` now hold, next to the Phase 1b models, `us_y1+fs`, `us_y1+w`, `us_y1+fsw`, `all_y1+fsw`, `not_us_y1+fs`, `us_wo_uswc_y1+fs`, `us_y1@trees` and `us_y1+fsw@trees`, each with block-bootstrap intervals. The ladder on the four scorable US regions (R² u / v, 95 % interval in brackets for the two models that matter):

| region | champion (SWOT + instantaneous wind) | + Coriolis, season | + 8 wind lags | + both | trees | trees + both |
|---|---|---|---|---|---|---|
| uswc | 0.286 [0.263, 0.307] / 0.407 [0.374, 0.437] | 0.291 / 0.405 | 0.273 / 0.388 | 0.291 [0.267, 0.312] / 0.404 [0.369, 0.435] | 0.270 / 0.375 | 0.219 / 0.382 |
| usegc | 0.457 [0.413, 0.495] / 0.527 [0.496, 0.556] | 0.450 / 0.517 | 0.428 / 0.515 | 0.427 [0.381, 0.467] / 0.518 [0.486, 0.546] | 0.430 / 0.475 | 0.445 / 0.456 |
| prvi | 0.183 / 0.069 | 0.184 / 0.095 | 0.193 / 0.009 | 0.192 / 0.073 | 0.100 / −0.006 | 0.006 / 0.021 |
| ushi | 0.196 / 0.060 | 0.175 / 0.074 | 0.185 / 0.058 | 0.205 / 0.078 | 0.177 / −0.056 | 0.069 / −0.067 |

**Reading.** No Phase 2 input moves the champion outside its own bootstrap interval in any region, and the signs are mixed: wind history alone costs a point on uswc and three on usegc in u, Coriolis and season are flat, the two together land where the base model is. For the all-regions model the gain from the full Phase 2 set is +0.00 to +0.05 in the US and ±0.02 in Europe; the Australian swings (au_newc +0.15, au_rot −0.09, au_cof −0.08) are single-seed numbers on regions with tens of passes and the out-of-region seed spread was ±0.2 yesterday, so they are noise until reseeded. The trees learner is a useful control: on the base columns it sits 0.02 to 0.08 below the champion, and giving it the Phase 2 columns makes it worse on three regions out of four (uswc u 0.27 to 0.22, prvi u 0.10 to 0.01), which is what a learner does with sixteen highly collinear columns it cannot regularise, while the champion's ridge-residual plus validation-based early stopping simply ignores them. So the conclusion is not "the network could not use the history", it is "there is nothing in the history, as ERA5 at 0.25° sees it, that the instantaneous wind does not already carry for a 2 km radar cell at the pass time". That is consistent with the response function: the summed response is 1.2 % of wind speed and 70 to 80 % of it sits at lag 0, the rest within a day.

**What Phase 2 delivers for the paper.** (1) A clean negative on the hypothesis that eight days of wind history add skill (Ubelmann 2025's drifter result does not carry over to a top-metre radar current predicted from a single-pass SWOT stencil). (2) A response function with the right physics, 1.2 % of wind speed at 28 to 41° to the right of the wind, almost all instantaneous, with a weak 12 to 24 h structure of the right shape for a damped inertial oscillation but too coarsely sampled to claim, and a least-squares fit that agrees (1.1 % at 40° and 0.9 % at 37°). (3) The closing of the Coriolis question from Phase 1b: f as an input does not rescue cross-continent transfer (uswc v goes from +0.28 to −1.77) and within the US it recovers part of v (us_wo_uswc_y1: v from +0.01 to +0.26 with f, u still −0.31), which is one seed and an interval of [0.23, 0.29] against [−0.07, 0.08], so real but partial; the transfer failure is about the regional relation between geostrophy, wind and current, not about rotation.

**Not done, deferred with reasons.** The 70 km Gaussian geostrophic pair and the cyclogeostrophic speed need the gridded field, which the frozen stencil does not carry. A finer lag grid (every 3 h to 48 h) for the response function is cheap (perturbation rows only, no retrain if the model is retrained once with those columns) and worth doing before the figure goes in a paper. Seeds 43 and 44 for `all_y1+fsw` would settle the Australian swings. A separate `ann` backend run was not made because the champion already contains the lineage MLP as a member.

### 02:00 Correction to yesterday's 22:50 note: the children never died

Both `us_y1+fsw@trees` and `us_y1+fs` have predictions and `status: ok` meta files written at 22:24 and 23:07, an hour after their parents reported failure. What died at 21:22 and 22:35 was the parent `holdout_eval.py` process only, each time within a minute of one of my log-tail monitors expiring, so the likely cause is a console control event reaching the parent when the monitor's `tail` pipeline was torn down, not the commit limit (which stood at 49 to 54 GB of 78 throughout). The training children ignored it and finished, which also means two trainings overlapped on the GPU for an hour (us_y1+fs ran 22:04 to 23:07 under us_y1+w), explaining the 40 to 60 min run times. Consequences: the lean-parent change from 22:50 stays (it is right anyway), `train()` already skips a variant whose predictions exist, so the retry pass found nothing to redo, and the results above include every run. Lesson for the harness: a chain's bash wrapper survived, its python parent did not; a `setsid`-style detachment or running chains from a plain terminal would avoid it.


### 23:45 Coriolis input does not rescue transfer; wind history alone is neutral

`not_us_y1+fs` (Europe + Australia year one, with f and season as inputs) scored on the US regions, R² u / v, against the same model without them:

| region | not US | not US + Coriolis, season |
|---|---|---|
| uswc | −1.50 / +0.28 | −0.94 / −1.77 |
| usegc | +0.17 / +0.09 | +0.22 / 0.00 |
| prvi | −0.10 / −0.50 | −0.03 / −0.76 |
| ushi | −0.01 / −0.43 | −0.02 / −0.35 |

The hypothesis from Phase 1b was that the cross-continent failure might be a missing-input problem: a model that never sees f cannot know the hemisphere or the latitude it is predicting for. Giving it f (and the season) does not help; u improves a little where it was catastrophic and v gets worse, in the uswc case much worse. The US latitudes (f × 10⁴ of 0.5 to 1.1) are inside the range the training set covers (Europe 0.9 to 1.3, Australia −0.5 to −0.9), so this is not extrapolation in f. The likely reading is that f acts as a region label: it lets the network specialise its wind and geostrophy mapping per training region, which sharpens in-sample fit and makes the map it carries to an unseen region more arbitrary, not less. The transfer failure is therefore about the regional relation between SWOT geostrophy, wind and the radar current, not about rotation. `us_wo_uswc_y1+fs` (running) asks the same question within the US.

`us_y1+w` (wind history without f and season) came in at uswc 0.27 / 0.39, usegc 0.43 / 0.51, prvi 0.19 / 0.01, ushi 0.19 / 0.06, against the base 0.29 / 0.41, 0.46 / 0.53, 0.18 / 0.07, 0.20 / 0.06: neutral to a point or two worse. With `+fsw` at 0.29 / 0.40 and 0.43 / 0.52 on the two big regions, none of the three Phase 2 feature sets moves in-region skill beyond seed noise. The wind-history result is negative and clean.

### 22:10 First Phase 2 result: wind history adds no skill; the network's wind response is 1.2 % of wind speed, 30-40° to the right, almost all instantaneous

`us_y1+fsw` (champion plus Coriolis, season and eight wind lags, trained on US year one) finished at 21:54 after the full 54 min budget. Preview R² (u / v) on the clean test rows against the base champion `us_y1`:

| region | champion | + Coriolis, season, wind history | trees (LightGBM, base columns) |
|---|---|---|---|
| uswc | 0.287 / 0.406 | 0.291 / 0.404 | 0.271 / 0.375 |
| usegc | 0.457 / 0.527 | 0.427 / 0.517 | 0.430 / 0.475 |
| prvi | 0.183 / 0.069 | 0.192 / 0.073 | 0.100 / −0.006 |
| ushi | 0.196 / 0.060 | 0.205 / 0.078 | 0.177 / −0.056 |

The wind history changes R² by at most ±0.03 and in no consistent direction (usegc loses, the small regions gain a point or two), which is inside the seed-to-seed spread for usegc and barely outside it elsewhere. So on these radars, with ERA5 at 0.25° sampled at the pass time, eight days of wind history buy nothing the instantaneous wind did not already give. The bootstrap intervals and the `+fs` and `+w` ablations arrive with the chain. Trees on the raw columns sit 0.02-0.08 below the champion, with the gap largest in v and in the small regions, so the champion's engineered block and its ensemble are worth a few points over a strong off-the-shelf learner on the same inputs.

**Response function (figure `wind_response`).** The perturbation rows give the network's partial derivative with respect to the wind at each lag, which is a cleaner object than a skill number. For a +1 m/s wind at the pass time, the predicted current moves by about 0.4 % of that along the wind and 0.6-0.7 % to the right (cross-wind negative), a deflection of about 60° to the right. Each earlier lag adds far less: 0.1-0.2 % at 3 h, a second along-wind bump of 0.2-0.3 % at 12 h with a cross-wind dip to the right at 12 h on uswc and a swing to the left at 24 h, then nothing beyond two days. Summing over all lags, which is the response to a steady +1 m/s wind, gives 1.20 % of wind speed at 28° right of the wind on usegc and 1.23 % at 41° right on uswc. That is the Ekman picture (surface drift a percent or so of the wind speed, to the right in the northern hemisphere, classical surface deflection 45°) recovered from a network that was never told about rotation; the Coriolis parameter is an input to this model, but its sign is the same for every training row, so the rightward deflection is learned from the data. The 12 h and 24 h structure is the right shape for a damped inertial oscillation (inertial period 18-21 h at these latitudes), though with eight lags it is coarsely sampled and the 12 h lag also sits at the opposite phase of the diurnal sea breeze, so I would not lean on it before a finer lag grid. Seasons differ little (May-Sep slightly stronger deflection at lag 0 on uswc). Caveat on the magnitude: lagged winds are correlated (3 h lag r = 0.94 with lag 0), so the network can spread one physical response over several inputs, and single-lag perturbations understate each lag; the sum over lags is the robust number. Compared with the drogued-drifter literature (Ubelmann 2025, about 1-2 % at 15 m), 1.2 % at the top metre is on the low side rather than the stronger, more downwind response the plan expected for a radar; and the linear `geos_cal+wind_lsq` fit on the same year-one rows, which has no network in it, agrees: wind factor 1.10 % at 40° right of the wind on uswc and 0.90 % at 37° right on usegc (from the 2 × 2 wind-to-current coefficient block, along = mean diagonal, cross = half the antisymmetric part). So the network and a least-squares line see the same steady wind response, and the radar's top-metre current follows the wind at about 1 % and 30-40° to the right.

**What this means for the plan.** The mechanism figure exists and is physically sensible, which was the point of Phase 2; the skill gain the plan hoped for does not. The remaining chain runs (`+fs`, `+w`, the transfer reruns with f, `all_y1+fsw`) will say whether the Coriolis input moves transfer, which is now the more interesting Phase 2 question.

### 20:45 David: "commit, push and start on phase 2 all steps. keep a log and create intuitive figures as you go."

Phase 1b committed and pushed (ba448d9). Phase 2 is the wind-history experiment: does the surface current remember the wind of the past days, as Ubelmann 2025 finds with drifters, and does giving the network that history move skill and yield a response function.

**Design choice: build on the frozen rows, not on the pipeline.** The pipeline's `interp_sources` step is working code and the Phase 1b freeze already holds every row's SWOT stencil, radar target, time and position for all 19 regions and 58 cycles. So the new inputs are computed per row from those files and appended as extra columns, nothing in `src/` changes. `scripts/phase2_features.py` writes `experiments/holdout/<rid>_p2.npz` (on Z: through the junction): ERA5 10 m u and v at the SWOT time minus 3, 6, 12, 18, 24, 48, 96 and 192 hours, nearest hour and nearest 0.25° cell (lag 0 is already in the stencil, so it is not duplicated), the Coriolis parameter f = 2Ω sin φ (scaled by 10⁴ so it is order one), and sin and cos of the day of year. Sanity check on prvi: the 3 h lag correlates 0.94 with the stencil's instantaneous wind, the 8 d lag 0.33, as it should. All 19 regions took 90 s. The plan's "cheap extras" (SSH Laplacian, vorticity, strain, Okubo-Weiss, geostrophic advection) turn out to be computed already inside the champion's `_featurize`, so they need no work; the Rossby number is implied once f is an input; the 70 km Gaussian geostrophic pair and the cyclogeostrophic speed need the gridded field rather than a 3 × 3 stencil and are deferred.

**How the champion takes extra columns.** The champion reshapes its input as 8 features × 9 cells for a convolutional path, so extra scalars cannot simply be appended. `scripts/phase2_candidate.py` is the champion file verbatim with one addition: when `params["n_stencil_cols"]` is set, columns after it are standardised and appended to the engineered block, which is exactly what the dense path and the MLP member already consume. Without the parameter the file is the champion. Smoke test on synthetic data with a signal hidden in column 74: R² 0.96, so the extra columns are read.

**Runs (seed 42, same protocol as Phase 1b: train on cycles 001-016, score 017-058).** Feature sets: `fs` = f + season, `w` = the 16 lag columns, `fsw` = both. Chain in `SWOT_L3/science/phase2_train.log`: `us_y1+fsw`, `us_y1+fs`, `us_y1+w` (the ablation ladder for the stacked explained-variance figure: DUACS, SWOT geostrophy, + instantaneous wind which the base champion already has, + f and season, + wind history); `not_us_y1+fs` and `us_wo_uswc_y1+fs` (does the Coriolis input rescue transfer, the question Phase 1b left open); `all_y1+fsw` (the deployable model). About 3 h of GPU.

**Response function without saved weights.** The recipe trains and predicts in one subprocess and keeps no weights, so the perturbation experiment rides inside the test set: for 150,000 clean test rows each from uswc and usegc, copies are appended with +2 m/s added to one wind input at a time (the nine stencil cells of era5_u or era5_v for lag 0, one extra column for each of the eight lags), 18 copies per row, 5.4 million rows in all, with the bookkeeping in `pert_meta.json`. The response at lag L is (prediction with the perturbed lag − prediction of the same row unperturbed) / 2 m/s, averaged over rows and split by season, which is a finite-difference Jacobian of the trained network with respect to the wind at that lag. It costs prediction time only. Disk: every new variant writes a 6-10 GB `data.npz` into `experiments/holdout/` on Z:; C: unaffected.

**Silent deaths and the commit limit (22:50 note).** `us_y1+fs` died at 22:35 after 31 min the same way the trees run had: no traceback, no meta file, parent and child gone together, nothing in the Windows event logs. The commit charge at the time was 54 GB of a 78 GB limit before training even started, and the parent `holdout_eval.py` process was sitting on 10 GB of data-build memory while its training child ran; a failed commit inside the C++ side of torch kills a process without a Python traceback. Fix: the data build now runs in its own child (`--_build_one`), so the parent is lean during training, and a missing meta file is reported with the child's exit code instead of a bare FileNotFoundError. A retry pass is queued after the chain (`SWOT_L3/science/phase2_retry.log`): `train()` skips variants whose predictions exist, so it redoes only the failures, then rescored. If this recurs the page file needs raising.

**Trees as the second learner (21:25 note).** `us_y1@trees` finished in 17 min on the CPU. `us_y1+fsw@trees` died silently after 8 min with no traceback and no meta file while the GPU chain held about 25 GB; memory contention is the likely cause, so it is queued to rerun once the GPU chain ends, followed by a final rescore.

**Trees as the second learner.** The plan asks for RF and MLP alongside the champion. The champion already contains the lineage MLP as its second ensemble member, so a separate `ann` run would duplicate it; the tree model is the pipeline's `rf` backend, LightGBM, and this build has no CUDA tree learner, so `scripts/phase2_trees_candidate.py` runs it on four CPU threads concurrently with the GPU chain (`SWOT_L3/science/phase2_trees.log`): `us_y1@trees` on the base columns and `us_y1+fsw@trees` on the Phase 2 columns, reusing the champion folders' `data.npz`. Trees see raw columns with NaN handled natively, no featurisation, so the comparison also says how much of the champion's edge is its engineered block.


### 11:15 David: "i need a really simple explanation of this written somewhere"

David asked why the bars in `loro_us` do not sit at the mean of the seed dots. The bar scores the seed-averaged prediction (an ensemble), the dots score each seed alone; averaging predictions cancels the seeds' independent errors, so the ensemble beats a typical single seed wherever the seeds disagree. A plain-language section was added at the end of `docs/glossary.md` covering seeds, ensembles against single-seed scores (with a toy example), how to read R² and %ΔRMSE, y1, LORO and cell climatology, plus LORO and y1 as glossary entries. The figure title now says the same in one line.

### 11:05 David: "are there figures that demonstrate these results"

The grid averages u and v, which hides the shape of the failure, so `docs/figures/holdout/loro_us` was added (`fig_loro` in `holdout_eval.py`): grouped bars of R² per component for uswc, usegc, prvi, ushi under the five training sets that matter, single-seed values as white dots. It shows in one glance that the leave-one-region-out bar drops below zero in u for three of four regions while staying near zero or positive in v, that the in-training dots sit on top of each other, and that the out-of-region dots scatter.

### 05:35 Results: the recipe does not transfer between US regions either; seed noise is small

Chain finished 05:31 (10 retrains, 5.2 h of GPU; `SWOT_L3/science/holdout_loro.log`). Results rescored into `experiments/holdout/results.{json,md}` and the four figures redrawn; `transfer_grid` now carries a "US w/o own region" column.

**Leave-one-region-out (LORO) within the US.** Each of the four scorable US regions, predicted by the champion recipe trained on year one of the other five US regions (R² u / v, %ΔRMSE against calibrated geostrophy; own-continent model in brackets):

| held out | US without it | US (own) | all 19 | not US |
|---|---|---|---|---|
| uswc | −0.36 / +0.01 (+23 / +9 %) | +0.29 / +0.41 | +0.28 / +0.41 | −1.50 / +0.28 |
| usegc | −0.43 / +0.35 (+44 / +9 %) | +0.46 / +0.53 | +0.45 / +0.54 | +0.17 / +0.09 |
| prvi | +0.12 / 0.00 (−1 / +1 %) | +0.18 / +0.07 | +0.17 / +0.06 | −0.10 / −0.50 |
| ushi | −0.01 / +0.03 (+6 / −1 %) | +0.20 / +0.06 | +0.17 / +0.02 | −0.01 / −0.43 |

So the answer to the question the experiment was built to ask is the sobering one. Holding out a single US network while keeping the hemisphere, the latitude band and the processing chain the same still destroys the skill: the held-out region is predicted worse than calibrated geostrophy in three of four cases, and the failure has the same shape as the cross-continent one, u collapsing to a negative R² while v keeps some skill. prvi is the exception, where the held-out model is about level with geostrophy, but prvi has little skill to lose. The recipe is therefore learning something specific to each network (or to each region's regime, which within the US is confounded with the network: the California Current, the Gulf Stream shelf, Puerto Rico and Hawaii are four different oceans), not a general map from SWOT geostrophy and wind to surface current. Adding a region to the training set fixes that region (the `all` column) without hurting the others, so the practical rule for the paper is "train on every network you intend to predict", and the claim of spatial generalisation is withdrawn rather than qualified.

**Seed spread.** Three seeds (42, 43, 44) for `us_y1`, `all_y1` and `not_us_y1`; single-seed R² is stored as `per_seed_r2` in `results.json` and printed in `results.md`. For the in-training models the spread is ±0.01 in R² (uswc us_y1 u: 0.282, 0.285, 0.284; usegc us_y1 v: 0.521, 0.520, 0.532), so the differences between `us_y1` and `all_y1` in the US (0.00 to 0.03) are within seed noise, as suspected. For the out-of-region model the spread is an order of magnitude larger (uswc not_us_y1 u: −1.35, −1.58, −1.71; usegc not_us_y1 v: +0.13, +0.14, −0.04), which is itself informative: a model extrapolating off its training manifold is unstable from seed to seed, while one interpolating is not. The three-seed mean prediction is now what the tables and figures show for those three variants; the headline US numbers moved by at most 0.01.

**What changes in the plan.** Phase 1b is closed except for the latitude-aware inputs, which move to the start of Phase 2. The LORO result sharpens what that experiment can show: if a Coriolis-scaled input does not rescue the within-US transfer, the missing information is not a hemisphere sign but the regional regime itself, and the paper should say so.

### 00:25 David: "can we finish phase 1b? ... let's do 1 and 2 for now."

Two of the three open Phase 1b items launched as one unattended chain (log `SWOT_L3/science/holdout_loro.log`); the third, latitude-aware inputs, moves to the start of Phase 2 where the Coriolis parameter is a planned input anyway.

**Why these two.** Every number in the 2026-11-11 table rests on one training run per training set, so a gap of a point or two between, say, `us_y1` and `all_y1` cannot yet be told from initialisation noise. Seeds 43 and 44 for `us_y1`, `all_y1` and `not_us_y1` give a three-seed mean prediction (the scorer averages every `pred_seed*.npz` in the variant folder, unchanged) and, new, a per-seed single-run R² stored as `per_seed_r2` in `results.json` and printed under each region's table in `results.md`, so the spread is on the record. The leave-one-continent-out failure confounds two things: the model never saw the physical regime, and it never saw the particular radar network. Four new training sets (`us_wo_<rid>_y1`: the five other US regions, held-out region scored) separate them. If uswc is predictable from the other five US networks, the continent failure is about regime (latitude, hemisphere, shelf), not about memorising a network; if it fails inside the US too, the recipe is learning network-specific structure. Only uswc, usegc, prvi and ushi are held out, because gak and glna have no clean test rows to score.

**Changes.** `holdout_eval.py`: `LORO` dict merged into `VARIANTS`; `_variant_preds` returns the per-seed list; `score_all` records `per_seed_r2`; `write_md` prints it; `transfer_grid` gets one column "US w/o own region" (each US row shows its own held-out model) instead of four nearly empty columns. GPU estimate: four LORO retrains at about 30 min, six seed retrains (2 x 30, 2 x 35, 2 x 10 min), about 4.5 h in all, then rescore and figures. Disk: each new variant writes a 5-6 GB `data.npz` into `experiments/holdout/`, which is a junction to Z: since last night, so C: stays at 269 GB free.

## 2026-11-11 — Radar targets for cycles 017-058; the out-of-time evaluation

### 01:40 David: "do those three steps. what do i do after that?"

Three steps from the status report: the 25-hour radar targets (colocation) for cycles 017-058, ERA5 Sep-Oct 2026, and commit/push. The commit went out as 6baba3a. The NCAR mirror still ends at Aug 2026, so ERA5 has nothing to fetch yet; the README line reruns it. The colocation could not use `build_science_colocations.py --phase hfr`: it reads the radar from the S3 aggregates, which end in 2024/2025 anyway, and it skips any target that exists. `build_hfr_multires.py` reads the local hourly archives on Z:, so it got an append mode (cycles already in the pkl are kept; only cycles present in the SWOT pkl and absent from the target are colocated) and six new default-resolution targets for the US regions (uswc/usegc/glna/prvi/ushi 6 km, gak 2 km) that are saved to `hfr_science_<rid>.pkl` as well as the per-resolution name. Three streams by continent from 01:43. Australia finished 02:03 (159 to 530 colocated passes per region over the 42 new cycles; the "skipped" passes have no radar within 36 h); glna's empty cycles line up with the Great Lakes winter shutdowns and the NCEI archive ending Aug 2026. Europe and the US streams were still running at 02:20; usegc, with 60 passes per cycle on per-hour files, is the long tail.

The answer to "what after that": the extended set makes three things possible that the Phase 1 tables could not do, a true out-of-time test (train year one, score 42 later cycles), a spatial generalization test across continents, and the wind-history experiment at nineteen latitudes. David: "ok once that is done, proceed with headline evaluation. come up with some intuitive and clear visualization to portray the results. i agree that spatial (and temporal) generalization is important, and i would like to test that too. so we retrain alphaevolve?"

### 22:10 Results of the out-of-time and out-of-region evaluation

The chain finished at 21:51 (uswc froze in six chunks, the seven retrains took 32, 9, 5, 35, 11, 35 and 35 minutes in the order us, eu, au, all, not-us, not-eu, not-au, which is training time scaling with rows under the recipe's early stopping; scoring with 1000 block-bootstrap draws took four minutes). Three regions have no clean test rows and are skipped: glna (the lake record ends with the winter shutdowns and the NCEI archive), gak (93 rows; the radar record there stops at cycle 036) and eu_gbight (its radar record ends in 2023, so the region is training-only). The test window ends on 2026-08-31 for every region because the ERA5 mirror ends there; the US radar archives end at cycle 055 as well. Two things to keep in mind when reading the numbers: uswc and usegc hold 4.4 M and 4.2 M of the 11 M scored rows, so any pooled statement is a statement about those two; and the calibrated-geostrophy reference is broken for au_cof (R² of -15.65 for u from a year-one calibration on a small, noisy set), so au_cof's percent-RMSE columns mean nothing and its R² is what to read.

R² (Nash-Sutcliffe, mean of u and v) on cycles 017-058, every model trained or fitted on cycles 001-016:

| region | rows | calibrated geostrophy | DUACS calibrated + wind | champion, own continent | champion, all 19 | champion, other continents |
|---|---|---|---|---|---|---|
| uswc | 4.4 M | 0.13 | 0.35 | 0.34 | 0.34 | -0.55 |
| usegc | 4.2 M | 0.38 | 0.46 | 0.49 | 0.50 | 0.15 |
| prvi | 293 k | 0.07 | 0.21 | 0.11 | 0.11 | -0.42 |
| ushi | 96 k | 0.06 | 0.13 | 0.13 | 0.10 | -0.17 |
| eu_biscay | 135 k | 0.07 | 0.19 | 0.21 | 0.23 | 0.14 |
| eu_galicia | 258 k | 0.04 | 0.37 | 0.39 | 0.36 | 0.20 |
| eu_wmed | 507 k | 0.24 | 0.29 | 0.30 | 0.24 | 0.11 |
| eu_tirlig | 120 k | 0.21 | 0.24 | 0.25 | 0.28 | 0.20 |
| eu_norway | 255 k | 0.25 | 0.33 | 0.48 | 0.42 | -0.10 |
| au_rot | 15 k | 0.12 | 0.37 | 0.24 | 0.25 | 0.04 |
| au_turq | 349 k | 0.09 | 0.14 | 0.13 | 0.07 | -0.05 |
| au_cof | 27 k | (broken) | n/a | 0.21 | 0.30 | -0.85 |
| au_newc | 65 k | 0.11 | 0.22 | 0.24 | 0.12 | -0.03 |
| au_sag | 51 k | -0.01 | 0.45 | 0.34 | 0.10 | 0.11 |
| au_nwa | 44 k | 0.11 | 0.31 | 0.09 | 0.03 | -0.18 |
| au_corl | 194 k | 0.04 | 0.11 | 0.05 | 0.03 | -0.17 |

Full tables with intervals and percent-RMSE columns are in `experiments/holdout/results.md`; `results.json` has the per-cycle numbers.

Out of time, the recipe holds. Retrained on year one and scored on the next two years, the own-continent champion beats calibrated geostrophy in 13 of the 16 scored regions, and in the US and Europe it sits level with or above the strongest baseline (DUACS calibrated with a fitted wind response): uswc 0.34 against 0.35, usegc 0.49 against 0.46, eu_galicia 0.39 against 0.37, eu_norway 0.48 against 0.33. The percent-RMSE gains against calibrated geostrophy are the same size as in the Phase 1 tables (uswc -13 percent, usegc -9, eu_galicia -20, eu_norway -17). Drift over the two years is small. The per-cycle median gain of the own-continent champion in the second test year (cycles 034-058) against the first (017-033): uswc -10.7 then -13.8 percent, usegc -9.6 then -9.1, ushi -6.5 then -3.7, eu_galicia -20.9 then -14.5, eu_norway -19.4 then -16.9, eu_wmed -5.3 then -3.1; prvi, eu_tirlig and the Australian shelf regions sit near zero in both years. Where there is any erosion it is a few points, not a collapse, and the calibrated baselines erode by the same amount in the same regions, which says the drift is in the data (radar coverage, SWOT reprocessing state) rather than in the network.

Out of region, in the leave-one-continent-out sense, it fails, and the failure has a shape. Trained on Europe and Australia and applied to uswc, v keeps an R² of 0.25 (about the calibrated-plus-wind baseline) while u collapses to -1.35; trained on the US and applied to Europe, skill stays positive everywhere (0.07 to 0.20) but well below the own-continent 0.21 to 0.48; trained on Australia alone (509 k rows, the smallest set) and applied anywhere else it is negative across the board. One component blows up in magnitude while the other survives, and the damage grows with the distance between the target regime and the training mix. The reading: the model takes 72 raw columns in metres per second and no coordinates, so it cannot know where it is, but the feature distributions tell it anyway, and the same surface slope maps to a different velocity at a different latitude (the 1/f factor applies to the wind-driven response too), while the European and Australian shelves are far more tidal than the US west coast. A network tuned to the US range of those relationships extrapolates on Norwegian or Australian inputs and extrapolation in a nonlinear model gives magnitude blow-ups. It is a coverage problem, not a capacity one: the all-19 model recovers the own-continent skill in the US and Europe at no cost (uswc 0.34, usegc 0.50, eu_galicia 0.36, eu_norway 0.42), so one network can hold these regimes at once as long as it has seen them. In Australia the all-19 model loses to the own-continent one in four of seven regions (au_newc 0.12 against 0.24, au_sag 0.10 against 0.34), which is what one expects when seven small regions are 8 percent of the training rows.

The honest claim is therefore narrower than "a recipe found on one coastline transfers": the recipe transfers in time, with two more years and little drift, and it transfers in space only when the training set covers the target's regime. Australia is the weak spot either way: the regions are small and DUACS plus wind beats the champion in au_rot, au_nwa and au_sag, which also means those regions are the right place to test whether a latitude-aware input fixes the transfer.

Next, in order of cost: a leave-one-region-out within a continent (train on five US regions, score the sixth) to separate "never saw this regime" from "never saw this continent"; then latitude-aware or latitude-invariant inputs (add sin(latitude), or scale velocities and winds by f, or standardise each region's columns by its own year-one statistics) and a rerun of the not-US variant to see whether the u blow-up goes away; seeds 43 and 44 for us_y1, all_y1 and not_us_y1 so the headline numbers carry a seed spread. The second search (fitness on 017-030, holdout 031-058) is not justified by the drift curve: the recipe did not lose skill with time, so a time-aware search has nothing obvious to fix.

Figure fixes on the way to this entry: per-cycle dates had been written with seconds read as days (year 4.7 million; the scorer now converts through `datetime64[s]`); a list of `np.datetime64` scalars plots as raw integers, so the time axis takes a datetime64 array and python dates; the cmr10 font has no superscript two, no underscore and no "<", so those go through mathtext; the own-continent outlines in the grid had compared a continent name to a region list and never drew; map numbers collided in the European and Australian clusters and were dropped (the grid carries them); lines in the drift figure no longer bridge radar gaps.

### 23:40 David: "is there a way we can denoise this RMSE change plot? is that an honest move?" then "yes do 2 plus 3"

The per-cycle drift figure is noisy because each 21-day cycle holds a few dozen passes (a handful in prvi, au_rot, au_sag), so the ratio of two RMSEs computed on small samples jumps around; that is sampling noise and summarising it is honest as long as the summary is a statistic one can defend and the raw points stay visible. Added `skill_through_time_quarterly`: the scorer now keeps per-pass sums of squared error per model (`per_pass` in `results.json`), which is all that pooled RMSE over any window and a bootstrap over passes need. Each panel shows the percent RMSE change against calibrated geostrophy pooled by calendar quarter with a 95 percent interval from 500 resamples of passes, the single-cycle values as faint dots, and for the own-continent champion, the all-regions champion and DUACS plus wind a linear trend fitted to the per-cycle values weighted by rows, with the slope in percent per year and its bootstrap interval printed in the panel. Reading: uswc and usegc have slopes of about -1 to +1 percent per year with intervals straddling zero, so no erosion over two years; prvi shows a small positive slope for all three (+1.6 to +5.3), the baselines included, which says the reference moved rather than the model; eu_galicia's +7 to +9 per year comes from a record that thins out in 2026 (two passes per quarter at the end) and the interval reaches zero; the Australian panels with wide intervals (au_rot, au_sag, au_newc) have too few passes per quarter for the slope to mean anything, and the figure says so by its error bars. The per-cycle figure stays as the raw view.

### 23:20 David: "create a bibliography of data sources in bibtex format, find a good place to save all of it"

`docs/data-sources.bib`: one entry per dataset or service the pipeline reads (SWOT L3 LR SSH Expert v3.0 with its CNES DOI and the Fu et al. 2024 GRL paper; the AVISO orbit shapefiles; the NCEI HF radar RTV archive, which has no collection DOI, the radial-velocity accession's DOI is noted so nobody cites it for the totals; the European HFR Node with the JERICO-NEXT QC report it points to; IMOS ACORN with the IMOS citation form; ERA5 as the CDS dataset DOI plus Hersbach et al. 2020 plus the NCAR AWS mirror actually read; the DUACS reprocessed and near-real-time products; GOES ABI L2 SST). Access dates are the mirror-build days from the replication guide. Two DOIs copied from provider catalogues are marked "verify" (NCAR ds633.0, the DUACS NRT product). `docs/replication.md` section 2 now points to the file. Lives in `docs/` because the data story is part of the replication guide; `papers/` holds the literature PDFs, which have no bib yet.

### 22:40 David: "we are running low on hard drive space once again. think about what we can move over to Z"

C: had 21 GB free of 952. The audit: `experiments/<rid>/flattened/` held 190 GB of flatten caches (usegc 109 GB, uswc 51 GB, including today's six chunk pickles per region and the July and October caches), `experiments/holdout/` held 55 GB of which 37 GB were seven identical copies of the 16 M-row test matrix (one `data.npz` per retrain variant), `cache/` holds 50 GB of interp_sources pickles, and the two biggest radar pkls existed twice (`hfr_science_<rid>.pkl` and its `_6km` twin, 8.1 GB and 3.4 GB). Done tonight: every `flattened/` folder and `experiments/holdout/` moved to the same relative path under Z: with a junction left behind (robocopy /MOVE, log `Z:\...\SWOT-data-analysis\logs\move_to_z_20261111.log`), the twin pkls replaced by NTFS hard links (11.5 GB back at once), and a 2.2 GB temp file from the crashed freeze deleted. The move finished at 23:35 (usegc 38 min, uswc 16 min, holdout 21 min); C: went from 21 GB free to 268 GB free. `cache/` and the model weights under `experiments/<rid>/{ann,rf}/` are the next candidates. The rule now lives in `CLAUDE.md` ("DISK SPACE"): before any job that writes more than about 1 GB, decide whether the output belongs on Z:, and keep the junction mechanism so scripts never change.

### 18:34 David: "yes do steps 1-5. keep everything recorded and logged."

usegc froze in six chunks by 16:32: 8.3 M rows over cycles 001-055 (the NCEI archive ends before cycle 056), 6.0 M of them in the test cycles; the process peaked near 69 GB of commit even chunked, so Windows grew the page file to 25 GB on its own. With 18 of 19 regions frozen and David's go, one chained run started at 18:34: freeze uswc (chunked), the seven year-one retrains in order us_y1, eu_y1, au_y1, all_y1, not_us_y1, not_eu_y1, not_au_y1 (seed 42, GPU, one at a time), then scoring with 1000 block-bootstrap draws and the three figures. Log `SWOT_L3/science/holdout_run.log`. Expected finish around 02:00 on Nov 12. Results entry follows when it lands.

### 15:50 usegc does not fit; chunked flatten

All nineteen colocations finished at 15:27 (usegc last: 3,150 colocated passes over cycles 017-058, 8.5 GB pkl; the per-cycle checkpoint save made the last cycles take 13 minutes each). The usegc freeze then died in flatten with `_ArrayMemoryError: Unable to allocate 2.58 MiB` while nothing else heavy was running: the SWOT and radar pkls plus 60 passes times 58 cycles of 72-column frames exceed the machine's 72 GB commit limit by themselves. The preset pkls load whole whatever the cycle range, so the relief is in the freeze: shared steps run once from their caches, then `step_flatten` runs on ten cycles at a time (`--chunk 10`; each chunk gets its own flatten cache name through `cycles_start`/`cycles_end`) and the rows are extracted and the chunk freed before the next. Output identical to the one-shot path; only peak memory changes.

### 11:35 Resume after the memory kills; one NCEI file quirk

Overnight the three jobs died from the Windows commit limit (59 GB held by browsers and chat apps, not by us). David said "continue" at 10:29 with 51 GB of commit free, so the US colocation resumed from its per-cycle checkpoint (ushi at cycle 040) and the four remaining European freezes ran beside it; all six European regions were frozen by 10:55 (eu_wmed is the biggest at about one million rows). ushi and prvi colocated and froze by 11:27. The uswc colocation then crashed at cycle 026 with `ValueError: coordinate 'time_run' not present in all datasets.`: some NCEI hourly files carry a `time_run` scalar coordinate (the model run time of the near-real-time product) and others do not, and `xr.concat` refuses to join them. `slab_mean` in `build_hfr_multires.py` now drops every non-index coordinate (`reset_coords(drop=True)`) before the concat; only u, v on (time, lat, lon) are needed for the 25-hour mean. Resumed from the cycle-025 checkpoint.

### 02:00 Retrain the champion, do not rerun the search

The question came up three times in different forms and the answer is worth recording. The champion `gen031_00` is a training recipe; every use retrains it from scratch (about 27 min on the GPU). The search ranked recipes by training them on cycles 001-012 and scoring on 013-016, so it already used year one the only way a search can: with a scoring set carved out of it. Rerunning the search "on 1-16" would be the same procedure with different dice (wall-clock budgets and the LLM mutator make it nondeterministic) and would produce a second champion of unknown relation to the published one. The evaluation instead refits the chosen recipe on all sixteen cycles of year one, the standard refit-after-selection step, and scores it once on 017-058, which no decision in the chain ever saw. The only search worth running later uses the new data for selection: train 001-016, fitness 017-030, holdout 031-058; that costs GPU days and belongs after the drift curve is seen.

Design of `scripts/holdout_eval.py` (new): freeze every region's rows for all cycles through the pipeline's own shared steps and flatten (cache names carry `_1_58`, so nothing stale is reused; the glna freeze reproduces the old evolve test rows exactly, 109 rows for cycles 13-16); seven retrains of the recipe on year one (US, Europe, Australia, all, and leave-one-continent-out), training rows in chronological order so the recipe's internal validation slice is the latest 10 percent; baselines fitted on the same year-one rows per region; scoring as in `baselines_eval.py` (clean pairing, SWOT-valid rows, block bootstrap over cycle and pass, percent RMSE change against calibrated geostrophy), plus per-cycle skill for the drift figure. One pipeline trap found on the way: `interp_to_swot` takes the nearest ERA5 hour with no tolerance, so passes after the end of the ERA5 record (2026-08-31) would silently get the last hour's wind; those rows are flagged and excluded. DUACS daily maps for Jul 2024 to Oct 2026 were pulled for all nineteen regions from Copernicus (free; the tail comes from the near-real-time product, recorded per day in the file). Figures planned: skill through time per region with the training year shaded, the 19-by-10 transfer grid, and a world map of out-of-continent R².

## 2026-11-09 — ERA5 winds for the 13 new regions; last two movies and the SWOT-era cuts

### 22:52 David: "yes do those three tasks. go / and do ERA5 winds"

The three render steps that the memory kill of Nov 8 had interrupted were restarted as one sequential chain (usegc re-render from 2024-07-01, then the North America continent from the same date, then `--assemble-only --since 2023-04-01` for every region and continent). Logs `render_S6.log`, `render_S7.log`, `render_since.log` and `chain3.log` on Z: under `archive/hfr_anim/`.

ERA5: `build_era5_winds.py --mission science` for the six European and seven Australian regions, from the public NCAR mirror `s3://nsf-ncar-era5` (AWS Open Data, anonymous, egress paid by the bucket owner, so $0; the estimate given before launch was ~36 GB streamed). Window Jul 2023 to Jul 2024, the same window the US pkls have, i.e. science cycles 001-016.

### 23:15 ERA5 was 20 minutes into the first month with nothing written

The script opened each monthly file lazily through `s3fs` and subset it once per region. The NCAR files are 1.5 GB per variable per month, gzip-compressed HDF5 with chunks of 27 h x 139 lat x 277 lon, so every region pulled its own chunk columns for the whole month and the thirteen regions (clustered in two places on the globe, so largely the same chunks) re-fetched the same bytes with no cache between them. At the ~40 MB/s the connection gives, the first month alone was heading past 30 minutes. Fix: one `fs.cat()` GET per file into memory (`io.BytesIO`, 1.5 GB), then `xr.open_dataset(engine="h5netcdf")` on the buffer and all thirteen subsets locally. Months then took ~2 minutes each; the 13 months finished at 23:46 and the thirteen pkls were written (8 to 60 MB each, 9528 hours, 10x10 to 24x24 cells). The process exited 139 (segfault in the h5netcdf/s3fs teardown after its own "done." line); the pkls check out: hourly axis without gaps, longitude monotone after the prime-meridian stitch for the western Med (-1.0 to 4.0), winds within +-23 m/s, no NaNs.

Still open: the same winds for cycles 017-058 (Aug 2024 to Oct 2026, 27 more months for all 19 regions, ~80 GB more streamed, $0) so the new cycles can be used as test rows with the full feature set. Not launched; needs David's word.

### 03:15 (2026-11-10) The campaign is complete

Chain finished at 03:11: usegc movie (5423 frames, 60 MB, 23:45), North America (6127 frames, 55 MB, 02:12; 858 frames each redone from 2024-07-01 so the SWOT panel runs to Nov 2026), then the 22 SWOT-era cuts (1315 frames each, 2023-04-01 to 2026-11-05, 13 to 71 MB; 03:11). Every HFR+SWOT product now exists: 19 region movies, 3 continent movies, 22 `_since2023` cuts, 3.1 GB on Z: behind the `docs/figures/hfr_animations` junction. The continent re-render ran at 7 to 9 s per frame instead of 4.6 because the ERA5 stream shared the CPU; sequential jobs would have been faster in total.

What the campaign leaves in place: the full radar records for 19 regions (US 2006/2012 to Aug 2026 from NCEI, Europe 2016/2019 to Oct 2026, Australia 2009 to Nov 2026) as hourly archives on Z:, every SWOT science cycle 001-058 regridded into each region's pkl, ERA5 10 m winds Jul 2023 to Aug 2026 for every region, and the movies above. Not done: the colocation `hfr` phase (25-hour radar targets) for cycles 017-058, so the new cycles are not yet training or test rows; Sep-Oct 2026 ERA5 (mirror lag); COSYNA radar after Jun 2023 (the node hangs on those months).

### 23:55 David: "yes get all that ERA5 too"

The NCAR mirror ends at Aug 2026 (listing checked), so the extension is Aug 2024 to Aug 2026, 25 months, 19 regions; Sep and Oct 2026 are not on the mirror yet and the same command picks them up when they appear. `build_era5_winds.py` got a `--months START END` override and an append mode: when a region's pkl exists only the requested months absent from its time axis are fetched, cut, concatenated onto the existing record and saved, so the US pkls were extended in place rather than rebuilt. Launched 23:58 next to the North America render (log `SWOT_L3/science/era5_ext.log`).

### 00:57 (2026-11-10) MemoryError on the usegc concat; per-month disk cache

uswc saved (Jul 2023 to Aug 2026, 27,792 hours, 791 MB), then the usegc concat failed with `Unable to allocate 1.15 GiB` while 21 GB of RAM was still free: the process held every region's 25 months in memory on top of the two 1.5 GB file buffers, the North America render held ~25 GB, and the Windows commit limit (RAM plus page file) was what ran out. Everything streamed for the other 18 regions was lost. Fix: every (region, month) subset is pickled to `experiments/<rid>/era5/_months/` the moment it is cut, the final concat reads one region at a time and deletes its month files after the save, and a month whose regions are all cut already is not downloaded again, so a crash costs one month and the run resumes. Rerun 01:00 to 02:10 (log `era5_ext2.log`; ~2 min per month alone, ~5 min while the render was on the CPU). All 19 science pkls now span 2023-07-01T00 to 2026-08-31T23 hourly without gaps or NaNs (checked), 16 MB (glna) to 2.46 GB (usegc). Both ERA5 runs exited 139 after their own "done." line, a segfault in the h5netcdf/s3fs teardown, harmless.

## 2026-11-07 — Full radar records, every SWOT cycle, HFR+SWOT animations per region and continent

### 01:35 What David asked and the plan

David's answer to "how much more can we fetch?" was: do (1) refetch the US gaps and (2) extend Europe and Australia, fetch all SWOT cycles, save to Z:, and make animations of HFR and SWOT across all times, per region and per continent. Everything here is free HTTP or the AVISO SFTP account; nothing touches S3.

Server inventory before starting: the European node answered again (it had timed out the evening before) and its aggregated datasets run from 2019; IMOS ACORN holds Rottnest 2010-2026, Turquoise Coast and South Australia 2009-2026, Coffs 2012-2026, Newcastle 2017-2026, Coral Coast 2019-2026, North West Shelf 2021-2026 (Capricorn Bunker and Bonney Coast end in 2017 and have no region config, so they were left out). AVISO's `l3_lr_ssh/v3_0/Expert` has two folders: `reproc` with science cycles 001-032 (plus the calval 474-578) and `forward` with 032-058, cycle 058 ending 2026-10-24; granules are only 11 MB, so the 90 s per granule seen in the first campaign is SFTP latency, not volume. HFRNet's THREDDS server resolved in DNS but refused every connection, so the US part waits.

### 01:40 Radar fetches launched

Three background jobs write to the Z: archive: European node networks in two streams (EUSKOOS, Galicia, Ibiza, DeltaEbro, ICATMAR in one; TirLig, ARPAS, Vestlandet in the other, followed by COSYNA restricted to 2019-01 .. 2023-06 because German Bight requests from Oct 2023 are what hung the node last time), each 2019-01 .. 2026-10, and the seven active IMOS sites 2009-01-01 .. 2026-11-06. Rates at launch: Biscay months in 15 s, TirLig months (30 MB) in 45 s, IMOS about 12 files per second, so Europe takes a few hours and Australia about a day. `hfr_convert_networks.py` got `--start/--end` so the monthly archives can be extended over the new months afterwards (it skips months already converted).

### 01:50 SWOT cycles 017-058 for all 19 regions

`build_science_colocations.py` now lists both the reproc and forward folders per cycle (reproc wins when a pass is in both), takes `--cycles 017-058`, and a `--manifest-tag` so parallel workers keep separate manifests and temp granules; the first launch without the per-worker temp file had four processes overwriting one `_tmp_granule.nc`, caught within minutes and relaunched. The pkl phase changed from "exists, skip" to append mode: an existing pkl is loaded and only cycles with local segments that it lacks are regridded and added, which is what lets the US regions (whose cycle 001-016 segments were deleted after the S3 upload) extend without re-downloading. Four workers over cycles 017-027, 028-038, 039-048, 049-058; 184 unique passes per cycle across the 19 regions; measured 65 s per granule per worker, so the 7,700 granules take about a day and a half.

### 02:05 HFR gap fetcher for HFRNet (ready, server down)

`fetch_hfrnet.py` compares the local archive's hours per calendar month with the server's time axis and plans (a) months with no local hours at all and (b) everything after the last local hour; partly present months are left alone so no hour is duplicated when the hourly readers concatenate. Output is one zlib month file in the archive's own naming (`<rid>_6km_Resolution_Hourly_RTV_best_YYYYMM01_YYYYMMDD.nc4`, u/v/hdop/number_of_sites), fetched a day per DAP request. From the frame census the empty months after each network matured are: uswc 2015-04, 2015-06, 2016-06, 2017-06; usegc 2025-01 .. 2025-06; prvi 2023-10 (its 2010-2013 and 2017-18 holes look like real outages and are also planned, cheap to try); ushi 2013-01, 2022-03..05, 2022-08..09, 2023-10; glna 2023-10, 2024-09..10, 2025-02; gak none. Plus the tails: every US archive ends between Apr and Jul 2025 and the server runs to the present. A background probe retries the server every ten minutes and the fetch starts when it answers.

### 02:10 HFR and SWOT side by side

`animate_hfr_swot.py`: left panel the daily-mean radar current, right panel the SWOT L3 geostrophic current (`ugos_filtered`, `vgos_filtered` from the regridded pkls, science and calval) on the swaths that crossed the box that day, same cmocean speed scale 0-1 m/s and the same arrow scale so the eye compares them directly. One frame per calendar day over the union of the two records, blank panels where a source is missing; when no pass fell on a day the most recent one up to ten days old is drawn and the title gives its age, because a region sees SWOT only every few days and a mostly-empty panel reads as broken. Radar is reduced once to a daily-mean cache per region and year (NetCDF on Z:, about 1 MB per year for the small regions) that is rebuilt only when the archive gets newer files, and a rebuild deletes that year's frames for the region and its continent so they re-render; new SWOT cycles are handled by `--redo-from`. Continents (North America, Europe, Australia) reuse the same figure with every region's grid drawn on one map, panels stacked when the box is wide. A Rottnest test frame on 2023-08-03 showed the two ascending/descending passes next to the radar field, about 1 s per frame. Four render jobs are running (uswc with the Australian regions; usegc with the European ones; prvi, glna; ushi, gak), continents after all caches exist. The region frames made yesterday under `archive/hfr_anim_frames/` are untouched; this is a second product.

### 02:10 (2026-11-08) C: at 98 %: movies and SWOT pkls moved to Z:

David saw C: down to 19.5 GB. The repo's `experiments/` holds 88 GB (pkls, colocations, targets) and `cache/` 14 GB, both from before; the day added 2 GB of movies, and the pending pkl append would add about 25 GB (usegc's 3.3 GB pkl grows with 42 more cycles). Moved `docs/figures/hfr_animations/` and the 19 `experiments/<region>/swot_cycles/` folders (8.5 GB) to the Z: mirror of the repo and left directory junctions in their place, so every path in the scripts and the app still resolves; deleted the 3.4 GB of Nov 5-6 HFR-only frames under `archive/hfr_anim_frames/` on C: (David: do not save frames; the daily MP4s exist, the coverage table in docs/model-data.md stays as computed). C: free went from 19.5 to 33 GB.

### 01:30 (2026-11-08) SWOT-era cuts

David watched a movie and saw no SWOT: at 24 fps the prvi film is 3 min 55 s for 2010-2026 and SWOT exists only from 2023, so the right panel is empty for the first 3 min 10 s and the comparison year is a 15 s stretch near the end (and blank again after Jul 2024 until the new cycles are appended). `animate_hfr_swot.py --since 2023-04-01` now also writes `<name>_hfr_swot_since2023.mp4` from the frames on or after that day; with `--assemble-only` it writes only the cuts. Queued to run after the Jul-2024-onward re-render.

Overnight (Nov 7-8): all radar fetches finished (Europe 10 networks, IMOS 7 sites at ~500k hourly files, NCEI 47k files for the US gaps and the Apr-2025 to Aug-2026 tails); all converted; the six US and seven Australian region movies re-rendered on the full records; North America and Europe continents done; Australia continent rendering. SWOT: 26 of 42 cycles complete by 01:00 with twelve workers (four more added at 23:40 on the tail of each range); the download end triggers the pkl append (three parallel jobs) and five re-render jobs for every frame from Jul 2024 on. Three processes (the North America render and the Coffs and South Australia converters) died silently at 18:33 on Nov 7 with nothing in their logs or the system log; all were resumed from where they stopped, and the monitor line now counts live python processes.

### 12:20 HFRNet is gone; the US record lives at NCEI

The Scripps HFRNet THREDDS server never answered (its DNS resolves, connections time out) because CORDC retired it: IOOS now points real-time totals at NDBC's THREDDS (`dods.ndbc.noaa.gov/thredds/catalog/hfradar.html`) and the CoastWatch and PacIOOS ERDDAPs mirror that, but all of them hold only the last three months (Aug to Nov 2026). The full record is NOAA NCEI's HF radar RTV archive, plain HTTPS directory listings by year, month and region, one NetCDF per hour from June 2006 to Aug 2026 (the archive lags about three months). Most hours up to mid-2025 exist twice, an SIO file (the HFRNet product, ~280 KB for the West Coast) and an NDBC one (~120 KB); from Aug 2025 there is one producer under a new `rtv-<region>-6km-uwls_v1r0_...` naming. `fetch_hfrnet.py` was rewritten for it: same plan logic (empty local months plus everything after the last local hour), files saved in the archive's own one-per-hour naming so every reader picks them up, SIO preferred, 25-hour averages skipped, eight download threads. The plan: uswc 24 months, usegc 19, gak 13, glna 20, prvi 33, ushi 21, about 95,000 files and 25 GB; two streams started at 12:22. April 2015, the first uswc hole, has its full 1,440 files on NCEI, so those holes were fetch gaps in our archive, not outages.

### 06:40 Continent maps: arrows by pixels, not by grid

The first North America continent frames were black blobs: arrow spacing was "one in every grid/30 cells" and arrow length "1 m/s = a sixth of the panel height", both fine for one region filling a panel and wrong when six regions are specks on a hemisphere. Both are now in pixels: arrows every ~30 px from the panel's degrees-per-pixel and the grid spacing, length 170 px per m/s on region panels (what they had) and 60 px per m/s with a thinner shaft on continent panels. Region movies already rendered are unchanged by construction. Job A (uswc plus the seven Australian regions on their current archives), C (prvi, glna) and D's ushi are done; usegc, gak and the six European regions are rendering; North America restarted with the fix.

Fetch notes from the morning: EUSKOOS Aug 2024 and Galicia Dec 2025 came back as whole-record files (250 MB and 1 GB, the node glitch already handled by the converter's time slice); COSYNA publishes 20-minute maps, so its "hourly" month files hold ~2,170 steps; the node's records per network are EUSKOOS and Galicia from 2019, Ibiza and DeltaEbro from 2019, ICATMAR from Apr 2023, TirLig from Aug 2016 (fetched too), ARPAS Nov 2022 to Jul 2025, Vestlandet from Oct 2023, COSYNA from 2019. The IMOS fetcher died once on a connection reset inside a file body (its retry only wrapped the request), fixed and resumed from Turquoise Coast; Rottnest alone is 82,586 hour files with 2,568 missing days over 2010-2026.

Disk note: C: is at 98 % (23 GB free), so the cache and frames went to Z: via `HFR_ANIM_ROOT`; the 1.6 GB of 800 px frames parked yesterday under `archive/hfr_anim_frames_100dpi/` are still waiting for David to delete.

## 2026-11-06 — Radar animations re-rendered: sharper, Computer Modern

### 11:20 200 dpi frames, project font, higher-rate encoder

David: "the image quality is quite blurry, can we sharpen it? ... can we
use LaTeX font in the animations". Two causes of the blur: frames were 800
pixels wide (100 dpi) and the shared `assemble_animation` helper encodes at
imageio quality 8. The script now renders at 200 dpi (1600 pixels wide, the
height rounded to a multiple of 16 pixels so ffmpeg does not resize) and
writes the MP4 itself with libx264 at quality 10, yuv420p, which players
and browsers decode without a plugin. Font: the same Computer Modern
settings the paper figures use (cmr10 serif, cm mathtext, no unicode
minus). cmr10 has no degree glyph, so the gridline labels use cartopy's
longitude and latitude formatters with a mathtext degree sign; cmr10 also
has no vertical bar, which rendered as a dash in the title, so the title
separators are commas. The first set of frames was moved aside to
`archive/hfr_anim_frames_100dpi/` (1.6 GB, can be deleted) and all nineteen
regions relaunched as four jobs at 11:20; the German Bight test took 0.9 s
per frame at the new size, so about three hours for the US records.

14:10 Re-render finished, 2 h 50 min for all nineteen regions, same frame
counts as the first pass, no errors. MP4s total 935 MB (US West Coast alone
450 MB at 1600 px and quality 10, against 112 MB before); frames 3.4 GB in
`archive/hfr_anim_frames/`.

19:15 David: "the videos wont play...". ffprobe showed the cause: imageio
quality 10 means lossless x264, and lossless x264 switches to the High
4:4:4 Predictive profile, which Windows Media Player, browsers and
hardware decoders refuse. The writer now passes CRF 18 in the standard
High profile (visually lossless, plays everywhere, about half the size).
All nineteen MP4s re-encoded from the cached frames with
`--assemble-only`, no re-rendering.

19:40 David asked how many dates are missing elsewhere and whether we keep
a record of the spans. We did not; only the archive filenames carried year
ranges. Added `--coverage` to the animation script (days with data per
region from the frame cache, gaps of a week or more listed) and wrote the
table into `docs/model-data.md` under a new section. Findings: the three
western Med, Ligurian and Galicia archives are complete for Jul 2023 to Jul
2024; Norway misses one day; the long US records miss 60 (gak) to 1,211
(prvi, mostly 2010 to 2013 and Sep 2017 to Feb 2018) days. Two gap patterns
point at the archive rather than the radars: October 2023 is absent in
prvi, ushi and glna together, and uswc misses whole calendar months (Apr
and Jun 2015, Jun 2016, Jun 2017) while usegc misses Jan to Jun 2025. These
are probably HFRNet files never fetched; October 2023 sits inside the
science training window, so refetching it is worth doing before the next
scoring pass.

## 2026-11-05 — Daily animations of every radar region

### 16:10 One script, nineteen regions, daily-mean frames

David: "can you make animations of every single hfr region we have in the
world for whatever times we have?" Built `scripts/animate_hfr_regions.py`.
It walks each region's hourly archive on Z: (the six US HFRNet 6 km
archives over their full records, 2010 or 2012 to 2024/2025, and the
thirteen converted European and IMOS archives over July 2023 to July 2024),
averages each calendar day, and draws one frame per day that has any finite
cell: speed as a sequential colour field fixed at 0 to 1 m/s for every
region so the continents compare, arrows thinned to about thirty across the
grid, Natural Earth coastline for orientation, cell count in the title.
Days with no data are skipped rather than drawn empty, so the date in the
title jumps over radar outages. Frames are cached as PNGs under the
gitignored `archive/hfr_anim_frames/<region>/` and skipped when present, so
a hibernation or crash costs nothing; the MP4 is assembled with the
project's existing `assemble_animation` helper at 24 frames per second.

Why daily means rather than hourly: the US archives are up to fifteen years
of hourly fields (Hawaii alone is 117,709 one-hour files), which would be
130,000 frames per region; a day per frame gives three to four minutes of
video for the long US records and about fifteen seconds for the new regions,
and the daily mean removes the tidal and inertial signal the 25-h target
also removes, so the animation shows the same low-frequency circulation the
models are scored on. Rendering reuses one figure per region and only
updates the colour array, arrow vectors and title, which keeps a frame
under a second. Two layout bugs found on the German Bight test: the figure
height used a cosine-corrected aspect, but PlateCarree draws degrees square,
so the map sat in a tall box of white space; and the pixel height must be a
multiple of 16 or ffmpeg resizes the video. Both fixed before the full run.

Launched as four parallel processes (Hawaii; Puerto Rico; US West Coast,
Gulf of Alaska and Europe; US East-Gulf, Great Lakes and Australia) at
16:06, about 29,000 frames in all, estimated two hours. Outputs
`docs/figures/hfr_animations/<region>_daily.mp4`, listed in the figure
library; MP4s are gitignored by the repo-wide rule.

16:20 First five minutes showed Hawaii and Puerto Rico at about 15 s per
day: the one-file-per-hour archives were being opened with
`open_mfdataset`, which on the USB drive with four processes contending
took 4.8 s per day against 1.0 s for a plain per-file open and `concat`.
Switched to the latter and relaunched those two jobs (cached frames kept).
Measured per-frame costs with the contention: a 14-day US West Coast file
loads in 17 s, the daily resample in 1 s, one frame renders in 0.85 s.
Revised estimate: about three hours for the long US records.

18:50 All nineteen animations finished, 25,870 frames, 248 MB of MP4, 1.6 GB
of cached PNG frames. Two more problems on the way: Hawaii skipped three
days in September 2016 whose hourly files are not readable NetCDF (three of
5,001 days, left out); and the Gulf of Alaska job died with a MemoryError
because its archive is in year-long files (9,116 hours by 223 by 413 cells,
3 GB per variable) and the reader loaded and then sorted a whole file with
four jobs sharing memory. The reader now opens multi-day files lazily and
reads one day at a time, which also dropped the per-frame cost to 0.6 s.
Frame counts and spans: uswc 4,521 (2012-01 to 2024-12), usegc 4,729 (2012-01
to 2025-07), prvi 4,423 (2010-01 to 2025-06), ushi 5,001 (2010-07 to
2025-06), gak 2,754 (2017-11 to 2025-07), glna 677 (2022-08 to 2025-04);
Europe 296 to 397 days each except German Bight 56; Australia 287 to 386
except Coffs 47 and South Australia 194 (radar record Aug 2023 to Feb 2024
only, a gap the colocation count of 96 of 161 passes had already hinted at).

## 2026-11-04 — New radar networks: Europe and Australia

### 11:40 Downloads started for fourteen new regions

David, after the data-coverage discussion: "i would like to add more data from
other radar networks. i think adding point measurements from drifters adds
some complication", then "get whatever SWOT we need" and a time estimate
before disconnecting the machine. Agreed on both points: drifters would need
a second colocation framework (moving points, 15-m drogue, wind slip, no cell
for the per-cell rungs), while other radar networks reuse the whole pipeline
and turn the regional table into a cross-continent test of the same method.

Catalogue check (free, no login): the European HFR node serves hourly
gridded totals as one aggregated THREDDS dataset per network with a NetCDF
subset service, 2019 to present; IMOS ACORN serves per-hour files of about
125 KB per site, 2023 and 2024 present. Chosen regions (bounding boxes from
the catalogue grid bounds plus 0.5 degree): eu_biscay (EUSKOOS), eu_galicia,
eu_wmed (Ibiza, Ebro, Catalan), eu_tirlig (Ligurian/Tyrrhenian, Tuscany,
Sardinia), eu_gbight (COSYNA), eu_norway (Vestlandet); au_rot, au_turq,
au_cof, au_newc, au_cbg, au_sag, au_bonc, au_nwa. `find_swaths` gives 82
unique science passes over the fourteen boxes, so about 1,300 granules over
cycles 1 to 16. Added the boxes to `REGIONS` in
`build_science_colocations.py` (additive; no `HFR_SOURCES` entry, the HFR
for these comes from local files). Wrote `scripts/fetch_hfr_eu.py` (NCSS,
one file per network per month, Jul 2023 to Jul 2024, v3 with v2.2 fallback)
and `scripts/fetch_hfr_imos.py` (day-catalogue listing then fileServer, eight
threads, missing days recorded). Both skip existing files, so a dropped
connection costs nothing.

Launched three background jobs at 11:41: the SWOT download phase for the six
European regions followed by the eight Australian ones (AVISO SFTP, logs in
`SWOT_L3/science/download_eu.log` and `download_au.log`), the European HFR
fetch, and the IMOS fetch (logs beside them). Estimate given: 200 to 330 GB
of SWOT granules over SFTP, 8 to 14 hours, kept on disk only as about 6 GB
of region segments; about 3 GB and 30 minutes for Europe; about 9 GB and one
to two hours for IMOS. Cost zero, nothing touches S3. Disk on C: is 35 GB
free, enough for the segments and the radar files. AVISO credentials are now
read from the gitignored `.env` at the repo root at launch time only.

First European subset request failed with HTTP 400: the node's NCSS grid
service rejects `accept=netcdf4` ("Format netcdf4 is not supported for
Grid data request"); switched to `accept=netcdf` (NetCDF-3), a month of
EUSKOOS is 3.4 MB, relaunched 11:45. IMOS runs at about nine files per
second, so one site-year takes about a quarter of an hour.

12:05 David: "actually i will work from home today. can you save this data to
the Z drive, which is now connected?" Disk was again flagged Offline;
brought online with elevated `Set-Disk`. Stopped the three jobs, deleted
`.part` files, checked every saved SWOT segment opens (all six did), moved
`SWOT_L3/` to `Z:\...\SWOT-data-analysis\SWOT_L3` and left a directory
junction at the repo path so the colocation script needs no change; moved the
radar folders to the Z: archive beside the HFRNet ones and relaunched the two
fetch scripts with `HFR_DATA_ROOT` pointing there. Everything resumed from
where it stopped.

12:45 IMOS finished in about 50 minutes, all on Z:. Files per site over
July 2023 to July 2024 (8,760 possible): Rottnest 5,294, Turquoise Coast
8,291, Newcastle 7,029, North West Shelf 6,232, South Australia Gulfs
2,991, Coffs Harbour 418 (dark most of the year). Capricorn Bunker and
Bonney Coast returned nothing: their THREDDS folders end in 2017, so both
regions are dropped. The catalogue also has CORL, "Coral Coast" (WA,
28 to 32 S, 112 to 116 E, 2019 to present), a wider grid spanning the
Rottnest and Turquoise Coast footprints; added as `au_corl` and queued.

14:55 European node: eight networks complete (Basque, Galicia, Ibiza, Ebro,
Catalan, Ligurian/Tyrrhenian, Sardinia; Tuscany is access-restricted, HTTP
401, dropped). German Bight requests then began timing out at ten minutes,
first October then November 2023, and by 14:50 the server answered nothing at
all, not even its catalogue page, so the fetch was stopped and a watcher left
running that probes the catalogue every five minutes and resumes German
Bight and Norway when it returns. Whether our long monthly requests wedged
the server or it fell over on its own is unknown; a one-day request also
hung, so it was not the window size.

20:30 Server back at 20:05 after five hours. The German Bight v3 dataset
hangs on any request from October 2023 onward, even a six-hour window,
while its catalogue entry claims coverage to the present; the v2.2 dataset
ends in October 2022. So German Bight keeps July to September 2023 only
(SWOT cycles 1 to 4) and is parked; retry another day, possibly a broken
aggregation on their side. Norway's record starts 2023-10-09 (the earlier
months returned HTTP 400 "does not intersect actual time range"), so its
fetch runs from October 2023; 400 is now a permanent skip like 401/404.

2026-11-05 09:00 Europe finished at 03:46 (620 granules, about 1,030
segments, 16 hours). Australia started 03:47, 33 unique passes over seven
regions, about 45 minutes per cycle. At 08:38 the SFTP transfer silently
stalled mid-granule (temp file frozen at 4.5 MB for twenty minutes, process
alive, no exception, so the reconnect logic never fired); killed and
relaunched at 09:00, resumed from cycle 7 with nothing lost. If this recurs
the fix is a socket timeout or keepalive on the paramiko transport.

12:05 Loader written: `scripts/hfr_convert_networks.py` turns the two
foreign layouts into the HFRNet-style monthly archive that
`build_hfr_multires.py` already reads (dims time/lat/lon, u/v, range-dated
filenames), so the target builder needed only thirteen new rows in its
table. Findings from the files: European totals are on regular 1-D grids
(2 km Ligurian/Sardinia/German Bight, 3 km western Med, 5 km Basque/Norway,
6 km Galicia) with QC flags 1 and 4 only; IMOS CODAR sites (Rottnest,
Coffs, South Australia, North West Shelf) are regular 1-D, but the WERA
sites (Turquoise Coast, Newcastle, Coral Coast) are curvilinear 2-D grids,
so those are nearest-cell binned through a KD-tree onto a regular grid at
native spacing; flags 1 and 2 kept. Regions with several networks (western
Med: Ibiza, Ebro, Catalan; Ligurian: TirLig, Sardinia) are binned to the
finest native spacing and averaged where they overlap. One surprise: the
Basque July 2024 subset request had returned the network's entire 2019 to
2026 record (250 MB), so the converter now clips every month to its
calendar bounds. SWOT pkl phase run for the six European regions; ERA5
and DUACS region tables extended (ERA5 subset also fixed for a box that
crosses the prime meridian, the western Med); ERA5 not pulled, it is an
S3 read and needs David's approval.

12:50 European regions through the colocation chain: SWOT pkls (116 to 231
pass entries per region), converted archives, and 25-h radar targets via
`build_hfr_multires.py` with thirteen new rows in its table. Colocated passes:
Biscay 114 of 116, Galicia 126, western Med 172, Ligurian/Tyrrhenian 231,
Norway 156 of 201 (radar record starts October 2023), German Bight 20 of 180
(only July to September 2023 radar, see above). The builder names outputs
`hfr_science_<region>_<suffix>.pkl` where the suffix repeats part of the
region name (it splits on the first underscore); copied each to the default
`hfr_science_<region>.pkl` the pipeline and `baselines_eval.py` expect rather
than touch the builder. DUACS L4 pulled from Copernicus for all thirteen
regions (3 to 27 MB each). Thirteen regions added to `presets.REGION_META`
so `config_overrides` resolves them through the local mirror; GOES stays
unset for them. Australian chain armed to run pkls and targets when the SWOT
download and archive conversion finish.

13:40 SWOT download finished for all thirteen regions: Australia 293
granules in just under ten hours (one stall), 818 segments (Rottnest 83,
Turquoise Coast 86, Coffs 93, Newcastle 108, South Australia 161, North West
Shelf 116, Coral Coast 171); Europe 620 granules, about 1,030 segments. The
whole SWOT store for the new regions is 606 MB on Z:, against roughly 170 GB
transferred. Australian pkl and target steps running from the armed chain.

14:05 Australian regions through the chain. Pkls 83 to 171 pass entries;
colocated passes: Rottnest 68 of 83, Turquoise Coast 80 of 86, Coffs 9 of 93
(radar up four months only), Newcastle 95 of 108, South Australia 96 of 161,
North West Shelf 116 of 116, Coral Coast 158 of 171. All thirteen regions now
have SWOT pkl, 25-h radar target and DUACS in the local mirror; Coffs Harbour
and German Bight are too thin to score and will be reported as such. The only
missing input is ERA5 wind, which the ladder needs on every row.

(The loader and per-region pkl and target phases named here as still to
build were done the next morning; see 12:05 to 14:05 above. ERA5 remains the
one missing input.)

## 2026-11-03 — Methods notes: R² and the climatology rung

### 09:30 Written explanation of pooled R² and the per-cell climatology, for review

David: "what do you mean reference is climatology", "how to compute
climatology? just demeaning?", "i still don't get it", "wait i thought we
measure point by point, not the entire region!", "so climatology is still
pooled over region", "so we get a climatology per cell?", "and how does
climatology compare to r squared. please also add these to research notes
clearly so i can review". Z: drive ejected at the start of the exchange.

New `docs/methods-notes.md` (indexed in the README tree), a plain-prose
companion to the glossary, with two sections: how the project computes R²
(one pooled number per region and component, regional held-out mean as the
reference, predictions per row but score per list) and what the climatology
rung is (per-cell training-period mean as a zero-input model, scored with the
same pooled R²; worked two-cell example with the arithmetic; the two ways it
differs from R²'s own reference, per-cell versus regional and training versus
held-out; the day-to-day share as model R² minus climatology R²; the skill
score and per-cell R² as alternative displays; the results table with the
day-to-day share per region). The sticking point in the conversation was
pooled versus per-cell scoring: predictions are per row, R² is per region, so
a model is credited for reproducing the between-cell mean flow, and the
climatology rung exists to make that credit visible. Future method questions
get a section in the same file.

### 11:00 One equation per ladder rung, from the code

David, after walking through climatology, climatology + wind and SWOT
calibrated + wind: "i think we should list equations for each regression
no?" Added section 3 to `docs/methods-notes.md`: a table with the prediction
equation and parameter count for all fifteen rungs, read directly from
`baselines_eval.py` (`fit_linear` least squares with intercept, u and v fitted
separately; `cell_linear` ridge-toward-global shrinkage with lambda 5 written
out; `fit_ridge72` standardised with NaN to zero and alpha 1; Ekman rule 3 %
at 45 degrees). Section 2 gained the full ladder tables with a
champion-minus-climatology row. Point of the exercise: the paper's methods
section can be lifted from this table, and the reader can see that every
linear rung is the same least-squares fit with a different input set.

### 11:40 LaTeX version of the equations

David: "let's get these equations down in latex format somewhere" and "so all
of these are regressions?" No manuscript exists yet, so
`docs/methods-equations/methods-equations.tex` is a standalone article
(pdflatex, amsmath, booktabs) whose body between the BEGIN BODY / END BODY markers can be
`\input` into the paper: notation, pooled R² and RMSE with the block
bootstrap, the skill score against climatology, every ladder rung as a
numbered equation (fixed rules, climatology, the seven least-squares rungs,
the per-cell shrinkage, ridge, the champion), and the truth tiers with the
25-h boxcar. Given its own folder at David's request and compiled with
TeX Live 2024 (two passes, no errors); the PDF is tracked beside the source,
aux and log files ignored. Answer to
the regression question, also in the notes: four rungs are fixed rules with
no parameters, climatology is a lookup, every rung from climatology + wind
to DUACS + wind is the same ordinary least squares with a different input
set, per-cell linear and ridge are penalised least squares, and the champion
is the one nonlinear fit.

## 2026-11-02 — Z: drive jobs: rotary spectrum on real data, calval truth tiers

### 11:10 Rotary spectrum rendered; calval tiers for three regions; tier guards in the figures

David: "connected my Z drive. what tasks required it, the rotary power spectrum?"

The WD Elements disk came up Offline again (Windows keeps the flag after a
safe eject); brought online with an elevated `Set-Disk -Number 1 -IsOffline
$false`.

**Rotary spectrum** (`scripts/hfr_rotary_spectrum.py --regions usegc,uswc
--start 2024-03-01 --end 2024-06-30`, 30 fully covered cells per region, about
six minutes, mostly reading the archive). Written to
`docs/figures/hfr_target/`. Reading of the figure is in the 2 November
addendum to the research update: M2 dominant on both coasts, clockwise-only
inertial bump at 1.27 cpd (usegc, 39.9 N) and 1.16 cpd (uswc, 35.5 N),
counterclockwise excess at periods over five days on the East Coast (Gulf
Stream), strong clockwise diurnal lines on the West Coast. The filter panel
shows the 25-h boxcar's first null at 0.96 cpd and a 5 % side lobe near 1.5
cpd, the 18-h Butterworth leaking half the diurnal/inertial band, the 48-h
filter damping the 2-5 day band.

**Calval tiers.** `hfr_tiers.py --run evolve_uswc_v1 --regions
ushi,uswc,usegc` built raw, 18-h and 48-h tiers from the 2023 archive; the
rebuilt 25-h mean matches the stored target exactly (r = 1.0000, rms 0.0000) in
all three regions, so the tier files sample the same hours and cells the
pipeline trained on. `baselines_eval.py --run evolve_uswc_v1 --regions
uswc,usegc,ushi --buffer-days 7` re-scored the ladder on every tier (results
in `experiments/evolve/evolve_uswc_v1/baselines/`). Numbers in the update
addendum. Finding worth keeping: on the East Coast common subset (29 % of
rows, the densest radar coverage) the per-cell linear model beats the
retrained champion by 0.10/0.18, where the full-row table had them tied. The
champion's parity there is subset-dependent.

**Figure guards.** Hawaii has 127 rows finite in every tier; R² on that subset
is meaningless (train-mean R² of -57). `fig_tiers` now drops regions with
under 1,000 common rows and says so in the caption; the benchmark grid greys
tier blocks under the same rule. The tiers figure also takes the champion
label from the per-mission table and the caption's training-period wording
from the mission, so the calval version no longer says "72 stencil cols" or
"cycles 1-12". Calval figures regenerated; figure index, science README,
replication task table updated.

## 2026-11-01 — Research update, calval on three regions, figures split by mission

### 14:30 Calval table for usegc and ushi; figure folders split into science / calval / hfr_target

David: "can we do all that now for calval?", "we should separate the figures
into science cycle and calval", and "can you provide an update of what was
done since the last research update".

**Eval bug.** The first three-region run silently scored only uswc: for a
single-region run `evaluate()` overwrote the requested region list with the
run's own region. Changed so a non-pooled run keeps the requested sister
regions whenever their solo freeze (`solo/<rid>/data.npz`) exists, own region
first. Relaunched; usegc and ushi replayed and verified against their frozen
Y_test exactly.

**Numbers** (25-h target, SWOT-valid, 7-day buffer, R² u/v): usegc retrained
champion 0.62/0.62 against per-cell linear 0.59/0.65, ridge 0.52/0.65,
climatology 0.41/0.59, 5-parameter linear 0.37/0.60 (intervals about plus or
minus 0.07 in u); uswc campaign champion 0.43/0.56 against per-cell linear
0.38/0.36 (unchanged); ushi, only 1,240 rows and 12 passes, climatology
0.90/0.73, per-cell linear 0.87/0.69, ridge 0.73/0.56, champion 0.72/0.60. The
West Coast calval margin does not generalise: on the East Coast the network
ties the strongest linear baseline, and in Hawaii a steady flow makes location
alone the best model. The one place the network clearly wins is the run it was
evolved on. Written into the 1 November research update as an addendum.

**Figures by mission.** `docs/figures/baselines/` became `docs/figures/science/`
(git mv, references repointed); `baselines_figures.py` now reads the run's
mission from `data_meta.json` and writes to `docs/figures/<mission>/`, with
per-mission protocol key (buffer30d or buffer7d), caption text, champion labels
and provenance note, regions narrowed to those present, panel widths scaled to
the region count, tier columns hidden when no tier has data, and the
science-only figures (overshoot, coverage, two orbits) skipped for calval. For
calval the champion is one row per region: campaign predictions for uswc, the
retrained twin for usegc and ushi, labelled as such. Ladder x-range extended to
1.0 (Hawaii climatology at 0.90 was clipped), the ">=" glyph replaced by "at
least" (cmr10 lacks it), the legend moved to the empty upper-left so it cannot
sit on the champion row. The rotary-spectrum figure writes to
`docs/figures/hfr_target/` since it belongs to neither orbit.
`docs/figures/README.md` rewritten with one section per folder.

**Research update** `docs/updates/research-update-2026-11-01.md` written,
covering 30 and 31 October (calval table, climatology rungs, cleanup,
replication, pipeline map, figure library, rotary spectrum) and the 1 November
discussion of the goal: an R² above 0.9 against the 25-hour radar is above the
measurement ceiling; the field-recognised version of a large margin is
scale-dependent skill against DUACS below 100 km, or the West Coast regime.

## 2026-10-31 — Repository cleanup plan

### 19:40 Rotary-spectrum figure: colours, split panels, legend placement

David: "can we get some colors on that rotary spectral plot", "i need some help
interpreting it too", "lord this is hard to get", "so what's the purpose of
having two vertical axes", "try splitting it", "also watch for collisions
between the legend and plot", and "no keep the frequency per cycle" when a
period axis was offered.

Changes to `scripts/hfr_rotary_spectrum.py`: filters coloured consistently in
every panel (target 25-h mean teal, Butterworth 18-h amber, 48-h violet;
regions ink and magenta); the twin right-hand axis replaced by a separate
middle panel for the filter responses sharing the frequency axis, so reading
is "find a spike on top, drop down, read the fraction passed"; tide and
inertial labels moved inside the top panel; the time-strip legend placed below
its panel so it cannot cross the tidal swings; frequency (cycles per day) kept
as the only horizontal axis per David's preference, with the axis label
spelling out slow-left, fast-right. Self-test re-run and inspected after each
change. The interpretation that landed, for the paper's methods paragraph: the
hourly radar current is mostly tide and inertial motion the altimeter cannot
see; the spectrum shows where that energy sits; the 25-hour mean removes it
while keeping the multi-day flow, with the two Butterworth cutoffs bracketing
it (18 h leaks the diurnal band, 48 h removes real two-day flow).

### 19:00 Figure library without numbers; rotary-spectrum figure (script ready, data pending)

David: "yes i want to do the power spectrum. should i do a rotary power spectrum
here comparing our options? you also need not number the figures, i will do
that in the paper. just create a library of them and a glossary so i know
which is what." Earlier in the thread: "should we make animations of the hfr
under butterworth?" (answered: no for the paper; one spectrum figure instead).

**Numbering dropped.** The eight baselines figures were renamed from
`figN_name` to `name` (git mv, both PNG and SVG), the save calls in
`baselines_figures.py` changed to match, and every reference in the README,
the figure README, the pipeline map, the replication guide and the plan
updated. `docs/figures/README.md` is the new library index: one table per
topic folder (baselines, poster, regions) with what each figure shows, what it
is for, and the script that regenerates it, plus the colour and font
conventions. Numbering now happens only in the paper.

**Rotary spectrum, why.** For a vector current the rotary spectrum (complex
series u + iv, negative frequencies clockwise, positive counterclockwise) is
the right diagnostic: inertial oscillations are clockwise-only in the northern
hemisphere and show as a clean one-sided peak at the local inertial period;
tidal ellipses appear on both sides; the sub-inertial flow is roughly balanced.
The target filters act on u and v with the same real coefficients, so one
response curve per filter applies to both rotary sides. The figure therefore
shows where the energy the altimeter cannot see lives and how much of it each
filter passes, against the continuum they keep.

**Script.** `scripts/hfr_rotary_spectrum.py` reuses `hfr_tiers.hourly_files`
and the baselines figure style. Welch with 30-day Hann segments and 50 %
overlap, averaged over the 30 best-covered cells per region (coverage >= 90 %,
gaps linearly interpolated), held-out window Mar-Jun 2024 by default. Filter
power responses computed analytically: boxcar 25-point |H|^2 (applied once),
Butterworth order 2 |H|^4 (filtfilt applies it twice). A `--selftest` builds a
synthetic series (red noise, CW-dominant M2 ellipse, K1, clockwise inertial at
35 N, white noise) and asserts: the inertial peak is clockwise-only (ratio > 5),
M2 is CW-dominant, the boxcar passes < 1 % at M2 and K1, the 48-h Butterworth
< 0.1 % at M2, the 18-h leaks more K1 than the 48-h, and all three pass > 90 %
of 8-day variance. The last threshold was first set at 95 % and failed on the
boxcar, which passes 94.5 % at 8 days; that is a real property of the running
mean (it damps week-scale flow by about 5 %) and is now stated in the figure
notes rather than hidden. Rendered self-test figure in `archive/selftest/`.
`hfr_tiers.py` now also honours `HFR_DATA_ROOT`.

**Pending.** The real-data render needs the hourly archive on Z:. Command in
the README; output `docs/figures/baselines/hfr_rotary_spectrum.{png,svg}`;
entry already in the figure README and library index marked pending.

### 17:30 Pipeline map

David, after a run of questions on where the 25-hour mean and the Butterworth
tiers sit relative to training: "i think i need a visual map of the entire
pipeline somewhere."

Wrote `docs/pipeline-map.md`: three Mermaid flowcharts (sources to local
mirrors; mirrors to flattened rows, data.npz and the evolve harness;
predictions to the baselines table and figures) plus reading notes. Mermaid
over a drawn figure because it renders on GitHub and in VS Code with nothing
to maintain, and can be exported to SVG for the paper later. The questions
that prompted it are answered by the map's structure: the target is fixed at
stage 1 (25-hour running mean at pass time), the evolve harness bypasses the
pipeline's train step and owns training inside each candidate, and the
Butterworth tiers enter only at stage 3 as alternative yardsticks for the same
predictions. README points to it from the Replication section and the file
hierarchy.

### 16:40 Replication gaps closed: lock file, HFRNet recipe, archive manifest, guide

David: "do all of the four things too. make a note that these replication
tasks should be updated as i'm progressing with the research in project-level
claude.md."

1. `requirements-lock.txt` at the repo root: `pip list --format=freeze` of the
   swotopentoolkit env (276 pins; Python 3.13.1; torch 2.13.0+cu126). A first
   attempt with `pip freeze` produced 167 `@ file:///` conda-build references
   that pip cannot install elsewhere, so the list form was used instead; the
   header says some conda-installed packages may resolve to different builds.
2. HFRNet route. Our hourly radar files came as handed-over NetCDFs screened at
   HDOP 1.0; HFRNet's public THREDDS "best" aggregations are screened at 1.25,
   so a public rebuild has slightly more cells. The recipe (an xarray/OPeNDAP
   pull per region, resolution and year into a folder named like ours, then
   `aggregate_hfr.py --phase build --keep-local` and `build_hfr_multires.py`)
   is in `docs/replication.md` 2.3. The two HFR scripts had our machine's path
   hard-coded; both now honour `HFR_DATA_ROOT` with the old default kept. The
   colocation script's `HFR_SOURCES` dict (S3 paths) was left as is and the
   guide says to repoint it; that code opens the archive inside a retry
   closure and changing it was not worth the risk today.
3. Data archive manifest: ten files (both runs' `data.npz`, `data_meta.json`,
   champion `candidate.py`, `params.json`, `predictions.npz`), sizes and
   SHA-256, about 1.95 GB, in `docs/replication.md` 2.7 with the Zenodo deposit
   steps. The deposit itself needs David's account and is pending; the DOI slot
   is marked.
4. `docs/replication.md`: the three levels with commands, the expected
   headline numbers, where Level 2 can diverge (HDOP, row-level rebuild
   differences, GPU jitter), the Level 3 caveat that the search is not
   replayable and the audit trail that replaces replay, and a task table.
   README gains a "Replication" section pointing there. CLAUDE.md gains a
   "Replication tasks (keep current)" rule so the guide and lock file are
   updated in the same session as any change to runs, protocols or data.

### 16:00 Replication: three levels, and what the paper must say

David: "how would someone replicate this research?" then "make a note of these
three levels in my research notes."

Everything below the commit `7b4baa3` (pushed to GitHub) is the state being
described.

**Level 1, regenerate the paper's numbers and figures from the repository.**
`results.json` for the science and calval baselines runs, the solo-versus-pooled
comparisons, and the per-seed metadata are tracked. `scripts/baselines_figures.py`
reproduces fig1 to fig7 from them with no data download and no GPU. The research
log records every protocol decision in order; `docs/figures/baselines/README.md`
says what each model regresses against what. Fully covered today; a reviewer can
do it in an afternoon.

**Level 2, rebuild the data and retrain the champion and the baselines.**
Possible from public sources, with effort. SWOT L3 Expert v3 from AVISO over
SFTP (free account; `scripts/build_science_colocations.py`, credentials from
`AVISO_USER`/`AVISO_PW`); pass selection from the tracked orbit shapefiles.
ERA5 winds and GOES SST from anonymous public S3 (`build_era5_winds.py`,
`build_goes_sst.py`). DUACS from Copernicus Marine, free account
(`duacs_pull.py`). The weak link is the HF radar: the project reads hourly
aggregates built from raw HFRNet files that live only locally and on Z:, with
the aggregates in a private S3 bucket. A replicator must pull the networks from
the HFRNet THREDDS server and run `aggregate_hfr.py` and `build_hfr_multires.py`;
the README names the source but has no turnkey command for that first hop. After
the mirrors exist, the pipeline, 25-hour detiding, stencil flattening and
temporal split are deterministic code. The champion is retrainable without the
search: its `candidate.py`, `params.json` and the pooled-data recipe are tracked,
and `solo_vs_pooled.py` / `animate_evolve_champion.py` retrain it with seeds
42, 43, 44. Budget: about 100 GB disk, a modest GPU, a few days, mostly
downloads.

**Level 3, rerun the evolutionary search.** Not replicable in the strict sense,
and the paper should say so. The mutator is an LLM, the search is stochastic, a
second run yields a different champion with a different architecture and
fitness. What is replicable is the procedure and the claim: LLM-guided search
over the training code with the buffered per-region fitness finds a model that
beats the linear ladder by the reported margins. The tracked `database.jsonl`
holds every candidate, its idea, metrics and parent, so the champion's lineage
is auditable even though the search cannot be replayed. Present it as artifact
plus provenance plus harness, which is the standard framing for this class of
result.

**Gaps to close before a preprint (not yet done).** (1) A pinned environment:
`pyproject.toml` has unversioned dependencies and torch+CUDA is installed by
hand; a `pip freeze` lock and the Python version remove the most common failure.
(2) A documented HFRNet-to-aggregate command so the radar side has the one-line
recipe the SWOT and wind sides have. (3) A DOI'd archive (Zenodo) of the frozen
`data.npz` (about 1.4 GB) and champion predictions so Level 2 can start from the
exact rows rather than a rebuild that may differ by a few rows. (4) A short
`docs/replication.md` walking the three levels and stating the Level 3 caveat.

### 15:20 Group E leftovers; bathymetry and orbit data checked

David: "finish up with E" and "we don't need the bathymetry? or orbit data?"

Swept README, CLAUDE.md, .gitignore, pyproject and docs for paths to the moved
folders. CLAUDE.md still said `src/swot/` was used only by the example
notebooks; corrected to name the three modules the pipeline imports
(`download_swaths.find_swaths`, `data_loaders`, `swot_utils`). Ten `.gitignore`
rules for folders that no longer exist at the top level were removed and the
comment block rewritten to point at `archive/`.

`orbit_data/` is required: `config.py`, `batch.py`, `build_science_colocations.py`
and `find_swaths` read the two orbit shapefile zips to select passes. The 84
tracked files in `ne_10m_bathymetry_all/` (35 MB) are read only by
`src/swot/plotting_scripts.py`, which nothing imports, and that module
downloads and unzips the Natural Earth archive itself when the folder is
missing. The folder is dead weight in the working tree; untracking it would not
shrink clones because it is already in history. Left in place pending David's
call.

### 15:00 Cleanup group B: loose folders archived to Z:

David: "Z is plugged in."

The WD Elements disk was still flagged Offline by Windows from the 2026-10-30
eject (the flag persists across unplugging); an elevated `Set-Disk -IsOffline
$false` brought Z: back. Robocopy then copied the five large untracked folders
and the two RF animation folders to
`Z:\data_repository\columbia_oceanography\SWOT-data-analysis\archive\`
(old_movies, SWOT_hf_plotting, data as data_era5_grib, notebooks,
animations_rf/{uswc,usegc}; 87 files, 5.6 GB, zero failures). Byte totals and
file counts were compared per folder before anything was removed; all six
matched. The local copies went to the Recycle Bin rather than a hard delete,
so they are recoverable until it is emptied, and C: frees the 5.6 GB at that
point. The small folders (examples, images, scratch_notebooks) and the stray
`experiments/duacs_pull.log` moved into the gitignored `archive/` locally.

Top level is now 13 folders, down from 21: src, scripts, tests, docs, papers,
orbit_data, ne_10m_bathymetry_all, experiments, cache, frames, animations,
archive, plus .streamlit. Every group of `docs/cleanup-plan.md` is executed.

### 14:00 Cleanup groups A, C, D, E executed

David: "i've reconnected the Z drive. do A and D. what are the loose folders in
B?" then "and do C and E".

**Group D first (credentials).** The grep for the hard-coded AVISO SFTP password
found four text sites, not one: `src/swot/download_swaths.py` (function default
and a module-level dict), `src/swot/thredds.py`, and
`scripts/build_science_colocations.py`, which had the password as the fallback
of an `os.environ.get`. All four now read `AVISO_USER` and `AVISO_PW` from the
environment with no fallback. The README sentence pointing at the file for
credentials now names the two variables. Compiled `.pyc` files carrying the
literal were purged with every `__pycache__` in the tree. The password remains
in two commits of git history (`53e3c8c`, `0316896`); the owner of the account
should rotate it. History was not rewritten.

**Group A.** Deleted `build/`, root and test `__pycache__`, `src/swotxai.egg-info`
(editable install still imports), the empty `experiments/akns/`, the stale July
frame set `frames/usegc/ann/ann_20260718_112506_3e1298/`, and 224 compiled
candidate caches under `experiments/evolve/`. The five cache twin pairs
(`swot_features_science_<rid>_1_16.pkl` with and without the
`_evolve_gen031_00` run_id suffix) were not byte-identical: 1,700 of 38 MB
differ in gak, starting at byte 105. Loading both and comparing every array
showed the content identical for gak, glna, uswc, usegc; the byte difference is
pickle key order. Rather than delete one of each pair, the suffixed file was
replaced by an NTFS hard link to its twin, so both cache keys still resolve and
about 8 GB came back. prvi and ushi have only the suffixed file and were left
alone. The RF animation folders (57 MP4s under `animations/{uswc,usegc}/rf/`,
id001 to id016 and earlier) were not deleted: they are a complete record of the
spring random-forest work, and the plan's "id012 to id016" item would have cut
a sequence in half. Moved to Group B as "archive to Z:".

**Group C.** `git mv figures docs/figures/regions`; `docs/poster` to
`docs/figures/poster` with the two output-path strings changed in
`scripts/poster_figures.py` and `scripts/champion_importance.py`, then
`poster_figures.py` rerun to confirm it writes to the new folder (it does; the
importance JSON and plots moved with the folder and need no rerun);
`docs/research-update-2026-10-29.md` to `docs/updates/` with the research-log
link updated; `swot_documentation/` to `papers/handbooks/`;
`docs/poster/importance_run.log` to the evolve run folder it belongs to;
`gen_netrc.py` removed from git (NASA Earthdata helper copied from NeurOST,
nothing imported it, PO.DAAC is not a data source here).

**Group E.** README "File hierarchy" block redrawn to the actual tree (the old
one listed `pipeline.py` and other files that no longer exist) and a "Scripts
index" table added with one row per script and the folder it writes to;
`CLAUDE.md` gains a "Repository layout" rule (no new top-level folders, figures
under `docs/figures/<topic>/`, memos under `docs/updates/`, scratch under
`archive/`); `.gitignore` gains `/archive/` ready for Group B.

### 10:30 Cleanup plan drafted, nothing moved

David: "this repo has so much sprawl. multiple figures, nested folders...can
you create a plan to clean up."

Surveyed the tree (sizes, git tracking, which code reads which folder) and
wrote `docs/cleanup-plan.md`. No file was moved or deleted. Findings that
shaped the plan:

- 21 top-level entries, 9 of them output or scratch folders nothing reads
  (old_movies 2.3 GB, SWOT_hf_plotting 1.3 GB, data 1.1 GB of raw ERA5 GRIB
  already converted, notebooks, scratch_notebooks, images, examples, build,
  swot_documentation). Figures live in three places (figures/,
  docs/figures/baselines/, docs/poster/).
- cache/ holds 22 GB; five `*_evolve_gen031_00.pkl` files are the same size as
  their un-suffixed twins (about 8 GB), left by the champion animation run.
  To be confirmed byte-identical with cmp before deletion.
- experiments/ (86 GB) is internally consistent per region and is the
  pipeline's own cache_path layout; left alone except an empty akns/ and a
  stray log.
- Security: `src/swot/download_swaths.py` has a third party's AVISO SFTP
  username and password hard-coded and tracked in git. Flagged as the first
  thing to fix, with a note to have the owner rotate it.

Plan structure: Group A regenerable deletions, Group B moves of untracked
folders into a gitignored archive/ (3.6 GB better sent to Z:), Group C tracked
moves with the two script path strings that change (poster_figures.py,
champion_importance.py), Group D credential removal, Group E README layout
block, a scripts index table, and a CLAUDE.md rule against new top-level
folders. Output folders cache/, frames/, animations/ stay in place because the
pipeline writes there and moving them means editing working code.

## 2026-10-30 — Calval table, climatology and per-cell baselines

### 12:30 — Calval (1-day repeat) baselines table; two new rungs on the ladder
**Prompted:** "do the last item for phase 1, but explain what that is" and
"do we not have calval for the other regions too?"
**What calval is:** SWOT's first six months (Apr-Jul 2023) flew a 1-day
repeat over a few ground tracks; only uswc, usegc, gak and ushi radars sit
under them (glna/prvi have no calval passes). The existing calval evolve
run is `evolve_uswc_v1` (uswc only, 9 features incl. GOES SST, 81 stencil
columns, champion `gen020_02`, pooled fitness 0.361). Daily revisits mean
~84 training days per radar cell instead of ~12 cycles.
**Done (code, additive):** `scripts/baselines_eval.py` generalised to
single-region runs (features/stencil/cycle range read from the run's
`data_meta.json`; training rows from the run's own `data.npz`; sister
regions can be added from `solo/<rid>/`); `sample_duacs` concatenates every
`duacs_l4_{rid}_*.nc`; `scripts/duacs_pull.py --start/--end`;
`scripts/solo_vs_pooled.py --regions` accepts any preset region so the
calval champion can be retrained on usegc and ushi (running, 3 seeds; usegc
frozen at 1,784,455 train / 478,167 test rows). DUACS pulled for Mar-Aug
2023 over uswc, usegc, ushi (Copernicus, free, 270 MB). README updated.
**Protocol note:** calval training ends 2023-06-19 and the record ends
2023-07-10, so a 30-day buffer leaves zero held-out passes; the calval table
uses a 7-day buffer (25 of 39 passes, 117,018 SWOT-valid rows). Truth tiers
are not available (Z: drive offline), so the table is 25-h target only.
**Two new baselines, both missions:** (1) `cell_mean`, the training-period
mean (u, v) at each radar grid point: pure climatology, the score a model
gets for knowing only where it is. (2) `cell_linear_geos_wind`, a
cell-specific linear fit on (1, g_u, g_v, W_u, W_v), partially pooled
toward the global fit with a prior worth 5 rows (predictors standardised):
the cell-specific calibration slope and wind response a network could learn
from repeat tracks. Local fits cover 73 % of calval rows (median 71 rows per
cell) and 43-70 % of science rows (median 7-10 rows per cell, so the prior
dominates there).
**Results, headline protocol (R² u / v):**
- Calval uswc (7-d buffer): climatology 0.20/0.06; SWOT cal + wind
  0.04/0.26; DUACS cal + wind 0.11/0.29; ridge (81 cols) 0.10/0.14;
  per-cell linear 0.38/0.36; calval champion 0.43/0.56 [0.36,0.47] /
  [0.51,0.59]. N_eff ~550.
- Science usegc: climatology 0.37/0.55; climatology + wind 0.45/0.56;
  SWOT cal + wind 0.48/0.56; per-cell linear 0.48/0.59; DUACS cal + wind
  0.53/0.58; ridge 0.54/0.59; champion 0.57/0.64.
- Science uswc: climatology -0.01/-0.98 (sign flips: training Aug-Mar,
  test Apr-Jun, upwelling-season reversal); per-cell linear 0.25/0.11;
  champion 0.21/0.11.
- prvi, ushi: intervals too wide; DUACS + wind best in both.
**Reading (Findings 7-9):**
7. *Climatology carries most of the East Coast score.* A lookup of the
   training mean at each cell reaches 0.37/0.55; the champion's increment
   over climatology + wind is ~0.12 on u and ~0.09 on v. Nash-Sutcliffe R²
   against the held-out mean credits a model for knowing the mean field,
   so the paper must also report skill relative to the spatial
   climatology (the anomaly-skill convention). Caveat: this climatology is
   an eight-month, seasonally biased mean, not a multi-year one; on the
   West Coast it is worse than useless because the mean flow reverses
   between the training and test seasons.
8. *Under daily sampling the network earns its keep; under 21-day sampling
   it does not.* On calval uswc the champion beats every linear model by
   0.3 and the per-cell linear model by 0.05 on u and 0.20 on v; the
   per-cell rung shows that location-conditional linear response explains
   most of u, and that what remains is nonlinear and mostly in v. On
   science uswc the same region gives champion = ridge = 5-parameter
   linear = per-cell linear within 0.03. The difference is not the
   region, it is the number of visits per cell (84 vs 12) and, possibly,
   the SST feature the calval run had and the science run did not.
   Separating those two is a one-run experiment: science uswc with SST.
9. *The calval result is the strongest positive result in the project so
   far,* but it rests on one region, 25 held-out passes after the buffer,
   and a 3-week test window. The usegc and ushi calval retrains (running)
   decide whether it generalises.
**Figures:** all seven regenerated with the two new rungs (fig1/fig2 are
now 10-row ladders; fig6 has 15 model rows). Plan item ticked; figures
README table extended.

### 13:30 — fig7 (two orbits, one radar); fig1-3 switched to the headline protocol
**Done:** `fig_two_orbits()` added to `scripts/baselines_figures.py`
(`fig7_uswc_two_orbits`): science uswc (30-d buffer, pooled champion) beside
calval uswc (7-d buffer, calval champion), full ladder incl. the new
climatology and per-cell rungs. fig1, fig2, fig3 now default to
`buffer30d/swot_valid` so the figures match the headline protocol decided
on 2026-10-29 (they had been drawn on all four test cycles); captions
updated. **Why:** the paper's cleanest contrast is the same radar under two
sampling densities, and the figures should show the protocol the text
quotes. **Retrain progress:** usegc calval seed 42 scored 0.635/0.507 on its
unbuffered test rows; seeds 43-44 and ushi follow.

## 2026-10-29 — Truth tiers, DUACS baseline, and the paper figures

### 08:40 — Predictors written onto the figures
**Prompted:** "make it clear on the figures too". **Done:** in
`scripts/baselines_figures.py` the ladder labels (fig1, fig2) are now two
lines, model name then right-hand side and parameter count (e.g. "SWOT +
instantaneous wind / 1, g_u, g_v, W_u, W_v (5 par.)"; "ridge on 3x3
stencil / 72 stencil cols, L2 (73 par.)"; champion rows "72 stencil cols,
nonlinear"); fig3 legend names the predictors; fig6 row labels are
"model: predictors". A shared caption line (RHS_NOTE) states the target
(HFR 25-h u, v at the pass point and time) and the symbol key. fig3's
legend moved below the panels (it had grown wide enough to squeeze the
first panel). All seven figures re-rendered and inspected; README updated.
**Why:** a reader of the ladder has to see that the target never changes
and only the predictors grow, or the "what does nonlinearity buy" reading
of the ridge-to-MLP gap is not available from the figure alone.

### 08:20 — "What is regressed against what" table
**Prompted:** "so what is regressed against what?" then "can we make that
clear". **Done:** new section in `docs/figures/baselines/README.md` with
one row per `results.md` model key: the predictors on the right-hand side,
the number of fitted parameters per component, and a one-line note (e.g.
`geos_cal+wind_lsq` = 1, ug, vg, Wu, Wv; `ridge72_solo` = the 72 stencil
columns; `geos+wind_lsq` fits wind to the residual HFR - g with geostrophy
at slope 1). `results.md` header now points to that section (one-line
change in `render_md`, re-rendered with `--render-only`). **Why:** the
ladder only means something if a reader can see that the target is fixed
and only the right-hand side grows from row to row; that was implicit in
the code and nowhere in prose.

### 08:00 — fig6: heatmap of the full benchmark grid
**Prompted:** "holy crap so many numbers in this results md, why" ... "can
you make a visualization of all the different benchmark 'tests' you
create in the 1000 rows?" **Done:** `fig_benchmark_grid()` added to
`scripts/baselines_figures.py` (additive; runs at the end of the script),
writing `docs/figures/baselines/fig6_benchmark_grid_{u,v}.{png,svg}`: six
region panels x 13 models x (5 truth tiers x 4 protocols), tile colour and
label = R², headline column boxed, unscored cells grey. 892 scored cells
for u. README entry added. **Why:** the thousand-row table is the full
factorial of region x tier x protocol x model; a single page that shows
the whole grid makes two things checkable at a glance that the table
hides: the ladder ordering is stable across protocol columns on the two
large regions (the conclusions do not hinge on the protocol decision),
and the small regions flip sign between adjacent columns. Not a paper
figure; a supplement or an internal audit view.

### 07:30 — Three-seed region-only retrain finished; baselines and figures regenerated
**Prompted:** follow-through on "ok what else to do in this first phase";
the multi-seed `solo_vs_pooled.py --seeds 42,43,44` run launched then
(regions uswc, usegc, prvi, ushi) has finished.
**Done:** `scripts/baselines_eval.py --bootstrap 1000` rerun; it found and
averaged the three seeds per region (`solo/<rid>/seed4{2,3,4}/pred.npz`),
so the `champion_solo` row in `baselines/results.{json,md}` is now a
three-seed mean on every protocol and tier. `scripts/baselines_figures.py`
rerun; the "region-only retrain" bars in fig1 to fig3 carry that mean.
Figures README, plan checkbox and the research update edited to say so.
Per-seed scores stay in `solo/comparison.md` (log: `solo/multiseed_run.log`).
**Results (headline protocol, 25-h target, SWOT-valid rows, 30-day buffer;
R² u / v, pooled vs region-only mean):** uswc 0.206/0.112 vs 0.240/0.103;
usegc 0.571/0.643 vs 0.563/0.635; prvi 0.138/-0.053 vs 0.058/-0.143;
ushi 0.172/0.129 vs 0.177/0.139. Seed spread (solo, unbuffered test set):
uswc u 0.235 to 0.240, usegc within 0.01, prvi u 0.033 to 0.056, ushi u
-0.138 to 0.003 and v 0.087 to 0.182.
**Reading:** (1) Seed noise is small where the data are large (uswc, usegc:
under 0.01) and comparable to the pooled-vs-solo gap where they are small
(ushi spread 0.14 on u). So the one-seed row was already representative
for the two regions the paper leads with; Puerto Rico and Hawaii remain
too small for a pooled-vs-solo verdict either way. (2) Pooled training
beats region-only in usegc, prvi and ushi and loses in uswc by 0.03 on u,
every difference inside the bootstrap interval. Transfer across regions is
a small positive at best, not a selling point; the paper should report
pooled as the default and this comparison as a robustness check. (3) The
region-only West Coast number (0.240) equals the ridge on the same 72
columns (0.217 [0.16, 0.27]) within CI, which reinforces Finding 4: on the
West Coast the network adds nothing the linear model does not.
**Phase 1 remaining:** calval-phase table.

### 06:30 — Headline protocol decided; evolve fitness redefined to it; research update written
**Prompted:** "yes do 25-hour buffered now. just make the advisor memo a
'research update' with the date." **Decision (David):** the paper's
headline protocol is the 25-h detided HFR target, SWOT-valid rows (finite
centre-cell L3 geostrophy), 30-day buffer after the last training pass,
per-region R² with block-bootstrap CIs; the 18-h tier reported beside it;
gak and glna excluded.
**Done (code, additive):** (1) `step_flatten` now writes `entry["time"]`
(the SWOT pass time) into every flatten entry. (2) `prepare_pooled_data`
replays per-row pass times for train and test rows (`_row_times`; legacy
caches without the key fall back to the SWOT pass list by position, exact
for unthinned cycles), saves `test_time` (int64 s) in `data.npz` and
`region_train_end` in `data_meta.json`. (3) New
`harness.protocol_fitness()` = mean over regions of per-region
mean(R²_u, R²_v) on rows with finite centre-cell SWOT geostrophy and pass
time >= train_end + buffer; regions with < 50 such rows are skipped. (4)
`EvolveSettings.fitness` ∈ {pooled (legacy), per_region_buffered};
`scripts/evolve.py --fitness per_region_buffered --fitness-buffer-days 30
--regions uswc,usegc,prvi,ushi` (the `--regions` subset applies to both
the pooled data prep and the fitness). Candidates record `fitness_pooled`
and the full `fitness_protocol` breakdown alongside the new `fitness`.
**Verification:** `protocol_fitness` applied to the existing champion with
per-row times reconstructed from the baselines replay reproduces
`baselines_eval.py`'s buffer30d/swot_valid champion numbers to 1e-6 in
all four regions (uswc 0.206/0.112, usegc 0.571/0.643, prvi 0.138/−0.053,
ushi 0.172/0.129; protocol fitness of the current champion = 0.2398 vs
its pooled 0.4458). A mock-mutator smoke run on a prvi+ushi pool
(`--fitness per_region_buffered`, CPU, 1 generation) froze `test_time`
and `region_train_end` and scored candidates with the protocol
(fitness 0.021 vs pooled −0.009 for the same predictions); smoke dir
removed. **Why per-region mean rather than pooled:** the pooled R² was
93 % usegc+uswc rows and rewarded between-region variance (07-23
decomposition); the per-region mean selects for mappings that transfer,
matches how the paper reports skill, and makes the fitness a number the
paper can quote. Caveat: prvi/ushi contribute equal weight with far
fewer rows and wide CIs, so a noisier fitness — acceptable for selection,
and the per-region breakdown is stored for inspection.
**Also:** `docs/updates/research-update-2026-10-29.md` — the dated research
update for the advisor (Phase-1 table, the five findings, what changes,
open questions).

### 05:00 — Champion provenance made explicit in the figures and tables
**Prompted:** "what is the scored MLP in the figures?" / "MLP meaning?" /
"can we make clearer where the MLP is from somewhere". **Done:** the two
network rows are now labelled "AlphaEvolve champion MLP, pooled training"
and "..., region-only retrain" in fig1/fig2, the fig1 and fig3 captions
name candidate gen031_00 of run evolve_all_science_v1 and say the pooled
row uses the campaign predictions while the retrain row is the same code
trained on one region; `docs/figures/baselines/README.md` gained a section
"Where the AlphaEvolve champion MLP comes from" (search setup, code path,
model form in words, what each row is, why the production RF/MLP are
absent); `results.md` header states the same. Rendering note: cmr10 has no
underscore glyph, so identifiers in captions go through `\mathtt{}`.

### 04:30 — Re-pairing results: prvi loses 4.4 % of training rows, held-out rows unchanged
**Done:** rebuilt the prvi and ushi flatten caches with time-paired passes
(prvi: 6 + 8 SWOT passes in cycles 004/005 had no HFR field within 1 h
and were skipped; ushi: 5 skipped), re-froze the solo datasets, retrained
the solo twins (seed 42), re-ran the full baselines evaluation with the
replay now calling the pipeline's own `_pair_by_time` (so the evaluation's
row reconstruction can no longer drift from the pipeline), regenerated
the five figures. **Before/after:** prvi training rows 168,021 → 160,683;
test rows identical in both regions (byte-equal `Y_test`), so every
held-out number for the pooled champion and the SWOT/DUACS baselines is
unchanged. ushi's dataset is byte-identical — the single radar field in
its thinned cycle 004 matched the same pass under both rules, and cycle
005 had no radar at all. The only moved numbers are the solo twin and the
training-row-fitted baselines on prvi: solo twin −0.008/−0.055 → 
+0.056/−0.092 (u/v, SWOT-valid rows), ridge 0.079/−0.179 → 0.076/−0.183,
calibrated geostrophy 0.033/0.070 → 0.037/0.070 — all inside the
bootstrap intervals. **Conclusion:** the pairing bug contaminated ~4 % of
prvi's training rows and nothing else that reaches the paper; the fix is
a correctness fix with no effect on the Phase-1 findings. The pooled
champion's training set still contains those ~7 k mispaired prvi rows
(0.2 % of 3.8 M); it will be retrained on clean data in Phase 2.
Mispaired artifacts kept for provenance under `*.mispaired_20261029` and
`solo/_mispaired_20261029/`; delete when no longer wanted.

### 03:30 — Pass-pairing bug fixed in `step_flatten`; gak and glna dropped from SWOT-skill results
**Prompted:** "ok fix it. i thought we drop great lakes? and gak?" after the
10-28 discussion of thresholds. **Decision:** gak and glna are dropped from
every SWOT-skill claim and from the next pooled training (no SWOT L3
geostrophy at their radar cells; 10-28 Finding 3). The pairing fix still
goes in because prvi and ushi carry the same bug and it is a pipeline
correctness fix.
**Done:** `src/swotxai/pipeline/steps_ml.py` — new `_pair_by_time()`
replaces the positional `zip(hfr_list, swot_list)`: each SWOT pass is
paired with the HFR entry nearest in time and used only if the gap is
<= 1 h (`_PAIR_MAX_HOURS`); unmatched passes are skipped and counted in
the progress message; entries without a time coordinate fall back to
positional pairing so legacy pickles still load. Self-check in the
scratchpad: a thinned HFR list re-pairs correctly and the skipped pass is
reported. **Thresholds, with reasons:** time 1 h — the radar is hourly and
a pass crosses a box in ~1 min, so a true match is <= 0.5 h by
construction and anything beyond 1 h is a shifted pair; the build's 36 h
is a data-loading window, never a match tolerance. Space — unchanged:
linear interpolation from the 6-km radar grid to the SWOT grid returns
NaN unless all four surrounding radar cells are valid, i.e. an implicit
one-radar-cell rule, consistent with Kachelein's 15–30 km decorrelation
scales; disclose in the methods that the finer SWOT grid oversamples the
radar (why uncertainties come from the pass-level block bootstrap, not row
counts). Optional refinement for the raw hourly tier only: nearest-
neighbour sampling instead of linear, to avoid a small spatial smoothing.
**Scope of the damage:** all mispaired cycles (glna 003–011, prvi 004/005,
ushi 004/005) are *training* cycles; the held-out cycles 13–16 were clean
in every region (verified by the replay), so the Phase-1 evaluation rows
were already correct; only some prvi/ushi training rows were wrong (and a
small share of the pooled champion's training set — not retrained now;
the Phase-2 pooled retrain, which also drops gak/glna, will use fixed data).
**Rebuild launched:** old prvi/ushi flatten caches renamed
`*.mispaired_20261029`, old solo artifacts moved to
`solo/_mispaired_20261029/`; `solo_vs_pooled.py --regions prvi,ushi`
rebuilds the flatten with time pairing, re-freezes the solo datasets and
retrains the solo twin (seed 42). Then `baselines_eval.py` reruns for the
two regions (training-row baselines and the solo twin change; the
champion's held-out predictions do not).

### 02:00 — Phase 1 extended: four truth tiers and the DUACS column
**Prompted:** David pointed the project at the hourly HFRNet files on his
external drive (`Z:\data_repository\columbia_oceanography\HFR\Code\Data`)
and created a Copernicus Marine account; "backup other data i have to here
as well". **Done:** (1) `scripts/hfr_tiers.py` builds, for every held-out
row, the raw hourly radar field at the hour nearest the pass, an 18-h and a
48-h zero-phase Butterworth (order 2, `filtfilt`) low-pass from the
continuous hourly record (±10 days of padding, gaps ≤ 6 h interpolated,
cells with < 80 % coverage within ±2 cutoff periods masked), and a rebuilt
25-h running mean. **Verification:** the rebuilt 25-h mean reproduces the
stored target with r = 1.0000 and zero RMS difference on prvi, uswc and
usegc (ushi r = 0.999, 45 of 12,806 rows differ — the target came from a
slightly different file set), which validates the whole chain from hourly
files → rolling mean → interpolation → frozen `Y_test`. (2)
`scripts/duacs_pull.py` fetched DUACS L4 (reprocessed, 1/8°, daily;
`cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D`) for all six
regional boxes, July 2023 – June 2024, 550 MB total, free; all 366 days
came from the reprocessed series so no NRT fill was needed. (3)
`scripts/baselines_eval.py` gained the DUACS baselines (raw, calibrated on
training rows, calibrated + instantaneous wind; the training-row metadata
is replayed and verified against the solo `Y_train` exactly) and a
truth-tier loop that scores every model against all four truths on the
common subset of rows where every tier is finite. (4) Backup of
`experiments/` and `cache/` (~80 GB) to the external drive via robocopy in
copy-newer mode (never deletes).

**Finding 5 — DUACS matches or beats SWOT L3 at the radar.** On SWOT-valid
held-out rows, calibrated DUACS geostrophy vs calibrated SWOT geostrophy
(R²_u/R²_v): usegc 0.46/0.54 vs 0.39/0.51; uswc 0.09/−0.15 vs 0.10/−0.35;
prvi 0.16/0.18 vs 0.03/0.07; ushi 0.15/0.47 vs 0.16/0.20. Adding
instantaneous wind to DUACS (5 linear parameters) gives usegc 0.51/0.56,
uswc 0.24/0.19, prvi 0.19/0.07, ushi 0.20/0.55. **The evolved SWOT-based
champion beats DUACS + wind only on usegc (0.53/0.61 vs 0.51/0.56, u
inside the CI overlap), ties it on uswc u (0.24 vs 0.24) and loses on
uswc v (0.12 vs 0.19), prvi v and ushi v.** Reading for the paper: at
coastal radar cells, the wide-swath L3 geostrophic velocity as currently
used (centre-cell level features, 3×3 stencil, instantaneous wind) adds
little over the conventional nadir-altimeter maps, and the DUACS maps have
no nadir gap, no swath edges and a longer effective averaging window.
This is the honest Phase-1 headline and it reshapes the paper's claim:
the contribution has to be shown in a band where DUACS cannot compete
(sub-100-km high-passed skill, Jensen's logic) or with features that use
SWOT's resolution rather than its level (70-km smoothed pair, slope and
curvature fields, Phase 2 wind history). Caveat: SWOT L3 is cross-
calibrated to DUACS maps during processing, so the two are not
independent at large scales; and DUACS at 1/8° is smooth, which is itself
an advantage against a 25-h-mean truth.

**Finding 6 — skill vs the truth's timescale (common rows).** usegc
champion: raw 0.31/0.30 → 18-h 0.53/0.48 → 25-h 0.62/0.63 → 48-h
0.64/0.63. The ~0.3 gap between raw hourly and the detided tiers is the
sub-daily (tidal + near-inertial) floor no snapshot model reaches; the
18-h tier, which keeps near-inertial motion, sits halfway, so roughly half
of that floor is near-inertial — exactly the band the Phase-2 wind history
targets. uswc is flat and low across tiers (0.22 → 0.28 → 0.29 → 0.30 for
u; v ≈ 0.03–0.09): the floor is not the West Coast's problem; the
reachable slow signal is simply small. prvi and ushi curves are flat or
fall with more smoothing. Note the common-row subset (27 % of usegc rows,
the well-covered cells) scores higher than the full table — report both.

**Figures for the paper:** `docs/figures/baselines/` — fig1 skill ladder
with block-bootstrap CIs; fig2 % RMSE change vs calibrated SWOT geostrophy;
fig3 skill vs truth tier; fig4 geostrophy-overshoot joint densities (slope
0.25–0.53, σ ratio 1.2–1.4); fig5 coverage map (fraction of passes with
SWOT geostrophy per grid point; the nadir gap and swath edges show as
diagonal bands). `README.md` alongside describes each figure and how to
read it. `scripts/baselines_figures.py` regenerates all five.

**Open decisions carried forward:** pairing-bug fix location; whether to
evaluate in a sub-100-km high-passed band (needs along-swath spectra —
Phase 2 adjacent); which truth tier becomes the headline (recommend 25-h
target for continuity with the training, 18-h reported alongside).

---

## 2026-10-28 — Dated research plan written

### 17:30 — docs/glossary.md
**Prompted:** "in general, list a glossary of acronyms in my research
notes." **Done:** `docs/glossary.md` — ~130 acronyms harvested by regex from
papers/NOTES.md, the research log, the research plan and the preprint
checklist, defined and grouped (altimetry/SWOT, dynamics, ground truth,
other inputs, statistics, ML, venues, project). Products name their owner
for citation.

### 16:30 — Phase 1 results: the baselines table (science, cycles 13–16, 25-h detided HFR)
**Done:** full six-region run of `scripts/baselines_eval.py` (B = 1000
block bootstrap over (cycle, pass)); replay verified exactly in all six
regions; usegc pairing confirmed clean (so the pairing bug is confined to
glna/prvi/ushi and only to cycles the HFR build thinned). Added after the
first pass: a *calibrated* geostrophy baseline (per-component a + b·ugos
fitted on training rows) and a calibrated-geostrophy-plus-wind linear
model (5 parameters per component), because raw L3 geostrophy turned out
to be a worse predictor than the mean (below), which makes "% better than
raw SWOT" meaningless. Table: `experiments/evolve/evolve_all_science_v1/
baselines/results.md` (full JSON alongside).

**Result 1 — raw SWOT L3 geostrophy overshoots the radar everywhere.**
On SWOT-valid held-out rows, R² of ugos/vgos used directly as a prediction:
uswc −1.17/−0.99, usegc −0.15/+0.06, prvi −0.44/−2.26, ushi −0.88/−1.33.
Yet it is correlated with the radar (Pearson r: uswc 0.32/0.34, usegc
0.63/0.72, prvi 0.32/0.29, ushi 0.42/0.49). The mismatch is amplitude and
offset: the L3 velocity has ~1.3× the radar's standard deviation (uswc
0.147 vs 0.114 m/s for u) and misses the mean alongshore flow (uswc v mean:
radar −0.139 m/s, geostrophy −0.056). Least-squares slopes of radar on
geostrophy are 0.25–0.30 (uswc, prvi, ushi) and 0.46–0.53 (usegc) — the
attenuation a regression applies to a noisy regressor. Reading: at coastal
radar cells the 20–30-km-filtered L3 velocity is dominated by small-scale
SSH-slope noise (velocity is a derivative), consistent with Tchonang's
finding that 70-km smoothing is the CCS optimum against in situ velocity.
Calibrated geostrophy explains R² 0.10/−0.35 (uswc; v negative because a
single slope can't fix the offset structure), 0.39/0.51 (usegc), 0.03/0.07
(prvi), 0.16/0.20 (ushi).

**Result 2 — the champion vs linear physics, SWOT-valid rows, all test
cycles (R²_u/R²_v; %ΔRMSE vs calibrated geostrophy):**
- usegc: calibrated geos 0.39/0.51 → +wind linear 0.44/0.53 → ridge on
  72 stencil cols 0.52/0.56 → **champion 0.53/0.61** (−12.4 %/−11.0 %
  RMSE), solo twin 0.52/0.60. 95 % CI on the champion: u [0.44, 0.61],
  v [0.54, 0.67]. Genuine, significant skill; the nonlinear model adds
  ~0.09 over the 5-parameter linear and ~0.05 over the linear stencil.
- uswc: calibrated geos 0.10/−0.35 → +wind linear **0.24/0.11** → ridge
  0.24/0.12 → champion 0.24/0.12 (−8.2 %/−19.1 %), solo twin 0.27/0.09.
  CI u [0.19, 0.30], v [0.03, 0.19]. **A five-parameter linear model
  (calibrated geostrophy + instantaneous wind) matches the 45-hour evolved
  champion on the West Coast.** Nonlinearity and the spatial stencil add
  nothing there; wind adds most of what there is (v: −18.5 % RMSE from
  wind alone). This is the strongest argument yet for the wind-history
  experiment (Phase 2): the West Coast signal the model can reach is
  ageostrophic, and the only wind information it has is instantaneous.
- prvi: everything is near zero (champion 0.13/−0.08; CI_u [0.02, 0.18],
  CI_v includes 0 only on the low side). ushi: champion 0.09/0.16 with
  CIs spanning zero (u [−0.51, 0.21]). Neither supports a skill claim.
- gak / glna: no SWOT coverage (10-28 14:00 entry); champion CIs span
  zero or are deeply negative; omit from SWOT-skill claims.

**Result 3 — the 30-day buffer does not cost skill.** With the buffer
(cycles 15–16 only; 44–92 passes), usegc champion rises to 0.57/0.64 and
uswc stays 0.21/0.11; every region's buffered numbers sit inside the
unbuffered CIs. Training-adjacent cycles are not inflating the holdout
at this scale; the pooled 0.4458 is a forward-skill number, not a
leakage artefact. (Kachelein's ~6-month tidal-state window remains
untestable with 16 cycles — state as a limitation.)

**Result 4 — effective sample sizes are in the hundreds, not the
hundreds of thousands.** Block-bootstrap N_eff for the champion's errors:
uswc ≈ 700 (u) / 410 (v) from 429,643 rows and 67 passes; usegc ≈ 490 /
860 from 405,248 rows and 138 passes; prvi ≈ 90 / 65; ushi ≈ 40 / 30.
Roughly 5–10 independent samples per pass. Any significance claim in the
paper must use these; a naive N would make every 0.01 difference
"significant". The champion-vs-ridge gap on usegc (0.53 vs 0.52 for u)
is inside the CI; the champion-vs-calibrated-geostrophy gap is not.

**Caveats recorded in the table header:** R²_res is relative to Var(HFR −
raw L3 geos), which is inflated by the overshoot, so it reads high;
calibration coefficients are per region and fitted on training rows
only; "SWOT-valid" rows are 59–71 % of radar rows in the four usable
regions (the rest are swath edges / nadir gap / coastal mask where the
champion predicts from MDT + wind alone — scored separately in the
"all_rows" blocks, where the champion is 0.22/0.05 on uswc and 0.46/0.53
on usegc).

**What this changes in the plan:** (1) the paper's headline must be
per-region on usegc and uswc with CIs, not the pooled 0.4458; (2) Phase 2
(wind history) is now the critical experiment, because on uswc the
champion is exactly a linear geostrophy-plus-wind model; (3) a 70-km
geostrophic pair is worth adding to the same retrain to test whether the
L3 overshoot is scale noise; (4) DUACS and the 18-h/48-h tiers still
need downloads and approval.

### 14:00 — Phase 1 begun: baselines evaluation script + three findings from mapping the data
**Prompted:** "i agree with first establishing baselines. can you work on that
and log major things that you do?"
**Done:** `scripts/baselines_eval.py` (new, additive; pipeline untouched).
It scores the pooled-science champion `gen031_00` and its solo-trained twin
(from `solo_vs_pooled.py`) against the baselines the field reports — SWOT
L3 geostrophy (centre stencil cell), geostrophy + classical Ekman (3 % of
wind speed, 45° right), geostrophy + a least-squares instantaneous wind
response fitted on the region's training rows, a ridge on all 72 stencil
columns (the linear-skill reference), a wind-only linear fit, and the
training-period mean — all on the SAME held-out rows (the frozen evolve
test split, cycles 13–16), under two temporal protocols (all test rows;
rows ≥ 30 days after the last training pass) and two row sets (every row;
rows with finite centre-cell SWOT + ERA5). Metrics: R² (Nash–Sutcliffe with
the held-out mean), RMSE in m/s, % RMSE change vs geostrophy, R² on the
residual HFR − ugos. 95 % CIs from a block bootstrap over (cycle, pass)
snapshots (B = 1000), plus an effective-N estimate (iid variance of the
mean error / block-bootstrap variance of it). Self-check in `--selftest`
(metric identities vs sklearn; N_eff ≈ N for independent blocks and ≈ number
of blocks for block-correlated errors). Run command in the README.
**Design choice — no retraining:** the frozen `data.npz` holds no per-row
metadata, so the script replays `step_flatten` + `concat_for_ann` row
construction from the cached `swot_features` and `hfr_target` pickles
(dict order, list order, row-major grid, rows kept when either target is
finite) and asserts the replayed HFR values equal `Y_test` exactly. Verified
on gak and glna; the gak champion numbers reproduce the 08-24 log entry
(−0.74 / 0.19). Full six-region run launched in the background.

**Finding 1 — the HFR truth is already a 25-hour running mean, not raw
hourly.** The colocation build (`scripts/build_science_colocations.py`)
applies a centred 25-h rolling mean before interpolating to the pass grid
(documented in the README's HFR-target section; the 10-28 research plan
wrongly assumed raw hourly). Consequence for the paper: the 0.4458 was
measured against a crudely detided target. A 25-h boxcar has its first
spectral null at 25 h and sits at ~0.5 % amplitude at M2, so semidiurnal and
diurnal tides are essentially gone; near-inertial motion at 18–20 h is
attenuated to ~18 % amplitude (~3 % variance); the half-power point is
~56 h. So the existing target is closest to Tchonang's 48-h tier, with
sinc side-lobe leakage rather than a flat Butterworth passband. The
three-tier plan needs the continuous hourly record around each pass, which
exists locally only for usegc (`HFR/Code/Data/aggregated_hfr/usegc/*.nc4`,
57 GB, 1 km); other regions would need a THREDDS re-pull (free, but sized
and approved first). Kachelein's non-phase-locked floor is therefore
already mostly removed from the target; the paper should say "25-h detided"
everywhere and drop the raw-hourly tier from the plan.

**Finding 2 — a SWOT↔HFR pass-pairing bug in small regions.** `step_flatten`
pairs passes with `zip(hfr_list, swot_list)` by list position, but the HFR
build drops passes with no HFR sample within ±36 h, so when a cycle loses
HFR passes the lists shift. Mapped by the exploration pass: glna cycles
003/004/005/009/010/011, prvi 004/005, ushi 004/005 have unequal list
lengths; paired HFR-minus-SWOT time offsets reach +351 h (glna) and
+447 h (prvi); prvi cycle 005 pairs 0–2 are on different grids. uswc and
gak are clean (all pairs within ±0.5 h); usegc is being checked by the
replay. The evaluation script drops pairs with |Δt| > 2 h or mismatched
grids from scoring and reports the clean fraction. Not fixed in the
pipeline (working code; needs David's decision — the fix is to match on
pass time, not position, in `step_flatten` or in the HFR build).

**Finding 3 — gak and glna have (almost) no SWOT geostrophic coverage at
HFR cells.** Centre-cell `ugos_filtered` is finite on only 2 % of gak's
held-out rows and 0 % of glna's (uswc/usegc 69 %, prvi 59 %, ushi 71 %;
MDT 65 % / 0 %; ERA5 100 %). The L3 filtered geostrophic product is masked
where the radar lives in those two regions (coast / swath-edge / nadir
gap). So every gak and glna result in the project — including the 08-24
"pooling actively harmed gak" finding — is about rows where the SWOT
columns are NaN→0-imputed and the model sees only MDT and wind. First
numbers (B = 300): on gak, a wind-only linear fit scores v R² 0.40 and u
−0.02; the pooled champion −0.74 / 0.19; the solo twin −0.06 / 0.36; a
ridge on the stencil 0.07 / 0.38. The pooled champion's gak failure is
negative transfer of a mapping that expects SWOT inputs onto rows that
have none — not a statement about SWOT skill in the Gulf of Alaska. For
the paper: report gak/glna as "no SWOT coverage" and drop them from any
SWOT-skill claim; the cross-region story should be told on uswc, usegc,
prvi, ushi.

**Also noted:** the 30-day buffer with 21-day cycles means scoring on
cycles 15–16 only (cycle 13 starts ≈ 0 days after training ends, cycle 14
≈ 21 days); Kachelein's ~6-month tidal-state leakage window cannot be met
with 16 cycles and should be stated as a limitation. HFR source files are
HDOP-filtered at 1.0 by HFRNet (gak attrs: "Removed 9 solutions exceeding
HDOP threshold of 1"), stricter than Kachelein's 1.25, so the HDOP mask is
effectively done at source; no HDOP variable survives in the targets.
**Not done (needs download + approval):** DUACS L4 baseline; hourly HFR
for the 18-h/48-h tiers outside usegc.

### 10:30 — docs/research-plan.md
**Prompted:** "can we create an outline of next research steps, dated?
somewhere in this project directory" (following the 2026-10-27 discussion of
research direction based on papers/NOTES.md and the project state).
**Done:** `docs/research-plan.md` — four phases with target dates and
checkboxes. Phase 1 (to 2026-11-18): lock the evaluation protocol (buffered
temporal holdout in `step_evaluate`, three HFR truth tiers raw/18 h/48 h
with HDOP and coverage masks, DUACS/ugos/Ekman baselines with
Nash-Sutcliffe, percent-vs-DUACS and residual R2, calval and science
separately, block bootstrap over (cycle, pass) for effective N, drop glna,
multi-seed solo-vs-pooled, redefine evolve fitness on the new protocol).
Phase 2 (to 2026-12-16): lagged ERA5 wind history {0..192 h} plus f and
day-of-year plus the cheap derived features, and a perturbation-derived
response function to overlay on Ubelmann 2025 Fig. 8. Phase 3 (to
2027-01-20): draft the preprint around three figures. Phase 4: Helmholtz
head, SST gradients, and the AlphaEvolve methods paper as paper two.
**Why this order:** measurement, not model skill, is the current bottleneck.
Every existing number is scored on raw hourly HFR with an unbuffered split
and no baselines; Kachelein's non-phase-locked tidal floor and the field's
"percent better than DUACS" convention mean the protocol change rewrites
every result. The wind experiment follows because it is cheap and can yield
a physical mechanism (a learned response function), the differentiator
against Zhou 2025 and Wang 2025. Also on 2026-10-27, at David's request,
CLAUDE.md gained a project-only rule to explain research and science in
full prose rather than terse fragments.

---

## 2026-10-23 — Paper notes for the preprint

### 14:00 — papers/NOTES.md: structured notes on all 15 PDFs in papers/
**Prompted (from the oceanscout session):** "look in the papers in
/SWOT-data-analysis/papers and provide notes of insightful things for my SSV
project from each paper." **Done:** five parallel readers, three papers each,
every page read (PDFs are owner-password-locked; text extracted with PyMuPDF,
sources untouched). Per paper: what it does, numbers, methods to borrow,
direct SSV implications, caveats, verbatim quotes with page numbers,
products to match/disclose. A synthesis section at the top ranks the
actionable items.

**Why it matters / headline findings:**
- Two mislabeled files: "Sinha 2024" is Sinha & Abernathey 2021 (pure OSSE,
  no drifters); "Manucharyan 2026" is the 2027 Annual Review, not the 2021
  JAMES OSSE paper.
- Two direct competitors surfaced via the review: Zhou et al. 2025 GRL
  (SWOT + drifters ML velocity) and C. Wang et al. 2025 GRL (SWOT + HFR
  balanced/unbalanced). Novelty claim must be scoped to multi-region,
  temporal-holdout, wind/SST-ablated HFR-network validation, not "first."
- Biggest feature gap: Ubelmann 2025 shows the wind-driven gain needs an
  ~8-day lagged wind history; instantaneous ERA5 leaves most of the inertial
  band unexplained. Second: GOFLOW gets r² ~0.7 from log|grad SST| and its
  hourly change; SST level is probably the wrong representation.
- Kachelein 2024 gives a target-noise floor: 48% of M2-band HFR energy in
  the CCS is non-phase-locked (64% after FES2014). Report skill on raw and
  18-h/48-h low-passed HFR; mask HDOP > 1.25.
- Tchonang 2026: L3 filtered ugos ≈ 20–30 km Gaussian; CCS optimum vs in
  situ is 70 km. Add a 70-km geostrophic pair as features.
- Berlinghieri 2023 motivates a (Phi, Psi) Helmholtz output head; the
  current u/v feature asymmetry is the frame-dependence it warns about.

---

## 2026-10-16 — Preprint style and formatting checklist

### 18:30 — docs/preprint-style-checklist.md added
David asked (from the oceanscout session): "compile a comprehensive list of
stylistic, formatting things i need to do in my SSV preprint so it maximizes
likelihood of getting accepted to a top tier oceanography journal", encoded in
a markdown file. No preprint draft exists yet, so the checklist is written
against the journal rules rather than against a manuscript.

Sources: AMS formatting page (fetched directly), AGU rules via the agutex
template and third-party restatements (agu.org blocks scrapers; numbers marked
"verify"), AGU Open Research guidance from data.agu.org, section outlines and
availability statements extracted from the exemplar PDFs in `papers/`, the
ml-ssv literature review gaps, and an oceanscout `ask` on genre conventions
(110 sources; saved at `../oceanscout/answers/2026-10-16-what-do-the-most-cited-...md`).

Why it matters for the paper: the field's currency is "percent better than
DUACS against independent in situ velocity"; representativeness disclosures
(product version, orbit phase, filter scale, platform depth, wind and tide
corrections) are now reviewer expectations; bootstrap significance and
Lagrangian skill are the two differentiators almost nobody reports. The
temporal-holdout leakage finding (2026-07-21) must be stated in the abstract.

---

## 2026-09-26 — Poster figures: fitness trajectory + champion architecture

### (later) — Poster iteration: importance styling + simplified architecture
**Prompted:** color/style requests on the importance chart (rectangular bars
kept, teal/orange palette, value labels, ΔR² definition caption) and "this
architecture diagram is still too verbose for my poster... maybe have it go
side to side." **Done:** `champion_architecture_simple` — horizontal 7-box
version (inputs → physics features → ridge baseline → CNN/MLP residual pair
→ average+baseline → (u,v)), one idea per box, evolution provenance as the
single caption line. The detailed vertical diagram is retained for the paper.

### (later) — Champion feature importances (grouped permutation)
**Prompted:** "let's get a graph of the feature importances too." **Done:**
`scripts/champion_importance.py` — the champion has no importance API
(free-form candidate code), so: retrain once on the frozen pooled data (same
params, 750 s), then predict the temporal holdout plus 8 copies in which one
base feature's 9 stencil columns are row-shuffled *together* (grouped, shared
permutation — per-cell shuffling would leave the other 8 stencil copies
carrying the signal). Importance = drop in held-out R² per component. All
9 prediction sets (11.7 M rows) came from the single training call.
Checkpointed to `docs/poster/champion_importance.json`; figure alongside.
**Results (ΔR²_u / ΔR²_v):** ugos 0.870/0.054 — u skill is overwhelmingly
carried by the geostrophic u field; MDT 0.236/0.363 (largest for v; makes
sense pooled: the mean dynamic topography encodes which regime/current
system a row sits in); vgos 0.216/0.243 (both components — consistent with
cross-component coupling in the flow-regime features); ugosa 0.197/0.034;
ERA5 v10 0.100/0.130 (wind matters more for v, the weaker geostrophic
component); vgosa 0.084/0.032; ERA5 u10 0.062/0.044; **SSHA ≈ 0.01/0.01 —
near-zero: the level anomaly itself is redundant once its gradients are in
via the gos/gosa fields and the champion's own spatial-derivative features.**
That last point is a paper-worthy negative result: SWOT's information enters
through slopes, not levels. Caveat for the poster: permutation importance on
correlated features (gos fields are SSHA derivatives) splits credit
arbitrarily between correlates — state importances as "reliance," not
causal contribution.

**Prompted:** "i need to make a scientific poster with these results — fitness
graph from the app, but on a white background, and best model architecture in
a clear diagram" (+ "make sure the graphs have latex font"). **Done:** new
`scripts/poster_figures.py` → `docs/poster/` (PNG 300 dpi + SVG for print):
(1) `fitness_evolve_all_science_v1` — all 138 scored candidates of the pooled
run, chronological, viridis-colored by generation with the best-so-far
envelope; seed (0.294) and champion (`gen031_00`, 0.4458) direct-labeled.
Same content as the app's Evolve-tab plot but publication-styled (white
surface, Computer Modern). (2) `champion_architecture_gen031_00` — flow
diagram drawn from the champion's actual source (72-col input → 152-col
engineered features → ridge baseline → ConvWideDeep + HeteroMLP residual
ensemble → (u,v), training recipe footer). Deliberately NOT the app's regex
heuristic diagram, which has a documented false-positive history (07-21
"residual connections" mislabel). **Typesetting note:** LaTeX look via
matplotlib mathtext with the cm fontset rather than `usetex` — cmr10 lacks
glyphs for `—`/`_`/unicode math, so identifiers render through `\mathtt{}`
and symbols through mathtext; this keeps the figure build dependency-free
and fast while matching Computer Modern output.

---

## 2026-08-24 — Champion animations per region + pooled-vs-solo comparison design

### (afternoon) — Two new post-processing scripts for the pooled-science champion
**Prompted:** "1) create animations of each region using the BEST model
produced from the AlphaEvolve implementation; 2) [my advisor] suggests it is
worth comparing this model against individual models (of the same form)
trained in each region — how to proceed?"

**Done (1):** `scripts/animate_evolve_champion.py`. The evolve harness never
persists champion weights (candidates are train-and-predict subprocesses that
only emit held-out predictions), so the script retrains `gen031_00` exactly
once on the run's frozen pooled `data.npz` with the candidate's own
`params.json` (seed 42, 60-epoch cap, 3240 s budget — deterministic up to GPU
nondeterminism), and in the same call predicts every full-stencil grid row of
every cycle/pass in all six regions (enumerated from each region's cached
flatten, byte-identical to what the animation plotter builds). A tiny lookup
"model" (content-hash of the feature matrix → stored prediction slice) plugs
into the backend-agnostic `swotxai.models.predict` interface, so the existing
`step_inference` + `step_animate` pipeline runs unmodified — panel gating
(SST excluded, as in the run), output paths
(`animations/{region}/ann/evolve_gen031_00`), and frame styling all inherited.
Predictions are checkpointed (`anim_preds.npz`) so reruns skip the ~1 h
retrain. Animation titles carry the champion's *per-region* held-out metrics
from the run database, not the pooled 0.4458 — honest per-region skill on
screen. **Why this design:** don't touch working pipeline code; one training
instead of six; the hash lookup avoids fragile call-order coupling with the
plotter.

**Done (2):** `scripts/solo_vs_pooled.py` — the advisor comparison. For each
region in the pool: freeze that region's own dataset via the existing
`harness.prepare_data` (same temporal 80/20 split the pooled prep used, so
the held-out rows are IDENTICAL to the rows behind the pooled champion's
per-region breakdown), train the same `candidate.py` with the same params
via the run's own `run_candidate` subprocess, score with the same
`score_predictions`. Output: `solo/comparison.{json,md}` — per region,
pooled r2_u/r2_v vs solo r2_u/r2_v and the winner. Supports `--seeds a,b,c`
(mean across seeds) since single-seed deltas on small regions are noise.
**Fairness notes for the paper:** same wall-clock budget per model means the
solo models get far more epochs per row (budget is a cap; early stopping
active on both sides, so this is the "each side trains to convergence within
the same compute envelope" comparison, which is the operationally relevant
one). The champion's hyperparameters were evolved *for pooled data* — a solo
model of the same form is a transfer, so a solo win in a region is strong
evidence pooling hurt there; a pooled win is weaker evidence pooling helped
(a per-region evolve could still beat it). Expected axis of interest: usegc
(93 % of pooled skill mass) should be ~tied; small regions (gak, glna, prvi,
ushi) test whether cross-region transfer beats tiny-sample solo training;
glna is the physical outlier and likely solo-wins.

**Launched:** both scripts chained in one detached job (animations first —
GPU serialized), logs at `experiments/evolve/evolve_all_science_v1/
{anim_run,solo_run}.log`. Also added `.gitignore` cover for the new
regenerable `.npz` artifacts and README commands for both scripts.

### (late evening) — Pooled vs region-solo results (seed 42): interaction is
### gak-shaped, not uniform
**Result** (full table in `experiments/evolve/evolve_all_science_v1/solo/
comparison.md`; same candidate code/params, identical per-region temporal
holdouts):
- **Big regions are ties.** uswc: solo 0.137 vs pooled 0.133 mean R²
  (components split: solo better on u, pooled on v). usegc: pooled 0.494 vs
  solo 0.486. With ~1.7–1.9 M rows each, a region trains itself; pooling
  neither transfers skill in nor drags it down. The pooled 0.4458 headline
  is therefore not an artifact of borrowing between the big regions.
- **gak is the decisive case: pooling actively harmed it.** Solo on 2,394
  rows: −0.06/0.36 (u/v). Pooled: −0.74/0.19. The universal row-weighted
  mapping is simply wrong for gak's regime, and its 2 k rows can't bend the
  shared weights — the negative-transfer signature. A 2-minute solo model
  beats the 45-hour pooled champion there.
- **Mid-size regions get a small positive transfer.** ushi (34 k rows):
  pooled 0.081 vs solo 0.026. prvi (168 k rows): pooled 0.005 vs solo
  −0.050. Both effects are small and near the noise floor, but both point
  the same way: below ~200 k rows and above gak's scale, sharing weights
  helps slightly.
- **glna fails both ways** (−1.13 pooled vs −0.98 solo on 110 test rows) —
  no learnable geostrophic signal, as expected.
**Reading for the paper:** pooling is not uniformly good or bad — it's
neutral where data is plentiful, mildly positive at intermediate scale, and
harmful where the regime differs (gak). The `--fitness per-region` idea from
07-23 would push evolution toward transferable mappings; a cheaper fix is
dropping glna and either dropping gak or giving candidates a per-region loss
reweighting. Caveat: single seed; gak/glna/ushi deltas should be re-run with
`--seeds 42,43,44` before quoting (the script resumes and only trains the
new seeds).

### (evening) — Animations done: 5/6 regions; glna structurally unanimatable
**Result:** champion retrain + prediction of all 24,577,534 animation rows
took 1165 s — far under the 3240 s budget, because the champion's own
GPU-staging innovation (the throughput fix that won gen031) makes its
training converge and early-stop quickly. Animations delivered for uswc,
usegc, gak, prvi, ushi under `animations/{region}/ann/evolve_gen031_00/`,
titles carrying each region's own held-out R² from the run database.
**Finding — glna cannot be animated at k=3:** the Great Lakes box is so
small that *every* grid cell sits within stencil reach of a swath edge, so
the animation plotter's full-stencil rule (drop any row with a NaN feature)
leaves zero predictable cells; all 16 cycles skip and `step_animate` raises
"No frames were generated." Training was unaffected (the pooled prep keeps
rows with NaN stencil cells; the loss masks them) — glna contributes ~450
train rows but has no visualizable full-stencil area. This is a second,
independent reason (after the no-geostrophic-regime argument from 07-23) to
drop glna from the pool in future runs. Also: science-mission passes are
dense — uswc has ~343 (cycle, pass) blocks over 16 cycles (~21 passes per
cycle) vs calval's 2 — but animations render only passes [0, 1] per cycle
(`build_frame_dicts` default), so the MP4s show a thin slice of what the
champion actually predicted; the full 24.6 M-row prediction set is
checkpointed in `candidates/gen031_00/anim_preds.npz` if a denser
visualization is ever wanted. Script hardened mid-run (per-region try/except
+ explicit skip for regions with no full-stencil rows); the in-flight process
ran the old code, crashed on glna after gak, and prvi/ushi were finished by
an immediate checkpoint-resumed relaunch (no retrain, CPU-only) that ran
concurrently with the solo-comparison GPU job.

**Prompted:** "push this code to github, add to .gitignore anything you see
fit, but keep the logs public." **Done:** pushed the AlphaEvolve subsystem
(`src/swotxai/evolve/`, `scripts/evolve.py`, Evolve tab), this research log,
and the full evolution provenance of both campaigns — databases with every
candidate's idea/metrics/lineage, run logs, and all 224 generated
`candidate.py` modules (~4 MB) — to github.com/DALEE9000/swot-data-analysis.
Gitignored: the frozen `data.npz` arrays (0.4–1.5 GB, regenerable from the
pipeline) and per-candidate `predictions.npz` dumps. **Why:** the candidate
code + idea trail *is* the paper's evidence base; publishing it makes the
evolution auditable end-to-end.

---

## 2026-07-23 — Pooled-science campaign complete: 0.4458, and what "pooled skill" really means

### 20:07 — `evolve_all_science_v1` finished (launched 2026-07-21 23:05, ~45 h wall)
**Setup:** pooled science mission (uswc+usegc+gak+glna+prvi+ushi,
time-interleaved), 8 features (SST deselected by David in the new launcher),
k=3; 35 gens × 4 children, Fable via claude-cli, 60-min candidate budget;
first run with diagnostics-guided prompts + wildcard slots active.
**Result:** champion `gen031_00` — **fitness 0.4458** (r2_u 0.4055, r2_v
0.4861) vs seed 0.2943 = **1.51×**. 141 candidates, 138 trained OK; the only
3 failures were a network outage + laptop sleep on 07-23 (~14:37–15:37) that
the loop absorbed as rejected slots and continued (negative-timeout signature
in the log = system slept mid-`claude` call). 28 record-setting candidates;
progress was still nonzero at the end (last record gen031).
**Wildcards earned their slots:** 34 wildcard candidates averaged slightly
lower fitness than refiners (0.413 vs 0.423 — by design, they buy
information) but set 3 of the records, including the two decisive
plateau-breaks (gen012_03, gen022_03 → the 0.4436 lineage). The
honor-the-parent instruction held: no champion-grafting observed in ideas.
**Champion's closing innovation was *throughput*, not modeling:** it
diagnosed that parents were wall-clock-bound on CPU fancy-indexing + PCIe
transfer of every 4096-row batch (~3.4M×160 matrix), and restructured the
input pipeline so the LR schedule/early stopping actually get to operate
within the budget. The evolution optimized the *systems* layer once the
modeling layer saturated — a finding in itself.

### Key finding — decomposing pooled R² (prompted by David asking how overall
skill can be 0.4458 when per-region skill is poor). Champion per-region
(r2_u/r2_v): usegc 0.46/0.53, uswc 0.22/0.05, gak −0.74/0.19, glna
0.12/−2.37, prvi 0.08/−0.07, ushi 0.02/0.14. Measured decomposition:
uswc+usegc hold 93% of held-out rows; a region-mean-only baseline (zero
within-region skill) scores pooled R² 0.053 (u) / 0.124 (v) purely from
between-region variance; pooled R² = between-region bonus + variance-weighted
(not row-weighted) average of per-region R²s — usegc dominates via rows ×
variance × skill. Honest reading: strong genuine East/Gulf-coast skill,
modest uswc-u, near-zero transfer to small regions; glna (Great Lakes, no
geostrophic regime at these scales) is physically misplaced in the pool.
→ Candidate next steps: `--fitness per-region` (mean of per-region R²s,
  optionally excluding glna) to select for transferable skill; per-region
  loss reweighting inside candidates; compare champion vs calval champion
  cross-mission.

---

## 2026-07-21 (evening) — Evolve v2: pooled regions, architecture summaries, diagnostics-guided mutation

*(From here on, entries follow the logging convention David set at ~22:05:
date+time, what he prompted, what was done, and why — raw material for the
research paper.)*

### ~19:30–21:00 — Pooled multi-region evolve support
**Prompted:** "is there no way of combining all the regions in science or
cal/val at once?" **Done:** added `--pooled {calval,science}` to
`scripts/evolve.py` (`prepare_pooled_data` in `evolve/harness.py`): reuses the
existing `multiregion.py` machinery conceptually but concatenates per region
*before* pooling, so every region gets its own temporal 80/20 split; per-region
test slices are stored and every candidate now records a per-region R²
breakdown. Verified all local mirrors exist for both missions (no S3).
**Why:** cross-region generalization is a stronger test of whether evolved
techniques are physics or regional quirks; per-region splits prevent one
region's date range from leaking into another's holdout. **Finding:** likely
latent bug in the app's existing pooled path — `run_multiregion` drops `"df"`
from flattened entries (memory optimization, commit 17cf8ad) but ANN's
`concat_for_ann` requires it → pooled+ANN in the app likely raises KeyError;
pooled+RF unaffected. Not fixed pending David's decision. Memory estimate for
pooled calval: ~2.5–4 M rows ≈ 1–1.4 GB arrays, ~4–5 GB per candidate process
— comfortable in 64 GB; science pooled is *smaller* (16 cycles vs ~105).

### ~21:40–22:00 — Per-candidate architecture summaries in the Evolve tab
**Prompted:** "can you provide a summary and even a diagram of the model
architecture and hyperparameters involved for each candidate" (+ follow-up:
include the fixed run config, e.g. stenciling). **Done:** new
`evolve/inspect.py` — heuristic (regex/pattern) extraction of hyperparameters
and components from candidate source, rendered in the tab as a table +
Graphviz flow diagram (input → feature engineering → ridge/MLP/trees →
combine), plus a "Run configuration" expander (mission, region, cycles,
stencil k, features, rows, epoch cap). **Why:** candidates are free-form code;
a structured view makes the evolution legible. Labeled "heuristic — the diff
is ground truth." **Correction found while explaining the champion:** the
detector's "Residual/skip connections" label was a false positive (matched the
word "skipped" in a comment); the champion's MLP is a plain feedforward stack —
its "residual" is the statistical kind (predicting ridge errors), not ResNet
skips. Pattern tightened.

### ~22:05–22:25 — Diagnostics-guided mutation + wildcard exploration (v2)
**Prompted:** "it converged around 0.36, how do i improve the score? what can
i do to prompt the LLM to improve the performance?" then "can you encode these
features in the alphaevolve code?" **Done:** (1) `harness.diagnostics()` — every
candidate's held-out error is now binned by forecast horizon (early/late
test), flow regime (true-speed terciles), and observation quality (stencil
validity), stored in the DB and injected into the parent block of every
mutation prompt, with system-prompt guidance to attack the weakest bin.
(2) Wildcard slots — every Nth candidate (`--wildcard-every`, default 4) gets
an explore-don't-refine prompt (structurally new predictive core; plumbing
reuse allowed; "a lower score is acceptable — this slot buys information").
(3) Honor-the-assigned-parent instruction added, since run 1 showed the
mutator systematically grafting onto the champion, collapsing lineage
diversity (the gen 8–13 plateau). **Why:** a scalar fitness gives the proposer
almost no gradient; diagnostic bins turn mutation into targeted debugging.
Wildcards are the prompting equivalent of island models. Verified end-to-end
on the synthetic smoke set (wildcard fired at the scheduled index; 11
diagnostic keys per candidate). Also added the mandatory research-log rule to
CLAUDE.md at David's request.

### 22:25–22:40 — Evolve run launcher in the app (features/stencil/gens/children)
**Prompted:** "i want a UI option to change the stenciling and features in
evolve, with number of generations and children toggable too." **Done:**
(1) `scripts/evolve.py` gained `--features` and `--stencil-k` overrides
(re-validated through `SWOTConfig`; warns-and-ignores if the run's dataset is
already frozen, since datasets freeze at first launch by design). (2) The
Evolve tab gained a "Launch a new run" panel: run name, mutator (+CLI model),
data domain (config region / pooled calval / pooled science), feature
multiselect, stencil k, generations, children, epoch cap, timeout, wildcard
cadence. It spawns `scripts/evolve.py` as a **detached** Windows process
(survives app restarts, identical to a CLI launch, resumable), logging to the
run's `full_run.log`; the tab's existing monitor picks it up. Guards: run-name
validation, running-run collision block, and — for `claude-api` — a shown
dollar estimate with an explicit approval checkbox before `--yes` is passed
(the CLI's interactive cost gate can't prompt from a detached process).
**Why:** feature-set and stencil ablations were identified as the next
experiments; a form + button lowers the cost of running many. Verified:
override validation rejects unknown features; a detached mock run completed
end-to-end; headless app executes clean.

### ~22:45 — Pooled rows now time-interleaved across regions
**Prompted:** "so when i train on pooled science, the weights optimize across
all regions?" (conceptual question; answering it exposed a prep flaw).
**Done/why:** yes — one weight set, row-weighted loss over all regions'
stacked rows, and candidates are region-blind (no region label or lat/lon in
the features), which forces a universal mapping. But the pooled prep had
concatenated regions as sequential blocks, so candidates' evolved
temporal-tail validation / recency weighting ("later rows = later in time")
would have degenerated to "last region in the list." Fixed: regions are now
interleaved in 20 time-chunks (chunk i of each region covers the same
fraction of the shared mission window), so global row order ≈ chronological
across regions; per-region test rows are tracked as span lists and the
per-candidate region breakdown uses them. `row_order` documented in
data_meta so the mutator LLM knows. Unit-tested: row-index↔time correlation
0.999 after interleave; spans recover each region's rows exactly. Caveat
noted: pooled loss is row-weighted, so uswc dominates — watch the per-region
R² spread per candidate.

### ~22:55 — First UI-launched run crashed on Windows encoding; fixed + relaunched
**Prompted:** "is it running or did it hit an error?" (David had launched
`evolve_all_science_v1` from the new panel: pooled science, 35×4, claude-cli/
Fable, 8 features — SST deselected — k=3). **What happened:** the detached
process died during region 1/6 data prep with `UnicodeEncodeError` — Windows
gives redirected stdout the cp1252 codepage, and a pipeline progress message
contains "→". **Fix:** `scripts/evolve.py` now reconfigures stdout/stderr to
UTF-8 at startup; the app launcher and the candidate sandbox both set
`PYTHONIOENCODING=utf-8` as well (an LLM-written candidate printing unicode
could have crashed a run the same way). Relaunched with the reconstructed
command; region caches built before the crash are reused. **Lesson for the
paper's reproducibility notes:** long-running evolutionary harnesses need
locale-independent I/O — the crash came from a *log message*, not the science.

### ~22:50 — Region picker in the Evolve launcher
**Prompted:** "i want the region to be in the config UI on evolve." **Done:**
`scripts/evolve.py` gained `--region {uswc,usegc,gak,ushi,glna,prvi}` +
`--mission {calval,science}` (applies the region's preset paths/bbox/cycles
via `presets.config_overrides`, rejecting untrainable combos like
prvi·calval); the launcher's "Data domain" dropdown now lists every trainable
region×mission (10 single-region options) plus the two pooled modes.
Pre-checked that every region×mission has complete local mirrors (swot/hfr/
era5/goes) so no launch can touch S3. **Why:** removes the config.yaml-editing
step for cross-region evolve experiments; each domain still freezes its own
dataset per run name. Verified: gak·calval preset resolves correct paths;
prvi·calval rejected; headless app clean.



**Run:** `evolve_uswc_v1` — LLM-guided code evolution of the ANN training module
(mutator: Claude Fable 5 via `claude -p`, $0 API; 20 generations × 4 children;
uswc / calval cycles 474–578; all 9 features, stencil k=3; 1,018,355 train /
273,146 test rows × 81 inputs; candidates screened at 60-epoch cap on the
GTX 1650 Ti, ~5–7 min each).

**Final result (run completed 2026-07-21 10:14, ~11 h wall, 81/81 candidates
trained successfully, $0 API):** champion `gen020_02` — **fitness 0.3609**
(r2_u 0.320, r2_v 0.402) vs the **seed's 0.1700** = **2.12×** the production
architecture's forward-in-time skill, discovered autonomously overnight.
Progression of bests: 0.170 (seed) → 0.284 (gen1) → 0.306 (gen2) → 0.311
(gen4) → 0.329 (gen6) → 0.3339 (gen7) → *six-generation plateau* → 0.3502
(gen14, the MLP+tree hybrid breakthrough) → 0.3609 (gen20, still climbing at
the end — the run was stopped by schedule, not convergence; resuming with more
generations is likely to keep paying). Per-generation mean fitness rose 0.17 →
0.35 — the whole population improved, not just the champion. The champion's
final innovation: recency-weighted refit of the ridge *baseline* itself via a
leak-free "tail-stacked" ensemble interface it had built two generations
earlier.

**Techniques the winning lineage discovered/stacked** (each kept only after
surviving the temporal holdout; full code + per-candidate "idea" text in
`experiments/evolve/evolve_uswc_v1/`):

1. **Ridge residualization** — fit an exact linear ridge first; train the MLP
   on residuals only. (Linear part carries the quasi-geostrophic signal.)
2. **Physics-derived features** — wind pseudo-stress (|W|·W components from
   era5_u/v) and current-speed magnitudes computed inside the model.
3. **Missingness as signal** — per-base-feature stencil validity fractions
   (fraction of non-NaN cells in each k² block) appended as features; encodes
   position relative to swath edges.
4. **Temporal-tail validation** — early stopping validated on the *most recent*
   training rows instead of a random split (first idea Fable proposed, gen 1;
   matches the temporal test).
5. Component-balanced masked **Huber** loss (vs seed's masked MSE);
   recency-weighted fine-tune pass; small seed ensemble within time budget;
   EMA/Polyak + checkpoint weight averaging. Gaussian input-noise augmentation
   was tried and measurably regressed → dropped.

**Observed emergent behavior:** the mutator routinely overrides its assigned
parent and grafts onto the best program on the leaderboard ("I build on the
strongest verified program rather than the weaker assigned parent") —
accelerated convergence, reduced lineage diversity.

**Key methodological finding — legacy evaluation is inflated by leakage.**
The pipeline's `step_evaluate` pools *all* cycles (`training_percentage=1.0`)
and takes a random 20% test split, but training used the first 80% of cycles —
so most "test" rows were in the training set; and even a clean random split
lets the model interpolate smooth ocean fields. This explains registry R² ≈ 0.8
vs. 0.17 for the same architecture on a strict *temporal* holdout (last 20% of
cycles, never seen). Registry numbers are best read as "in-period fit";
temporal-holdout numbers as "forward skill on new passes."
→ TODO: consider fixing `step_evaluate` (or adding a `r2_*_holdout` metric)
   pipeline-wide; do not compare evolve fitness to registry R² directly.

**Infrastructure built (2026-07-20→21):** `src/swotxai/evolve/` + `scripts/evolve.py`
+ app "Evolve" tab. Agent-agnostic mutators: `--mutator claude-api | claude-cli |
codex-cli | mock` (+`--cli-model`); CLI mutators run on subscriptions ($0/token).
Candidates run in sandboxed subprocesses (AST import whitelist; AWS_*/ANTHROPIC_*
env stripped; hard timeout); fitness scored by the trusted parent from predictions
only; append-only DB → resumable. Anthropic API console org got auto-banned before
first credit purchase (appeal filed via support.claude.com) — irrelevant in
practice since `--mutator claude-cli` (Claude subscription) is the working path.

**Addendum (same day):** evolve now supports pooled multi-mission-wide runs —
`--pooled calval` (uswc+usegc+gak+ushi) / `--pooled science` (+glna, prvi):
per-region temporal splits stacked into one frozen dataset, fitness = pooled
mean R², per-region breakdown recorded per candidate. All local mirrors for
both missions verified present. **Possible latent bug found while wiring it:**
`multiregion.run_multiregion` pops `"df"` from flattened entries to save
memory (commit 17cf8ad), but the ANN path's `concat_for_ann` requires
`entry["df"]` — pooled + ANN in the app likely crashes (KeyError) since that
commit; pooled + RF unaffected. Not fixed (needs a decision on rebuilding the
joint X without df); evolve's pooled prep sidesteps it by concatenating before
dropping anything.

**Next steps:**
- [ ] When the run completes: retrain champion at full budget (200 epochs);
      also score it under the legacy random-split protocol for an
      apples-to-apples number vs the registry (~0.8 expected).
- [ ] Read the champion code end-to-end; consider porting the robust wins
      (ridge residualization, validity fractions, temporal-tail validation,
      Huber) back into `models/ann/` as config-gated options.
- [ ] Feature-set ablations as separate evolve runs (e.g. no-SST) — feature
      sets are frozen per run by design.
- [ ] Optional A/B: same run with `--mutator codex-cli` (needs `npm i -g
      @openai/codex`) to compare mutator quality.
- [ ] Revisit lineage diversity (mutator ignores assigned parents) if plateaus
      persist — e.g. instruct it to honor the parent, or add islands.

---

## 2026-07-20 — AlphaEvolve subsystem designed and built

Decided at design time: full code mutation (not just hyperparameters), LLM as
proposer, CLI-owns-execution + Streamlit read-only viewer, ANN backend first.
Fitness deliberately defined on a temporal holdout to make memorization
unrewarding for an LLM optimizing against the metric. Verified with a
mock-mutator smoke test on synthetic data (`experiments/evolve/smoke_mock`,
disposable) before any real run.

---

# Project history (reconstructed from the git record, 2026-05 → 2026-07)

*Backfilled 2026-07-21 from 46 commits. The repo works in bursts with large
checkpoint commits, so dates mark when work landed, not necessarily when it
was done.*

**2026-05-01 — Project born.** Initial commit: SWOT L3 altimetry → subsurface
velocity ML pipeline with random-forest backend, Streamlit GUI, HFR radar as
ground truth; legacy `src/swot/` orbit/swath tooling carried in from earlier
notebook work.

**2026-05-03 → 05-07 — The GPU week.** Rapid iteration on training/inference
backends: cuML GPU backend added (PR #1), an XGBoost refactor tried and
reverted, dual-GPU parallel u/v training tried and reverted to sequential,
cuML FIL inference fought through several "invalid configuration argument"
fixes before settling on auto-detect-cuML-with-sklearn-CPU-fallback, plus
LightGBM CUDA as an alternative GPU path. Same week: pipeline re-architected
around *template flattened data* (runs share a flatten cache — the ancestor of
today's `_flat_stem()` sharing), ERA5/GOES moved to preprocessed pkl artifacts
with S3 paths, vast.ai/nohup remote-training workflow documented.

**2026-05-08 — Train/test split scare.** "fixed critical error in training
percentage", `held_out` argument added to the concat helpers, then "restoring
original evaluation logic." Notable in hindsight: the `held_out` (temporal
tail) machinery built this day is exactly what the 2026-07-21 evolve harness
uses for honest fitness — while the "restored" random-split evaluation is the
one now known to leak (see 2026-07-21 entry).

**2026-05 → 2026-07 — Uncommitted growth + data campaign.** Two months of work
accumulated outside git, landing later as one checkpoint. Per the data-side
records: the July colocation campaign built the two-mission dataset (science +
calval × all HFR networks, 25 h targets at every resolution) on
`s3://swot-ai-ssv` — and streaming ~4 TB from S3 (~$290) taught the
never-stream-repeatedly / local-mirrors-only rule now codified in CLAUDE.md.

**2026-07-18 — The big checkpoint.** One 48-file, +5,776-line commit
("two-mission data campaign + app upgrades") followed by structural cleanups:
`SWOTxAI/` flattened into the repo root, `docs/model-data.md` added,
"local-first everywhere" (closed the ERA5/GOES S3-streaming gap), pooled-
training memory halved via float32 flattening. This checkpoint is where the
modern shape of the repo landed: partitioned rf/ann model backends (PyTorch
MLP with masked-MSE joint u/v training), the batch runner, the experiment
registry (`experiments/registry/{rf,ann}/`), and the five-tab app.

**2026-07-20/21 — AlphaEvolve.** See the dated entries above. First run
doubled temporal-holdout skill over the production architecture overnight and
exposed the legacy evaluation leakage — arguably the project's two most
consequential findings since the dataset itself.
