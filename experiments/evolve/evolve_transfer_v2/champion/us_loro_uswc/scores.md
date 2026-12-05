# us_loro_uswc: gen021_01 (m_ens 2) vs linear control

train usegc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test uswc cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| uswc | 685,272 | 0.008 | 0.364 | -0.060 | 0.317 |

fitness: champion 0.1862 (floored 0.1862), linear 0.1289 (floored 0.1289)
