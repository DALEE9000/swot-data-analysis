# us_loro_usegc: gen021_01 (m_ens 2) vs linear control

train uswc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test usegc cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| usegc | 643,045 | 0.367 | 0.497 | 0.223 | 0.423 |

fitness: champion 0.4321 (floored 0.4321), linear 0.3230 (floored 0.3230)
