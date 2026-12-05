# us_loro_ushi: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, gak, glna, prvi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test ushi cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| ushi | 104,316 | 0.193 | -0.047 | 0.139 | -0.260 |

fitness: champion 0.0730 (floored 0.0730), linear -0.0605 (floored -0.0605)
