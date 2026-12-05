# eu_time: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| eu_biscay | 61,103 | 0.385 | 0.040 | -0.166 | -1.111 |
| eu_galicia | 107,233 | 0.285 | 0.281 | -0.240 | -0.232 |
| eu_wmed | 229,388 | 0.156 | 0.290 | -0.325 | -1.205 |
| eu_tirlig | 51,871 | 0.146 | 0.364 | -0.782 | -2.105 |
| eu_norway | 111,012 | 0.288 | 0.193 | -0.024 | -1.163 |

fitness: champion 0.2428 (floored 0.2428), linear -0.7352 (floored -0.6466)
