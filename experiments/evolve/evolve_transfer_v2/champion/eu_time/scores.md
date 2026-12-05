# eu_time: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| eu_biscay | 48,778 | 0.401 | 0.077 | 0.320 | -0.084 |
| eu_galicia | 87,032 | 0.293 | 0.286 | 0.321 | 0.213 |
| eu_wmed | 182,989 | 0.173 | 0.334 | 0.177 | 0.322 |
| eu_tirlig | 41,093 | 0.168 | 0.415 | 0.156 | 0.378 |
| eu_norway | 93,551 | 0.320 | 0.308 | 0.328 | -0.311 |

fitness: champion 0.2776 (floored 0.2776), linear 0.1818 (floored 0.1818)
