# us_loro_prvi: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, gak, glna, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test prvi cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| prvi | 320,516 | 0.160 | 0.039 | -0.074 | -0.174 |

fitness: champion 0.0995 (floored 0.0995), linear -0.1238 (floored -0.1238)
