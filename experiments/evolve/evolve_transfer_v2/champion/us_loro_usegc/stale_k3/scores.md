# us_loro_usegc: gen021_01 (m_ens 2) vs linear control

train uswc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test usegc cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| usegc | 784,433 | 0.339 | 0.457 | -0.087 | -8.911 |

fitness: champion 0.3981 (floored 0.3981), linear -4.4993 (floored -1.0000)
