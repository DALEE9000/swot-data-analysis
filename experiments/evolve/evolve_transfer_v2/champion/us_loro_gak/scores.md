# us_loro_gak: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test gak cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| gak | 93 | -0.766 | -0.194 | -1.988 | -1.586 |

fitness: champion -0.4803 (floored -0.4803), linear -1.7867 (floored -1.0000)
