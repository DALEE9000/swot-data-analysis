# us_loro_gak: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test gak cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| gak | 1,949 | -0.778 | -0.110 | -135.196 | -448.368 |

fitness: champion -0.4440 (floored -0.4440), linear -291.7816 (floored -1.0000)
