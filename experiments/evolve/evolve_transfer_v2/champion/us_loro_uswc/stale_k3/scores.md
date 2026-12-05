# us_loro_uswc: gen021_01 (m_ens 2) vs linear control

train usegc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test uswc cycles 017-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| uswc | 834,496 | -0.008 | 0.349 | -20.766 | -39.968 |

fitness: champion 0.1705 (floored 0.1705), linear -30.3669 (floored -1.0000)
