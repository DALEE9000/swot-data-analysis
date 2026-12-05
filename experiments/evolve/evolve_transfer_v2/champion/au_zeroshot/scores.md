# au_zeroshot: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test au_rot, au_turq, au_cof, au_newc, au_sag, au_nwa, au_corl cycles 001-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| au_rot | 28,652 | 0.018 | 0.385 | -0.020 | 0.401 |
| au_turq | 250,630 | -0.133 | -0.016 | -0.054 | -0.192 |
| au_cof | 13,677 | -0.153 | 0.371 | -0.087 | 0.291 |
| au_newc | 41,558 | 0.144 | 0.375 | 0.085 | 0.331 |
| au_sag | 52,170 | 0.325 | 0.426 | 0.235 | 0.394 |
| au_nwa | 30,396 | -0.461 | 0.309 | -0.762 | 0.409 |
| au_corl | 145,380 | -0.642 | -0.011 | -0.353 | -0.090 |

fitness: champion 0.0670 (floored 0.0670), linear 0.0421 (floored 0.0421)
