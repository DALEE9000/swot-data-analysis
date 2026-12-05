# au_zeroshot: gen021_01 (m_ens 2) vs linear control

train uswc, usegc, gak, glna, prvi, ushi, eu_biscay, eu_galicia, eu_wmed, eu_tirlig, eu_gbight, eu_norway cycles 001-016; test au_rot, au_turq, au_cof, au_newc, au_sag, au_nwa, au_corl cycles 001-058

| region | rows | champion r2_u | champion r2_v | linear r2_u | linear r2_v |
|---|---|---|---|---|---|
| au_rot | 34,155 | 0.012 | 0.346 | -17.898 | -28.738 |
| au_turq | 292,852 | -0.121 | -0.044 | -5.569 | -11.857 |
| au_cof | 17,243 | -0.173 | 0.158 | -3.648 | -6.156 |
| au_newc | 50,865 | 0.121 | 0.268 | -4.872 | -8.766 |
| au_sag | 61,938 | 0.311 | 0.407 | -4.759 | -21.405 |
| au_nwa | 33,615 | -0.473 | 0.292 | -23.035 | -38.181 |
| au_corl | 173,311 | -0.596 | -0.024 | -0.053 | -0.081 |

fitness: champion 0.0345 (floored 0.0345), linear -12.5013 (floored -0.8667)
