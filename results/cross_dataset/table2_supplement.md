# Table 2 supplement: ambiguity strata versus gold labels

Corrected evidence-axis tables exclude claims with `evidence_stratum == "unknown"`
(missing `evidence_contradiction`). Claim-axis tables keep all labeled claims.
Chi-square tests use `scipy.stats.chi2_contingency(..., correction=False)`.
Cramer's V = sqrt(chi2 / (N * min(rows-1, cols-1))).

## Summary (published vs corrected)

| dataset | axis | version | n | n_excluded | pct_excluded | labels | strata | chi2 | dof | p_value | cramers_v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FEVER | claim | published | 4000 | 0 | 0.0000 | 3 | 3 | 3.4038 | 4 | 0.4926 | 0.0206 |
| FEVER | claim | corrected | 4000 | 0 | 0.0000 | 3 | 3 | 3.4038 | 4 | 0.4926 | 0.0206 |
| FEVER | evidence | published | 4000 | 0 | 0.0000 | 3 | 3 | 1390.0211 | 4 | 0.0000 | 0.4168 |
| FEVER | evidence | corrected | 3378 | 622 | 15.5500 | 3 | 2 | 943.7153 | 2 | 0.0000 | 0.5286 |
| COVIDFact | claim | published | 3923 | 0 | 0.0000 | 2 | 3 | 0.7928 | 2 | 0.6727 | 0.0142 |
| COVIDFact | claim | corrected | 3923 | 0 | 0.0000 | 2 | 3 | 0.7928 | 2 | 0.6727 | 0.0142 |
| COVIDFact | evidence | published | 3923 | 0 | 0.0000 | 2 | 4 | 305.0873 | 3 | 0.0000 | 0.2789 |
| COVIDFact | evidence | corrected | 3673 | 250 | 6.3727 | 2 | 3 | 284.8292 | 2 | 0.0000 | 0.2785 |
| FaVIQ | claim | published | 979 | 0 | 0.0000 | 2 | 3 | 2.2757 | 2 | 0.3205 | 0.0482 |
| FaVIQ | claim | corrected | 979 | 0 | 0.0000 | 2 | 3 | 2.2757 | 2 | 0.3205 | 0.0482 |
| FaVIQ | evidence | published | 979 | 0 | 0.0000 | 2 | 4 | 188.5221 | 3 | 0.0000 | 0.4388 |
| FaVIQ | evidence | corrected | 901 | 78 | 7.9673 | 2 | 3 | 129.5068 | 2 | 0.0000 | 0.3791 |

## FEVER

Labeled claims: 4000. Evidence-axis exclusions (unknown): 622 (15.6%).

### Claim axis (corrected)

| label | low | mid | high | Total |
| --- | --- | --- | --- | --- |
| SUPPORTS | 713 | 676 | 669 | 2058 |
| REFUTES | 307 | 280 | 306 | 893 |
| NOT ENOUGH INFO | 335 | 354 | 360 | 1049 |
| Total | 1355 | 1310 | 1335 | 4000 |

### Evidence axis (corrected)

| label | low | high | Total |
| --- | --- | --- | --- |
| SUPPORTS | 1694 | 293 | 1987 |
| REFUTES | 148 | 524 | 672 |
| NOT ENOUGH INFO | 499 | 220 | 719 |
| Total | 2341 | 1037 | 3378 |

### Unknown evidence group by gold label

| label | n | pct |
| --- | --- | --- |
| SUPPORTS | 71 | 11.4 |
| REFUTES | 221 | 35.5 |
| NOT ENOUGH INFO | 330 | 53.1 |
| Total | 622 | 100.0 |

## COVIDFact

Labeled claims: 3923. Evidence-axis exclusions (unknown): 250 (6.4%).

### Claim axis (corrected)

| label | low | mid | high | Total |
| --- | --- | --- | --- | --- |
| SUPPORTS | 420 | 397 | 421 | 1238 |
| REFUTES | 898 | 899 | 888 | 2685 |
| Total | 1318 | 1296 | 1309 | 3923 |

### Evidence axis (corrected)

| label | low | mid | high | Total |
| --- | --- | --- | --- | --- |
| SUPPORTS | 751 | 266 | 171 | 1188 |
| REFUTES | 1080 | 351 | 1054 | 2485 |
| Total | 1831 | 617 | 1225 | 3673 |

### Unknown evidence group by gold label

| label | n | pct |
| --- | --- | --- |
| SUPPORTS | 50 | 20.0 |
| REFUTES | 200 | 80.0 |
| Total | 250 | 100.0 |

## FaVIQ

Labeled claims: 979. Evidence-axis exclusions (unknown): 78 (8.0%).

### Claim axis (corrected)

| label | low | mid | high | Total |
| --- | --- | --- | --- | --- |
| SUPPORTS | 175 | 169 | 156 | 500 |
| REFUTES | 154 | 154 | 171 | 479 |
| Total | 329 | 323 | 327 | 979 |

### Evidence axis (corrected)

| label | low | mid | high | Total |
| --- | --- | --- | --- | --- |
| SUPPORTS | 297 | 102 | 94 | 493 |
| REFUTES | 119 | 66 | 223 | 408 |
| Total | 416 | 168 | 317 | 901 |

### Unknown evidence group by gold label

| label | n | pct |
| --- | --- | --- |
| SUPPORTS | 7 | 9.0 |
| REFUTES | 71 | 91.0 |
| Total | 78 | 100.0 |

