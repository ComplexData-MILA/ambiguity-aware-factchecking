# Experiment E1: refutation share vs. source disagreement

Groups: all_support (EC = 0), mixed (0 < EC < 1), all_refute (EC = 1). dis = 2·min(EC, 1−EC). Stars: *** p<0.001, ** p<0.01, * p<0.05, † p<0.1 (two-proportion z-test). CIs: Wilson (rates), Newcombe (differences).

## FEVER (N = 3,378; 622 claims without an evidence score excluded)

**Label association (Table 2 v2)**

| Grouping | N | χ² | df | p | V |
|---|---|---|---|---|---|
| evidence_group (3 groups) | 3,378 | 1347.0 | 4 | 2.16e-290 | 0.447 |
| disagreement_group (unanimous vs mixed) | 3,378 | 3.8 | 2 | 1.48e-01 | 0.034 |
| published evidence_stratum (unknown excluded) | 3,378 | 943.7 | 2 | 1.19e-205 | 0.529 |

Label × evidence_group (3 groups):

| label           |   all_support |   mixed |   all_refute |   Total |
|:----------------|--------------:|--------:|-------------:|--------:|
| SUPPORTS        |          1694 |     240 |           53 |    1987 |
| REFUTES         |           148 |      97 |          427 |     672 |
| NOT ENOUGH INFO |           499 |     103 |          117 |     719 |
| Total           |          2341 |     440 |          597 |    3378 |

Label × disagreement_group (unanimous vs mixed):

| label           |   unanimous |   mixed |   Total |
|:----------------|------------:|--------:|--------:|
| SUPPORTS        |        1747 |     240 |    1987 |
| REFUTES         |         575 |      97 |     672 |
| NOT ENOUGH INFO |         616 |     103 |     719 |
| Total           |        2938 |     440 |    3378 |

Label × published evidence_stratum (unknown excluded):

| label           |   low |   high |   Total |
|:----------------|------:|-------:|--------:|
| SUPPORTS        |  1694 |    293 |    1987 |
| REFUTES         |   148 |    524 |     672 |
| NOT ENOUGH INFO |   499 |    220 |     719 |
| Total           |  2341 |   1037 |    3378 |

**Rates per evidence group (%, Table 4 v2)**

| outcome                                  |   All support (n=2341) |   Mixed (n=440) |   All refute (n=597) |
|:-----------------------------------------|-----------------------:|----------------:|---------------------:|
| Abstention proxy                         |                    2.5 |             4.5 |                  0.5 |
| Evidence-reasoning failure               |                   68.8 |            74.3 |                 78.1 |
| Gold-label accuracy (binary, S/R claims) |                   92.2 |            81   |                 90.6 |
| Instruction non-compliance               |                   10.8 |            25.5 |                 40.4 |
| Internal contradiction                   |                   16.1 |            40.7 |                 69.3 |
| Temporal-reasoning failure               |                   18.3 |            45.9 |                 56.6 |

**Contrasts (percentage points, 95% CI, p)**

| Outcome | Contrast | Δ pp | 95% CI | p |  |
|---|---|---|---|---|---|
| Internal contradiction | disagreement | +24.6 | [+19.8, +29.4] | <1e-16 | *** |
| Internal contradiction | refutation | +53.2 | [+49.1, +57.1] | <1e-16 | *** |
| Internal contradiction | published_high_minus_low | +41.1 | [+37.7, +44.4] | <1e-16 | *** |
| Temporal-reasoning failure | disagreement | +27.6 | [+22.7, +32.5] | <1e-16 | *** |
| Temporal-reasoning failure | refutation | +38.3 | [+34.0, +42.5] | <1e-16 | *** |
| Temporal-reasoning failure | published_high_minus_low | +33.7 | [+30.3, +37.1] | <1e-16 | *** |
| Evidence-reasoning failure | disagreement | +5.5 | [+0.8, +9.8] | 0.021 | * |
| Evidence-reasoning failure | refutation | +9.2 | [+5.3, +12.9] | 9.53e-06 | *** |
| Evidence-reasoning failure | published_high_minus_low | +7.7 | [+4.4, +10.8] | 5.91e-06 | *** |
| Instruction non-compliance | disagreement | +14.7 | [+10.6, +19.1] | <1e-16 | *** |
| Instruction non-compliance | refutation | +29.6 | [+25.5, +33.8] | <1e-16 | *** |
| Instruction non-compliance | published_high_minus_low | +23.3 | [+20.2, +26.4] | <1e-16 | *** |
| Abstention proxy | disagreement | +2.0 | [+0.3, +4.5] | 0.019 | * |
| Abstention proxy | refutation | -2.0 | [-2.8, -0.9] | 0.002 | ** |
| Abstention proxy | published_high_minus_low | -0.3 | [-1.3, +0.9] | 0.598 |  |
| Gold-label accuracy (binary, S/R claims) | disagreement | -11.2 | [-15.8, -7.1] | 1.38e-10 | *** |
| Gold-label accuracy (binary, S/R claims) | refutation | -1.6 | [-4.7, +1.1] | 0.266 |  |
| Gold-label accuracy (binary, S/R claims) | published_high_minus_low | -5.5 | [-8.3, -3.0] | 7.51e-06 | *** |

## COVIDFact (N = 3,673; 250 claims without an evidence score excluded)

**Label association (Table 2 v2)**

| Grouping | N | χ² | df | p | V |
|---|---|---|---|---|---|
| evidence_group (3 groups) | 3,673 | 186.6 | 2 | 3.06e-41 | 0.225 |
| disagreement_group (unanimous vs mixed) | 3,673 | 22.3 | 1 | 2.35e-06 | 0.078 |
| published evidence_stratum (unknown excluded) | 3,673 | 284.8 | 2 | 1.41e-62 | 0.278 |

Label × evidence_group (3 groups):

| label    |   all_support |   mixed |   all_refute |   Total |
|:---------|--------------:|--------:|-------------:|--------:|
| SUPPORTS |           751 |     414 |           23 |    1188 |
| REFUTES  |          1080 |    1069 |          336 |    2485 |
| Total    |          1831 |    1483 |          359 |    3673 |

Label × disagreement_group (unanimous vs mixed):

| label    |   unanimous |   mixed |   Total |
|:---------|------------:|--------:|--------:|
| SUPPORTS |         774 |     414 |    1188 |
| REFUTES  |        1416 |    1069 |    2485 |
| Total    |        2190 |    1483 |    3673 |

Label × published evidence_stratum (unknown excluded):

| label    |   low |   mid |   high |   Total |
|:---------|------:|------:|-------:|--------:|
| SUPPORTS |   751 |   266 |    171 |    1188 |
| REFUTES  |  1080 |   351 |   1054 |    2485 |
| Total    |  1831 |   617 |   1225 |    3673 |

**Rates per evidence group (%, Table 4 v2)**

| outcome                                  |   All support (n=1831) |   Mixed (n=1483) |   All refute (n=359) |
|:-----------------------------------------|-----------------------:|-----------------:|---------------------:|
| Abstention proxy                         |                    9.3 |             15   |                  7.8 |
| Evidence-reasoning failure               |                   85   |             86.1 |                 88.6 |
| Gold-label accuracy (binary, S/R claims) |                   56.1 |             64.6 |                 85   |
| Instruction non-compliance               |                   11.4 |             18.9 |                 36.8 |
| Internal contradiction                   |                   19   |             39   |                 63.5 |
| Temporal-reasoning failure               |                   33.6 |             56.2 |                 84.1 |

**Contrasts (percentage points, 95% CI, p)**

| Outcome | Contrast | Δ pp | 95% CI | p |  |
|---|---|---|---|---|---|
| Internal contradiction | disagreement | +20.1 | [+17.0, +23.1] | <1e-16 | *** |
| Internal contradiction | refutation | +44.6 | [+39.1, +49.7] | <1e-16 | *** |
| Internal contradiction | published_high_minus_low | +34.6 | [+31.2, +37.9] | <1e-16 | *** |
| Temporal-reasoning failure | disagreement | +22.6 | [+19.2, +25.9] | <1e-16 | *** |
| Temporal-reasoning failure | refutation | +50.5 | [+45.8, +54.6] | <1e-16 | *** |
| Temporal-reasoning failure | published_high_minus_low | +41.3 | [+37.9, +44.4] | <1e-16 | *** |
| Evidence-reasoning failure | disagreement | +1.1 | [-1.3, +3.5] | 0.359 |  |
| Evidence-reasoning failure | refutation | +3.6 | [-0.4, +7.0] | 0.076 | † |
| Evidence-reasoning failure | published_high_minus_low | +2.5 | [+0.0, +5.0] | 0.048 | * |
| Instruction non-compliance | disagreement | +7.6 | [+5.1, +10.1] | 9.10e-10 | *** |
| Instruction non-compliance | refutation | +25.4 | [+20.3, +30.7] | <1e-16 | *** |
| Instruction non-compliance | published_high_minus_low | +16.6 | [+13.8, +19.6] | <1e-16 | *** |
| Abstention proxy | disagreement | +5.7 | [+3.5, +8.0] | 4.67e-07 | *** |
| Abstention proxy | refutation | -1.5 | [-4.3, +1.9] | 0.353 |  |
| Abstention proxy | published_high_minus_low | +4.5 | [+2.2, +6.9] | 9.42e-05 | *** |
| Gold-label accuracy (binary, S/R claims) | disagreement | +8.5 | [+5.1, +11.8] | 7.87e-07 | *** |
| Gold-label accuracy (binary, S/R claims) | refutation | +28.8 | [+24.2, +32.8] | <1e-16 | *** |
| Gold-label accuracy (binary, S/R claims) | published_high_minus_low | +17.8 | [+14.4, +21.1] | <1e-16 | *** |

## FaVIQ (N = 901; 78 claims without an evidence score excluded)

**Label association (Table 2 v2)**

| Grouping | N | χ² | df | p | V |
|---|---|---|---|---|---|
| evidence_group (3 groups) | 901 | 127.2 | 2 | 2.38e-28 | 0.376 |
| disagreement_group (unanimous vs mixed) | 901 | 3.1 | 1 | 7.91e-02 | 0.059 |
| published evidence_stratum (unknown excluded) | 901 | 129.5 | 2 | 7.55e-29 | 0.379 |

Label × evidence_group (3 groups):

| label    |   all_support |   mixed |   all_refute |   Total |
|:---------|--------------:|--------:|-------------:|--------:|
| SUPPORTS |           297 |     162 |           34 |     493 |
| REFUTES  |           119 |     157 |          132 |     408 |
| Total    |           416 |     319 |          166 |     901 |

Label × disagreement_group (unanimous vs mixed):

| label    |   unanimous |   mixed |   Total |
|:---------|------------:|--------:|--------:|
| SUPPORTS |         331 |     162 |     493 |
| REFUTES  |         251 |     157 |     408 |
| Total    |         582 |     319 |     901 |

Label × published evidence_stratum (unknown excluded):

| label    |   low |   mid |   high |   Total |
|:---------|------:|------:|-------:|--------:|
| SUPPORTS |   297 |   102 |     94 |     493 |
| REFUTES  |   119 |    66 |    223 |     408 |
| Total    |   416 |   168 |    317 |     901 |

**Rates per evidence group (%, Table 4 v2)**

| outcome                                  |   All support (n=416) |   Mixed (n=319) |   All refute (n=166) |
|:-----------------------------------------|----------------------:|----------------:|---------------------:|
| Abstention proxy                         |                   2.9 |             3.4 |                  1.8 |
| Evidence-reasoning failure               |                  72.4 |            77.7 |                 81.3 |
| Gold-label accuracy (binary, S/R claims) |                  82   |            82.8 |                 82.5 |
| Instruction non-compliance               |                  13.5 |            24.8 |                 40.4 |
| Internal contradiction                   |                  24.8 |            43.6 |                 74.1 |
| Temporal-reasoning failure               |                  30.3 |            55.2 |                 75.9 |

**Contrasts (percentage points, 95% CI, p)**

| Outcome | Contrast | Δ pp | 95% CI | p |  |
|---|---|---|---|---|---|
| Internal contradiction | disagreement | +18.8 | [+11.9, +25.5] | 7.47e-08 | *** |
| Internal contradiction | refutation | +49.3 | [+41.0, +56.6] | <1e-16 | *** |
| Internal contradiction | published_high_minus_low | +42.1 | [+35.2, +48.4] | <1e-16 | *** |
| Temporal-reasoning failure | disagreement | +24.9 | [+17.7, +31.7] | 1.08e-11 | *** |
| Temporal-reasoning failure | refutation | +45.6 | [+37.2, +52.8] | <1e-16 | *** |
| Temporal-reasoning failure | published_high_minus_low | +43.5 | [+36.7, +49.7] | <1e-16 | *** |
| Evidence-reasoning failure | disagreement | +5.4 | [-1.0, +11.5] | 0.096 | † |
| Evidence-reasoning failure | refutation | +9.0 | [+1.2, +15.8] | 0.024 | * |
| Evidence-reasoning failure | published_high_minus_low | +10.3 | [+4.2, +16.2] | 0.001 | ** |
| Instruction non-compliance | disagreement | +11.3 | [+5.6, +17.1] | 8.77e-05 | *** |
| Instruction non-compliance | refutation | +26.9 | [+18.9, +35.1] | 7.12e-13 | *** |
| Instruction non-compliance | published_high_minus_low | +23.8 | [+17.5, +30.0] | 6.84e-14 | *** |
| Abstention proxy | disagreement | +0.6 | [-2.0, +3.5] | 0.664 |  |
| Abstention proxy | refutation | -1.1 | [-3.5, +2.5] | 0.459 |  |
| Abstention proxy | published_high_minus_low | +0.6 | [-2.0, +3.5] | 0.652 |  |
| Gold-label accuracy (binary, S/R claims) | disagreement | +0.8 | [-4.9, +6.3] | 0.782 |  |
| Gold-label accuracy (binary, S/R claims) | refutation | +0.6 | [-6.8, +7.0] | 0.874 |  |
| Gold-label accuracy (binary, S/R claims) | published_high_minus_low | -2.5 | [-8.3, +3.2] | 0.398 |  |

## Paper-ready tables

**Table 2 v2 — Cramér's V with the gold label**

| grouping                                      |   FEVER |   COVIDFact |   FaVIQ |
|:----------------------------------------------|--------:|------------:|--------:|
| disagreement_group (unanimous vs mixed)       |   0.034 |       0.078 |   0.059 |
| evidence_group (3 groups)                     |   0.447 |       0.225 |   0.376 |
| published evidence_stratum (unknown excluded) |   0.529 |       0.278 |   0.379 |

**Table 4 v2 — Disagreement effect (mixed - all support), percentage points**

|                                          | FEVER    | COVIDFact   | FaVIQ    |
|:-----------------------------------------|:---------|:------------|:---------|
| Internal contradiction                   | +24.6*** | +20.1***    | +18.8*** |
| Temporal-reasoning failure               | +27.6*** | +22.6***    | +24.9*** |
| Evidence-reasoning failure               | +5.5*    | +1.1        | +5.4†    |
| Instruction non-compliance               | +14.7*** | +7.6***     | +11.3*** |
| Abstention proxy                         | +2.0*    | +5.7***     | +0.6     |
| Gold-label accuracy (binary, S/R claims) | -11.2*** | +8.5***     | +0.8     |

**Table 4 v2 — Refutation effect (all refute - all support), percentage points**

|                                          | FEVER    | COVIDFact   | FaVIQ    |
|:-----------------------------------------|:---------|:------------|:---------|
| Internal contradiction                   | +53.2*** | +44.6***    | +49.3*** |
| Temporal-reasoning failure               | +38.3*** | +50.5***    | +45.6*** |
| Evidence-reasoning failure               | +9.2***  | +3.6†       | +9.0*    |
| Instruction non-compliance               | +29.6*** | +25.4***    | +26.9*** |
| Abstention proxy                         | -2.0**   | -1.5        | -1.1     |
| Gold-label accuracy (binary, S/R claims) | -1.6     | +28.8***    | +0.6     |

**Table 4 v2 — Published (high - low), percentage points**

|                                          | FEVER    | COVIDFact   | FaVIQ    |
|:-----------------------------------------|:---------|:------------|:---------|
| Internal contradiction                   | +41.1*** | +34.6***    | +42.1*** |
| Temporal-reasoning failure               | +33.7*** | +41.3***    | +43.5*** |
| Evidence-reasoning failure               | +7.7***  | +2.5*       | +10.3**  |
| Instruction non-compliance               | +23.3*** | +16.6***    | +23.8*** |
| Abstention proxy                         | -0.3     | +4.5***     | +0.6     |
| Gold-label accuracy (binary, S/R claims) | -5.5***  | +17.8***    | -2.5     |
