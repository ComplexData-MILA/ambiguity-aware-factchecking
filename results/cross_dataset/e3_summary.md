# Experiment E3: evidence-side effects within each gold label

Cells: percentage-point change within the label (mixed − all-support, or all-refute − all-support), stars from a two-proportion z-test (*** p<0.001, ** p<0.01, * p<0.05, † p<0.1). MH OR: Mantel–Haenszel odds ratio pooled across labels, Robins–Breslow–Greenland 95% CI, stars from the CMH test.

## Disagreement effect (mixed - all support)

|                                          | FEVER SUP   | FEVER REF   | FEVER NEI   | FEVER MH OR          | COVIDFact SUP   | COVIDFact REF   | COVIDFact MH OR       | FaVIQ SUP   | FaVIQ REF   | FaVIQ MH OR           |
|:-----------------------------------------|:------------|:------------|:------------|:---------------------|:----------------|:----------------|:----------------------|:------------|:------------|:----------------------|
| Internal contradiction                   | +1.2*       | +9.3**      | +3.7*       | 4.69 [2.29, 9.58]*** | +0.2            | +4.6***         | 7.65 [3.64, 16.10]*** | +4.2**      | +4.9*       | 5.13 [1.82, 14.50]*** |
| Temporal-reasoning failure               | +14.6***    | +17.8**     | +12.8**     | 3.33 [2.51, 4.42]*** | +3.0            | +14.8***        | 2.25 [1.86, 2.74]***  | +14.2***    | +19.7**     | 2.44 [1.72, 3.47]***  |
| Evidence-reasoning failure               | +9.4***     | +4.1        | -8.1†       | 1.39 [1.05, 1.84]*   | +1.9            | -2.3            | 0.94 [0.78, 1.13]     | +8.4*       | +7.3        | 1.66 [1.14, 2.43]**   |
| Instruction non-compliance               | +9.6***     | +14.5*      | +13.4**     | 2.24 [1.72, 2.92]*** | +0.1            | +9.4***         | 1.67 [1.37, 2.03]***  | +2.5        | +15.9**     | 1.73 [1.16, 2.56]**   |
| Abstention proxy                         | +2.5**      | -0.3        | +1.4        | 1.64 [0.97, 2.78]†   | +10.3***        | +2.6†           | 1.61 [1.30, 1.99]***  | +2.6†       | -3.3        | 1.09 [0.48, 2.46]     |
| Gold-label accuracy (binary, S/R claims) | -16.5***    | +22.4***    | –           | 0.55 [0.40, 0.76]*** | -7.6***         | +24.9***        | 1.97 [1.69, 2.29]***  | -12.1***    | +25.7***    | 1.18 [0.82, 1.71]     |

## Refutation effect (all refute - all support)

|                                          | FEVER SUP   | FEVER REF   | FEVER NEI   | FEVER MH OR          | COVIDFact SUP   | COVIDFact REF   | COVIDFact MH OR        | FaVIQ SUP   | FaVIQ REF   | FaVIQ MH OR          |
|:-----------------------------------------|:------------|:------------|:------------|:---------------------|:----------------|:----------------|:-----------------------|:------------|:------------|:---------------------|
| Internal contradiction                   | +7.1***     | +3.8†       | +2.2†       | 3.91 [1.74, 8.78]*** | +0.0            | +10.0***        | 15.98 [7.35, 34.74]*** | +1.6        | +2.2        | 3.04 [0.64, 14.39]   |
| Temporal-reasoning failure               | +28.3***    | +7.8†       | +12.9***    | 2.35 [1.73, 3.20]*** | +11.6†          | +28.8***        | 4.91 [3.73, 6.46]***   | +53.6***    | +22.6***    | 3.89 [2.55, 5.94]*** |
| Evidence-reasoning failure               | +14.1***    | -8.7**      | -3.0        | 0.87 [0.62, 1.21]    | +3.7            | +3.0            | 1.19 [0.90, 1.59]      | +21.6***    | +0.5        | 1.50 [0.93, 2.40]†   |
| Instruction non-compliance               | +24.6***    | +17.6***    | +15.7***    | 2.58 [1.95, 3.41]*** | +13.9*          | +24.0***        | 3.77 [2.87, 4.93]***   | +30.7***    | +19.1**     | 3.19 [2.01, 5.08]*** |
| Abstention proxy                         | +0.6        | -3.4***     | -4.7*       | 0.24 [0.08, 0.72]**  | +12.5**         | -5.3**          | 0.65 [0.43, 0.98]*     | +4.2        | -5.1*       | 0.53 [0.16, 1.79]    |
| Gold-label accuracy (binary, S/R claims) | -60.5***    | +31.4***    | –           | 1.10 [0.79, 1.53]    | -59.0***        | +55.7***        | 6.53 [4.85, 8.80]***   | -72.3***    | +37.1***    | 1.05 [0.70, 1.58]    |

## Group sizes per label

|                              |   all_support |   mixed |   all_refute |
|:-----------------------------|--------------:|--------:|-------------:|
| ('COVIDFact', 'REFUTES')     |          1066 |    1046 |          334 |
| ('COVIDFact', 'SUPPORTS')    |           738 |     410 |           23 |
| ('FEVER', 'NOT ENOUGH INFO') |           499 |     103 |          117 |
| ('FEVER', 'REFUTES')         |           148 |      97 |          427 |
| ('FEVER', 'SUPPORTS')        |          1694 |     240 |           53 |
| ('FaVIQ', 'REFUTES')         |           119 |     157 |          132 |
| ('FaVIQ', 'SUPPORTS')        |           297 |     162 |           34 |
