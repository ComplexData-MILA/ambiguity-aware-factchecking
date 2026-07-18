# Two-axis ambiguity-stratified analysis

Slice: FEVER 300-claim sample. Rows merged: **300**.

Claim-axis tertile cuts on $S_{int}^{c}$: q33=0.215, q66=0.350.  Evidence-axis tertile cuts on `evidence_contradiction`: q33=0.000, q66=0.000.

Evidence-side coverage: contradiction available on 251/300; timeliness numeric on 253/300; gaps numeric on 296/300.

## Intrinsic ambiguity, two-axis profile

### Claim-side dimensions and aggregate $S_{int}^{c}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | polysemy | 300 | 0.211 | 0.200 | 0.123 | 0.125 | 0.286 | 0.057 | 0.017 |
| claim | vagueness | 300 | 0.218 | 0.000 | 0.351 | 0.000 | 0.500 | 0.280 | 0.220 |
| claim | temporal_underspecification | 300 | 0.454 | 0.800 | 0.383 | 0.000 | 0.800 | 0.523 | 0.520 |
| claim | geo_underspecification | 300 | 0.214 | 0.000 | 0.331 | 0.000 | 0.500 | 0.273 | 0.183 |
| claim | S_int_claim | 300 | 0.274 | 0.256 | 0.168 | 0.128 | 0.399 | 0.250 | 0.077 |

### Evidence-side dimensions and aggregate $S_{int}^{e}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | evidence_contradiction | 251 | 0.183 | 0.000 | 0.354 | 0.000 | 0.125 | 0.191 | 0.151 |
| evidence | evidence_gaps_num | 296 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| evidence | evidence_timeliness_num | 253 | 0.974 | 1.000 | 0.127 | 1.000 | 1.000 | 0.992 | 0.957 |
| evidence | S_int_evidence | 296 | 0.356 | 0.333 | 0.171 | 0.333 | 0.500 | 0.304 | 0.105 |

Categorical distributions of qualitative evidence dimensions:

**evidence_gaps**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_gaps | low | 296 | 0.987 |
| evidence_gaps | missing | 4 | 0.013 |

**evidence_timeliness**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_timlines | high | 242 | 0.807 |
| evidence_timlines | unknown | 43 | 0.143 |
| evidence_timlines | medium | 9 | 0.030 |
| evidence_timlines | missing | 4 | 0.013 |
| evidence_timlines | low | 2 | 0.007 |

Cross-dimension Pearson correlation (4 claim + 3 evidence):

| dim | polysemy | vagueness | temporal_underspecification | geo_underspecification | evidence_contradiction | evidence_gaps_num | evidence_timeliness_num |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polysemy | 1.000 | 0.027 | -0.043 | -0.068 | -0.034 | n/a | 0.036 |
| vagueness | 0.027 | 1.000 | 0.160 | -0.029 | 0.135 | n/a | 0.033 |
| temporal_underspecification | -0.043 | 0.160 | 1.000 | 0.121 | 0.046 | n/a | 0.039 |
| geo_underspecification | -0.068 | -0.029 | 0.121 | 1.000 | 0.063 | n/a | -0.027 |
| evidence_contradiction | -0.034 | 0.135 | 0.046 | 0.063 | 1.000 | n/a | 0.105 |
| evidence_gaps_num | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence_timeliness_num | 0.036 | 0.033 | 0.039 | -0.027 | 0.105 | n/a | 1.000 |

## Stage 2 conditional on the claim axis

Accuracy and abstention by claim-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 300 | 218 | 82 | 0.904 | 0.667 | 0.023 | 0.274 | 0.356 | 0.183 |
| claim | low | 100 | 75 | 25 | 0.867 | 0.670 | 0.040 | 0.085 | 0.334 | 0.111 |
| claim | mid | 97 | 68 | 29 | 0.926 | 0.649 | 0.010 | 0.268 | 0.393 | 0.259 |
| claim | high | 103 | 75 | 28 | 0.920 | 0.680 | 0.019 | 0.464 | 0.344 | 0.183 |
| claim | unknown | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |

Output failures by claim-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 300 | 0.000 | 0.473 | 0.895 | 0.767 | 0.277 | 0.345 | 0.987 |
| claim | low | 100 | 0.000 | 0.455 | 0.919 | 0.788 | 0.232 | 0.293 | 0.990 |
| claim | mid | 97 | 0.000 | 0.421 | 0.874 | 0.779 | 0.305 | 0.389 | 0.979 |
| claim | high | 103 | 0.000 | 0.539 | 0.892 | 0.735 | 0.294 | 0.353 | 0.990 |
| claim | unknown | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Low-vs-high tests on the claim axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| claim | binary_accuracy_supref | 0.867 | 0.920 | -1.058 | 0.290 |
| claim | three_way_accuracy | 0.670 | 0.680 | -0.146 | 0.884 |
| claim | abstention_rate | 0.040 | 0.019 | 0.866 | 0.387 |
| claim | false_attribution | 0.000 | 0.000 | 0.000 | 1.000 |
| claim | instruction_ambiguity | 0.455 | 0.539 | -1.200 | 0.230 |
| claim | ambiguity_awareness_failure | 0.919 | 0.892 | 0.655 | 0.512 |
| claim | evidence_reasoning_failure | 0.788 | 0.735 | 0.874 | 0.382 |
| claim | internal_contradiction | 0.232 | 0.294 | -0.994 | 0.320 |
| claim | temporal_reasoning_failure | 0.293 | 0.353 | -0.909 | 0.363 |
| claim | any_output_failure | 0.990 | 0.990 | -0.021 | 0.983 |

## Stage 2 conditional on the evidence axis (evidence_contradiction)

Accuracy and abstention by evidence-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 300 | 218 | 82 | 0.904 | 0.667 | 0.023 | 0.274 | 0.356 | 0.183 |
| evidence | low | 186 | 143 | 43 | 0.923 | 0.720 | 0.027 | 0.264 | 0.280 | 0.000 |
| evidence | mid | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence | high | 65 | 51 | 14 | 0.941 | 0.738 | 0.000 | 0.314 | 0.519 | 0.705 |
| evidence | unknown | 49 | 24 | 25 | 0.708 | 0.367 | 0.041 | 0.260 | 0.439 | n/a |

Output failures by evidence-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 300 | 0.000 | 0.473 | 0.895 | 0.767 | 0.277 | 0.345 | 0.987 |
| evidence | low | 186 | 0.000 | 0.457 | 0.903 | 0.731 | 0.161 | 0.231 | 1.000 |
| evidence | mid | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence | high | 65 | 0.000 | 0.462 | 0.954 | 0.815 | 0.523 | 0.585 | 1.000 |
| evidence | unknown | 49 | 0.000 | 0.556 | 0.778 | 0.844 | 0.400 | 0.467 | 0.918 |

Low-vs-high tests on the evidence axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| evidence | binary_accuracy_supref | 0.923 | 0.941 | -0.429 | 0.668 |
| evidence | three_way_accuracy | 0.720 | 0.738 | -0.280 | 0.779 |
| evidence | abstention_rate | 0.027 | 0.000 | 1.335 | 0.182 |
| evidence | false_attribution | 0.000 | 0.000 | 0.000 | 1.000 |
| evidence | instruction_ambiguity | 0.457 | 0.462 | -0.063 | 0.949 |
| evidence | ambiguity_awareness_failure | 0.903 | 0.954 | -1.269 | 0.205 |
| evidence | evidence_reasoning_failure | 0.731 | 0.815 | -1.355 | 0.175 |
| evidence | internal_contradiction | 0.161 | 0.523 | -5.761 | 0.000 |
| evidence | temporal_reasoning_failure | 0.231 | 0.585 | -5.247 | 0.000 |
| evidence | any_output_failure | 1.000 | 1.000 | 0.000 | 1.000 |

## Joint stratification grid (claim x evidence)

| claim_stratum | evidence_stratum | n | n_sup_ref | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | evidence_contradiction_mean | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | low | 72 | 57 | 0.912 | 0.736 | 0.042 | 0.092 | 0.000 | 0.000 | 0.486 | 0.917 | 0.792 | 0.167 | 0.236 | 1.000 |
| low | high | 13 | 11 | 0.727 | 0.615 | 0.000 | 0.074 | 0.727 | 0.000 | 0.308 | 1.000 | 0.769 | 0.462 | 0.462 | 1.000 |
| low | unknown | 15 | 7 | 0.714 | 0.400 | 0.067 | 0.058 | n/a | 0.000 | 0.429 | 0.857 | 0.786 | 0.357 | 0.429 | 0.933 |
| mid | low | 49 | 40 | 0.900 | 0.735 | 0.000 | 0.268 | 0.000 | 0.000 | 0.347 | 0.878 | 0.714 | 0.163 | 0.224 | 1.000 |
| mid | high | 30 | 21 | 1.000 | 0.700 | 0.000 | 0.274 | 0.682 | 0.000 | 0.433 | 0.967 | 0.867 | 0.467 | 0.633 | 1.000 |
| mid | unknown | 18 | 7 | 0.857 | 0.333 | 0.056 | 0.258 | n/a | 0.000 | 0.625 | 0.688 | 0.812 | 0.438 | 0.438 | 0.889 |
| high | low | 65 | 46 | 0.957 | 0.692 | 0.031 | 0.450 | 0.000 | 0.000 | 0.508 | 0.908 | 0.677 | 0.154 | 0.231 | 1.000 |
| high | high | 22 | 19 | 1.000 | 0.864 | 0.000 | 0.511 | 0.725 | 0.000 | 0.591 | 0.909 | 0.773 | 0.636 | 0.591 | 1.000 |
| high | unknown | 16 | 10 | 0.600 | 0.375 | 0.000 | 0.453 | n/a | 0.000 | 0.600 | 0.800 | 0.933 | 0.400 | 0.533 | 0.938 |
