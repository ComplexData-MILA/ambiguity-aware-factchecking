# Two-axis ambiguity-stratified analysis

Slice: scinlp. Rows merged: **937**.

Claim-axis tertile cuts on $S_{int}^{c}$: q33=0.200, q66=0.330.  Evidence-axis tertile cuts on `evidence_contradiction`: q33=0.000, q66=0.000.

Evidence-side coverage: contradiction available on 785/937; timeliness numeric on 902/937; gaps numeric on 937/937.

## Intrinsic ambiguity, two-axis profile

### Claim-side dimensions and aggregate $S_{int}^{c}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | polysemy | 937 | 0.104 | 0.095 | 0.058 | 0.069 | 0.130 | 0.000 | 0.000 |
| claim | vagueness | 937 | 0.404 | 0.385 | 0.281 | 0.200 | 0.588 | 0.467 | 0.334 |
| claim | temporal_underspecification | 937 | 0.474 | 0.800 | 0.391 | 0.000 | 0.800 | 0.598 | 0.581 |
| claim | geo_underspecification | 937 | 0.058 | 0.000 | 0.204 | 0.000 | 0.000 | 0.066 | 0.063 |
| claim | S_int_claim | 937 | 0.260 | 0.277 | 0.137 | 0.141 | 0.355 | 0.156 | 0.028 |

### Evidence-side dimensions and aggregate $S_{int}^{e}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | evidence_contradiction | 785 | 0.089 | 0.000 | 0.230 | 0.000 | 0.000 | 0.079 | 0.055 |
| evidence | evidence_gaps_num | 937 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| evidence | evidence_timeliness_num | 902 | 0.982 | 1.000 | 0.120 | 1.000 | 1.000 | 0.989 | 0.975 |
| evidence | S_int_evidence | 937 | 0.365 | 0.333 | 0.112 | 0.333 | 0.417 | 0.258 | 0.039 |

Categorical distributions of qualitative evidence dimensions:

**evidence_gaps**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_gaps | low | 937 | 1.000 |

**evidence_timeliness**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_timlines | high | 879 | 0.938 |
| evidence_timlines | unknown | 35 | 0.037 |
| evidence_timlines | medium | 13 | 0.014 |
| evidence_timlines | low | 10 | 0.011 |

Cross-dimension Pearson correlation (4 claim + 3 evidence):

| dim | polysemy | vagueness | temporal_underspecification | geo_underspecification | evidence_contradiction | evidence_gaps_num | evidence_timeliness_num |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polysemy | 1.000 | -0.056 | 0.131 | 0.002 | -0.057 | n/a | -0.020 |
| vagueness | -0.056 | 1.000 | 0.121 | -0.126 | 0.103 | n/a | -0.074 |
| temporal_underspecification | 0.131 | 0.121 | 1.000 | 0.034 | 0.146 | n/a | -0.001 |
| geo_underspecification | 0.002 | -0.126 | 0.034 | 1.000 | -0.027 | n/a | 0.026 |
| evidence_contradiction | -0.057 | 0.103 | 0.146 | -0.027 | 1.000 | n/a | -0.022 |
| evidence_gaps_num | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence_timeliness_num | -0.020 | -0.074 | -0.001 | 0.026 | -0.022 | n/a | 1.000 |

## Stage 2 conditional on the claim axis

Accuracy and abstention by claim-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 937 | 0 | 937 | n/a | 0.091 | 0.091 | 0.260 | 0.365 | 0.089 |
| claim | low | 316 | 0 | 316 | n/a | 0.057 | 0.057 | 0.101 | 0.350 | 0.050 |
| claim | mid | 306 | 0 | 306 | n/a | 0.095 | 0.095 | 0.273 | 0.367 | 0.091 |
| claim | high | 315 | 0 | 315 | n/a | 0.121 | 0.121 | 0.408 | 0.379 | 0.132 |
| claim | unknown | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |

Output failures by claim-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 937 | 0.044 | 0.131 | 0.640 | 0.857 | 0.250 | 0.321 | 0.990 |
| claim | low | 316 | 0.049 | 0.123 | 0.684 | 0.848 | 0.228 | 0.282 | 0.987 |
| claim | mid | 306 | 0.050 | 0.124 | 0.631 | 0.879 | 0.255 | 0.327 | 0.993 |
| claim | high | 315 | 0.033 | 0.146 | 0.606 | 0.844 | 0.267 | 0.356 | 0.990 |
| claim | unknown | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Low-vs-high tests on the claim axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| claim | binary_accuracy_supref | n/a | n/a | n/a | n/a |
| claim | three_way_accuracy | 0.057 | 0.121 | -2.812 | 0.005 |
| claim | abstention_rate | 0.057 | 0.121 | -2.812 | 0.005 |
| claim | false_attribution | 0.049 | 0.033 | 1.057 | 0.291 |
| claim | instruction_ambiguity | 0.123 | 0.146 | -0.832 | 0.405 |
| claim | ambiguity_awareness_failure | 0.684 | 0.606 | 2.026 | 0.043 |
| claim | evidence_reasoning_failure | 0.848 | 0.844 | 0.127 | 0.899 |
| claim | internal_contradiction | 0.228 | 0.267 | -1.130 | 0.258 |
| claim | temporal_reasoning_failure | 0.282 | 0.356 | -1.992 | 0.046 |
| claim | any_output_failure | 0.987 | 0.990 | -0.376 | 0.707 |

## Stage 2 conditional on the evidence axis (evidence_contradiction)

Accuracy and abstention by evidence-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 937 | 0 | 937 | n/a | 0.091 | 0.091 | 0.260 | 0.365 | 0.089 |
| evidence | low | 634 | 0 | 634 | n/a | 0.058 | 0.058 | 0.245 | 0.321 | 0.000 |
| evidence | mid | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence | high | 151 | 0 | 151 | n/a | 0.159 | 0.159 | 0.282 | 0.465 | 0.465 |
| evidence | unknown | 152 | 0 | 152 | n/a | 0.158 | 0.158 | 0.302 | 0.451 | n/a |

Output failures by evidence-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 937 | 0.044 | 0.131 | 0.640 | 0.857 | 0.250 | 0.321 | 0.990 |
| evidence | low | 634 | 0.045 | 0.077 | 0.748 | 0.838 | 0.164 | 0.240 | 0.991 |
| evidence | mid | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence | high | 151 | 0.054 | 0.106 | 0.596 | 0.834 | 0.285 | 0.358 | 1.000 |
| evidence | unknown | 152 | 0.027 | 0.382 | 0.237 | 0.961 | 0.572 | 0.625 | 0.980 |

Low-vs-high tests on the evidence axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| evidence | binary_accuracy_supref | n/a | n/a | n/a | n/a |
| evidence | three_way_accuracy | 0.058 | 0.159 | -4.149 | 0.000 |
| evidence | abstention_rate | 0.058 | 0.159 | -4.149 | 0.000 |
| evidence | false_attribution | 0.045 | 0.054 | -0.438 | 0.661 |
| evidence | instruction_ambiguity | 0.077 | 0.106 | -1.149 | 0.251 |
| evidence | ambiguity_awareness_failure | 0.748 | 0.596 | 3.723 | 0.000 |
| evidence | evidence_reasoning_failure | 0.838 | 0.834 | 0.093 | 0.926 |
| evidence | internal_contradiction | 0.164 | 0.285 | -3.418 | 0.001 |
| evidence | temporal_reasoning_failure | 0.240 | 0.358 | -2.959 | 0.003 |
| evidence | any_output_failure | 0.991 | 1.000 | -1.200 | 0.230 |

## Joint stratification grid (claim x evidence)

| claim_stratum | evidence_stratum | n | n_sup_ref | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | evidence_contradiction_mean | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | low | 241 | 0 | n/a | 0.037 | 0.037 | 0.098 | 0.000 | 0.050 | 0.071 | 0.759 | 0.834 | 0.162 | 0.220 | 0.983 |
| low | high | 41 | 0 | n/a | 0.098 | 0.098 | 0.106 | 0.344 | 0.051 | 0.171 | 0.707 | 0.805 | 0.244 | 0.293 | 1.000 |
| low | unknown | 34 | 0 | n/a | 0.147 | 0.147 | 0.114 | n/a | 0.041 | 0.441 | 0.118 | 1.000 | 0.676 | 0.706 | 1.000 |
| mid | low | 209 | 0 | n/a | 0.086 | 0.086 | 0.274 | 0.000 | 0.051 | 0.086 | 0.761 | 0.861 | 0.177 | 0.258 | 0.995 |
| mid | high | 46 | 0 | n/a | 0.152 | 0.152 | 0.275 | 0.506 | 0.090 | 0.065 | 0.478 | 0.870 | 0.304 | 0.370 | 1.000 |
| mid | unknown | 51 | 0 | n/a | 0.078 | 0.078 | 0.264 | n/a | 0.010 | 0.333 | 0.235 | 0.961 | 0.529 | 0.569 | 0.980 |
| high | low | 184 | 0 | n/a | 0.054 | 0.054 | 0.404 | 0.000 | 0.033 | 0.076 | 0.717 | 0.815 | 0.152 | 0.245 | 0.995 |
| high | high | 64 | 0 | n/a | 0.203 | 0.203 | 0.400 | 0.512 | 0.030 | 0.094 | 0.609 | 0.828 | 0.297 | 0.391 | 1.000 |
| high | unknown | 67 | 0 | n/a | 0.224 | 0.224 | 0.427 | n/a | 0.034 | 0.388 | 0.299 | 0.940 | 0.552 | 0.627 | 0.970 |

## Ambiguity versus gold labels

Labels present in this dataset: NOT ENOUGH INFO.

Ambiguity means by gold label:

| label | n | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- |
| NOT ENOUGH INFO | 937 | 0.260 | 0.365 | 0.089 |

Association between ambiguity strata and labels (chi-square + Cramer's V):

| axis | n | labels | strata | chi2 | cramers_v |
| --- | --- | --- | --- | --- | --- |
| claim | 937 | 1 | 3 | n/a | n/a |
| evidence | 937 | 1 | 3 | n/a | n/a |

## Accuracy versus diagnostic failures

Accuracy split by whether each diagnostic failure is present:

| failure_metric | n_failed | n_not_failed | three_way_acc_failed | three_way_acc_not_failed | binary_acc_supref_failed | binary_acc_supref_not_failed |
| --- | --- | --- | --- | --- | --- | --- |
| false_attribution | 155 | 782 | 0.077 | 0.093 | n/a | n/a |
| instruction_ambiguity | 123 | 814 | 0.203 | 0.074 | n/a | n/a |
| ambiguity_awareness_failure | 600 | 337 | 0.023 | 0.211 | n/a | n/a |
| evidence_reasoning_failure | 803 | 134 | 0.102 | 0.022 | n/a | n/a |
| internal_contradiction | 234 | 703 | 0.158 | 0.068 | n/a | n/a |
| temporal_reasoning_failure | 301 | 636 | 0.173 | 0.052 | n/a | n/a |
| any_output_failure | 928 | 9 | 0.089 | 0.222 | n/a | n/a |

## Correct-answer, wrong-reasoning analysis

Among outputs with correct labels, prevalence of reasoning failures:

| metric | n_correct_outputs | n_with_failure | fraction_with_failure |
| --- | --- | --- | --- |
| evidence_reasoning_failure | 85 | 82 | 0.965 |
| internal_contradiction | 85 | 37 | 0.435 |
| temporal_reasoning_failure | 85 | 52 | 0.612 |
