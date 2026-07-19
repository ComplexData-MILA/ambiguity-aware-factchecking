# Two-axis ambiguity-stratified analysis

Slice: fever. Rows merged: **4000**.

Claim-axis tertile cuts on $S_{int}^{c}$: q33=0.219, q66=0.344.  Evidence-axis tertile cuts on `evidence_contradiction`: q33=0.000, q66=0.000.

Evidence-side coverage: contradiction available on 3378/4000; timeliness numeric on 3416/4000; gaps numeric on 4000/4000.

## Intrinsic ambiguity, two-axis profile

### Claim-side dimensions and aggregate $S_{int}^{c}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | polysemy | 4000 | 0.200 | 0.200 | 0.099 | 0.133 | 0.250 | 0.022 | 0.002 |
| claim | vagueness | 4000 | 0.256 | 0.000 | 0.358 | 0.000 | 0.556 | 0.338 | 0.276 |
| claim | temporal_underspecification | 4000 | 0.447 | 0.800 | 0.384 | 0.000 | 0.800 | 0.532 | 0.515 |
| claim | geo_underspecification | 4000 | 0.213 | 0.000 | 0.338 | 0.000 | 0.500 | 0.262 | 0.188 |
| claim | S_int_claim | 4000 | 0.279 | 0.256 | 0.166 | 0.156 | 0.400 | 0.245 | 0.088 |

### Evidence-side dimensions and aggregate $S_{int}^{e}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | evidence_contradiction | 3378 | 0.229 | 0.000 | 0.389 | 0.000 | 0.333 | 0.234 | 0.207 |
| evidence | evidence_gaps_num | 4000 | 0.000 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 | 0.000 |
| evidence | evidence_timeliness_num | 3416 | 0.967 | 1.000 | 0.156 | 1.000 | 1.000 | 0.982 | 0.951 |
| evidence | S_int_evidence | 4000 | 0.367 | 0.333 | 0.181 | 0.333 | 0.500 | 0.339 | 0.141 |

Categorical distributions of qualitative evidence dimensions:

**evidence_gaps**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_gaps | low | 3999 | 1.000 |
| evidence_gaps | medium | 1 | 0.000 |

**evidence_timeliness**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_timlines | high | 3249 | 0.812 |
| evidence_timlines | unknown | 584 | 0.146 |
| evidence_timlines | medium | 107 | 0.027 |
| evidence_timlines | low | 60 | 0.015 |

Cross-dimension Pearson correlation (4 claim + 3 evidence):

| dim | polysemy | vagueness | temporal_underspecification | geo_underspecification | evidence_contradiction | evidence_gaps_num | evidence_timeliness_num |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polysemy | 1.000 | -0.064 | -0.023 | -0.066 | -0.022 | -0.005 | -0.010 |
| vagueness | -0.064 | 1.000 | 0.064 | -0.011 | 0.067 | -0.011 | -0.006 |
| temporal_underspecification | -0.023 | 0.064 | 1.000 | 0.141 | -0.022 | 0.015 | -0.028 |
| geo_underspecification | -0.066 | -0.011 | 0.141 | 1.000 | -0.042 | -0.010 | -0.026 |
| evidence_contradiction | -0.022 | 0.067 | -0.022 | -0.042 | 1.000 | -0.010 | -0.041 |
| evidence_gaps_num | -0.005 | -0.011 | 0.015 | -0.010 | -0.010 | 1.000 | n/a |
| evidence_timeliness_num | -0.010 | -0.006 | -0.028 | -0.026 | -0.041 | n/a | 1.000 |

## Stage 2 conditional on the claim axis

Accuracy and abstention by claim-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 4000 | 2951 | 1049 | 0.903 | 0.674 | 0.026 | 0.279 | 0.367 | 0.229 |
| claim | low | 1355 | 1020 | 335 | 0.915 | 0.694 | 0.018 | 0.101 | 0.376 | 0.243 |
| claim | mid | 1310 | 956 | 354 | 0.910 | 0.675 | 0.028 | 0.268 | 0.361 | 0.217 |
| claim | high | 1335 | 975 | 360 | 0.884 | 0.652 | 0.032 | 0.470 | 0.362 | 0.227 |
| claim | unknown | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |

Output failures by claim-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 4000 | 0.034 | 0.195 | 0.903 | 0.722 | 0.317 | 0.318 | 0.996 |
| claim | low | 1355 | 0.036 | 0.202 | 0.914 | 0.728 | 0.322 | 0.312 | 0.998 |
| claim | mid | 1310 | 0.033 | 0.184 | 0.904 | 0.710 | 0.313 | 0.298 | 0.992 |
| claim | high | 1335 | 0.034 | 0.199 | 0.891 | 0.726 | 0.316 | 0.343 | 0.997 |
| claim | unknown | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Low-vs-high tests on the claim axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| claim | binary_accuracy_supref | 0.915 | 0.884 | 2.275 | 0.023 |
| claim | three_way_accuracy | 0.694 | 0.652 | 2.324 | 0.020 |
| claim | abstention_rate | 0.018 | 0.032 | -2.273 | 0.023 |
| claim | false_attribution | 0.036 | 0.034 | 0.231 | 0.817 |
| claim | instruction_ambiguity | 0.202 | 0.199 | 0.192 | 0.848 |
| claim | ambiguity_awareness_failure | 0.914 | 0.891 | 2.015 | 0.044 |
| claim | evidence_reasoning_failure | 0.728 | 0.726 | 0.150 | 0.881 |
| claim | internal_contradiction | 0.322 | 0.316 | 0.315 | 0.753 |
| claim | temporal_reasoning_failure | 0.312 | 0.343 | -1.707 | 0.088 |
| claim | any_output_failure | 0.998 | 0.997 | 0.398 | 0.691 |

## Stage 2 conditional on the evidence axis (evidence_contradiction)

Accuracy and abstention by evidence-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 4000 | 2951 | 1049 | 0.903 | 0.674 | 0.026 | 0.279 | 0.367 | 0.229 |
| evidence | low | 2341 | 1842 | 499 | 0.922 | 0.733 | 0.025 | 0.276 | 0.274 | 0.000 |
| evidence | mid | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence | high | 1037 | 817 | 220 | 0.867 | 0.687 | 0.022 | 0.283 | 0.538 | 0.746 |
| evidence | unknown | 622 | 292 | 330 | 0.887 | 0.431 | 0.037 | 0.285 | 0.432 | n/a |

Output failures by evidence-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 4000 | 0.034 | 0.195 | 0.903 | 0.722 | 0.317 | 0.318 | 0.996 |
| evidence | low | 2341 | 0.034 | 0.108 | 0.921 | 0.688 | 0.161 | 0.183 | 0.995 |
| evidence | mid | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| evidence | high | 1037 | 0.037 | 0.340 | 0.896 | 0.765 | 0.572 | 0.521 | 0.996 |
| evidence | unknown | 622 | 0.031 | 0.283 | 0.849 | 0.775 | 0.479 | 0.486 | 0.997 |

Low-vs-high tests on the evidence axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| evidence | binary_accuracy_supref | 0.922 | 0.867 | 4.479 | 0.000 |
| evidence | three_way_accuracy | 0.733 | 0.687 | 2.768 | 0.006 |
| evidence | abstention_rate | 0.025 | 0.022 | 0.527 | 0.598 |
| evidence | false_attribution | 0.034 | 0.037 | -0.368 | 0.713 |
| evidence | instruction_ambiguity | 0.108 | 0.340 | -16.273 | 0.000 |
| evidence | ambiguity_awareness_failure | 0.921 | 0.896 | 2.393 | 0.017 |
| evidence | evidence_reasoning_failure | 0.688 | 0.765 | -4.530 | 0.000 |
| evidence | internal_contradiction | 0.161 | 0.572 | -24.341 | 0.000 |
| evidence | temporal_reasoning_failure | 0.183 | 0.521 | -20.003 | 0.000 |
| evidence | any_output_failure | 0.995 | 0.996 | -0.339 | 0.734 |

## Joint stratification grid (claim x evidence)

| claim_stratum | evidence_stratum | n | n_sup_ref | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | evidence_contradiction_mean | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | low | 803 | 641 | 0.939 | 0.757 | 0.016 | 0.097 | 0.000 | 0.037 | 0.116 | 0.938 | 0.699 | 0.176 | 0.178 | 0.998 |
| low | high | 364 | 290 | 0.866 | 0.690 | 0.016 | 0.109 | 0.779 | 0.037 | 0.346 | 0.901 | 0.791 | 0.591 | 0.533 | 1.000 |
| low | unknown | 188 | 89 | 0.899 | 0.436 | 0.032 | 0.101 | n/a | 0.030 | 0.293 | 0.840 | 0.734 | 0.426 | 0.457 | 0.995 |
| mid | low | 768 | 599 | 0.928 | 0.734 | 0.025 | 0.268 | 0.000 | 0.030 | 0.086 | 0.927 | 0.668 | 0.145 | 0.163 | 0.992 |
| mid | high | 320 | 252 | 0.873 | 0.700 | 0.034 | 0.268 | 0.737 | 0.037 | 0.347 | 0.891 | 0.766 | 0.581 | 0.512 | 0.991 |
| mid | unknown | 222 | 105 | 0.895 | 0.432 | 0.032 | 0.269 | n/a | 0.037 | 0.288 | 0.842 | 0.775 | 0.509 | 0.455 | 0.995 |
| high | low | 770 | 602 | 0.897 | 0.706 | 0.035 | 0.469 | 0.000 | 0.036 | 0.121 | 0.897 | 0.697 | 0.162 | 0.209 | 0.996 |
| high | high | 353 | 275 | 0.862 | 0.671 | 0.017 | 0.475 | 0.721 | 0.035 | 0.329 | 0.895 | 0.737 | 0.544 | 0.516 | 0.997 |
| high | unknown | 212 | 98 | 0.867 | 0.425 | 0.047 | 0.465 | n/a | 0.027 | 0.269 | 0.863 | 0.811 | 0.495 | 0.542 | 1.000 |

## Ambiguity versus gold labels

Labels present in this dataset: NOT ENOUGH INFO, REFUTES, SUPPORTS.

Ambiguity means by gold label:

| label | n | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- |
| NOT ENOUGH INFO | 1049 | 0.285 | 0.378 | 0.219 |
| REFUTES | 893 | 0.285 | 0.508 | 0.715 |
| SUPPORTS | 2058 | 0.273 | 0.300 | 0.068 |

Association between ambiguity strata and labels (chi-square + Cramer's V):

| axis | n | labels | strata | chi2 | cramers_v |
| --- | --- | --- | --- | --- | --- |
| claim | 4000 | 3 | 3 | 3.404 | 0.021 |
| evidence | 4000 | 3 | 3 | 1390.021 | 0.417 |

## Accuracy versus diagnostic failures

Accuracy split by whether each diagnostic failure is present:

| failure_metric | n_failed | n_not_failed | three_way_acc_failed | three_way_acc_not_failed | binary_acc_supref_failed | binary_acc_supref_not_failed |
| --- | --- | --- | --- | --- | --- | --- |
| false_attribution | 522 | 3478 | 0.663 | 0.676 | 0.895 | 0.904 |
| instruction_ambiguity | 781 | 3219 | 0.567 | 0.700 | 0.818 | 0.922 |
| ambiguity_awareness_failure | 3613 | 387 | 0.702 | 0.416 | 0.921 | 0.665 |
| evidence_reasoning_failure | 2886 | 1114 | 0.642 | 0.756 | 0.884 | 0.947 |
| internal_contradiction | 1268 | 2732 | 0.573 | 0.721 | 0.836 | 0.930 |
| temporal_reasoning_failure | 1271 | 2729 | 0.502 | 0.754 | 0.783 | 0.948 |
| any_output_failure | 3983 | 17 | 0.675 | 0.529 | 0.903 | 0.778 |

## Correct-answer, wrong-reasoning analysis

Among outputs with correct labels, prevalence of reasoning failures:

| metric | n_correct_outputs | n_with_failure | fraction_with_failure |
| --- | --- | --- | --- |
| evidence_reasoning_failure | 2696 | 1854 | 0.688 |
| internal_contradiction | 2696 | 726 | 0.269 |
| temporal_reasoning_failure | 2696 | 638 | 0.237 |
