# Two-axis ambiguity-stratified analysis

Slice: faviq. Rows merged: **979**.

Claim-axis tertile cuts on $S_{int}^{c}$: q33=0.228, q66=0.373.  Evidence-axis tertile cuts on `evidence_contradiction`: q33=0.000, q66=0.500.

Evidence-side coverage: contradiction available on 901/979; timeliness numeric on 834/979; gaps numeric on 979/979.

## Intrinsic ambiguity, two-axis profile

### Claim-side dimensions and aggregate $S_{int}^{c}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | polysemy | 979 | 0.186 | 0.182 | 0.078 | 0.125 | 0.222 | 0.008 | 0.001 |
| claim | vagueness | 979 | 0.276 | 0.000 | 0.332 | 0.000 | 0.556 | 0.403 | 0.253 |
| claim | temporal_underspecification | 979 | 0.439 | 0.800 | 0.388 | 0.000 | 0.800 | 0.536 | 0.511 |
| claim | geo_underspecification | 979 | 0.283 | 0.000 | 0.357 | 0.000 | 0.500 | 0.362 | 0.245 |
| claim | S_int_claim | 979 | 0.296 | 0.278 | 0.159 | 0.188 | 0.400 | 0.246 | 0.097 |

### Evidence-side dimensions and aggregate $S_{int}^{e}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | evidence_contradiction | 901 | 0.338 | 0.143 | 0.393 | 0.000 | 0.667 | 0.361 | 0.296 |
| evidence | evidence_gaps_num | 979 | 0.010 | 0.000 | 0.069 | 0.000 | 0.000 | 0.019 | 0.000 |
| evidence | evidence_timeliness_num | 834 | 0.968 | 1.000 | 0.148 | 1.000 | 1.000 | 0.987 | 0.948 |
| evidence | S_int_evidence | 979 | 0.399 | 0.375 | 0.183 | 0.333 | 0.500 | 0.461 | 0.229 |

Categorical distributions of qualitative evidence dimensions:

**evidence_gaps**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_gaps | low | 960 | 0.981 |
| evidence_gaps | medium | 19 | 0.019 |

**evidence_timeliness**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_timlines | high | 791 | 0.808 |
| evidence_timlines | unknown | 145 | 0.148 |
| evidence_timlines | medium | 32 | 0.033 |
| evidence_timlines | low | 11 | 0.011 |

Cross-dimension Pearson correlation (4 claim + 3 evidence):

| dim | polysemy | vagueness | temporal_underspecification | geo_underspecification | evidence_contradiction | evidence_gaps_num | evidence_timeliness_num |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polysemy | 1.000 | -0.070 | -0.017 | -0.106 | -0.006 | -0.039 | -0.024 |
| vagueness | -0.070 | 1.000 | 0.014 | -0.002 | 0.040 | 0.043 | -0.001 |
| temporal_underspecification | -0.017 | 0.014 | 1.000 | 0.068 | -0.076 | 0.070 | -0.024 |
| geo_underspecification | -0.106 | -0.002 | 0.068 | 1.000 | 0.009 | -0.035 | -0.044 |
| evidence_contradiction | -0.006 | 0.040 | -0.076 | 0.009 | 1.000 | -0.077 | -0.058 |
| evidence_gaps_num | -0.039 | 0.043 | 0.070 | -0.035 | -0.077 | 1.000 | 0.029 |
| evidence_timeliness_num | -0.024 | -0.001 | -0.024 | -0.044 | -0.058 | 0.029 | 1.000 |

## Stage 2 conditional on the claim axis

Accuracy and abstention by claim-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 979 | 979 | 0 | 0.831 | 0.817 | 0.027 | 0.296 | 0.399 | 0.338 |
| claim | low | 329 | 329 | 0 | 0.836 | 0.830 | 0.006 | 0.124 | 0.405 | 0.352 |
| claim | mid | 323 | 323 | 0 | 0.789 | 0.774 | 0.040 | 0.291 | 0.392 | 0.322 |
| claim | high | 327 | 327 | 0 | 0.869 | 0.847 | 0.034 | 0.474 | 0.399 | 0.338 |
| claim | unknown | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |

Output failures by claim-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 979 | 0.034 | 0.239 | 0.891 | 0.760 | 0.427 | 0.496 | 0.999 |
| claim | low | 329 | 0.039 | 0.246 | 0.924 | 0.766 | 0.419 | 0.483 | 1.000 |
| claim | mid | 323 | 0.033 | 0.254 | 0.858 | 0.777 | 0.443 | 0.511 | 1.000 |
| claim | high | 327 | 0.028 | 0.217 | 0.890 | 0.737 | 0.419 | 0.495 | 0.997 |
| claim | unknown | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Low-vs-high tests on the claim axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| claim | binary_accuracy_supref | 0.836 | 0.869 | -1.177 | 0.239 |
| claim | three_way_accuracy | 0.830 | 0.847 | -0.602 | 0.547 |
| claim | abstention_rate | 0.006 | 0.034 | -2.532 | 0.011 |
| claim | false_attribution | 0.039 | 0.028 | 0.748 | 0.454 |
| claim | instruction_ambiguity | 0.246 | 0.217 | 0.882 | 0.378 |
| claim | ambiguity_awareness_failure | 0.924 | 0.890 | 1.504 | 0.133 |
| claim | evidence_reasoning_failure | 0.766 | 0.737 | 0.858 | 0.391 |
| claim | internal_contradiction | 0.419 | 0.419 | 0.013 | 0.990 |
| claim | temporal_reasoning_failure | 0.483 | 0.495 | -0.311 | 0.756 |
| claim | any_output_failure | 1.000 | 0.997 | 1.004 | 0.315 |

## Stage 2 conditional on the evidence axis (evidence_contradiction)

Accuracy and abstention by evidence-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 979 | 979 | 0 | 0.831 | 0.817 | 0.027 | 0.296 | 0.399 | 0.338 |
| evidence | low | 416 | 416 | 0 | 0.820 | 0.808 | 0.029 | 0.298 | 0.272 | 0.000 |
| evidence | mid | 168 | 168 | 0 | 0.887 | 0.869 | 0.018 | 0.296 | 0.364 | 0.249 |
| evidence | high | 317 | 317 | 0 | 0.795 | 0.776 | 0.035 | 0.287 | 0.578 | 0.828 |
| evidence | unknown | 78 | 78 | 0 | 0.923 | 0.923 | 0.000 | 0.317 | 0.420 | n/a |

Output failures by evidence-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 979 | 0.034 | 0.239 | 0.891 | 0.760 | 0.427 | 0.496 | 0.999 |
| evidence | low | 416 | 0.031 | 0.135 | 0.911 | 0.724 | 0.248 | 0.303 | 0.998 |
| evidence | mid | 168 | 0.037 | 0.167 | 0.923 | 0.720 | 0.298 | 0.405 | 1.000 |
| evidence | high | 317 | 0.032 | 0.372 | 0.871 | 0.826 | 0.669 | 0.738 | 1.000 |
| evidence | unknown | 78 | 0.048 | 0.410 | 0.795 | 0.769 | 0.679 | 0.744 | 1.000 |

Low-vs-high tests on the evidence axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| evidence | binary_accuracy_supref | 0.820 | 0.795 | 0.845 | 0.398 |
| evidence | three_way_accuracy | 0.808 | 0.776 | 1.050 | 0.294 |
| evidence | abstention_rate | 0.029 | 0.035 | -0.450 | 0.652 |
| evidence | false_attribution | 0.031 | 0.032 | -0.074 | 0.941 |
| evidence | instruction_ambiguity | 0.135 | 0.372 | -7.491 | 0.000 |
| evidence | ambiguity_awareness_failure | 0.911 | 0.871 | 1.757 | 0.079 |
| evidence | evidence_reasoning_failure | 0.724 | 0.826 | -3.271 | 0.001 |
| evidence | internal_contradiction | 0.248 | 0.669 | -11.412 | 0.000 |
| evidence | temporal_reasoning_failure | 0.303 | 0.738 | -11.679 | 0.000 |
| evidence | any_output_failure | 0.998 | 1.000 | -0.874 | 0.382 |

## Joint stratification grid (claim x evidence)

| claim_stratum | evidence_stratum | n | n_sup_ref | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | evidence_contradiction_mean | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | low | 133 | 133 | 0.865 | 0.857 | 0.008 | 0.115 | 0.000 | 0.032 | 0.150 | 0.932 | 0.759 | 0.256 | 0.301 | 1.000 |
| low | mid | 62 | 62 | 0.855 | 0.855 | 0.000 | 0.145 | 0.228 | 0.039 | 0.145 | 0.952 | 0.694 | 0.274 | 0.371 | 1.000 |
| low | high | 115 | 115 | 0.783 | 0.774 | 0.009 | 0.120 | 0.826 | 0.043 | 0.400 | 0.913 | 0.809 | 0.687 | 0.722 | 1.000 |
| low | unknown | 19 | 19 | 0.895 | 0.895 | 0.000 | 0.145 | n/a | 0.061 | 0.316 | 0.842 | 0.789 | 0.421 | 0.684 | 1.000 |
| mid | low | 144 | 144 | 0.743 | 0.722 | 0.056 | 0.292 | 0.000 | 0.035 | 0.167 | 0.882 | 0.743 | 0.250 | 0.319 | 1.000 |
| mid | mid | 51 | 51 | 0.902 | 0.902 | 0.000 | 0.290 | 0.267 | 0.037 | 0.235 | 0.882 | 0.706 | 0.392 | 0.471 | 1.000 |
| mid | high | 100 | 100 | 0.770 | 0.750 | 0.050 | 0.290 | 0.814 | 0.025 | 0.340 | 0.830 | 0.850 | 0.630 | 0.730 | 1.000 |
| mid | unknown | 28 | 28 | 0.893 | 0.893 | 0.000 | 0.290 | n/a | 0.045 | 0.429 | 0.786 | 0.821 | 0.857 | 0.786 | 1.000 |
| high | low | 139 | 139 | 0.856 | 0.849 | 0.022 | 0.480 | 0.000 | 0.025 | 0.086 | 0.921 | 0.669 | 0.237 | 0.288 | 0.993 |
| high | mid | 55 | 55 | 0.909 | 0.855 | 0.055 | 0.473 | 0.255 | 0.034 | 0.127 | 0.927 | 0.764 | 0.236 | 0.382 | 1.000 |
| high | high | 102 | 102 | 0.833 | 0.804 | 0.049 | 0.473 | 0.844 | 0.026 | 0.373 | 0.863 | 0.824 | 0.686 | 0.765 | 1.000 |
| high | unknown | 31 | 31 | 0.968 | 0.968 | 0.000 | 0.448 | n/a | 0.042 | 0.452 | 0.774 | 0.710 | 0.677 | 0.742 | 1.000 |

## Ambiguity versus gold labels

Labels present in this dataset: REFUTES, SUPPORTS.

Ambiguity means by gold label:

| label | n | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- |
| REFUTES | 479 | 0.302 | 0.457 | 0.514 |
| SUPPORTS | 500 | 0.290 | 0.343 | 0.192 |

Association between ambiguity strata and labels (chi-square + Cramer's V):

| axis | n | labels | strata | chi2 | cramers_v |
| --- | --- | --- | --- | --- | --- |
| claim | 979 | 2 | 3 | 2.276 | 0.048 |
| evidence | 979 | 2 | 4 | 188.522 | 0.439 |

## Accuracy versus diagnostic failures

Accuracy split by whether each diagnostic failure is present:

| failure_metric | n_failed | n_not_failed | three_way_acc_failed | three_way_acc_not_failed | binary_acc_supref_failed | binary_acc_supref_not_failed |
| --- | --- | --- | --- | --- | --- | --- |
| false_attribution | 162 | 817 | 0.809 | 0.819 | 0.809 | 0.836 |
| instruction_ambiguity | 234 | 745 | 0.748 | 0.839 | 0.761 | 0.854 |
| ambiguity_awareness_failure | 872 | 107 | 0.849 | 0.561 | 0.853 | 0.654 |
| evidence_reasoning_failure | 744 | 235 | 0.805 | 0.855 | 0.824 | 0.855 |
| internal_contradiction | 418 | 561 | 0.761 | 0.859 | 0.782 | 0.868 |
| temporal_reasoning_failure | 486 | 493 | 0.767 | 0.866 | 0.786 | 0.876 |
| any_output_failure | 978 | 1 | 0.817 | 1.000 | 0.831 | 1.000 |

## Correct-answer, wrong-reasoning analysis

Among outputs with correct labels, prevalence of reasoning failures:

| metric | n_correct_outputs | n_with_failure | fraction_with_failure |
| --- | --- | --- | --- |
| evidence_reasoning_failure | 800 | 599 | 0.749 |
| internal_contradiction | 800 | 318 | 0.398 |
| temporal_reasoning_failure | 800 | 373 | 0.466 |
