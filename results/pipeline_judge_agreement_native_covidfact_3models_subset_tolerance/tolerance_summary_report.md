# Tolerance-based agreement summary

Input dir: `data\experiments\pipeline_judge_agreement_native_covidfact_3models_subset`
Deltas: 0.050, 0.100, 0.150, 0.200, 0.250

## By task (averaged across rater pairs)

| task | n_pairs | mean_abs_diff | median_abs_diff | agree_le_0.050 | agree_le_0.100 | agree_le_0.150 | agree_le_0.200 | agree_le_0.250 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 3 | 0.106 | 0.100 | 0.457 | 0.550 | 0.690 | 0.850 | 0.913 |
| evidence_ambiguity | 3 | 0.152 | 0.000 | 0.747 | 0.753 | 0.753 | 0.793 | 0.827 |
| grounding_ambiguity | 3 | 0.162 | 0.000 | 0.572 | 0.577 | 0.577 | 0.688 | 0.717 |
| reasoning_ambiguity | 3 | 0.188 | 0.250 | 0.395 | 0.395 | 0.395 | 0.395 | 0.881 |

## Kappa-style metrics under tolerance

| task | delta | n_raters | n_pairs | n_complete_items | mean_pairwise_observed_agreement | mean_pairwise_expected_agreement | mean_pairwise_tolerant_kappa | mean_pairwise_overlap_n | multirater_observed_agreement | multirater_expected_agreement | multirater_tolerant_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 0.050 | 3 | 3 | 100 | 0.457 | 0.152 | 0.361 | 100.000 | 0.457 | 0.159 | 0.354 |
| claim_ambiguity | 0.100 | 3 | 3 | 100 | 0.550 | 0.283 | 0.374 | 100.000 | 0.550 | 0.291 | 0.365 |
| claim_ambiguity | 0.150 | 3 | 3 | 100 | 0.690 | 0.413 | 0.473 | 100.000 | 0.690 | 0.422 | 0.464 |
| claim_ambiguity | 0.200 | 3 | 3 | 100 | 0.850 | 0.532 | 0.679 | 100.000 | 0.850 | 0.540 | 0.674 |
| claim_ambiguity | 0.250 | 3 | 3 | 100 | 0.913 | 0.637 | 0.757 | 100.000 | 0.913 | 0.644 | 0.757 |
| evidence_ambiguity | 0.050 | 3 | 3 | 100 | 0.747 | 0.460 | 0.535 | 100.000 | 0.747 | 0.465 | 0.526 |
| evidence_ambiguity | 0.100 | 3 | 3 | 100 | 0.753 | 0.464 | 0.545 | 100.000 | 0.753 | 0.469 | 0.535 |
| evidence_ambiguity | 0.150 | 3 | 3 | 100 | 0.753 | 0.464 | 0.544 | 100.000 | 0.753 | 0.470 | 0.535 |
| evidence_ambiguity | 0.200 | 3 | 3 | 100 | 0.793 | 0.491 | 0.596 | 100.000 | 0.793 | 0.496 | 0.590 |
| evidence_ambiguity | 0.250 | 3 | 3 | 100 | 0.827 | 0.532 | 0.630 | 100.000 | 0.827 | 0.536 | 0.626 |
| grounding_ambiguity | 0.050 | 3 | 3 | 69 | 0.572 | 0.593 | -0.051 | 69.333 | 0.570 | 0.596 | -0.064 |
| grounding_ambiguity | 0.100 | 3 | 3 | 69 | 0.577 | 0.603 | -0.064 | 69.333 | 0.575 | 0.606 | -0.080 |
| grounding_ambiguity | 0.150 | 3 | 3 | 69 | 0.577 | 0.603 | -0.066 | 69.333 | 0.575 | 0.608 | -0.083 |
| grounding_ambiguity | 0.200 | 3 | 3 | 69 | 0.688 | 0.699 | -0.024 | 69.333 | 0.686 | 0.704 | -0.063 |
| grounding_ambiguity | 0.250 | 3 | 3 | 69 | 0.717 | 0.723 | 0.003 | 69.333 | 0.715 | 0.728 | -0.049 |
| reasoning_ambiguity | 0.050 | 3 | 3 | 70 | 0.395 | 0.274 | 0.171 | 70.000 | 0.395 | 0.288 | 0.151 |
| reasoning_ambiguity | 0.100 | 3 | 3 | 70 | 0.395 | 0.274 | 0.171 | 70.000 | 0.395 | 0.288 | 0.151 |
| reasoning_ambiguity | 0.150 | 3 | 3 | 70 | 0.395 | 0.274 | 0.171 | 70.000 | 0.395 | 0.288 | 0.151 |
| reasoning_ambiguity | 0.200 | 3 | 3 | 70 | 0.395 | 0.274 | 0.171 | 70.000 | 0.395 | 0.288 | 0.151 |
| reasoning_ambiguity | 0.250 | 3 | 3 | 70 | 0.881 | 0.717 | 0.589 | 70.000 | 0.881 | 0.736 | 0.549 |

