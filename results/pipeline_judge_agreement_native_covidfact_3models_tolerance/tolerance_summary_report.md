# Tolerance-based agreement summary

Input dir: `data\experiments\pipeline_judge_agreement_native_covidfact_3models`
Deltas: 0.050, 0.100, 0.150

## By task (averaged across rater pairs)

| task | n_pairs | mean_abs_diff | median_abs_diff | agree_le_0.050 | agree_le_0.100 | agree_le_0.150 |
| --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 3 | 0.130 | 0.110 | 0.270 | 0.453 | 0.610 |
| evidence_ambiguity | 3 | 0.194 | 0.000 | 0.683 | 0.693 | 0.693 |
| grounding_ambiguity | 3 | 0.416 | 0.500 | 0.290 | 0.290 | 0.300 |
| reasoning_ambiguity | 3 | 0.188 | 0.250 | 0.414 | 0.414 | 0.414 |

## Kappa-style metrics under tolerance

| task | delta | n_raters | n_pairs | n_complete_items | mean_pairwise_observed_agreement | mean_pairwise_expected_agreement | mean_pairwise_tolerant_kappa | mean_pairwise_overlap_n | multirater_observed_agreement | multirater_expected_agreement | multirater_tolerant_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 0.050 | 3 | 3 | 100 | 0.270 | 0.155 | 0.135 | 100.000 | 0.270 | 0.164 | 0.127 |
| claim_ambiguity | 0.100 | 3 | 3 | 100 | 0.453 | 0.305 | 0.216 | 100.000 | 0.453 | 0.315 | 0.202 |
| claim_ambiguity | 0.150 | 3 | 3 | 100 | 0.610 | 0.441 | 0.303 | 100.000 | 0.610 | 0.454 | 0.286 |
| evidence_ambiguity | 0.050 | 3 | 3 | 100 | 0.683 | 0.498 | 0.371 | 100.000 | 0.683 | 0.511 | 0.352 |
| evidence_ambiguity | 0.100 | 3 | 3 | 100 | 0.693 | 0.501 | 0.388 | 100.000 | 0.693 | 0.515 | 0.368 |
| evidence_ambiguity | 0.150 | 3 | 3 | 100 | 0.693 | 0.501 | 0.387 | 100.000 | 0.693 | 0.515 | 0.368 |
| grounding_ambiguity | 0.050 | 3 | 3 | 61 | 0.290 | 0.296 | -0.028 | 64.000 | 0.295 | 0.362 | -0.104 |
| grounding_ambiguity | 0.100 | 3 | 3 | 61 | 0.290 | 0.312 | -0.052 | 64.000 | 0.295 | 0.379 | -0.136 |
| grounding_ambiguity | 0.150 | 3 | 3 | 61 | 0.300 | 0.323 | -0.054 | 64.000 | 0.306 | 0.390 | -0.138 |
| reasoning_ambiguity | 0.050 | 3 | 3 | 70 | 0.414 | 0.279 | 0.190 | 70.000 | 0.414 | 0.298 | 0.165 |
| reasoning_ambiguity | 0.100 | 3 | 3 | 70 | 0.414 | 0.279 | 0.190 | 70.000 | 0.414 | 0.298 | 0.165 |
| reasoning_ambiguity | 0.150 | 3 | 3 | 70 | 0.414 | 0.279 | 0.190 | 70.000 | 0.414 | 0.298 | 0.165 |

