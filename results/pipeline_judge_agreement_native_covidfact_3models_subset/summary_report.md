# Pipeline judge-agreement summary

Input dir: `data\experiments\pipeline_judge_agreement_native_covidfact_3models_subset`
Claims in sample: **100**

## Score spread by task

| task | n_rows | mean_score | std_score | frac_low | frac_mid | frac_high |
| --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 300 | 0.342 | 0.184 | 0.463 | 0.500 | 0.037 |
| evidence_ambiguity | 300 | 0.274 | 0.411 | 0.643 | 0.080 | 0.277 |
| grounding_ambiguity | 239 | 0.083 | 0.174 | 0.862 | 0.138 | 0.000 |
| reasoning_ambiguity | 240 | 0.487 | 0.234 | 0.317 | 0.388 | 0.296 |

## claim_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 100/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.575
- Mean full-cross kappa: 0.575
- Fleiss' kappa: 0.563

## evidence_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 100/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.606
- Mean full-cross kappa: 0.606
- Fleiss' kappa: 0.596

## grounding_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 69/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.016
- Mean full-cross kappa: 0.016
- Fleiss' kappa: -0.045

## reasoning_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 70/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.262
- Mean full-cross kappa: 0.262
- Fleiss' kappa: 0.237

