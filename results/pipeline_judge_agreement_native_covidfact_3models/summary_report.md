# Pipeline judge-agreement summary

Input dir: `data\experiments\pipeline_judge_agreement_native_covidfact_3models`
Claims in sample: **100**

## Score spread by task

| task | n_rows | mean_score | std_score | frac_low | frac_mid | frac_high |
| --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 300 | 0.345 | 0.170 | 0.463 | 0.503 | 0.033 |
| evidence_ambiguity | 300 | 0.233 | 0.387 | 0.690 | 0.070 | 0.240 |
| grounding_ambiguity | 201 | 0.253 | 0.340 | 0.642 | 0.234 | 0.124 |
| reasoning_ambiguity | 210 | 0.511 | 0.229 | 0.305 | 0.381 | 0.314 |

## claim_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 100/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.408
- Mean full-cross kappa: 0.408
- Fleiss' kappa: 0.397

## evidence_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 100/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.460
- Mean full-cross kappa: 0.460
- Fleiss' kappa: 0.436

## grounding_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 61/70.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: -0.090
- Mean full-cross kappa: -0.090
- Fleiss' kappa: -0.183

## reasoning_ambiguity

- Raters: 3 judges x 1 prompts = 3; complete items: 70/70.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.254
- Mean full-cross kappa: 0.254
- Fleiss' kappa: 0.232

