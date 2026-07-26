# Pipeline judge-agreement summary

Input dir: `data\experiments\pipeline_judge_agreement_native_covidfact_gemma_llama2`
Claims in sample: **100**

## Score spread by task

| task | n_rows | mean_score | std_score | frac_low | frac_mid | frac_high |
| --- | --- | --- | --- | --- | --- | --- |
| claim_ambiguity | 200 | 0.369 | 0.178 | 0.405 | 0.555 | 0.040 |
| evidence_ambiguity | 200 | 0.228 | 0.389 | 0.705 | 0.060 | 0.235 |
| grounding_ambiguity | 169 | 0.061 | 0.145 | 0.917 | 0.083 | 0.000 |
| reasoning_ambiguity | 170 | 0.462 | 0.232 | 0.359 | 0.382 | 0.259 |

## claim_ambiguity

- Raters: 2 judges x 1 prompts = 2; complete items: 100/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.570
- Mean full-cross kappa: 0.570
- Fleiss' kappa: 0.563

## evidence_ambiguity

- Raters: 2 judges x 1 prompts = 2; complete items: 100/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.685
- Mean full-cross kappa: 0.685
- Fleiss' kappa: 0.685

## grounding_ambiguity

- Raters: 2 judges x 1 prompts = 2; complete items: 69/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.207
- Mean full-cross kappa: 0.207
- Fleiss' kappa: 0.205

## reasoning_ambiguity

- Raters: 2 judges x 1 prompts = 2; complete items: 70/100.
- Mean prompt-sensitivity kappa: n/a
- Mean judge-sensitivity kappa: 0.249
- Mean full-cross kappa: 0.249
- Fleiss' kappa: 0.194

