# Judge-agreement study: summary report

Addresses reviewer tKGD/Tpmi: agreement across judge models, prompt variants,
and a human validation set, on a 100-claim LiveFact-500 subsample (the one
dataset here with an explicit ambiguous/not-ambiguous ground-truth label).

## Task 1: claim ambiguity judgment (0-1 score + low/mid/high level)
- Raters: 3 judges x 3 prompt variants = 9 raters, n=100/100 claims with all 9 raters successful.
- **Prompt-variant sensitivity** (same judge, different prompt), mean Cohen's kappa: 0.330
  - llama3.1:8b: 0.285
  - qwen2.5:7b-instruct: 0.162
  - gpt-4o-mini: 0.544
- **Judge-model sensitivity** (same prompt, different judge), mean Cohen's kappa: 0.147
  - v1_direct: 0.179
  - v2_interpretive_uncertainty: 0.234
  - v3_would_two_factcheckers_agree: 0.029
- **Full cross** (all 36 rater pairs), mean Cohen's kappa: 0.186
- **Fleiss' kappa** across all 9 raters: 0.148

### Agreement with LiveFact's own ambiguous/not-ambiguous label
- Mean Pearson r (ambiguity_score vs ground-truth ambiguous flag) across the 9 raters: 0.196
- Mean score on ambiguous claims: 0.442, on non-ambiguous claims: 0.360

### Agreement with human validation subset (rated_by=claude_proxy) [PROXY -- Claude-generated stand-in, not yet real human annotation]
- n claims in validation subset with usable overlap: 35
- Mean Cohen's kappa (rater level vs human level) across the 9 raters: 0.164

## Task 2: evidence-contradiction judgment (SUPPORT/CONTRADICT/UNRELATED per item)
- Raters: 3 judges x 3 prompt variants = 9 raters, n=500/500 evidence items with all 9 raters successful.
- **Prompt-variant sensitivity**, mean Cohen's kappa: 0.682
- **Judge-model sensitivity**, mean Cohen's kappa: 0.613
- **Full cross** mean Cohen's kappa: 0.604
- **Fleiss' kappa** across all 9 raters: 0.602

### Agreement with human validation subset (rated_by=claude_proxy) [PROXY -- Claude-generated stand-in, not yet real human annotation]
- Mean Cohen's kappa (per-claim contradiction level vs human level) across the 9 raters: -0.015

## Notes / caveats
- Evidence used for the contradiction task is LiveFact's own provided evidence (article titles + shared event context, capped at 5 items/claim), not any single fact-checking system's retrieved evidence -- this study measures judge reliability in general, independent of retrieval.
- Kappa interpretation (Landis & Koch 1977): <0 poor, 0-.20 slight, .21-.40 fair, .41-.60 moderate, .61-.80 substantial, .81-1.0 almost perfect.
