# Experiment E4: stability of the low / mid / high claim-ambiguity strata

Strata are tertiles of each rater's own scores (same rule as the audit). Pair statistics: % of claims in the same stratum, % moved one step, % moved low <-> high, quadratic-weighted Cohen's kappa; averaged over rater pairs.

## Summary

| comparison                                            |   pct_same |   pct_one_step |   pct_low_high |   weighted_kappa |   n_pairs |   kappa_min |   kappa_max |
|:------------------------------------------------------|-----------:|---------------:|---------------:|-----------------:|----------:|------------:|------------:|
| Paraphrase of the same definition ($S_c$, 4 settings) |     79.75  |         18.5   |          1.75  |            0.815 |         4 |       0.739 |       0.865 |
| Same judge, different framing (LiveFact, 100 claims)  |     72.667 |          4.889 |         22.444 |            0.519 |         9 |       0.416 |       0.618 |
| Same framing, different judge (LiveFact, 100 claims)  |     65.222 |          4.889 |         29.889 |            0.363 |         9 |       0.242 |       0.481 |
| Different judge and framing (LiveFact, 100 claims)    |     63.444 |          4.667 |         31.889 |            0.325 |        18 |       0.201 |       0.462 |

## Paraphrase study, per setting

| setting                 |   pct_same |   pct_one_step |   pct_low_high |   weighted_kappa |   n_pairs |   kappa_min |   kappa_max |
|:------------------------|-----------:|---------------:|---------------:|-----------------:|----------:|------------:|------------:|
| gemma2:9b / COVIDFact   |         76 |             23 |              1 |            0.803 |         1 |       0.803 |       0.803 |
| gemma2:9b / FEVER       |         87 |             11 |              2 |            0.865 |         1 |       0.865 |       0.865 |
| llama3.1:8b / COVIDFact |         80 |             20 |              0 |            0.853 |         1 |       0.853 |       0.853 |
| llama3.1:8b / FEVER     |         76 |             20 |              4 |            0.739 |         1 |       0.739 |       0.739 |

## Per-dimension paraphrase stability

| pair_type                                      |   pct_same |   pct_one_step |   pct_low_high |   weighted_kappa |   n_pairs |   kappa_min |   kappa_max |
|:-----------------------------------------------|-----------:|---------------:|---------------:|-----------------:|----------:|------------:|------------:|
| paraphrase, geographic_underspecification only |      91    |           0    |           9    |            0.635 |         4 |       0.315 |       0.826 |
| paraphrase, lexical_polysemy only              |      79.5  |          14.25 |           6.25 |            0.741 |         4 |       0.658 |       0.835 |
| paraphrase, temporal_underspecification only   |      68.25 |           4    |          27.75 |            0.387 |         4 |       0     |       0.826 |

## Construct-level study: rater group sizes

| judge               | framing                         |   n_claims | low/mid/high   |   q33 |   q66 |
|:--------------------|:--------------------------------|-----------:|:---------------|------:|------:|
| gpt-4o-mini         | v1_direct                       |        100 | 65/1/34        |  0.3  |  0.45 |
| gpt-4o-mini         | v2_interpretive_uncertainty     |        100 | 45/0/55        |  0.3  |  0.4  |
| gpt-4o-mini         | v3_would_two_factcheckers_agree |        100 | 46/0/54        |  0    |  0.1  |
| llama3.1:8b         | v1_direct                       |        100 | 52/0/48        |  0.32 |  0.42 |
| llama3.1:8b         | v2_interpretive_uncertainty     |        100 | 38/15/47       |  0.2  |  0.5  |
| llama3.1:8b         | v3_would_two_factcheckers_agree |        100 | 64/0/36        |  0.2  |  0.5  |
| qwen2.5:7b-instruct | v1_direct                       |        100 | 43/6/51        |  0.65 |  0.85 |
| qwen2.5:7b-instruct | v2_interpretive_uncertainty     |        100 | 41/0/59        |  0.3  |  0.6  |
| qwen2.5:7b-instruct | v3_would_two_factcheckers_agree |        100 | 52/0/48        |  0.3  |  0.4  |

## Paraphrase study: rater group sizes

| setting                 |   variant |   n_claims | low/mid/high   |   n_missing_vagueness |
|:------------------------|----------:|-----------:|:---------------|----------------------:|
| llama3.1:8b / COVIDFact |         1 |        100 | 34/32/34       |                     0 |
| llama3.1:8b / COVIDFact |         2 |        100 | 34/32/34       |                     0 |
| llama3.1:8b / FEVER     |         1 |        100 | 34/30/36       |                     0 |
| llama3.1:8b / FEVER     |         2 |        100 | 34/32/34       |                     0 |
| gemma2:9b / COVIDFact   |         1 |        100 | 34/32/34       |                     0 |
| gemma2:9b / COVIDFact   |         2 |        100 | 34/31/35       |                     0 |
| gemma2:9b / FEVER       |         1 |        100 | 34/32/34       |                     0 |
| gemma2:9b / FEVER       |         2 |        100 | 39/27/34       |                     0 |