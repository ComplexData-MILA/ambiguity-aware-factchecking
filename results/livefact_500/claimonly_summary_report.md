# LiveFact-500: claim-only (intrinsic) ambiguity analysis

**Partial pipeline.** The Veracity API monthly quota was exhausted mid-batch on the original 500-claim slice (400/500 claims returned HTTP 429 'monthly claim limit', 100 stuck in submitted limbo) -- see task notes. This covers only the intrinsic claim-ambiguity axis, which needs no Veracity output. Evidence/reasoning/grounding dims and accuracy/abstention metrics are pending a quota reset.

n = 500 claims, 3-way ground truth: 167 ambiguous / 167 fake / 166 real.

## Claim-dimension distributions
                        dim   n   mean    std    min    q25  median    q75    max
                   polysemy 500 0.0530 0.0272 0.0000 0.0286  0.0513 0.0690 0.1500
                  vagueness 500 0.2686 0.1921 0.0000 0.1316  0.2439 0.3947 1.0000
temporal_underspecification 500 0.4470 0.3948 0.0000 0.0000  0.5000 0.8000 1.0000
     geo_underspecification 500 0.4042 0.3657 0.0000 0.0000  0.5000 0.8000 1.0000
                S_int_claim 500 0.2932 0.1437 0.0054 0.1930  0.2922 0.3921 0.7263

## Mean claim ambiguity by LiveFact's own ground-truth label (ambiguous/fake/real)
    label   n  S_int_claim_mean  polysemy_mean  vagueness_mean  temporal_underspecification_mean  geo_underspecification_mean
ambiguous 167            0.2826         0.0471          0.2600                            0.4228                       0.4006
     fake 167            0.2963         0.0463          0.2538                            0.4222                       0.4629
     real 166            0.3007         0.0655          0.2922                            0.4964                       0.3488

## Mean claim ambiguity by FEVER-style label (SUPPORTS/REFUTES/NOT ENOUGH INFO)
          label   n  S_int_claim_mean  polysemy_mean  vagueness_mean  temporal_underspecification_mean  geo_underspecification_mean
NOT ENOUGH INFO 167            0.2826         0.0471          0.2600                            0.4228                       0.4006
        REFUTES 167            0.2963         0.0463          0.2538                            0.4222                       0.4629
       SUPPORTS 166            0.3007         0.0655          0.2922                            0.4964                       0.3488

Note: for LiveFact, `label` (SUPPORTS/REFUTES/NOT ENOUGH INFO) is a 1:1 re-encoding of `livefact_label` (real/fake/ambiguous) -- not an independent signal -- so only one association test is reported below.

## Association: claim-ambiguity stratum (low/mid/high tertile of S_int_claim) vs. ground-truth label
              axis   n  labels  strata   chi2  cramers_v
ground_truth_label 500       3       3 3.2483      0.057

## Robustness checks
- **Bootstrap 95% CI on Cramer's V** (2000 resamples): point estimate 0.0570, bootstrap mean 0.0845, 95% CI [0.0311, 0.1454]. The CI upper bound is still small, so this isn't a case where the point estimate got lucky on one sample.
- **Permutation test on chi2** (2000 label shuffles): observed chi2 = 3.2483, empirical p = 0.5057 (shuffled-label mean chi2 = 3.9953). This avoids relying on the asymptotic chi-square approximation, which can be unreliable with the small per-cell counts a 3x3 tertile table produces.
- **Kruskal-Wallis on continuous scores** (no tertile binning), per dimension and for the aggregate S_int_claim, across the three ground-truth label groups:
                        dim  n_groups  H_statistic  p_value
                   polysemy         3      48.8984   0.0000
                  vagueness         3       4.8855   0.0869
temporal_underspecification         3       3.5672   0.1680
     geo_underspecification         3       7.9916   0.0184
                S_int_claim         3       1.3141   0.5184

  Note: 2 of 4 individual dimensions show a significant group difference despite the *aggregate* S_int_claim not reaching significance -- averaging across dimensions can mask a real per-dimension effect. Direction, highest to lowest mean:
  - `polysemy` (p=2.409e-11): real=0.0655, ambiguous=0.0471, fake=0.0463
  - `geo_underspecification` (p=0.01839): fake=0.4629, ambiguous=0.4006, real=0.3488
  These per-dimension effects are worth checking for plausibility/direction before citing in a write-up rather than assuming they point the intuitive way.

Cramer's V interpretation: <.10 negligible, .10-.30 small, .30-.50 medium, >.50 large (Cohen 1988). A small/negligible V (0.0570) here means the intrinsic claim-ambiguity scorer does not simply reproduce LiveFact's own ambiguous/real/fake label -- consistent with the judge-agreement study's own weak correlation (Pearson r ~= 0.2) between judge ambiguity scores and this same ground truth. This is broadly the expected/desired result: intrinsic claim ambiguity is a distinct axis from veracity label, not a strong proxy for it. On robustness: the permutation test does not reach significance here (p=0.5057), so at this sample size the weak association is also not distinguishable from chance.
