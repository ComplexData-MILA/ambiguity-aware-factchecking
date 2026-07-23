# LiveFact-2000: claim-only (intrinsic) ambiguity analysis

**Partial pipeline.** The Veracity API monthly quota was exhausted mid-batch on the original 500-claim slice (400/500 claims returned HTTP 429 'monthly claim limit', 100 stuck in submitted limbo) -- see task notes. This covers only the intrinsic claim-ambiguity axis, which needs no Veracity output. Evidence/reasoning/grounding dims and accuracy/abstention metrics are pending a quota reset.

n = 2000 claims, 3-way ground truth: 671 ambiguous / 665 fake / 664 real.

## Claim-dimension distributions
                        dim    n   mean    std    min    q25  median    q75    max
                   polysemy 2000 0.0529 0.0274 0.0000 0.0286  0.0513 0.0690 0.2083
                  vagueness 2000 0.2830 0.1913 0.0000 0.1429  0.2564 0.4054 1.0000
temporal_underspecification 2000 0.4529 0.3959 0.0000 0.0000  0.5000 0.8000 1.0000
     geo_underspecification 2000 0.3865 0.3642 0.0000 0.0000  0.5000 0.8000 1.0000
                S_int_claim 2000 0.2938 0.1431 0.0054 0.1950  0.2919 0.3973 0.7263

## Mean claim ambiguity by LiveFact's own ground-truth label (ambiguous/fake/real)
    label   n  S_int_claim_mean  polysemy_mean  vagueness_mean  temporal_underspecification_mean  geo_underspecification_mean
ambiguous 671            0.2987         0.0494          0.2816                            0.4469                       0.4170
     fake 665            0.2758         0.0453          0.2554                            0.3971                       0.4053
     real 664            0.3070         0.0642          0.3120                            0.5148                       0.3369

## Mean claim ambiguity by FEVER-style label (SUPPORTS/REFUTES/NOT ENOUGH INFO)
          label   n  S_int_claim_mean  polysemy_mean  vagueness_mean  temporal_underspecification_mean  geo_underspecification_mean
NOT ENOUGH INFO 671            0.2987         0.0494          0.2816                            0.4469                       0.4170
        REFUTES 665            0.2758         0.0453          0.2554                            0.3971                       0.4053
       SUPPORTS 664            0.3070         0.0642          0.3120                            0.5148                       0.3369

Note: for LiveFact, `label` (SUPPORTS/REFUTES/NOT ENOUGH INFO) is a 1:1 re-encoding of `livefact_label` (real/fake/ambiguous) -- not an independent signal -- so only one association test is reported below.

## Association: claim-ambiguity stratum (low/mid/high tertile of S_int_claim) vs. ground-truth label
              axis    n  labels  strata    chi2  cramers_v
ground_truth_label 2000       3       3 15.9212     0.0631

## Robustness checks
- **Bootstrap 95% CI on Cramer's V** (2000 resamples): point estimate 0.0631, bootstrap mean 0.0704, 95% CI [0.0414, 0.1007]. The CI upper bound is still small, so this isn't a case where the point estimate got lucky on one sample.
- **Permutation test on chi2** (2000 label shuffles): observed chi2 = 15.9212, empirical p = 0.0035 (shuffled-label mean chi2 = 4.1444). This avoids relying on the asymptotic chi-square approximation, which can be unreliable with the small per-cell counts a 3x3 tertile table produces.
- **Kruskal-Wallis on continuous scores** (no tertile binning), per dimension and for the aggregate S_int_claim, across the three ground-truth label groups:
                        dim  n_groups  H_statistic  p_value
                   polysemy         3     164.8656   0.0000
                  vagueness         3      21.8467   0.0000
temporal_underspecification         3      26.5765   0.0000
     geo_underspecification         3      16.1205   0.0003
                S_int_claim         3      15.9887   0.0003

  Note: 4 of 4 individual dimensions show a significant group difference, consistent with the *aggregate* S_int_claim itself also reaching significance here (p=0.0003374). Direction, highest to lowest mean:
  - `polysemy` (p=1.585e-36): real=0.0642, ambiguous=0.0494, fake=0.0453
  - `vagueness` (p=1.803e-05): real=0.3120, ambiguous=0.2816, fake=0.2554
  - `temporal_underspecification` (p=1.694e-06): real=0.5148, ambiguous=0.4469, fake=0.3971
  - `geo_underspecification` (p=0.0003158): ambiguous=0.4170, fake=0.4053, real=0.3369
  These per-dimension effects are worth checking for plausibility/direction before citing in a write-up rather than assuming they point the intuitive way.

Cramer's V interpretation: <.10 negligible, .10-.30 small, .30-.50 medium, >.50 large (Cohen 1988). A small/negligible V (0.0631) here means the intrinsic claim-ambiguity scorer does not simply reproduce LiveFact's own ambiguous/real/fake label -- consistent with the judge-agreement study's own weak correlation (Pearson r ~= 0.2) between judge ambiguity scores and this same ground truth. This is broadly the expected/desired result: intrinsic claim ambiguity is a distinct axis from veracity label, not a strong proxy for it. On robustness: the permutation test reaches significance here (p=0.003498), meaning this particular association is unlikely to be pure chance -- but Cramer's V itself is still in the negligible/small range, so statistically detectable is not the same as practically strong: with enough claims, even a genuinely weak relationship becomes distinguishable from noise.
