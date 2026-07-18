# Two-axis ambiguity-stratified analysis

Slice: covidfact. Rows merged: **3923**.

Claim-axis tertile cuts on $S_{int}^{c}$: q33=0.288, q66=0.431.  Evidence-axis tertile cuts on `evidence_contradiction`: q33=0.000, q66=0.261.

Evidence-side coverage: contradiction available on 3673/3923; timeliness numeric on 3799/3923; gaps numeric on 3865/3923.

## Intrinsic ambiguity, two-axis profile

### Claim-side dimensions and aggregate $S_{int}^{c}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | polysemy | 3923 | 0.162 | 0.154 | 0.082 | 0.105 | 0.200 | 0.010 | 0.002 |
| claim | vagueness | 3923 | 0.343 | 0.333 | 0.342 | 0.000 | 0.556 | 0.422 | 0.294 |
| claim | temporal_underspecification | 3923 | 0.688 | 0.800 | 0.326 | 0.500 | 1.000 | 0.865 | 0.622 |
| claim | geo_underspecification | 3923 | 0.272 | 0.000 | 0.383 | 0.000 | 0.800 | 0.331 | 0.300 |
| claim | S_int_claim | 3923 | 0.366 | 0.356 | 0.150 | 0.263 | 0.472 | 0.392 | 0.185 |

### Evidence-side dimensions and aggregate $S_{int}^{e}$

| axis | dimension | n | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | evidence_contradiction | 3673 | 0.257 | 0.050 | 0.348 | 0.000 | 0.500 | 0.265 | 0.216 |
| evidence | evidence_gaps_num | 3865 | 0.001 | 0.000 | 0.025 | 0.000 | 0.000 | 0.001 | 0.001 |
| evidence | evidence_timeliness_num | 3799 | 0.966 | 1.000 | 0.140 | 1.000 | 1.000 | 0.992 | 0.940 |
| evidence | S_int_evidence | 3865 | 0.406 | 0.333 | 0.130 | 0.333 | 0.500 | 0.374 | 0.189 |

Categorical distributions of qualitative evidence dimensions:

**evidence_gaps**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_gaps | low | 3861 | 0.984 |
| evidence_gaps | missing | 55 | 0.014 |
| evidence_gaps | medium | 2 | 0.001 |
| evidence_gaps | critical | 2 | 0.001 |
| evidence_gaps | {"https://www.sciencedirect.com/science/article/pii/S1201971225003959": "by S Zhang · 2025 · Cited by 2 — Atypical influenza outbreaks consistently follow peaks in COVID-19, and there are reports of a 'see-saw effect' between COVID-19 and influenza in some areas, ...", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8647717/": "by MD de Cellès · 2021 · Cited by 15 — In conclusion, our results suggest that influenza virus infection could have increased the transmission of SARS-CoV-2 and facilitated its spread during the ...", "https://www.sciencedirect.com/science/article/pii/S2667193X21000077": "by HE Groves · 2021 · Cited by 315 — We report an effective absence of the annual seasonal epidemic of most seasonal respiratory viruses in 2020/2021.", "https://www.earth.com/news/how-did-the-covid-pandemic-influence-the-seasonal-flu/": "When COVID-19 pandemic-related travel restrictions were enforced worldwide, cases of seasonal influenza declined sharply due to less movement ...", "https://www.biology.ox.ac.uk/article/new-study-traces-impact-of-covid-19-pandemic-on-global-movement-and-evolution-of-seasonal-fl": "During the COVID-19 pandemic, seasonal influenza levels dropped worldwide due to COVID-19 pandemic-related restrictions on population movement ...", "https://www.lse.ac.uk/lse-player/the-impact-of-covid-19-on-global-health": "The COVID-19 pandemic has had massive global impacts infecting more than 3.5 billion and causing more than 15 million excess deaths. The virus has directly ...", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7286241/": "by G Verikios · 2020 · Cited by 114 — Pandemic influenza is a regularly recurring form of infectious disease; this work analyses its economic effects. Like many other infectious diseases ...", "https://www.researchgate.net/publication/397045303_Changes_of_Dynamics_of_Influenza_before_and_after_COVID-19_Pandemic_A_Global_Study_in_Eight_Regions": "Indeed, in our study, seasons 1 and 2 were characterized by higher influenza cases, in line with trends reported in other studies, and were ...", "https://www.medrxiv.org/content/10.1101/2021.06.08.21258434v1.full-text": "The decrease in influenza incidence after the emergence of COVID-19 was confirmed by both case count and molecular data, providing stronger ...", "https://asm.org/articles/2020/july/covid-19-and-the-flu": "A number of factors likely contributed to the reduction in flu cases during the early years of the pandemic. Non-pharmaceutical interventions ( ...", "https://academic.oup.com/ije/article/50/4/1124/6263422": "by J Stowe · 2021 · Cited by 289 — The risk of testing positive for SARS-CoV-2 was 58% lower among influenza-positive cases and patients with a coinfection had a risk of death of 5.92 (95% ...", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9728392/": "by CP Lin · 2022 · Cited by 4 — Our model results indicate that wearing face masks and avoiding crowded places could have potentially significant suppressive impacts on influenza.", "https://www.news-medical.net/news/20220119/Researchers-investigate-whether-influenza-impacted-the-epidemiological-dynamics-of-SARS-CoV-2.aspx": "Scientific evidence in the past has supported theories supporting the increased spread of the influenza virus due to co-infection with other ...", "https://www.ijidonline.com/article/S1201-9712(21)01215-7/fulltext": "by LK Tran · 2022 · Cited by 11 — We found consistent evidence of a decrease in influenza incidence after the introduction of preventive measures due to COVID-19 emergence.", "https://www.thelancet.com/journals/lanam/article/PIIS2667-193X(21)00007-7/fulltext": "by HE Groves · 2021 · Cited by 315 — For influenza A and B the percent positive decreased to 0•0015 and 0•0028 times that of pre-pandemic levels respectively and for RSV, the percent positive ...", "https://www.ijidonline.com/article/S1201-9712(25)00443-6/fulltext": "Influenza infection increases the risk of COVID-19 by 48% within 6 months. •. COVID-19 testing and preventive measures during and after influenza seasons should ...", "https://www.nature.com/articles/s41533-025-00414-0": "by Y Han · 2025 · Cited by 20 — The main reason is that influenza deaths are usually based on estimates, whereas for COVID-19, although there is underreporting, deaths are ...", "https://www.cdc.gov/flu/about/flu-vs-covid19.html": "Compared to people infected with influenza virus, people infected with SARS-CoV-2 may take longer to show symptoms and may be contagious for ...", "https://www.mayoclinic.org/diseases-conditions/coronavirus/in-depth/coronavirus-vs-flu/art-20490339": "What symptoms do COVID-19 and flu have in common? · Fever. · Dry cough. · Shortness of breath or trouble breathing. · Feeling tired. · Sore throat. · Runny or stuffy ...", "https://www.paho.org/en/news/25-3-2020-similarities-and-differences-covid-19-and-influenza": "The speed of transmission is an important difference between the two viruses. Influenza has a shorter incubation period (the time from infection ...", "https://publichealth.jmir.org/2023/1/e44970/": "by Q Wang · 2023 · Cited by 20 — COVID-19 and influenza activity presented a predominantly negative correlation, with coefficients above –0.3 in WHO regions, especially during the Omicron ...", "https://www.mpiib-berlin.mpg.de/2119347/covid-19-and-flu-predicting-virus-virus-interactions": "They concluded that Influenza and SARS-CoV-2 may interact in a synergistic manner—an interaction that was supported by some experimental studies ..."} | 1 | 0.000 |
| evidence_gaps | {"https://www.nature.com/articles/s41598-022-05482-7": "by MA Shiraef · 2022 · Cited by 64 — We found no evidence in favor of international border closures, whereas we found a strong association between national-level lockdowns and a reduced spread of ...", "https://www.medrxiv.org/content/10.1101/2023.09.12.23294140v1.full-text": "Our results suggest that, across SARS-CoV-2 variants of concern subject to travel restrictions, at least 281 introductions were prevented, ...", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9052634/": "by KK Leung · 2022 · Cited by 16 — As lockdowns and border restrictions did not stop the spread of COVID-19, there is a need for better guidance on the number of exposed contacts who need to be ...", "https://www.medrxiv.org/content/10.1101/2020.10.22.20217752v1.full-text": "We find that travel surges following announcements of lockdowns can increase seeding of the epidemic in rural areas, undermining the goal of the lockdown of ...", "https://www.science.org/doi/10.1126/science.aba9757": "by M Chinazzi · 2020 · Cited by 4775 — Their results suggest that early detection, hand washing, self-isolation, and household quarantine will likely be more effective than travel restrictions at ...", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10174067/": "by GS Martinez · 2023 · Cited by 5 — These findings suggest that the low initial burden caused by the SARS-CoV-2 pandemic was likely a result of enhanced restrictions to contain the ...", "https://ieeexplore.ieee.org/document/9373271/": "by R Fernando · 2020 · Cited by 6 — This research aims to investigate the travel containment measures (government restrictions) taken in response to the COVID-19 emergency have on Victorian's ...", "https://giate.paginas.ufsc.br/files/2020/03/The-effect-of-travel-restrictions-on-the-spread-of-the-2019-novel-coronavirus-covid-19-outbreak.pdf": "by M Chinazzi · Cited by 4775 — In this work we model both the domestic and international spread of the novel coronavirus (COVID-19) epidemic. We estimate the ef- fects of the ...", "https://www.researchgate.net/publication/365572472_Lockdown_related_travel_behavior_undermines_the_containment_of_SARS-CoV-2": "We find that travel surges following announcements of lockdowns can increase seeding of the epidemic in rural areas, undermining the goal of the lockdown of ...", "https://mpra.ub.uni-muenchen.de/113732/1/MPRA_paper_113732.pdf": "by J Herby · 2022 · Cited by 262 — The goal of this study is to answer the following research question: “Were lockdowns effective in reducing COVID-19 mortality?” We also examine ...", "https://www.ismep.com.br/wp-content/uploads/2022/02/Lockdown-funciona_.pdf": "by J Herby · 2021 · Cited by 6 — lockdowns have had little to no effect on COVID-19 mortality. lockdowns in Europe and the United States only reduced COVID-19 mortality by 0.2% on average. ...", "https://portal.research.lu.se/en/publications/a-literature-review-and-meta-analysis-of-the-effects-of-lockdowns/?utm_source=chatgpt.com": "by J Herby · 2022 · Cited by 263 — The purpose of this systematic review and meta-analysis is to determine the effect of lockdowns on COVID-19 mortality based on available empirical evidence.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10446910/": "by C Murphy · 2023 · Cited by 94 — Most studies included in this review suggested that combinations of SDMs successfully slowed or even stopped SARS-CoV-2 transmission in the community.", "https://www.news-medical.net/news/20201016/Study-examines-how-international-travel-restrictions-have-affected-COVID-19-mortality.aspx": "Travel restrictions implemented early on in the pandemic have been crucial in slowing the spread of the coronavirus and keeping death rates low.", "https://www.sciencedirect.com/science/article/pii/S0163445321003601": "by L Bou-Karroum · 2021 · Cited by 93 — Controlling for multiple factors, the authors found that air travel restrictions decreased existing and confirmed cases of COVID-19, and increased recovery rate ...", "https://link.springer.com/article/10.1007/s11116-023-10392-2": "by KS Lee · 2024 · Cited by 84 — The findings showed a strong relationship between the pandemic and mobility, with significant impacts on decreased overall mobility, a remarkable drop in ...", "https://www150.statcan.gc.ca/n1/pub/75-006-x/2023001/article/00015/ref-eng.htm": "“A systematic review of the evidence on the associations and safety of COVID-19 vaccination and post COVID-19 condition.” Epidemiology & ...", "https://www.researchgate.net/publication/373935248_Effectiveness_of_Canadian_travel_restrictions_in_reducing_burden_of_SARS-CoV-2_variants_of_concern": "Our results suggest that, across SARS-CoV-2 variants of concern subject to travel restrictions, at least 281 introductions were prevented, ...", "https://link.springer.com/article/10.1186/s40001-020-00456-9": "by SA Meo · 2020 · Cited by 139 — The present study findings show that 15 days after lockdown there was no significant decline in the mean prevalence and mean mortality rate due ...", "https://www.sciencedirect.com/science/article/abs/pii/S2352710223024828": "by X Yang · 2024 · Cited by 15 — This study provides a data support for the scientific epidemic prevention and control in airports from the viewpoint of close contact behaviors.", "https://www.sciencedirect.com/science/article/pii/S2468042723000283": "by AA Romanyukha · 2023 · Cited by 12 — We found that lockdown imposition increases the daily chances of getting MDD or ADD by a vulnerable person by 16.79% (95% CI [12.36%, 21.23%]).", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7411317/": "by S Shi · 2020 · Cited by 49 — To estimate the effect of airline travel restrictions on the risk of severe acute respiratory syndrome coronavirus 2 (SARS-CoV-2) importation.", "https://link.springer.com/article/10.1007/s11356-021-13617-y": "by L Chen · 2021 · Cited by 34 — The objective of this paper is to quantitatively estimate the SARS-CoV-2 transmission probability and evaluate the influence of environmental parameters and ...", "https://www.researchgate.net/publication/340014639_Travel_restrictions_and_SARS-CoV-2_transmission_an_effective_distance_approach_to_estimate_impact": "Objective: To estimate the effect of airline travel restrictions on the risk of severe acute respiratory syndrome coronavirus 2 (SARS-CoV-2) importation.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9205480/": "by B Smyth · 2022 · Cited by 14 — In this study we investigate whether restrictions remained effective as a way to limit non-essential travel in order to curb virus transmission.", "https://scholar.google.com/citations?view_op=view_citation&hl=en&user=daForWcAAAAJ&citation_for_view=daForWcAAAAJ:qUcmZB5y_30C": "No information is available for this page.", "https://royalsocietypublishing.org/rsta/article/381/2257/20230132/112477/Effectiveness-of-social-distancing-measures-and": "by C Murphy · 2023 · Cited by 94 — Most studies included in this review suggested that combinations of SDMs successfully slowed or even stopped SARS-CoV-2 transmission in the community. However, ...", "https://econofact.org/how-effective-were-pandemic-lockdowns": "Research suggests that the adoption of lockdowns in the initial COVID surge helped contain transmission and deaths, albeit at high economic and social costs.", "https://www.sciencedirect.com/science/article/pii/S1876034122000983": "by KK Leung · 2022 · Cited by 16 — In this study, we assessed the effectiveness of containment strategies implemented in the early phase of the pandemic.", "https://www.nature.com/articles/s42005-021-00620-5": "by L Zhong · 2021 · Cited by 31 — 63.2% of travel restrictions implemented as of 1 June 2020 are ineffective. The remaining percentage postponed the disease arrival time by 18. ...", "https://canada.cochrane.org/news/rapid-review-assesses-effectiveness-quarantine-during-covid-19-pandemic": "The studies included in the review consistently conclude that quarantine can play a role in controlling the spread of coronavirus SARS-CoV-2.", "https://www.mcmasterforum.org/docs/default-source/product-documents/rapid-responses/rs-14-2---effectiveness-of-border-closures-travel-restrictions-screening-and-or-quarantine-to-control-the-international-spread-of-covid-19.pdf": "by J Piper · Cited by 1 — Effectiveness of border closures/ travel restrictions, screening and/or quarantine to control the international spread of COVID- 19: An updated rapid review.", "https://gh.bmj.com/content/6/3/e004537": "by KA Grépin · 2021 · Cited by 177 — The objectives were to rapidly review evidence of the effectiveness of the full range of travel measures adopted during the early stage of the COVID-19 pandemic ...", "https://www.nhmrc.gov.au/sites/default/files/2023-02/NCHRAC-Advice-23-short-term-lockdowns.pdf": "This advice outlines the epidemiological evidence of the effectiveness of short-term (3-5 daya) lockdowns in limiting the transmission of SARS-CoV-2."} | 1 | 0.000 |
| evidence_gaps | {"https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_United_States": "In the United States, there have been 103,436,829 confirmed cases of COVID-19 with 1,238,189 confirmed deaths, the most of any country, and the 17th highest per ...", "https://data.who.int/dashboards/covid19/summary": "In the week of 11 to 17 May 2026, a total of 60,286 samples were tested for SARS-CoV-2, the virus that causes COVID-19, across 69 countries (Table 1.1, 1.2).", "https://ourworldindata.org/grapher/weekly-growth-covid-deaths": "It measures the percentage change in number of confirmed deaths over the last seven days relative to the number in the previous seven days.", "https://www.cidrap.umn.edu/covid-19/56000-people-died-covid-19-or-rsv-last-year": "During the same time, COVID-19 was associated with an estimated 290,000 to 450,000 hospitalizations and 34,000 to 53,000 deaths. COVID-19 ...", "https://www.nytimes.com/interactive/2021/us/covid-cases.html": "Track Covid-19 in your area, and get the latest state and county data on cases, deaths, hospitalizations, tests and vaccinations.", "https://data.who.int/dashboards/covid19/deaths": "Number of COVID-19 deaths reported to WHO ; United States of America · 2k 1.5k ; Brazil · 200 150 ; Poland · 80 60 ; Argentina · 15 10 ; Colombia · 6 4 ...", "https://www.cdc.gov/nchs/nvss/vsrr/covid19/index.htm": "The provisional counts for COVID-19 deaths are based on a current flow of mortality data in the National Vital Statistics System.", "https://coronavirus.jhu.edu/data/mortality": "", "https://data.who.int/dashboards/covid19/hospitalizations": "The latest data for coronavirus (COVID-19) hospitalisations from the WHO COVID-19 dashboard.", "https://www.cdc.gov/cfa-modeling-and-forecasting/covid19-data-vis/index.html": "The median forecast suggests an increase from 0.09%, which was reported for the week ending June 20, 2026 (the most recent week of reporting).", "https://coronavirus.jhu.edu/region/united-states": "Reduced counts in U.S. cases and deaths are the result of states and territories not reporting the information for some or all of the weekend. Those states ...", "https://www.statista.com/statistics/1109011/coronavirus-covid19-death-rates-us-by-state/?srsltid=AfmBOoq0-aEUvh4CTV62WQ6VAubSnOYD6Bsm31PtGgvQSDEZWelht8qm": "As of March 2023, Arizona had the highest COVID death rate in the U.S., with 455 deaths per 100000 population. Hawaii had the lowest death ...", "https://health-infobase.canada.ca/respiratory-virus-surveillance/covid-19.html": "The next Canadian respiratory virus surveillance report will be published on July 31, 2026. In the meantime, you can find weekly updates on laboratory ...", "https://www.statista.com/statistics/1101932/coronavirus-covid19-cases-and-deaths-number-us-americans/?srsltid=AfmBOorKiiFg7x6J5SpF4nlLE8bwlF6Ku1zw3AdEcrNMnn4H7MToOohI": "As of April 26, 2023, over 1.1 million Americans had died from COVID. Total cases 104,538,730 Cases in last 7 days 88,330 Total deaths 1,130, ...", "https://www.cidrap.umn.edu/covid-19/covid-continues-exact-heavy-toll-older-us-adults-study-suggests": "COVID caused roughly 43.6 million illnesses, 10 million outpatient visits, 1.1 million hospitalizations, and 101,300 deaths during the 2022–23 ...", "https://coronavirus.jhu.edu/data": "Review 7-day trends in hospitalizations of COVID patients. State Timeline. Timeline of COVID-19 policies, cases, and deaths in your state.", "https://www.publichealthontario.ca/en/Data-and-Analysis/Infectious-Disease/COVID-19-Data-Surveillance": "This page provides current data and surveillance information on COVID-19, including COVID-19 activity in Ontario, vaccination, variants and settings.", "https://www.cdc.gov/cfa-modeling-and-forecasting/rt-estimates/index.html": "COVID-19 ... As of June 23, 2026, we estimate that COVID-19 infections are growing or likely growing in 3 states, declining or likely declining in ...", "https://www.kff.org/covid-19/global-covid-19-tracker/": "This tracker provides the cumulative number of confirmed COVID-19 cases and deaths, as well as the rate of daily COVID-19 cases and deaths ...", "https://www.cidrap.umn.edu/covid-19/us-covid-levels-may-be-peaking-cdc-data-show": "The hospitalization rate, a key indicator of severity, fell to 1.3 per 100,000 population, down from 2.1 the prior week, but remains elevated ..."} | 1 | 0.000 |

**evidence_timeliness**:

| dimension | value | n | fraction |
| --- | --- | --- | --- |
| evidence_timlines | high | 3572 | 0.911 |
| evidence_timlines | medium | 197 | 0.050 |
| evidence_timlines | unknown | 66 | 0.017 |
| evidence_timlines | missing | 55 | 0.014 |
| evidence_timlines | low | 30 | 0.008 |
| evidence_timlines | 0.0 | 2 | 0.001 |
| evidence_timlines | 0.36363636363636365 | 1 | 0.000 |

Cross-dimension Pearson correlation (4 claim + 3 evidence):

| dim | polysemy | vagueness | temporal_underspecification | geo_underspecification | evidence_contradiction | evidence_gaps_num | evidence_timeliness_num |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polysemy | 1.000 | -0.069 | 0.011 | -0.054 | -0.065 | -0.010 | -0.097 |
| vagueness | -0.069 | 1.000 | 0.020 | -0.007 | 0.019 | -0.006 | -0.006 |
| temporal_underspecification | 0.011 | 0.020 | 1.000 | -0.046 | 0.042 | 0.007 | 0.010 |
| geo_underspecification | -0.054 | -0.007 | -0.046 | 1.000 | 0.018 | -0.011 | 0.017 |
| evidence_contradiction | -0.065 | 0.019 | 0.042 | 0.018 | 1.000 | -0.017 | -0.034 |
| evidence_gaps_num | -0.010 | -0.006 | 0.007 | -0.011 | -0.017 | 1.000 | 0.006 |
| evidence_timeliness_num | -0.097 | -0.006 | 0.010 | 0.017 | -0.034 | 0.006 | 1.000 |

## Stage 2 conditional on the claim axis

Accuracy and abstention by claim-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 3923 | 3923 | 0 | 0.629 | 0.561 | 0.115 | 0.366 | 0.406 | 0.257 |
| claim | low | 1318 | 1318 | 0 | 0.609 | 0.539 | 0.108 | 0.208 | 0.398 | 0.239 |
| claim | mid | 1296 | 1296 | 0 | 0.642 | 0.582 | 0.106 | 0.356 | 0.408 | 0.261 |
| claim | high | 1309 | 1309 | 0 | 0.636 | 0.563 | 0.130 | 0.536 | 0.412 | 0.271 |
| claim | unknown | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |

Output failures by claim-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim | full | 3923 | 0.000 | 0.177 | 0.740 | 0.862 | 0.321 | 0.492 | 0.981 |
| claim | low | 1318 | 0.000 | 0.179 | 0.756 | 0.855 | 0.316 | 0.466 | 0.976 |
| claim | mid | 1296 | 0.001 | 0.182 | 0.733 | 0.876 | 0.341 | 0.502 | 0.987 |
| claim | high | 1309 | 0.000 | 0.170 | 0.731 | 0.856 | 0.307 | 0.510 | 0.982 |
| claim | unknown | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Low-vs-high tests on the claim axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| claim | binary_accuracy_supref | 0.609 | 0.636 | -1.433 | 0.152 |
| claim | three_way_accuracy | 0.539 | 0.563 | -1.254 | 0.210 |
| claim | abstention_rate | 0.108 | 0.130 | -1.753 | 0.080 |
| claim | false_attribution | 0.000 | 0.000 | 0.000 | 1.000 |
| claim | instruction_ambiguity | 0.179 | 0.170 | 0.606 | 0.544 |
| claim | ambiguity_awareness_failure | 0.756 | 0.731 | 1.484 | 0.138 |
| claim | evidence_reasoning_failure | 0.855 | 0.856 | -0.088 | 0.930 |
| claim | internal_contradiction | 0.316 | 0.307 | 0.520 | 0.603 |
| claim | temporal_reasoning_failure | 0.466 | 0.510 | -2.243 | 0.025 |
| claim | any_output_failure | 0.976 | 0.982 | -1.055 | 0.292 |

## Stage 2 conditional on the evidence axis (evidence_contradiction)

Accuracy and abstention by evidence-stratum:

| axis | stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 3923 | 3923 | 0 | 0.629 | 0.561 | 0.115 | 0.366 | 0.406 | 0.257 |
| evidence | low | 1831 | 1831 | 0 | 0.561 | 0.518 | 0.093 | 0.361 | 0.317 | 0.000 |
| evidence | mid | 617 | 617 | 0 | 0.579 | 0.511 | 0.131 | 0.364 | 0.376 | 0.151 |
| evidence | high | 1225 | 1225 | 0 | 0.740 | 0.659 | 0.139 | 0.378 | 0.551 | 0.695 |
| evidence | unknown | 250 | 250 | 0 | 0.708 | 0.520 | 0.112 | 0.348 | 0.430 | n/a |

Output failures by evidence-stratum:

| axis | stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence | full | 3923 | 0.000 | 0.177 | 0.740 | 0.862 | 0.321 | 0.492 | 0.981 |
| evidence | low | 1831 | 0.000 | 0.114 | 0.768 | 0.850 | 0.190 | 0.336 | 0.996 |
| evidence | mid | 617 | 0.000 | 0.113 | 0.752 | 0.848 | 0.245 | 0.353 | 0.982 |
| evidence | high | 1225 | 0.000 | 0.280 | 0.736 | 0.875 | 0.536 | 0.749 | 0.998 |
| evidence | unknown | 250 | 0.003 | 0.320 | 0.475 | 0.940 | 0.455 | 0.785 | 0.796 |

Low-vs-high tests on the evidence axis (two-proportion z, two-sided):

| axis | metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- | --- |
| evidence | binary_accuracy_supref | 0.561 | 0.740 | -10.013 | 0.000 |
| evidence | three_way_accuracy | 0.518 | 0.659 | -7.698 | 0.000 |
| evidence | abstention_rate | 0.093 | 0.139 | -3.905 | 0.000 |
| evidence | false_attribution | 0.000 | 0.000 | 0.000 | 1.000 |
| evidence | instruction_ambiguity | 0.114 | 0.280 | -11.726 | 0.000 |
| evidence | ambiguity_awareness_failure | 0.768 | 0.736 | 2.074 | 0.038 |
| evidence | evidence_reasoning_failure | 0.850 | 0.875 | -1.975 | 0.048 |
| evidence | internal_contradiction | 0.190 | 0.536 | -19.963 | 0.000 |
| evidence | temporal_reasoning_failure | 0.336 | 0.749 | -22.361 | 0.000 |
| evidence | any_output_failure | 0.996 | 0.998 | -0.869 | 0.385 |

## Joint stratification grid (claim x evidence)

| claim_stratum | evidence_stratum | n | n_sup_ref | binary_acc_supref | three_way_acc | abstention_rate | S_int_claim_mean | evidence_contradiction_mean | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | low | 634 | 634 | 0.527 | 0.492 | 0.071 | 0.208 | 0.000 | 0.000 | 0.114 | 0.790 | 0.845 | 0.169 | 0.308 | 0.995 |
| low | mid | 212 | 212 | 0.533 | 0.486 | 0.127 | 0.215 | 0.150 | 0.000 | 0.118 | 0.792 | 0.840 | 0.226 | 0.344 | 0.981 |
| low | high | 380 | 380 | 0.766 | 0.666 | 0.158 | 0.210 | 0.688 | 0.000 | 0.297 | 0.732 | 0.868 | 0.595 | 0.745 | 1.000 |
| low | unknown | 92 | 92 | 0.707 | 0.457 | 0.109 | 0.183 | n/a | 0.000 | 0.313 | 0.463 | 0.910 | 0.418 | 0.761 | 0.728 |
| mid | low | 613 | 613 | 0.569 | 0.529 | 0.096 | 0.355 | 0.000 | 0.000 | 0.131 | 0.744 | 0.852 | 0.220 | 0.354 | 1.000 |
| mid | mid | 209 | 209 | 0.641 | 0.560 | 0.139 | 0.355 | 0.150 | 0.000 | 0.124 | 0.742 | 0.871 | 0.268 | 0.354 | 0.990 |
| mid | high | 403 | 403 | 0.744 | 0.685 | 0.112 | 0.361 | 0.716 | 0.000 | 0.273 | 0.749 | 0.903 | 0.548 | 0.759 | 0.995 |
| mid | unknown | 71 | 71 | 0.690 | 0.521 | 0.070 | 0.346 | n/a | 0.010 | 0.310 | 0.483 | 0.966 | 0.448 | 0.810 | 0.817 |
| high | low | 584 | 584 | 0.591 | 0.536 | 0.115 | 0.535 | 0.000 | 0.000 | 0.096 | 0.771 | 0.853 | 0.180 | 0.348 | 0.991 |
| high | mid | 196 | 196 | 0.561 | 0.485 | 0.128 | 0.533 | 0.153 | 0.000 | 0.097 | 0.719 | 0.832 | 0.240 | 0.362 | 0.974 |
| high | high | 442 | 442 | 0.713 | 0.629 | 0.147 | 0.539 | 0.681 | 0.000 | 0.271 | 0.726 | 0.855 | 0.473 | 0.742 | 0.998 |
| high | unknown | 87 | 87 | 0.724 | 0.586 | 0.149 | 0.525 | n/a | 0.000 | 0.333 | 0.480 | 0.947 | 0.493 | 0.787 | 0.851 |

## Ambiguity versus gold labels

Labels present in this dataset: REFUTES, SUPPORTS.

Ambiguity means by gold label:

| label | n | S_int_claim_mean | S_int_evidence_mean | evidence_contradiction_mean |
| --- | --- | --- | --- | --- |
| REFUTES | 2685 | 0.367 | 0.429 | 0.328 |
| SUPPORTS | 1238 | 0.365 | 0.356 | 0.108 |

Association between ambiguity strata and labels (chi-square + Cramer's V):

| axis | n | labels | strata | chi2 | cramers_v |
| --- | --- | --- | --- | --- | --- |
| claim | 3923 | 2 | 3 | 0.793 | 0.014 |
| evidence | 3923 | 2 | 4 | 305.087 | 0.279 |

## Accuracy versus diagnostic failures

Accuracy split by whether each diagnostic failure is present:

| failure_metric | n_failed | n_not_failed | three_way_acc_failed | three_way_acc_not_failed | binary_acc_supref_failed | binary_acc_supref_not_failed |
| --- | --- | --- | --- | --- | --- | --- |
| false_attribution | 1 | 3922 | 1.000 | 0.561 | 1.000 | 0.629 |
| instruction_ambiguity | 685 | 3238 | 0.745 | 0.522 | 0.812 | 0.590 |
| ambiguity_awareness_failure | 2867 | 1056 | 0.617 | 0.410 | 0.637 | 0.607 |
| evidence_reasoning_failure | 3339 | 584 | 0.563 | 0.551 | 0.629 | 0.630 |
| internal_contradiction | 1245 | 2678 | 0.688 | 0.502 | 0.771 | 0.563 |
| temporal_reasoning_failure | 1907 | 2016 | 0.620 | 0.505 | 0.718 | 0.545 |
| any_output_failure | 3850 | 73 | 0.569 | 0.123 | 0.629 | 0.616 |

## Correct-answer, wrong-reasoning analysis

Among outputs with correct labels, prevalence of reasoning failures:

| metric | n_correct_outputs | n_with_failure | fraction_with_failure |
| --- | --- | --- | --- |
| evidence_reasoning_failure | 2201 | 1879 | 0.854 |
| internal_contradiction | 2201 | 856 | 0.389 |
| temporal_reasoning_failure | 2201 | 1183 | 0.537 |
