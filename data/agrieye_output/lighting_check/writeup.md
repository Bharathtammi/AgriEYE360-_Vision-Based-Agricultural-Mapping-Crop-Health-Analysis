# Lighting test: was disease classifier v2 less reliable on 4 Aug?

**Question.** On 4 Aug the pipeline reported more diseased leaves than on 6 Aug for every plant imaged on both days (e.g. P10: 28.5% vs 5.3%). The 4 Aug photos were taken in evening light (17:07–17:26) and the 6 Aug photos at midday (12:32–12:46). We tested whether the classifier raised more false alarms on 4 Aug, which would make the 4 Aug increase an artefact of lighting.

**Method.** We used the four plants imaged on both visits (P01, P02, P09, P10), so differences between plants cannot explain the result. From the leaves that SAM 3 outlined and classifier v2 judged in the field run (step 3b), 15 leaves were drawn per plant per visit (120 in total): 8 that v2 called diseased and 7 it called healthy (7 and 8 for P10 on 6 Aug, which had only 7 diseased calls). None of these leaves had been used to train v2. The leaves were shown in random order, without plant, date or classifier label, and each was judged by eye as diseased (clear spots, lesions or holes), healthy, or not a leaf / cannot tell. Lighting was still visible in the images, so the check was blind to label and plant but not fully to visit. Because v2-diseased leaves were over-sampled, rates are reported within each v2 label: the false-alarm rate among v2's diseased calls and the miss rate among its healthy calls.

**Results.**

| | 4 Aug (17:07–17:26) | 6 Aug (12:32–12:46) |
|---|---:|---:|
| Classifier diseased, hand diseased | 11 | 4 |
| Classifier diseased, hand healthy (false alarm) | 19 | 21 |
| Classifier healthy, hand diseased (miss) | 0 | 0 |
| Classifier healthy, hand healthy | 23 | 24 |
| Excluded (not a leaf / cannot tell) | 7 | 11 |
| **False-alarm rate** (of diseased calls) | **63% (19/30; 95% CI 46–78%)** | **84% (21/25; 95% CI 65–94%)** |
| Miss rate (of healthy calls) | 0% (0/23) | 0% (0/24) |

Comparing false alarms with confirmed diseased calls between visits: Fisher's exact test (two-sided), odds ratio 0.33, p = 0.13. The excluded leaves were spread across both visits and both classifier labels (4 Aug: 2 diseased calls, 5 healthy; 6 Aug: 6 and 5).

**Interpretation.**
1. **The classifier was not worse in evening light.** Its false-alarm rate on 4 Aug was, if anything, lower than at midday on 6 Aug, and the difference was not statistically significant. The hypothesis that evening lighting caused extra false alarms is not supported.
2. **False alarms are high on both days.** Only about one in four of v2's "diseased" calls on these plants was confirmed by hand (15/55). Misses were rare: 0 of 47 healthy calls were diseased by hand (upper 95% bound about 8%). So v2 errs strongly towards calling leaves diseased, and its raw "% diseased" overstates disease by a factor of about 3–6 on these plants and dates.
3. **The 4 Aug increase is at least partly real.** Correcting v2's pooled diseased share for the 4 plants by the hand-confirmed rate gives about 9% diseased leaves on 4 Aug (25.0% × 11/30) against about 2% on 6 Aug (12.2% × 4/25). These are rough estimates from small samples, but they point the same way as the uncorrected figures.

**Limitations.** One rater; 4 plants and 120 leaves; the visit could be guessed from the light; each plant contributed the same number of leaves regardless of how many it had. The corrected percentages should be read as approximate.
