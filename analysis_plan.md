# Analysis plan and every later change

The rules were written on 2026-12-25, before the analyses ran, and later changes are dated below. The original sits in the author's private notes, so the dates can't be verified from this repository. This copy differs only in removed private links, small wording changes that follow from that, and the last section, which was copied from the rules of the author's separate rescoring project. `reanalysis/` below means that project; the parts used here are in `rescoring/` and `data/`.

Question: if a different trained person had scored a sleep study, would its conclusion be the same? Public data only.

## Known before this was written
- Total sleep per scorer in Dreem and Wearanize+, stage minutes per scorer in both, and that Dreem healthy scorer 4 is an outlier.
- Results of the open studies under their released human scores and under three algorithms (`reanalysis/`), except the mobile lab and ageing studies.
- Not known: any split-group result, any group comparison by scorer, any result of the scorer swap on the open studies, and everything in PSG-IPA.

## Data
- **Dreem:** DOD-H, 25 healthy nights, and DOD-O, 55 apnea nights, each scored by 5 people. Never pooled, because scorer numbers may not mean the same person in both.
- **Wearanize+:** 96 nights, 2 scorers.
- **PSG-IPA:** 5 nights, 12 scorers from one clinic. Descriptive only.
- **Open studies with released human scores:** zoster, temazepam, restriction, mobile, ageing. Claims, tests and exclusions as in the last section. The nap study is left out because its claim is about who reached N2 at all, which minutes can't carry. For ageing, a night runs from lights off to 30 minutes after the last human-scored sleep epoch, because the recordings last about 20 hours. No ageing score had been read when this was set.

Measures: total sleep, wake after sleep onset, N1, N2, N3, REM (minutes), sleep efficiency (%), sleep latency (minutes). Only epochs staged by every scorer of a night count. Nights under 4 hours of those are dropped.

## A. How far do human scorers move a study average?
Per dataset and measure: each scorer's mean, the mean absolute difference over all scorer pairs (typical pair), and highest minus lowest scorer (furthest pair). 95% intervals from resampling nights 10,000 times. Dreem healthy is also given without scorer 4.

## B. Can two scorers create a group difference that isn't there?
Split the nights of one dataset into two random halves. Score one half with scorer A and the other with scorer B, for every ordered pair, 500 splits each. Welch t test. The true difference is zero on average, so p < 0.05 should occur in about 5% of splits. The same with one scorer for both halves is the control. Reported per dataset and measure. Group sizes of 50 and 100 are reached by drawing nights with replacement, with separate draws per group, and labelled as projections.

## C. A real comparison scored 25 ways
Apnea against healthy nights in Dreem, for each of the 5 x 5 scorer combinations: difference, Welch p, and how many combinations reach p < 0.05. The two groups differ in more than apnea, so this shows what the scorer does to a comparison and says nothing about apnea.

## D. Which open studies would change under another human scorer?
For each draw (2,000): pick a source dataset (Dreem healthy, Dreem apnea, Wearanize+, equal chance), pick an ordered pair of its scorers, and give every night in the study the change that pair showed on a source night with a similar value: one of the 10 nearest under the first scorer. Values stay at or above zero. Then rerun the study's own test.
- **One new scorer** for the whole study.
- **Two scorers**, one per group or condition: the original keeps the first group, the new one scores the second. Not run for restriction and temazepam as a likely design, but reported for all.

Reported per claim: the 95% range of the effect, the share of draws where the conclusion stays (difference: same direction and p < 0.05, no difference: p >= 0.05), and the share where the direction reverses. A claim is called **sensitive** when its conclusion stays in under 80% of draws, **stable** at 95% or more, **in between** otherwise. Crossing p = 0.05 alone is weak evidence, so the effect range is always given beside it. "No difference" claims are listed apart, because scoring noise makes them look stable.

This is a projection from other scorers on other nights. It isn't a second human scoring of these studies.

Check of the method: apply it to Dreem itself, leaving the tested dataset out as a source, and compare the predicted spread of the group mean with the real spread over the five scorers.

## E. Tracker validations
A swap of scorer moves every tracker's mean sleep bias by the same minutes on the same nights. Published total sleep biases of trackers are compared with the shifts from A. This is arithmetic on published numbers and doesn't show that those studies were scored wrongly.

## Changed on 2026-12-25, after a trial run of D with 150 draws had been seen
A, B, C and PSG-IPA ran as planned. The trial run of D was compared with real rescorings of the same nights by three algorithms, a check that wasn't planned. The spread of the changes from night to night was about right, but the swap treats two nights of one person as unrelated. In the real rescorings the changes were largely shared within a person, so the planned version makes studies with repeated nights look too fragile, by up to a factor of two.

- Studies with repeated nights per person are now reported twice: **independent** changes per night, as planned, and **shared**, one change for all nights of a person. The truth should lie between. A claim is called sensitive or stable only when both agree.
- For within-person studies only "one new scorer" is discussed, because nobody would split the nights of one person over two scorers by condition. All results stay in the file.
- Mobile lab: sleep efficiency and latency are dropped, because lights-off times aren't released. Claims that our simpler test doesn't reproduce don't count, as in the last section.

## Changed on 2026-12-25 after two independent AI reviews, before the new versions ran
One reviewer recalculated A, B, C and PSG-IPA from the raw files and got the same numbers. Both reviews rejected the swap in D, and the trial results behind it are not reported in the paper.

- **D's swap is dropped.** It mostly added noise and shrank every effect towards the average, so it called marginal findings "sensitive" whatever the scorer did. It also failed its own check on Dreem and Wearanize+. In its place: the **tipping point**, the smallest constant scorer difference between the two groups that overturns a reproduced conclusion, set beside the differences real scorers show. If one scorer does both groups, a constant habit cancels, so tipping points only matter when scorer and group are mixed up. No study is called fragile.
- **Real rescorings** of the same studies come from the three algorithms in `reanalysis/`. They aren't human, and are reported as such.
- **B:** the main numbers are the real group sizes. Added: the median pair, the range when each scorer is left out, and a mix of scorers over the groups (90, 75 and 50% of group 1 with one scorer). B follows from A by arithmetic and shows its consequence, it isn't separate evidence. The 50 and 100 per group projections stay in the results file only.
- **C:** adds how many of the 25 comparisons would be significant if scorers had no habits (scorer labels shuffled within nights, 200 times).
- **A:** adds Dreem healthy without two nights that look like failed scorings (095d6e40 by scorer 1, aa160c78 by scorer 4). Dreem latency isn't interpreted, because scorers left different stretches at the ends unscored.
- **Ageing:** the planned window took in naps of the next day in 18 of 153 nights. A night now ends at the first 2 hours without sleep after 3 hours of sleep. For its tipping point, people older than the median form the second group.
- **E:** the trackers are all devices in the two multi-device validations already cited in an earlier draft (Chinoy 2021, Miller 2022). They aren't a systematic sample.

## Added on 2026-12-25 in the evening, after the draft was written
- **Real rescorings** now include the mobile lab, whose program scores were finished after the first draft. Its results had been seen in `reanalysis/` before they were added here. All its claims are in `results/F.csv`.
- **Ageing** gets the same treatment when its program scores are finished. The code was written with 41 of 153 nights scored, and only checked for matching labels, without looking at any result.
- **Ageing, run on 2026-12-26:** all 153 nights, on the night window set above. `reanalysis/` first reported wake rising by 41.5 minutes per ten years. Its window ran to the last sleep of the whole record, so with a nap the next day the waking day in between counted as wake at night (more than 30 minutes in 49 of 153 nights). On the night alone it is 13.1. The N1 result is the same in both windows.
- **G, exploratory, added on 2026-12-26:** the dataset page says the eighth letter of each ageing file name is its human scorer. After seeing the scorers' averages, we tested whether scorer and age are mixed up, and whether the age effects hold with the scorer held constant and within scorer C alone.
- **H, added on 2026-12-26:** a finding that loses p < 0.05 hasn't necessarily changed. For the three claims the paper says didn't hold under the programs, the change in the effect now has a 95% interval from resampling people. It covers zero for the shingles awakenings with all three programs, and for the bus study with one. `reanalysis/` had found the same.
- The supplement of the shingles study was read. It names "experienced sleep technicians" and doesn't say who scored which group.

## Added on 2026-12-27: I, can a study be repaired? Written before it ran
Asked for by the author, to give a remedy and not only a warning. All earlier results were known.
- **Repair:** as in B, group 1 is scored by A and group 2 by B. Now both also score k shared nights, half from each group. The mean A minus B difference on those nights is subtracted from the group difference, and its uncertainty is added: each night's total contribution to the estimate is taken as one value, variances are summed over the four strata (group, shared or not), with Satterthwaite degrees of freedom. k is 6, 10 and 20, and 40 where the groups are large enough. 1,000 splits per ordered pair.
- **False findings:** share of splits with p < 0.05, true difference zero. The repair works if this is 3 to 7%.
- **Cost:** a true difference is planted, sized so that one scorer for everyone would find it about 80% of the time. Reported: how often one scorer and the repair find it.
- **Applied to the shingles study:** if a second person rescored k of its nights and turned out to have the same habit on average, how large must k be for each finding to stay significant? The extra uncertainty is the night-to-night SD of the difference between two scorers (median Dreem pair, and Wearanize+) divided by the square root of k. This treats it as independent of the study's own error.
- **Limit known beforehand:** the repair assumes a habit is the same size in both groups. These data can't test that.

## Added on 2026-12-27 after the results of I were seen: J and the reporting survey, both written before they ran
**J, a repair that doesn't assume equal habits.** I takes its shared nights from both groups, so it is only right if the habit is the same in both. In J the scorer of group 1 rescores k random nights of group 2 only. That estimates what group 1's scorer would have found in group 2, whatever the habit is there. Same measures, splits, planted differences and success rule as I, k as far as 2 nights of group 2 stay unshared.
- **Test with groups that really differ:** each dataset is split at the median of wake after sleep onset (mean of its scorers) into calm and disturbed nights. For every ordered pair and both ways round, the expected error against scorer A doing everything is reported without repair, with I and with J.

**K, how often do papers say who scored what?** Europe PMC, open access research articles first published from 2024-01-01 to 2026-12-26 with polysomnography in the abstract and a word for a comparison (compared, versus, controls, placebo, crossover). Put in random order with a fixed seed and read in that order until 60 are eligible.
- **Eligible:** original study in humans, sleep measures from polysomnography that people scored or that the paper doesn't say were scored automatically, compared between groups or conditions. Not eligible: reviews, protocols, case reports, method papers on scoring or devices, polysomnography used only to diagnose or select people, and papers whose readable text lacks its methods.
- **Recorded per paper, with the sentence it rests on:** whether the number of scorers is stated, whether a reader can tell who scored which group or condition (one scorer for all counts as yes), whether the scorers were blind to group or condition, whether agreement between scorers is reported for this study.
- **Settled while reading:** only sleep time and sleep stages count as sleep measures, not breathing events. A single named or singular scorer ("a trained technician") counts as one person who scored everything. 165 papers were read to reach 60.
- An AI reads the passages about scoring. Unclear cases are recorded as not stated, and a paper that refers to an earlier one for its methods counts as not stated.
- 95% intervals are Wilson intervals. The supplements aren't read, which makes reporting look worse than it is.

## Added on 2026-12-27 after a hostile review of the draft: L, and corrections. Written before the new versions ran, but after the reviewer reported similar numbers
Three AI reviewers attacked the draft. The one on statistics reproduced the tables, found the repair's variance right, and found claims that went too far. Redone:
- **L_coverage, groups that really differ:** B, I and J only use random halves. Now group 1 is drawn from the calmer half of a dataset and group 2 from the more disturbed half (median of wake after sleep onset), and the other way round, 30 people each with replacement, 1,000 draws per ordered pair and direction. Reported: how often the 95% interval holds the true difference scorer A would find, without repair and with 10 and 20 shared nights, as mean and worst pair, also without the two odd healthy nights.
- **L_alternatives:** the obvious alternative is to drop scorer B and test only the nights A scored. Same splits, planted differences and k as J.
- **L_scaling:** the shared nights needed for a 70% chance when one scorer would have 80%, for groups of 50, 100 and 200. By formula, from the spread between people and the spread of the gap between two scorers.
- **L_shingles replaces I_shingles in the paper.** The old one could rescore more nights than one group has, used a formula that didn't fit the repair, and called about a 50% chance enough. Now: A's nights come from the 25 patients only, the added variance is g² (1/k - 1/25), the true gap is zero, and k is the smallest number with an 80% chance that the finding stays significant in the same direction. Lower REM share, which was tested but left out of the text, is included.
- **L_habits:** the typical gap is above zero even without habits. Scorer names are shuffled within nights 2,000 times to give the gap expected from noise.
- **G** adds the slope of human minus programs with age, with the scorer held constant, and the age slope of N1 after removing scorer habits estimated only from people whose two nights had different scorers.
- **Tipping points** use steps of 0.05 instead of 0.25 for percentages and awakenings.
- **Survey, second reader:** a second AI that hadn't seen the first one's answers coded all 165 papers from the full texts. Disagreements were settled by going back to the text. The first reader had missed the methods of several papers, so the number of eligible papers changes. All eligible papers among the 165 are counted.

## Added on 2026-12-27 after rounds 2 and 3 of review, before our own versions ran (the reviewer had reported similar numbers)
- **ipa_repeat:** the 12 PSG-IPA scorers staged the same five nights twice, by hand and later by correcting an automatic scoring, without being told that the nights were the same. Reported: the correlation of their averages between the two passes, and how far one person's average moved against the gap between two people.
- **Weighted repair (in L_alternatives):** instead of the full gap, a share of it is used, the regression slope of A on B over the shared nights. It's adopted only if its false findings stay between 3 and 7% on average at every k. If not, the simple repair stays and the weighted one is only mentioned.
- **Fig. 1** used the night with the median spread in deep sleep, but two nights tie, and the one shown had the largest spread in total sleep of all 55. Now the tie goes to the night closer to the median spread in total sleep.
- **Leaving out scorer B** needs about two thirds of group 2 for the same 70% chance. That row is added to the table of nights.
- **B** ran 1,000 splits instead of the planned 500, and the projection to 50 per half is now in the paper, because the rates at the real sizes made total sleep look safer than it is.
- **Survey:** paper 65 was scored with software and reviewed by an expert. It now counts as not stated. A strict count is added of papers that say outright that one person, or each of several, scored everything.
- The wake and efficiency measures are named more exactly: wake between the first and last sleep epoch, and the share of commonly scored epochs asleep.

**What counts against the idea that scorers matter:** false positive rates near 5% with two scorers, no change of direction in C, tipping points beyond what real scorers show. All are reported, in the abstract too.

## Added on 2026-12-27 in the evening, after AI readability reviews. Mostly about what the paper shows and advises, with one new check
- **Step 5 of the repair advice was wrong for N1.** It said to subtract the gap below two thirds, but `L_alternatives.csv` shows that leaving out scorer B finds more real N1 differences in all six cases tested. The advice now depends on the measure, and says to choose before looking at the results.
- **Table A2 shows seven of the eight measures** instead of three. The largest rates, wake after sleep onset (97%) and sleep efficiency (99%) in Wearanize+, were in `B.csv` but not in the paper. Time to fall asleep stays out because the Dreem recordings don't support it.
- **Left out of the text:** how many shingles patients would need rescoring (`L_shingles.csv`). We have no evidence that this study had two scorers.
- Real comparisons now come before the repair, and the abstract names the single Wearanize+ pair, the simulation, the 11% and the AI readers.
- **New check, asked for by an AI reviewer:** out-of-step nights lower kappa, so the Wearanize+ kappa might be low for that reason. With each night at its best shift, kappa goes from 0.698 to 0.711 and the gap in total sleep stays at 37 minutes (`agreement.csv`). Shifts of up to 10 epochs give 0.712.

## Added on 2026-12-27 late evening: M (a better repair) and N (how likely a scorer change is to overturn a finding). Written before the full runs
Asked for by the author. A quick trial of M had already been seen: at 20 shared nights it was within 2 points of the better of subtracting and leaving out B on all measures, with false findings of 4 to 6%. N had not been run in any form, and no result table of a surveyed paper had been read for it.
- **M, regression repair:** the standard double-sampling regression estimator (Tamhane 1978). Group 2 as A would have scored it is A's mean on the shared nights, plus the slope of A on B times the difference between B's mean on all of group 2 and on the shared nights. The variance includes the slope's own uncertainty, k - 2 degrees of freedom. Compared with subtracting the gap and with leaving out B, on the same random splits: false findings, real differences found, and 95% interval coverage when the groups differ (calm against restless nights), mean and worst pair, with 10, 20 and 40 shared nights. It replaces the subtraction in the paper if at 20 shared nights its mean false rate is 3 to 7% on every measure and it finds within 3 points of the better alternative on every measure. Otherwise the paper keeps the old advice.
- **N, the gap curve:** for each measure, the spread of the gap between two randomly chosen scorers. Variance of the scorers' averages in each dataset, minus what night-to-night noise explains, times two, pooled over Dreem healthy, Dreem apnea and Wearanize+ by scorers minus one (9 degrees of freedom). A t curve with 9 degrees of freedom and mean zero. PSG-IPA (12 scorers, 5 nights) only checks the shape and the size.
- **Applied to the survey:** the papers in which a reader can't tell who scored which group. Every comparison between two groups or conditions that the paper calls significant (p < 0.05), on total sleep, wake after onset, efficiency, N1, N2, N3 or REM in minutes or share, if both averages are given. SE comes from the averages, SDs and group sizes, or from the exact p. Chance of overturning is the chance that a gap from the curve, added to the difference, leaves it no longer significant in the same direction. This is conditional: *if* the groups had different scorers. No paper says so, so papers aren't named as wrong and only counts go in the text.
- **Bands:** under 5% safe, 5 to 25% uncertain, over 25% fragile. Reported by finding and by paper, with the spread halved and with each dataset left out as checks.
- **Fixed after reading the tables and before computing any chance:** SE comes from the exact p or test statistic if given, otherwise from SDs (quartile range / 1.35 for medians) and never larger than the reported p allows. Main tables only, no subgroup tables unless a paper has nothing else, and one between-group table per paper. Overall tests over three or more groups count only where the paper gives the pair that differed. Quality of the inputs is limited: medians are treated like averages, and paired designs rely on the paper's own p.
- **Paper groups, asked for by the author:** who scored is stated; every finding holds (all under 5%); mixed; every finding fragile (all over 25%); no usable finding. For each finding also how it changes: difference no longer significant, or significant in the opposite direction. One more study, a 40-year follow-up (10.1111/jsr.70039), is outside the sample and is shown separately because its two groups are known to have had different scorers.
- **Check of the curve, added after seeing N's first output and before running this check:** in each dataset, random splits with a planted difference (2.8 standard errors, as in part G) are tested with one scorer for both groups. For those that come out significant, group 2 is switched to another scorer and we count how often significance in the same direction is really lost. The prediction for the same splits comes from a curve built without that dataset. Reported whether or not they match.
- **Changed after an outside AI check of every finding and an AI review of the paper (results of N were known):** two rows from a questionnaire removed, one misprinted share removed, two subgroup rows replaced by whole-sample results, and overlooked findings added, also when a paper gives only the difference with its interval. Findings in which the smaller average is below the typical gap of that measure are left out of the counts, because a gap in minutes means nothing when there is hardly any of that sleep. Findings are split by design: separately recruited groups, one sample split up, or the same or randomised people. Paper groups are now: no finding over 25%, some, every one. Where only a p limit is given, the chance is an upper estimate, and the average without those rows is reported. For the 40-year study, a second calculation assumes that two scorers per round shared the nights equally.

## Rules for the open studies

**Finding a study.** Free download with no access request, human sleep EEG or released sleep scores, and a finding that is computed from sleep stages and can be recomputed from the released files.

**Reproduce first.** The claim is run with the released human scores. If direction or significance doesn't match, it doesn't count for or against.

| Study | Claims tested | Test |
|:--|:--|:--|
| zoster (shingles) | Patients have more wake after sleep onset, less REM in minutes and as a share, lower efficiency, more awakenings, and no difference in total sleep | Linear model with age and sex |
| mobile (bus) | Smaller share of N3 in the bus, no difference in total sleep, wake after sleep onset or the shares of N1, N2 and REM | Each person's mean over two nights per lab. Paired t test when Shapiro-Wilk on the differences gives p >= 0.05, otherwise Wilcoxon. The published study used a mixed model |
| temazepam | Effect of the drug against placebo on each measure, direction taken from the released scores | Wilcoxon signed-rank |
| restriction | Sleep restriction against normal sleep on each measure, direction taken from the released scores | Wilcoxon signed-rank on each person's mean difference |
| ageing | N3, REM and efficiency fall with age, wake after sleep onset and N1 rise. Textbook effects, not one paper's conclusion | Slope on age, one mean per person |

**Definitions.** Wake after sleep onset is wake between the first and last sleep epoch. Efficiency is total sleep divided by all staged epochs. Awakenings are runs of wake between the first and last sleep epoch. Tests are two-sided. There is no correction for multiple tests, and all results are reported.

**Exclusions.** In zoster, people whose scores and recording differ by more than 2 epochs are left out. C3-M2 replaces C4-M1 when C4-M1 sits at the recorder's limit in over 5% of the night and C3-M2 less so.
