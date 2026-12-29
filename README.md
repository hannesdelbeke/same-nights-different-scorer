# Who scored which group?

Code, stage labels and results for the paper "Who Scored Which Group? An Often Unreported Detail That Can Create False Findings in Sleep Studies" by Hannes Delbeke.

Most numbers in a sleep study are counted from labels that a trained person gave to 30-second pieces of the night, and every person has habits. If one person scores the patients and another the healthy group, a difference between the scorers can look like a difference between the groups. When we gave two random halves of the same group their own scorer, a false difference in deep sleep appeared in 13% of the tries in healthy adults and 43% in people with sleep apnea, averaged over pairs of scorers. Normal is 5%. The same healthy people also did or didn't differ significantly from published normal values, depending on who had scored them. In 72 recent papers, 26% let a reader tell who scored which group.

**Never give each group its own scorer, and always say who scored which group.**

![How often two random halves of the same group differed "significantly" when a different person had scored each half](figures/false_findings.png)

## Repair your own study

If your groups already had different scorers, the best fix is to let one person score every night again from the unscored recordings, in mixed order. If that's too much work, let one person rescore random nights of each group, at least 20 per group, without knowing the group. For deep sleep it takes far more to keep most real findings: 57 to 77 of every 100 nights. The supplement of the paper has the table and the steps. Then run:

```
python scripts/repair.py table.csv
```

The table has one row per night (one night per person) for one sleep measure, with the columns `group` (1 or 2), `original` (the first score) and `referee` (the new score, empty where there is none). The script estimates what the referee would have found in everyone, and adds the uncertainty to the test (the regression estimator for double sampling). It has been tested on scores where the answer was known, and on no published study yet.

Decide to use it before looking at the results.

## Rebuild every number

You need Python 3.12. The download is under 15 MB, with no brain recordings, and the whole run takes a few minutes.

```
python -m venv env && . env/bin/activate      # Windows: env\Scripts\activate
pip install -r requirements.txt
python scripts/get_scores.py                  # public score files, into ~/data or $SCORER_DATA
python scripts/human_scorers.py               # every part into results/, takes a few minutes
python scripts/figures.py                     # into figures/, uses the Liberation Sans font if installed
python survey/count.py
python scripts/independent_check.py ~/data    # main results again, with code that a separate AI wrote from the text alone
```

On 2026-12-29 this gave the same result files and figures, byte for byte, from freshly downloaded scores on Linux.

Tables and figures with an S are in the supplement.

| File in `results/` | In the paper |
|:--|:--|
| `A`, `L_habits`, `ipa`, `ipa_repeat` | Table S1, Fig. S1, section S2 |
| `B` | Fig. 2, Table S2 |
| `V` | Fig. 3, Table S8, healthy people against published normal values |
| `C`, `C_all_25` | Fig. S4 |
| `K` | Table 1, counted from `survey/sample.csv` |
| `agreement` | kappa, one-sided disagreement, and the shift in Wearanize+ |
| `M`, `P`, `Q`, `R` and their variants | the repair: Tables S3 to S5 and S7, Figs. S2 and S3 |
| `U` and its variants | the cost of the repair: Table S6, and the estimates for 50 nights per half |
| `D`, `F`, `G`, `H` | real comparisons: Tables S10 and S11, the ageing nights |
| `N` and its variants, `O` | how easily published findings could change: Fig. S5, Table S12 |
| `J`, `L` and their variants | an earlier, simpler repair. A few numbers in the supplement still come from here |

## Reporting survey in `survey/`

`sample.csv` lists the 165 papers in the order they were drawn, whether each was eligible, what it reports, and the sentence behind that. Two AI readers coded them separately (`first_reader.csv`, `second_reader.csv`), and no person has checked it. A fourth AI reading, asked to prove the answers wrong, changed none. `fetch.py` made the draw. The database keeps growing, so a new draw will differ.

## Stage labels in `data/`

One row per 30-second piece: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM, -1 not scored. `human` holds the released human score, `yasa`, `usleep` and `gssc` are the three programs. `rescoring/score.py` made these files from the raw recordings. To repeat that, which takes many hours and a large download:

```
pip install -r rescoring/requirements.txt
python rescoring/score.py zoster              # then temazepam, mobile and ageing
python rescoring/score.py merge
```

## Sources and licences

The code is under the [MIT licence](LICENSE). The files in `data/` are derived from the recordings below and keep the terms of their source. Please cite the original studies when you use them.

| Name here | Source | Licence | Included here |
|:--|:--|:--|:--|
| `zoster` | Li et al. 2026, [OpenNeuro ds007181](https://openneuro.org/datasets/ds007181) | CC0 | stage labels |
| `mobile` | Suzuki et al. 2025, [Zenodo 12742345](https://doi.org/10.5281/zenodo.12742345) | CC BY 4.0 | stage labels, recoded, program scores added |
| `temazepam`, `ageing` | Kemp et al. 2000 and Mourtazaev et al. 1995, [Sleep-EDF Expanded 1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/) | ODC-By 1.0 | stage labels, recoded, program scores added |
| restriction | Chen et al. 2026, [OSF mekxu](https://osf.io/mekxu/) | none stated | results only, the script downloads the scores |
| Dreem | Guillot et al. 2020, [score files](https://github.com/Dreem-Organization/dreem-learning-evaluation) | MIT (repository) | results only |
| Wearanize+ | Sikder et al. 2026, [score files](https://github.com/Niloy333/Wearanize_plus) | MIT (repository) | results only |
| ISRUC-Sleep | Khalighi et al. 2016, [cohort I](https://sleeptight.isr.uc.pt) | see the source | results only, the script downloads the scores |
| PSG-IPA | Alvarez-Estevez 2026, [PhysioNet](https://physionet.org/content/psg-ipa/1.0.0/) | CC BY 4.0 | results only |

The programs are YASA 0.8.1 (BSD-3), U-Sleep through NIDRA 0.2.4 (MIT) and GSSC 0.0.9 (AGPL-3.0). They are installed separately and aren't part of this repository.

## How this was made

Analysis code was written with an AI coding assistant (Claude Code, Anthropic) under the author's direction, and the AI read the papers of the survey. A separate AI recalculated the main numbers with its own code (`scripts/independent_check.py`). No person has independently checked the analysis yet, so if you find a mistake, please open an issue.

`findings.csv` lists the significant sleep differences in the papers where a reader can't tell who scored which group. The chances in `results/N.csv` apply only if a study's groups had different scorers. No paper in the survey says so, so they don't show that a finding is wrong. AI took the values from the papers and a second AI reader checked them, but no person has.
