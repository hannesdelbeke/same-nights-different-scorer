# Same nights, different scorer

Code, stage labels and results for the paper "Same Nights, Different Scorer: How Much the Person Scoring Sleep Can Change a Study's Result, and How to Repair It" by Hannes Delbeke.

Most numbers in a sleep study are counted from labels that a trained person gave to 30-second pieces of the night. This project measures what happens to a study's conclusion when another person labels the same nights. It uses public data only.

## Repair your own study

If two people scored different groups, let the first person also score some random nights of the second group. Table I of the paper says how many: about a third for total sleep, half to two thirds for deep sleep. Then run:

```
python scripts/repair.py table.csv
```

The table has one row per night (one night per person) and the columns `group` (1 or 2), `scorer_a` and `scorer_b`, holding one sleep measure. The script subtracts the gap between the two scorers and adds its uncertainty to the test. Details are at the top of the file.

For N1, the lightest sleep, don't use it. In our tests, comparing only the first person's nights found more real differences. Choose the method before looking at the results.

## Rebuild every number

You need Python 3.12. The download is under 15 MB, with no brain recordings, and the whole run takes a few minutes.

```
python -m venv env && . env/bin/activate      # Windows: env\Scripts\activate
pip install -r requirements.txt
python scripts/get_scores.py                  # public score files, into ~/data or $SCORER_DATA
python scripts/human_scorers.py               # all parts into results/, or name some: A B C D E F G H I J L agreement ipa
python scripts/figures.py                     # into figures/, uses the Liberation Sans font if installed
python survey/count.py
```

On 2026-12-27 this ran on Linux from an empty download folder and gave the same result files and PNG figures, byte for byte.

| File in `results/` | In the paper |
|:--|:--|
| `A.csv`, `L_habits.csv`, `ipa.csv`, `ipa_repeat.csv` | Table A1, Fig. 2, section III-A |
| `B.csv` | Fig. 3 (blue), Table A2 |
| `C.csv`, `C_all_25.csv` | Fig. 4 |
| `D.csv` | Table A4 and the tipping points |
| `E.csv` | sleep trackers |
| `F.csv`, `H.csv` | Table A5, the three scoring programs |
| `G.csv`, `G_scorers.csv` | the eleven scorers of the ageing nights |
| `J.csv`, `J_unequal.csv`, `L_alternatives.csv` | Fig. 3 (white), Table A3, the repair |
| `L_scaling.csv` | Table I, how many nights to rescore |
| `L.csv` | the repair when the groups really differ |
| `L_shingles.csv` | nights needed in the shingles study, no longer in the paper |
| `K.csv` | Table II, counted from `survey/sample.csv` |
| `I.csv`, `I_shingles.csv` | an earlier version of the repair, replaced by `J.csv` |
| `agreement.csv` | kappa, one-sided disagreement, and the shift in Wearanize+ |

[analysis_plan.md](analysis_plan.md) holds the rules and every later change, with dates.

## Reporting survey in `survey/`

`sample.csv` lists the 165 papers in the order they were drawn, whether each was eligible, what it reports, and the sentence behind that. Two AI readers coded them separately (`first_reader.csv`, `second_reader.csv`), and no person has checked it. `fetch.py` made the draw. The database keeps growing, so a new draw will differ.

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
| PSG-IPA | Alvarez-Estevez 2026, [PhysioNet](https://physionet.org/content/psg-ipa/1.0.0/) | CC BY 4.0 | results only |

The programs are YASA 0.8.1 (BSD-3), U-Sleep through NIDRA 0.2.4 (MIT) and GSSC 0.0.9 (AGPL-3.0). They are installed separately and aren't part of this repository.

## How this was made

Analysis code was written with an AI coding assistant (Claude Code, Anthropic) under the author's direction, and the AI read the papers of the survey. A separate AI reviewer recalculated the main numbers from the raw score files with its own code. No person has independently checked the analysis yet, so if you find a mistake, please open an issue.
