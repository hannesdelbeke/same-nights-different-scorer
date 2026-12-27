# Same nights, different scorer

Code, stage labels and results for the paper "Same Nights, Different Scorer: How Much the Person Scoring Sleep Can Change a Study's Result" by Hannes Delbeke.

Most numbers in a sleep study are counted from labels that a trained person gave to 30-second pieces of the night. This project measures what happens to a study's conclusion when another person labels the same nights. It uses public data only.

## Rebuild every number

You need Python 3.12. The download is under 10 MB, with no brain recordings, and the whole run takes a few minutes.

```
python -m venv env && . env/bin/activate      # Windows: env\Scripts\activate
pip install -r requirements.txt
python scripts/get_scores.py                  # public score files, into ~/data or $SCORER_DATA
python scripts/human_scorers.py               # all parts into results/, or name some: A B C D E F G H agreement ipa
python scripts/figures.py                     # into figures/, uses the Liberation Sans font if installed
```

On 2026-12-27 this ran on Linux from an empty download folder and gave the same result files and PNG figures, byte for byte.

| File in `results/` | In the paper |
|:--|:--|
| `A.csv`, `ipa.csv` | Table I, Fig. 2, section III-A |
| `B.csv` | Table II |
| `C.csv`, `C_all_25.csv` | Fig. 3, section III-C |
| `D.csv` | Table III and the tipping points |
| `E.csv` | sleep trackers, section III-E |
| `F.csv` | the three scoring programs |
| `G.csv`, `G_scorers.csv` | the eleven scorers of the ageing nights |
| `H.csv` | whether an effect itself changed under the programs |
| `agreement.csv` | kappa, and the one-piece shift in Wearanize+ |

[analysis_plan.md](analysis_plan.md) holds the rules and every later change, with dates.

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

Analysis code was written with an AI coding assistant (Claude Code, Anthropic) under the author's direction. A separate AI reviewer recalculated the main numbers from the raw score files with its own code. No person has independently checked the analysis yet, so if you find a mistake, please open an issue.
