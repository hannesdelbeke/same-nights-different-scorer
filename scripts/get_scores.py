#!/usr/bin/env python3
"""Fetch every score file the paper uses. python get_scores.py [folder, default $SCORER_DATA or ~/data]. About 13 MB, no EEG."""
import io
import json
import os
import re
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SCORER_DATA", "~/data")).expanduser()
P = "https://physionet.org/files/"


def read(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=120).read()


def get(url, dest):
    if not (dest.exists() and dest.stat().st_size):
        b = read(url)
        if not b:
            raise OSError("empty: " + url)
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(b)


jobs = [(P + "psg-ipa/1.0.0/Sleep_stages/Annotations/manual/" + n, D / "psg-ipa" / n) for n in (f"SN{i}_SleepStages_manual_scorer{s}.edf" for i in range(1, 6) for s in range(1, 13))]
jobs += [(P + f"psg-ipa/1.0.0/Sleep_stages/Annotations/semiauto/SN{i}_SleepStages_semiauto_scorer{s}.edf", D / "psg-ipa" / f"SN{i}_SleepStages_semiauto_scorer{s}.edf") for i in range(1, 6) for s in range(1, 13)]
E = P + "sleep-edfx/1.0.0/"
jobs += [(E + "sleep-cassette/" + n, D / "sleep-cassette-hypnograms" / n) for n in re.findall(r'href="(SC4\w+-Hypnogram\.edf)"', read(E + "sleep-cassette/").decode())]
jobs += [(E + "SC-subjects.xls", D / "sleep-cassette-hypnograms/SC-subjects.xls"), (E + "ST-subjects.xls", D / "reanalysis/temazepam/ST-subjects.xls"),
         ("https://s3.amazonaws.com/openneuro.org/ds007181/participants.tsv", D / "reanalysis/zoster/participants.tsv"),
         ("https://raw.githubusercontent.com/Niloy333/Wearanize_plus/2b7dde56/manual_sleep_scores/Manual_sleep_scores_2_sets.json", D / "wearanize/Manual_sleep_scores_2_sets.json")]
osf = json.loads(read("https://api.osf.io/v2/nodes/mekxu/files/osfstorage/"))["data"]
jobs.append(("https://osf.io/download/" + next(f["id"] for f in osf if f["attributes"]["name"] == "data_proj_YasaStaging.csv"), D / "reanalysis/restriction/scores.csv"))
with ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda j: get(*j), jobs))
if not (D / "dreem-scores/scorers").exists():
    t = tarfile.open(fileobj=io.BytesIO(read("https://codeload.github.com/Dreem-Organization/dreem-learning-evaluation/tar.gz/1e4c142")))
    for m in t.getmembers():
        n = m.name.split("/", 1)[-1]
        if m.isfile() and n.startswith("scorers/") and ".." not in n:
            f = D / "dreem-scores" / n; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(t.extractfile(m).read())
if not (D / "isruc/100_2.txt").exists():
    import get_isruc; get_isruc.main(D / "isruc")            # both scorers of ISRUC-Sleep cohort I
print(len(jobs), "files ready in", D)
