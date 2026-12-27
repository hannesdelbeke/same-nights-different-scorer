#!/usr/bin/env python3
"""Download each open dataset, score it with YASA, U-Sleep and GSSC, keep one small table per night.

python score.py <zoster|temazepam|mobile|ageing> [part/parts]     e.g. python score.py zoster 0/3
python score.py merge                                                 writes ../data/stages_<study>.csv.gz

Raw files go to $REANALYSIS_DATA (default ~/data/reanalysis) and big ones are deleted once scored.
Finished nights are skipped, so a run can be stopped and started again.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import scorers

DATA = Path(os.environ.get("REANALYSIS_DATA", "~/data/reanalysis")).expanduser()
HERE = Path(__file__).parent
S3 = "https://s3.amazonaws.com/openneuro.org/"
PHYSIO = "https://physionet.org/files/sleep-edfx/1.0.0/"
NAMES = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}


def get(url, dest):
    """Download once, retrying. Writes to .part first so a broken file is never mistaken for a full one."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for wait in (5, 20, 60, 120, 300, None):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                size, n = int(r.headers.get("content-length") or 0), 0
                while chunk := r.read(1 << 20):
                    f.write(chunk); n += len(chunk)
            if size and n != size:
                raise OSError(f"{n} of {size} bytes")
            part.rename(dest)
            return dest
        except OSError as e:
            if wait is None or getattr(e, "code", 429) in (400, 401, 403, 404, 410):
                raise
            print("retry", dest.name, e, flush=True); time.sleep(wait)


def fetch(url):
    """Small page or listing as text, retrying (OSF limits requests)."""
    for wait in (5, 30, 60, 120, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=60).read().decode()
        except OSError as e:
            if wait is None or getattr(e, "code", 429) in (400, 401, 403, 404, 410):
                raise
            time.sleep(wait)


def edf(path, picks):
    import mne
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    with open(path, "rb") as f:
        h = f.read(256); ns = int(h[252:256]); f.seek(256 + ns * 216)
        per = sum(int(f.read(8)) for _ in range(ns)) * 2
    said, there = int(h[236:244]), (os.path.getsize(path) - int(h[184:192])) // per
    if there < said:
        print(f"CUT OFF {Path(path).name}: {there} of {said} blocks", flush=True)
    return {k: raw.get_data(picks=[k])[0] * 1e6 for k in picks}, raw


def down(x, fs, to=200):
    from scipy.signal import resample_poly
    return resample_poly(x, to, int(fs))


# each study: records() lists nights, load(rec) returns eeg, eog, emg, fs, table with one row per epoch

def zoster_records():
    import re
    out = []
    for i in range(1, 80):
        x = fetch(f"{S3}?list-type=2&prefix=ds007181/sub-{i:02d}/eeg/")
        out += re.findall(r"(sub-\d+)_task-sleep_acq-PSG_eeg\.edf<", x)
    return sorted(set(out))


def zoster_load(rec):
    base = f"{S3}ds007181/{rec}/eeg/{rec}_task-sleep_acq-PSG_"
    ev = pd.read_csv(get(base + "events.tsv", DATA / f"zoster/{rec}.tsv"), sep="\t")
    p = get(base + "eeg.edf", DATA / f"zoster/{rec}.edf")
    x, raw = edf(p, ["C4-M1", "C3-M2", "E1-M2", "Chin 1-Chin 2"])
    fs = raw.info["sfreq"]
    # a dead electrode sits at the limit of the recorder: use the other side when C4 does so in over 5% of the night
    rail = {k: float((np.abs(x[k]) >= 0.99 * np.abs(x[k]).max()).mean()) for k in ("C4-M1", "C3-M2")}
    eeg = "C3-M2" if rail["C4-M1"] > 0.05 and rail["C3-M2"] < rail["C4-M1"] else "C4-M1"
    have, scored = int(len(x[eeg]) // (30 * fs)), int(ev.onset.max() // 30) + 1
    n = min(have, scored)
    human = np.full(n, -1)
    for o, du, s in zip(ev.onset, ev.duration, ev.stage):
        human[int(o // 30):int((o + du) // 30)] = NAMES.get(str(s), -1)
    a, b, c = (down(x[k], fs) for k in (eeg, "E1-M2", "Chin 1-Chin 2"))
    return a, b, c, 200, pd.DataFrame({"human": human, "eeg_channel": eeg, "rail_c4": rail["C4-M1"], "rail_c3": rail["C3-M2"],
                                       "scored_minus_recorded": scored - have})


def temazepam_records():
    r = fetch(PHYSIO + "RECORDS").split()
    return sorted(x.split("/")[1][:8] for x in r if x.startswith("sleep-telemetry") and "PSG" in x)


def temazepam_load(rec):
    import re
    import mne
    page = fetch(PHYSIO + "sleep-telemetry/")
    hyp = re.search(rf'href="({rec[:7]}\w-Hypnogram\.edf)"', page).group(1)
    p = get(f"{PHYSIO}sleep-telemetry/{rec}-PSG.edf", DATA / f"temazepam/{rec}.edf")
    h = get(f"{PHYSIO}sleep-telemetry/{hyp}", DATA / f"temazepam/{rec}-Hypnogram.edf")
    x, raw = edf(p, ["EEG Fpz-Cz", "EOG horizontal", "EMG submental"])      # no central channel exists here
    fs, an = raw.info["sfreq"], mne.read_annotations(h)
    n = int(len(x["EEG Fpz-Cz"]) // (30 * fs))
    human, code = np.full(n, -1), {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
    for o, du, s in zip(an.onset, an.duration, an.description):
        human[int(o // 30):int((o + du) // 30)] = code.get(s.split()[-1], -1)
    start = raw.info["meas_date"]
    t = start.hour * 60 + start.minute + start.second / 60 + np.arange(n) / 2
    a, b, c = x.values()
    return a, b, c, fs, pd.DataFrame({"human": human, "clock_min": t})


def ageing_records():
    r = fetch(PHYSIO + "RECORDS").split()
    return sorted(x.split("/")[1][:8] for x in r if x.startswith("sleep-cassette") and "PSG" in x)


def ageing_load(rec):
    """Same recorder as the temazepam nights, from the 1987-1991 healthy-ageing study."""
    import re
    import mne
    page = fetch(PHYSIO + "sleep-cassette/")
    hyp = re.search(rf'href="({rec[:7]}\w-Hypnogram\.edf)"', page).group(1)
    p = get(f"{PHYSIO}sleep-cassette/{rec}-PSG.edf", DATA / f"ageing/{rec}.edf")
    h = get(f"{PHYSIO}sleep-cassette/{hyp}", DATA / f"ageing/{rec}-Hypnogram.edf")
    x, raw = edf(p, ["EEG Fpz-Cz", "EOG horizontal", "EMG submental"])
    fs, an = raw.info["sfreq"], mne.read_annotations(h)
    n = int(len(x["EEG Fpz-Cz"]) // (30 * fs))
    human, code = np.full(n, -1), {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
    for o, du, s in zip(an.onset, an.duration, an.description):
        human[int(o // 30):int((o + du) // 30)] = code.get(s.split()[-1], -1)
    start = raw.info["meas_date"]
    t = start.hour * 60 + start.minute + start.second / 60 + np.arange(n) / 2
    a, b, c = x.values()
    return a, b, c, fs, pd.DataFrame({"human": human, "clock_min": t})


MOBILE = "https://zenodo.org/api/records/12742345/files/"


def mobile_records():
    d = pd.read_csv(get(MOBILE + "SleepStaging.csv/content", DATA / "mobile/SleepStaging.csv"), encoding="utf-8-sig", header=None, dtype=str)
    return sorted("s" + str(x)[1:] for x in d.iloc[0, ::5])          # one person is spelled a00110 in this table


def mobile_load(rec):
    d = pd.read_csv(DATA / "mobile/SleepStaging.csv", encoding="utf-8-sig", header=None, dtype=str)
    col = next(i for i in range(0, d.shape[1], 5) if str(d.iloc[0, i])[1:] == rec[1:])
    h = d.iloc[1:, [col + 2, col + 3]].dropna(); h.columns = ["clock", "stage"]
    x, raw = edf(get(f"{MOBILE}{rec}.EDF/content", DATA / f"mobile/{rec}.edf"), ["C4-M1", "REOG-M1", "REMG", "LEMG"])
    fs, st = raw.info["sfreq"], raw.info["meas_date"]
    a, b, c = (int(v) for v in h.clock.iloc[0].split(":"))
    lead = ((a - st.hour) * 3600 + (b - st.minute) * 60 + c - st.second + 43200) % 86400 - 43200    # scoring starts this long after the file
    if not 0 <= lead < 3600:
        raise ValueError(f"{rec}: scoring starts {lead} s after the recording")
    skip = int(round(lead * fs))
    sig = [down(v[skip:], fs) for v in (x["C4-M1"], x["REOG-M1"], x["REMG"] - x["LEMG"])]
    n = min(len(h), len(sig[0]) // 6000)
    human = h.stage.map({"WK": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}).fillna(-1).astype(int).to_numpy()[:n]
    return *sig, 200, pd.DataFrame({"human": human, "lead_s": lead})


STUDIES = {k: (globals()[k + "_records"], globals()[k + "_load"]) for k in ("zoster", "temazepam", "mobile", "ageing")}
BIG = {"zoster", "mobile"}


def run(study, part=0, parts=1):
    records, load = STUDIES[study]
    todo = records()[part::parts]
    for i, rec in enumerate(todo):
        dest = DATA / study / f"{rec}.stages.csv"
        if dest.exists():
            continue
        t0 = time.time()
        eeg, eog, emg, fs, table = load(rec)
        n = len(table)
        for k, v in scorers.score(eeg, eog, emg, fs).items():
            table[k] = np.r_[v, np.full(n, -1)][:n]
            if n > 100 and table[k].nunique() == 1:
                print("WARNING", rec, k, "gave one stage for the whole night", flush=True)
        table.insert(0, "epoch", np.arange(n)); table.insert(0, "record", rec)
        dest.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(dest, index=False, float_format="%.6g")
        if study in BIG:
            for p in (DATA / study).glob(f"{rec}*"):
                if p.suffix in (".edf", ".fdt", ".set") and "annot" not in p.name:
                    p.unlink()
        print(f"{study} {i + 1}/{len(todo)} {rec} {n} epochs {time.time() - t0:.0f} s", flush=True)


def merge():
    for study in STUDIES:
        f = sorted((DATA / study).glob("*.stages.csv"))
        dest = HERE.parent / f"data/stages_{study}.csv.gz"
        shipped = pd.read_csv(dest, usecols=["record"]).record.nunique() if dest.exists() else 0
        if f and len(f) < shipped:
            print(study, "kept as shipped:", len(f), "of", shipped, "nights scored so far")
        elif f:
            pd.concat(map(pd.read_csv, f)).to_csv(dest, index=False)
            print(study, len(f), "nights")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        run(sys.argv[1], *(map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else ()))
