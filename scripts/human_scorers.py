#!/usr/bin/env python3
"""Would a sleep study reach the same conclusion if another trained person had scored it?

python human_scorers.py [A B C D E F G H I J L M agreement ipa N] default: all, writes results/*.csv and prints a summary
Needs only score files, no EEG (get_scores.py fetches them).
"""
import itertools
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
DATA = Path(os.environ.get("SCORER_DATA", "~/data")).expanduser()
STAGES = Path(os.environ.get("STAGES", HERE.parent / "data"))
SEED, BOOT, SPLITS, MIN_EPOCHS = 20261225, 10000, 1000, 480
M = ["tst", "waso", "n1", "n2", "n3", "rem", "efficiency", "latency", "awakenings", "n1_share", "n2_share", "n3_share", "rem_share"]
MAIN = M[:8]
PCT = {"efficiency", "n1_share", "n2_share", "n3_share", "rem_share"}


def measures(st):
    st = np.asarray(st); s = np.flatnonzero(st > 0)
    if not len(s):
        return [np.nan] * len(M)
    wake = st[s[0]:s[-1] + 1] == 0
    t = (st > 0).sum() / 2
    n = [(st == i).sum() / 2 for i in (1, 2, 3, 4)]
    return [t, wake.sum() / 2, *n, 200 * t / (st >= 0).sum(), (st[:s[0]] >= 0).sum() / 2,
            float((np.diff(np.r_[0, wake.astype(int)]) == 1).sum()), *(100 * x / t for x in n)]


def cube(nights):
    """nights: list of scorers x epochs arrays -> nights x scorers x measures, on epochs every scorer staged."""
    out = []
    for m in nights:
        m = m[:, (m >= 0).all(0)]
        if m.shape[1] >= MIN_EPOCHS:
            out.append([measures(r) for r in m])
    return np.array(out, float)


def dreem(which):
    dirs = sorted((DATA / f"dreem-scores/scorers/{which}").iterdir())
    rows = [[json.load(open(d / f.name)) for d in dirs] for f in sorted(dirs[0].glob("*.json"))]
    return cube([np.array(r) for r in rows if len({len(x) for x in r}) == 1])


def wearanize():
    d = json.load(open(DATA / "wearanize/Manual_sleep_scores_2_sets.json")); out = []
    code = lambda x: np.array([{0: 0, 1: 1, 2: 2, 3: 3, 4: 4}.get(int(v), -1) if v is not None and v == v else -1 for v in x])
    for v in d.values():
        a, b = v.get("ManualScores_1"), v.get("ManualScores_2")
        if a and b and len(a) == len(b):
            out.append(np.array([code(a), code(b)]))
    return cube(out)


ODD = [0, 0]      # filled below: Dreem healthy nights 095d6e40 (scorer 1) and aa160c78 (scorer 4), found by the review
SETS = {"Dreem healthy": lambda: dreem("dodh"), "Dreem apnea": lambda: dreem("dodo"), "Wearanize+": wearanize}


def part_a(S):
    rows = []
    S = {**S, "Dreem healthy without two odd nights": np.delete(S["Dreem healthy"], ODD, 0)}; S["Dreem healthy without scorer 4"] = S["Dreem healthy"][:, [0, 1, 2, 4]]
    rng = np.random.default_rng(SEED)
    for name, c in S.items():
        n, k, _ = c.shape
        i = rng.integers(0, n, (BOOT, n)); boot = np.array([c[j].mean(0) for j in i])       # draws x scorers x measures
        pairs = list(itertools.combinations(range(k), 2))
        a, b = map(list, zip(*pairs))
        for q, m in enumerate(MAIN):
            mean = c[:, :, q].mean(0); typ = abs(mean[a] - mean[b]).mean()
            bb = boot[:, :, q]; far = np.ptp(bb, axis=1); night = abs(c[:, a, q] - c[:, b, q])
            rows.append({"dataset": name, "nights": n, "measure": m, **{f"scorer_{s+1}": mean[s] for s in range(k)},
                         "typical": typ, "typical_lo": np.percentile(abs(bb[:, a] - bb[:, b]).mean(1), 2.5), "typical_hi": np.percentile(abs(bb[:, a] - bb[:, b]).mean(1), 97.5),
                         "furthest": np.ptp(mean), "furthest_lo": np.percentile(far, 2.5), "furthest_hi": np.percentile(far, 97.5),
                         "typical_median_pair": np.median(abs(mean[a] - mean[b])), "one_night_median": np.median(night)})
    return pd.DataFrame(rows)


def welch(x, y):
    """x, y: splits x people"""
    vx, vy = x.var(1, ddof=1) / x.shape[1], y.var(1, ddof=1) / y.shape[1]
    t = (x.mean(1) - y.mean(1)) / np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (x.shape[1] - 1) + vy ** 2 / (y.shape[1] - 1))
    return 2 * stats.t.sf(abs(t), df)


def false_rate(c, a, b, q, rng, n1, n2, mix=1.0, replace=False):
    """Share of random splits of one group with p < 0.05. Group 1 has a share mix scored by a and the rest by b, group 2 the reverse."""
    n = len(c)
    order = rng.integers(0, n, (SPLITS, n1 + n2)) if replace else rng.permuted(np.tile(np.arange(n), (SPLITS, 1)), axis=1)
    g1, g2 = order[:, :n1], order[:, n1:n1 + n2]
    k1, k2 = round(mix * n1), round(mix * n2)
    x = np.c_[c[g1[:, :k1], a, q], c[g1[:, k1:], b, q]]; y = np.c_[c[g2[:, :k2], b, q], c[g2[:, k2:], a, q]]
    return float((welch(x, y) < 0.05).mean())


def part_b(S):
    rows = []; rng = np.random.default_rng(SEED)
    for name, c in S.items():
        n, k, _ = c.shape; pairs = list(itertools.combinations(range(k), 2))
        for size in (None, 50, 100):
            n1, n2 = (n // 2, n - n // 2) if size is None else (size, size)
            for q, m in enumerate(MAIN):
                f = lambda a, b, mix=1.0: false_rate(c, a, b, q, rng, n1, n2, mix, size is not None)
                rate = {(a, b): (f(a, b) + f(b, a)) / 2 for a, b in pairs}; v = np.array(list(rate.values()))
                loo = [np.mean([x for p, x in rate.items() if s not in p]) for s in range(k)] if k > 2 else [np.nan]
                rows.append({"dataset": name, "group_1": n1, "group_2": n2, "projected": size is not None, "measure": m, "same_scorer": np.mean([f(a, a) for a in range(k)]),
                             "two_scorers": v.mean(), "median_pair": np.median(v), "worst_pair": v.max(), "without_one_scorer_lo": min(loo), "without_one_scorer_hi": max(loo),
                             "pairs_over_10pct": f"{(v > 0.10).sum()} of {len(v)}", **({f"mix_{int(x*100)}": np.mean([f(a, b, x) for a, b in pairs]) for x in (0.9, 0.75, 0.5)} if size is None else {})})
    return pd.DataFrame(rows)


def part_c(S):
    h, o = S["Dreem healthy"], S["Dreem apnea"]; rows = []
    for q, m in enumerate(MAIN):
        for a, b in itertools.product(range(5), repeat=2):
            x, y = o[:, b, q], h[:, a, q]
            rows.append({"measure": m, "healthy_scorer": a + 1, "apnea_scorer": b + 1, "difference": x.mean() - y.mean(), "p": stats.ttest_ind(x, y, equal_var=False)[1]})
    r = pd.DataFrame(rows); rng = np.random.default_rng(SEED)
    def count(x, y, q):
        z = [(x[:, b, q].mean() - y[:, a, q].mean(), stats.ttest_ind(x[:, b, q], y[:, a, q], equal_var=False)[1]) for a, b in itertools.product(range(5), repeat=2)]
        return sum(p < 0.05 and d > 0 for d, p in z), sum(p < 0.05 and d < 0 for d, p in z)
    out = []
    for q, m in enumerate(MAIN):                                                       # what would the counts be if scorers had no habits?
        up, down = count(o, h, q); null = []
        for _ in range(200):
            null.append(sum(count(np.take_along_axis(o, rng.permuted(np.tile(np.arange(5), (len(o), 1)), axis=1)[:, :, None], 1),
                                  np.take_along_axis(h, rng.permuted(np.tile(np.arange(5), (len(h), 1)), axis=1)[:, :, None], 1), q)))
        d = r[r.measure == m].difference
        out.append({"measure": m, "lowest": d.min(), "highest": d.max(), "significant_higher": up, "significant_lower": down, "of": 25,
                    "without_habits_lo": np.percentile(null, 2.5), "without_habits_hi": np.percentile(null, 97.5)})
    r.to_csv(OUT / "C_all_25.csv", index=False, float_format="%.5g")
    return pd.DataFrame(out)


# ---------- D: open studies with released human scores ----------
SCORER = "human"          # part F swaps this for an algorithm


def human_table(study):
    d = pd.read_csv(STAGES / f"stages_{study}.csv.gz"); d["human_only"] = d.human; d["human"] = d[SCORER]
    ok = d.human_only >= 0
    return d, {r: measures(x.human[ok[x.index]].to_numpy()) for r, x in d.groupby("record")}


def frame(t):
    return pd.DataFrame(t, index=M).T


def zoster():
    d, t = human_table("zoster"); off = d.groupby("record").scored_minus_recorded.first()
    m = frame(t).drop(off[off.abs() > 2].index)
    p = pd.read_csv(DATA / "reanalysis/zoster/participants.tsv", sep="\t").set_index("participant_id").loc[m.index]
    second = (p.group == "ZAN").to_numpy()
    X = np.c_[np.ones(len(p)), second, p.age, p.sex == "M"].astype(float); XI = np.linalg.pinv(X); v = np.linalg.inv(X.T @ X)[1, 1]

    def test(y):
        b = XI @ y; r = y - X @ b; df = len(y) - 4
        return b[1], 2 * stats.t.sf(abs(b[1] / np.sqrt(r @ r / df * v)), df)
    cl = [("waso", 1, "more wake after sleep onset"), ("rem", -1, "less REM"), ("rem_share", -1, "lower REM share"), ("efficiency", -1, "lower sleep efficiency"),
          ("awakenings", 1, "more awakenings"), ("tst", 0, "no difference in total sleep")]
    return m, second, test, cl, "between"


def paired(who, second, how):
    ids = sorted(set(who)); A = np.array([[(w == i) & (second == s) for w, s_ in ((who, 0),)][0] for i in ids for s in (False, True)], float)
    A /= A.sum(1, keepdims=True); W = A[1::2] - A[::2]                                # person x night weights

    def test(y):
        d = W @ y
        if how == "shapiro":
            return d.mean(), stats.ttest_1samp(d, 0)[1] if stats.shapiro(d)[1] >= 0.05 else stats.wilcoxon(d)[1]
        return d.mean(), stats.wilcoxon(d)[1] if np.any(d) else 1.0
    return test


def signs(m, test, names):
    """Effect tests have no published direction: take it from the released human scores, as in the reanalysis plan."""
    out = []
    for k in names:
        e, p = test(m[k].to_numpy(float)); out.append((k, int(np.sign(e)) if p < 0.05 else 0, k))
    return out


def temazepam():
    s = pd.read_excel(DATA / "reanalysis/temazepam/ST-subjects.xls", header=None, skiprows=2); info = {}
    for _, r in s.iterrows():
        for night, t, drug in ((r[3], r[4], False), (r[5], r[6], True)):
            info[f"ST7{int(r[0]):02d}{int(night)}J0"] = (int(r[0]), drug, t.hour * 60 + t.minute)
    d, t = human_table("temazepam"); m = frame(t)
    for rec, x in d.groupby("record"):                                                 # latency from lights off
        m.loc[rec, "latency"] = np.flatnonzero(x.human.to_numpy() > 0)[0] / 2 - ((info[rec][2] - x.clock_min.iloc[0] + 720) % 1440 - 720)
    who, second = np.array([info[r][0] for r in m.index]), np.array([info[r][1] for r in m.index])
    test = paired(who, second, "wilcoxon")
    return m, second, test, signs(m, test, [k for k in MAIN if k != "tst"]), "within"


def mobile():
    _, t = human_table("mobile"); m = frame(t); assert len(m) == 60, "mobile needs all 60 nights"
    who, second = np.array([r[:6] for r in m.index]), np.array(["MSL" in r for r in m.index])
    cl = [("n3_share", -1, "less N3 share"), ("tst", 0, "no difference in total sleep"), ("waso", 0, "no difference in wake after sleep onset"), ("n1_share", 0, "no difference in N1 share"),
          ("n2_share", 0, "no difference in N2 share"), ("rem_share", 0, "no difference in REM share")]     # efficiency and latency need lights off, which isn't released
    return m, second, paired(who, second, "shapiro"), cl, "within"


def restriction():
    d = pd.read_csv(DATA / "reanalysis/restriction/scores.csv"); d = d[(d["ana1.valid"] == 1) & d.condition.isin([1, 2])]
    col = {"n1": "stage1", "n2": "stage2", "n3": "stage3", "rem": "stageR", "waso": "WASO", "efficiency": "sleepEfficiency", "latency": "sleepLatency"}
    m = pd.DataFrame({k: d[f"{v}_manu"].to_numpy(float) for k, v in col.items()}); ok = m.notna().all(axis=1).to_numpy()
    d, m = d[ok], m[ok].reset_index(drop=True)
    both = d.groupby("subID").condition.transform("nunique").to_numpy() == 2; d, m = d[both], m[both].reset_index(drop=True)
    second = (d.condition == 2).to_numpy(); test = paired(d.subID.to_numpy(), second, "wilcoxon")
    return m, second, test, signs(m, test, list(col)), "within"


def night_end(st, gap=240, after=360):
    """Cut 30 minutes after the last sleep epoch of the night. The night ends at the first 2 h without sleep once 3 h were slept,
    because these recordings last about 20 hours and hold naps of the next day."""
    s = np.flatnonzero(st > 0); far = np.flatnonzero((np.diff(s) > gap) & (np.arange(1, len(s)) >= after))
    return st[:(s[far[0]] if len(far) else s[-1]) + 61]


def ageing():
    import mne
    f = DATA / "sleep-cassette-hypnograms"
    s = pd.read_excel(f / "SC-subjects.xls"); s.columns = ["who", "night", "age", "female", "lights"]
    t, who, age = {}, {}, {}
    code = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
    if SCORER != "human":
        other = {k[:7]: x.sort_values("epoch")[SCORER].to_numpy() for k, x in pd.read_csv(STAGES / "stages_ageing.csv.gz").groupby("record")}
    for _, r in s.iterrows():
        h = sorted(f.glob(f"SC4{int(r.who):02d}{int(r.night)}*-Hypnogram.edf"))
        if not h:
            print("ageing: no file for", int(r.who), int(r.night)); continue
        start = open(h[0], "rb").read(184)[176:184].decode().split("."); a = mne.read_annotations(h[0])
        st = np.full(int(max(a.onset + a.duration) // 30), -1)
        for o, du, x in zip(a.onset, a.duration, a.description):
            st[int(o // 30):int((o + du) // 30)] = code.get(x.split()[-1], -1)
        off = int(round(((r.lights.hour * 60 + r.lights.minute - int(start[0]) * 60 - int(start[1])) % 1440) * 2))
        st = night_end(st[off:]); keep = st >= 0
        if SCORER != "human":                                                          # same pieces, labels of a program
            st = np.r_[other[h[0].name[:7]][off:], np.full(100, -1)][:len(keep)]; assert (st[keep] >= 0).all(), h[0].name      # two signals end before the unscored tail
        t[h[0].name[:7]] = measures(st[keep]); who[h[0].name[:7]] = int(r.who); age[h[0].name[:7]] = float(r.age)
    m = frame(t); who = np.array([who[r] for r in m.index]); age = np.array([age[r] for r in m.index])
    ids = sorted(set(who)); W = np.array([who == i for i in ids], float); W /= W.sum(1, keepdims=True); ap = W @ age

    def test(y):
        r = stats.linregress(ap, W @ y)
        return 10 * r.slope, r.pvalue
    cl = [("n3", -1, "N3 falls with age"), ("waso", 1, "wake after sleep onset rises with age"), ("rem", -1, "REM falls with age"), ("efficiency", -1, "sleep efficiency falls with age"), ("n1", 1, "N1 rises with age")]
    return m, age > np.median(ap), test, cl, "between"


STUDIES = {"zoster": zoster, "ageing": ageing, "mobile": mobile, "temazepam": temazepam, "restriction": restriction}


def verdict(sign, e, p):
    return bool(p >= 0.05) if sign == 0 else bool(np.sign(e) == sign and p < 0.05)


def tipping(v, second, test, sign, q, step=0.25, top=120):
    """Smallest constant shift of the second group, in each direction, that overturns the conclusion (nan: none up to top)."""
    out = []
    for way in (-1, 1):
        out.append(next((d for d in np.arange(step, top + step, step) if not verdict(sign, *test(v + way * d * second))), np.nan))
    return out


def gaps(S, q):
    """Mean difference between two scorers of the same nights, one value per unordered pair, per dataset."""
    return {k: np.array([abs((c[:, a, q] - c[:, b, q]).mean()) for a, b in itertools.combinations(range(c.shape[1]), 2)]) for k, c in S.items()}


def part_d(S):
    rows = []
    for name, load in STUDIES.items():
        m, second, test, claims, design = load()
        for k, sign, nm in claims:
            q, v = M.index(k), m[k].to_numpy(float); e, p = test(v)
            r = {"study": name, "design": design, "nights": len(v), "claim": nm, "measure": k, "kind": "difference" if sign else "no difference", "effect": e, "p": p, "reproduced": verdict(sign, e, p)}
            if r["reproduced"]:
                lo, hi = tipping(v, second, test, sign, q, 0.05 if k in PCT or k == 'awakenings' else 0.25); t = np.nanmin([lo, hi, np.inf])
                r |= {"tips_down": lo, "tips_up": hi, "tipping": t}
                for d, g in gaps(S, q).items():
                    r[f"pairs_beyond, {d}"] = f"{(g >= t).sum()} of {len(g)}"
            rows.append(r)
    return pd.DataFrame(rows)


TRACKERS = [  # published mean total sleep bias, SD of the bias or t value, people or nights. Chinoy 2021 table 1, Miller 2022 table of biases
    ("Chinoy 2021", "Actiwatch", 23.9, "t", 7.3), ("Chinoy 2021", "Fatigue Science Readiband", 13.3, "t", 1.6), ("Chinoy 2021", "Fitbit Alta HR", 2.6, "t", 0.8),
    ("Chinoy 2021", "Garmin Fenix 5S", 43.7, "t", 5.2), ("Chinoy 2021", "Garmin Vivosmart 3", 46.8, "t", 7.1), ("Chinoy 2021", "EarlySense Live", 13.6, "t", 3.3),
    ("Chinoy 2021", "ResMed S+", -0.3, "t", -0.1), ("Chinoy 2021", "SleepScore Max", 7.5, "t", 1.4),
    ("Miller 2022", "Apple Watch", 39.5, "sd", 41.5), ("Miller 2022", "Garmin", 43.8, "sd", 38.0), ("Miller 2022", "Polar", -0.8, "sd", 45.3),
    ("Miller 2022", "Oura (Gen. 2)", 1.5, "sd", 40.9), ("Miller 2022", "WHOOP 3.0", -12.2, "sd", 36.3), ("Miller 2022", "Somfit", -5.5, "sd", 44.9)]


def part_e(S):
    g = gaps(S, 0); r = pd.DataFrame(TRACKERS, columns=["paper", "device", "bias_min", "kind", "spread"])
    for k, v in g.items():
        r[f"smaller than typical pair, {k}"] = r.bias_min.abs() < v.mean()
    return r


def part_f(S):
    """Real rescorings by three algorithms (reanalysis/score.py), same test, same epochs. Claims are fixed with the human scores first."""
    global SCORER
    rows = []
    for name in ("zoster", "temazepam", "mobile", "ageing"):
        SCORER = "human"; claims = STUDIES[name]()[3]
        for SCORER in ("human", "yasa", "usleep", "gssc"):
            m, _, test, _, _ = STUDIES[name]()
            for k, sign, nm in claims:
                e, p = test(m[k].to_numpy(float)); rows.append({"study": name, "claim": nm, "scorer": SCORER, "effect": e, "p": p, "conclusion_stays": verdict(sign, e, p)})
    SCORER = "human"
    d = pd.read_csv(DATA / "reanalysis/restriction/scores.csv"); d = d[(d["ana1.valid"] == 1) & d.condition.isin([1, 2])]
    for k, v in {"n1": "stage1", "n2": "stage2", "n3": "stage3", "rem": "stageR", "waso": "WASO"}.items():
        for s, end in (("human", "manu"), ("yasa", "pred")):
            x = d.groupby(["subID", "condition"])[f"{v}_{end}"].mean().unstack().dropna(); x = x[2] - x[1]; e, p = x.mean(), stats.wilcoxon(x)[1]
            if s == "human":
                sign = int(np.sign(e)) if p < 0.05 else 0
            rows.append({"study": "restriction", "claim": k, "scorer": s, "effect": e, "p": p, "conclusion_stays": verdict(sign, e, p)})
    return pd.DataFrame(rows)


def part_g(S):
    """Ageing nights: the eighth letter of a file name is its human scorer. Did the scorer change with age, and does that carry the age effects?
    Exploratory, added on 2026-12-26. Writes G_scorers.csv (one row per scorer) and returns the slopes."""
    global SCORER
    f = DATA / "sleep-cassette-hypnograms"; T = {}
    for SCORER in ("yasa", "usleep", "gssc", "human"):
        T[SCORER] = ageing()[0]
    m = T["human"]; keys = ["tst", "waso", "n1", "n2", "n3", "rem"]
    gap = m[keys] - (T["yasa"][keys] + T["usleep"][keys] + T["gssc"][keys]) / 3           # human minus the mean of three programs, same night
    s = pd.read_excel(f / "SC-subjects.xls"); s.columns = ["who", "night", "age", "female", "lights"]
    by = {f"SC4{int(r.who):02d}{int(r.night)}": float(r.age) for _, r in s.iterrows()}; name = {g.name[:7]: g.name[7] for g in f.glob("SC4*-Hypnogram.edf")}
    sc, age, who = (np.array([g(i) for i in m.index]) for g in (lambda i: name[i], lambda i: by[i[:6]], lambda i: i[:5]))
    pd.DataFrame([{"scorer": x, "nights": (sc == x).sum(), "people": len(set(who[sc == x])), "mean_age": age[sc == x].mean(), **{k: m[k][sc == x].mean() for k in keys},
                   **{f"{k}_minus_programs": gap[k][sc == x].mean() for k in keys}} for x in sorted(set(sc))]).to_csv(OUT / "G_scorers.csv", index=False, float_format="%.5g")

    def fit(y, X):                                                                      # least squares, errors clustered by person
        X = np.c_[np.ones(len(y)), X]; B = np.linalg.pinv(X.T @ X); b = B @ X.T @ y; r = y - X @ b
        u = np.array([X[who == w].T @ r[who == w] for w in sorted(set(who))]); return b[1], np.sqrt((B @ u.T @ u @ B)[1, 1])
    D = np.array([sc == x for x in sorted(set(sc))[1:]], float).T; a = age[:, None] / 10
    big = [x for x in sorted(set(sc)) if (sc == x).sum() >= 9]; one = np.unique(who, return_index=True)[1]; keep = one[np.isin(sc[one], big)]
    kw = lambda v: stats.kruskal(*[v[keep][sc[keep] == x] for x in big])[1]              # one night per person, scorers with at least 9 nights
    c = sc == "C"; rows = [{"measure": "age", "scorers_differ_p": kw(age)}]
    for k in keys:
        y = m[k].to_numpy(float); (b, e), (b1, e1) = fit(y, a), fit(y, np.c_[a, D]); g = gap[k].to_numpy(float); rg = g - np.polyval(np.polyfit(age, g, 1), age)
        r = stats.linregress(age[c] / 10, y[c])
        rows.append({"measure": k, "scorers_differ_p": kw(rg), "slope": b, "slope_se": e, "slope_scorer_held": b1, "slope_scorer_held_se": e1, "slope_scorer_C_only": r.slope, "slope_scorer_C_only_se": r.stderr})
        (b2, e2) = fit(g, np.c_[a, D]); P = np.array([who == w for w in sorted(set(who))], float).T            # person columns: habits come only from people with two scorers
        habit = lambda i: np.linalg.lstsq(np.c_[P[i], D[i]], y[i], rcond=None)[0][P.shape[1]:]; ids = [np.flatnonzero(who == w) for w in sorted(set(who))]
        slope = lambda i: np.polyfit(age[i] / 10, y[i] - D[i] @ habit(i), 1)[0]; rng = np.random.default_rng(SEED)
        draw = [slope(np.concatenate([ids[j] for j in rng.integers(0, len(ids), len(ids))])) for _ in range(1000)]
        rows[-1] |= {"minus_programs_slope_scorer_held": b2, "minus_programs_slope_scorer_held_se": e2, "slope_within_person_habits": slope(np.arange(len(y))), "within_lo": np.percentile(draw, 2.5), "within_hi": np.percentile(draw, 97.5)}
    print("people with two scorers", sum(len(set(sc[i])) > 1 for i in ids), "| scorer C, N1 and human minus programs under and over 50:", [(round(m.n1[c & z].mean(), 1), round(gap.n1[c & z].mean(), 1), int((c & z).sum())) for z in (age < 50, age >= 50)])
    return pd.DataFrame(rows)


def part_h(S):
    """Did the effect itself change under a program? 95% interval of program minus human, resampling people (10,000 draws). A lost p < 0.05 alone doesn't show that."""
    global SCORER
    rows = []; rng = np.random.default_rng(SEED)
    for study, k in (("zoster", "awakenings"), ("mobile", "n3_share"), ("ageing", "n1")):
        T = {}
        for SCORER in ("yasa", "usleep", "gssc", "human"):
            m, second, *_ = STUDIES[study](); T[SCORER] = m[k].to_numpy(float)
        if study == "zoster":
            p = pd.read_csv(DATA / "reanalysis/zoster/participants.tsv", sep="\t").set_index("participant_id").loc[m.index]
            X = np.c_[np.ones(len(p)), second, p.age, p.sex == "M"].astype(float); who = np.arange(len(p)); c = 1; g1, g2 = np.flatnonzero(second), np.flatnonzero(~second)
        elif study == "mobile":
            X = np.c_[np.ones(len(m)), second].astype(float); who = np.array([r[:6] for r in m.index]); c = 1
        else:
            s = pd.read_excel(DATA / "sleep-cassette-hypnograms/SC-subjects.xls"); s.columns = ["who", "night", "age", "female", "lights"]
            by = {f"SC4{int(r.who):02d}{int(r.night)}": r.age / 10 for _, r in s.iterrows()}
            X = np.c_[np.ones(len(m)), [by[i[:6]] for i in m.index]].astype(float); who = np.array([i[:5] for i in m.index]); c = 1
        ids = [np.flatnonzero(who == w) for w in sorted(set(who))]
        draws = [np.r_[rng.choice(g1, len(g1)), rng.choice(g2, len(g2))] if study == "zoster" else np.concatenate([ids[j] for j in rng.integers(0, len(ids), len(ids))]) for _ in range(BOOT)]
        D = np.array([T[a] - T["human"] for a in ("yasa", "usleep", "gssc")]).T
        est = np.linalg.lstsq(X, D, rcond=None)[0][c]; B = np.array([np.linalg.lstsq(X[i], D[i], rcond=None)[0][c] for i in draws])
        for j, a in enumerate(("yasa", "usleep", "gssc")):
            lo, hi = np.percentile(B[:, j], [2.5, 97.5]); rows.append({"study": study, "measure": k, "scorer": a, "change": est[j], "lo": lo, "hi": hi, "effect_changed": lo > 0 or hi < 0})
    return pd.DataFrame(rows)


def repair_p(c, a, b, q, order, n1, k, plant=0.0):
    """Group 1 scored by a, group 2 by b, k nights (half per group) by both. p of the group difference after subtracting the mean a - b on the shared nights."""
    x, y = c[:, a, q], c[:, b, q]; d = (x - y) / k; h = k // 2; n2 = order.shape[1] - n1; g1, g2 = order[:, :n1], order[:, n1:]
    part = [x[g1[:, :h]] / n1 - d[g1[:, :h]], x[g1[:, h:]] / n1, -y[g2[:, :h]] / n2 - d[g2[:, :h]], -y[g2[:, h:]] / n2]
    v = np.array([z.shape[1] * z.var(1, ddof=1) for z in part]); df = v.sum(0) ** 2 / sum(w ** 2 / (z.shape[1] - 1) for w, z in zip(v, part))
    return 2 * stats.t.sf(abs((sum(z.sum(1) for z in part) + plant) / np.sqrt(v.sum(0))), df)


def part_i(S):
    """Repair by shared nights: false findings, and how often a real difference is still found. Writes I_shingles.csv too."""
    rows = []; rng = np.random.default_rng(SEED)
    for name, c in S.items():
        n, s, _ = c.shape; n1 = n // 2; n2 = n - n1; pairs = list(itertools.permutations(range(s), 2))
        for q, m in enumerate(MAIN):
            plant = 2.8 * np.sqrt(c[:, :, q].var(0, ddof=1).mean() * (1 / n1 + 1 / n2)); r = {"dataset": name, "group_1": n1, "group_2": n2, "measure": m, "planted": plant}
            new = lambda: rng.permuted(np.tile(np.arange(n), (SPLITS, 1)), axis=1)
            both = lambda a, b, o, e: (welch(c[o[:, :n1], a, q] + e, c[o[:, n1:], b, q]) < 0.05).mean()
            r["false_one"] = np.mean([both(a, a, new(), 0) for a in range(s)]); r["false_two"] = np.mean([both(a, b, new(), 0) for a, b in pairs]); r["found_one"] = np.mean([both(a, a, new(), plant) for a in range(s)])
            for k in (6, 10, 20, 40):
                if k // 2 <= n1 - 2:
                    f = [(repair_p(c, a, b, q, new(), n1, k) < 0.05).mean() for a, b in pairs]
                    r[f"false_{k}"], r[f"false_{k}_worst"] = np.mean(f), max(f); r[f"found_{k}"] = np.mean([(repair_p(c, a, b, q, new(), n1, k, plant) < 0.05).mean() for a, b in pairs])
            rows.append(r)
    m, second, test, claims, _ = zoster(); df = len(m) - 4; out = []
    sd = lambda c, q: np.median([(c[:, a, q] - c[:, b, q]).std(ddof=1) for a, b in itertools.combinations(range(c.shape[1]), 2)])
    for key, sign, nm in claims:
        if sign:
            e, p = test(m[key].to_numpy(float)); se = abs(e) / stats.t.isf(p / 2, df); r = {"claim": nm, "effect": e, "p": p}
            for d, c in S.items():
                g = sd(c, M.index(key)); r[f"night_sd, {d}"] = g
                r[f"nights_needed, {d}"] = next((k for k in range(2, len(m) + 1) if 2 * stats.t.sf(abs(e) / np.sqrt(se ** 2 + g ** 2 / k), df) < 0.05), np.nan)
            out.append(r)
    pd.DataFrame(out).to_csv(OUT / "I_shingles.csv", index=False, float_format="%.5g")
    return pd.DataFrame(rows)


def repair_j(c, a, b, q, order, n1, k, plant=0.0):
    """Group 1 scored by a, group 2 by b, and a also rescores the first k nights of group 2."""
    x, y = c[:, a, q], c[:, b, q]; g1, g2 = order[:, :n1], order[:, n1:]; n2 = g2.shape[1]
    part = [x[g1] / n1, -y[g2[:, :k]] / n2 - (x - y)[g2[:, :k]] / k, -y[g2[:, k:]] / n2]
    v = np.array([z.shape[1] * z.var(1, ddof=1) for z in part]); df = v.sum(0) ** 2 / sum(w ** 2 / (z.shape[1] - 1) for w, z in zip(v, part))
    return 2 * stats.t.sf(abs((sum(z.sum(1) for z in part) + plant) / np.sqrt(v.sum(0))), df)


def part_j(S):
    """Repair with the shared nights taken from group 2 only. Writes J_unequal.csv: expected error when the groups really differ."""
    rows, out = [], []; rng = np.random.default_rng(SEED)
    for name, c in S.items():
        n, s, _ = c.shape; n1 = n // 2; n2 = n - n1; pairs = list(itertools.permutations(range(s), 2)); wake = c[:, :, 1].mean(1); calm = wake <= np.median(wake)
        new = lambda: rng.permuted(np.tile(np.arange(n), (SPLITS, 1)), axis=1)
        for q, m in enumerate(MAIN):
            plant = 2.8 * np.sqrt(c[:, :, q].var(0, ddof=1).mean() * (1 / n1 + 1 / n2)); r = {"dataset": name, "group_1": n1, "group_2": n2, "measure": m, "planted": plant}
            for k in (6, 10, 20, 40):
                if k <= n2 - 2:
                    f = [(repair_j(c, a, b, q, new(), n1, k) < 0.05).mean() for a, b in pairs]
                    r[f"false_{k}"], r[f"false_{k}_worst"] = np.mean(f), max(f); r[f"found_{k}"] = np.mean([(repair_j(c, a, b, q, new(), n1, k, plant) < 0.05).mean() for a, b in pairs])
            rows.append(r); e = []
            for a, b in pairs:
                d = c[:, a, q] - c[:, b, q]
                for g2 in (calm, ~calm):
                    e.append((abs(d[g2].mean()), abs(d[g2].mean() - (d[g2].mean() + d[~g2].mean()) / 2)))
            e = np.array(e); out.append({"dataset": name, "measure": m, "no_repair": e[:, 0].mean(), "shared_from_both": e[:, 1].mean(), "shared_from_both_worst": e[:, 1].max(), "shared_from_group_2": 0.0})     # zero by algebra: the gap is measured in group 2 itself. L_coverage tests it
    pd.DataFrame(out).to_csv(OUT / "J_unequal.csv", index=False, float_format="%.5g")
    return pd.DataFrame(rows)


def weighted(c, a, b, q, order, n1, k, plant=0.0):
    """Like repair_j, but uses only a share of the gap: the slope of a on b over the shared nights."""
    x, y = c[:, a, q], c[:, b, q]; g1, g2 = order[:, :n1], order[:, n1:]; n2 = g2.shape[1]; s = g2[:, :k]; xs, ys = x[s], y[s]
    dx, dy = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True); beta = (dx * dy).sum(1) / (dy ** 2).sum(1)
    est = x[g1].mean(1) - xs.mean(1) - beta * (y[g2].mean(1) - ys.mean(1)); res = ((dx - beta[:, None] * dy) ** 2).sum(1) / (k - 2)
    v1, v2 = x[g1].var(1, ddof=1) / n1, res * (1 / k - 1 / n2) + xs.var(1, ddof=1) / n2; df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (k - 2))
    return 2 * stats.t.sf(abs((est + plant) / np.sqrt(v1 + v2)), df)


def part_l(S):
    """Checks added after a hostile review: groups that really differ, dropping scorer B instead, group size, the shingles study, and habits against noise."""
    rng = np.random.default_rng(SEED); cov, alt, sca, hab = [], [], [], []; N, B = 30, 1000
    sets = {**S, "Dreem healthy without two odd nights": np.delete(S["Dreem healthy"], ODD, 0)}
    for name, c in sets.items():
        s = c.shape[1]; pairs = list(itertools.permutations(range(s), 2)); wake = c[:, :, 1].mean(1); calm, rest = np.flatnonzero(wake <= np.median(wake)), np.flatnonzero(wake > np.median(wake))
        for q, m in enumerate(MAIN):
            hit = {0: [], 10: [], 20: []}
            for (a, b), (p1, p2) in itertools.product(pairs, ((calm, rest), (rest, calm))):
                x, y = c[:, a, q], c[:, b, q]; i, j = p1[rng.integers(0, len(p1), (B, N))], p2[rng.integers(0, len(p2), (B, N))]; true = x[p2].mean() - x[p1].mean()
                for k in hit:
                    part = [-x[i] / N, y[j] / N] if not k else [-x[i] / N, y[j[:, :k]] / N + (x - y)[j[:, :k]] / k, y[j[:, k:]] / N]
                    v = np.array([z.shape[1] * z.var(1, ddof=1) for z in part]); df = v.sum(0) ** 2 / sum(w ** 2 / (z.shape[1] - 1) for w, z in zip(v, part))
                    hit[k].append((abs(sum(z.sum(1) for z in part) - true) < stats.t.isf(0.025, df) * np.sqrt(v.sum(0))).mean())
            cov.append({"dataset": name, "measure": m, **{f"{w}_{n}": f(h) for k, h in hit.items() for n, w, f in ((k, "mean", np.mean), (k, "worst", min))}})
    for name, c in S.items():
        n, s, _ = c.shape; n1 = n // 2; n2 = n - n1; pairs = list(itertools.permutations(range(s), 2)); un = list(itertools.combinations(range(s), 2))
        for q, m in enumerate(MAIN):
            x = c[:, :, q]; va = x.var(0, ddof=1).mean(); plant = 2.8 * np.sqrt(va * (1 / n1 + 1 / n2)); r = {"dataset": name, "measure": m}
            for k in (10, 20, 40):
                if k <= n2 - 2:
                    o = [rng.permuted(np.tile(np.arange(n), (SPLITS, 1)), axis=1) for _ in pairs]
                    r[f"repair_{k}"] = np.mean([(repair_j(c, a, b, q, z, n1, k, plant) < 0.05).mean() for (a, b), z in zip(pairs, o)])
                    r[f"drop_B_{k}"] = np.mean([(welch(c[z[:, :n1], a, q] + plant, c[z[:, n1:n1 + k], a, q]) < 0.05).mean() for (a, b), z in zip(pairs, o)])
                    for w, e in (("weighted", plant), ("weighted_false", 0.0)):
                        f = [(weighted(c, a, b, q, z, n1, k, e) < 0.05).mean() for (a, b), z in zip(pairs, o)]; r[f"{w}_{k}"] = np.mean(f)
            alt.append(r); vd = np.mean([(x[:, a] - x[:, b]).var(ddof=1) for a, b in un])
            power = lambda N, k: stats.norm.sf(1.96 - 2.8 * np.sqrt((2 * va / N) / (2 * va / N + vd * (1 / k - 1 / N))))
            sca.append({"dataset": name, "measure": m, **{f"found_with_20_of_{N}": power(N, 20) for N in (50, 100, 200)}, **{f"needed_of_{N}": next(k for k in range(1, N + 1) if power(N, k) >= 0.7) for N in (50, 100, 200)},
                        **{f"drop_B_needs_of_{N}": next(k for k in range(1, N + 1) if stats.norm.sf(1.96 - 2.8 * np.sqrt((2 / N) / (1 / N + 1 / k))) >= 0.7) for N in (50, 100, 200)}})
            typ = lambda z: np.mean([abs((z[:, a] - z[:, b]).mean()) for a, b in un]); null = np.array([typ(rng.permuted(x, axis=1)) for _ in range(2000)])
            hab.append({"dataset": name, "measure": m, "typical": typ(x), "expected_from_noise": null.mean(), "p": ((null >= typ(x)).sum() + 1) / 2001})
    m, second, test, claims, _ = zoster(); df = len(m) - 4; n2 = int(second.sum()); out = []; z0 = rng.normal(0, 1, 40000)
    for key, sign, nm in claims:
        if sign:
            e, p = test(m[key].to_numpy(float)); se = abs(e) / stats.t.isf(p / 2, df); r = {"claim": nm, "patients": n2, "controls": len(m) - n2, "effect": e, "p": p}
            for d, c in S.items():
                g = np.median([(c[:, a, M.index(key)] - c[:, b, M.index(key)]).std(ddof=1) for a, b in itertools.combinations(range(c.shape[1]), 2)])
                def stays(k):
                    v = g * g * (1 / k - 1 / n2); z = e + z0 * np.sqrt(v); return ((2 * stats.t.sf(abs(z) / np.sqrt(se ** 2 + v), df) < 0.05) & (z * e > 0)).mean()
                r[f"nights_for_80pct, {d}"] = next(k for k in range(2, n2 + 1) if stays(k) >= 0.8)
            out.append(r)
    for n, r in (("alternatives", alt), ("scaling", sca), ("habits", hab), ("shingles", out)):
        pd.DataFrame(r).to_csv(OUT / f"L_{n}.csv", index=False, float_format="%.5g"); print(f"\n== L_{n}\n", pd.DataFrame(r).round(3).to_string(index=False))
    return pd.DataFrame(cov)


def regression(c, a, b, q, g1, s, rest, plant=0.0, true=None):
    """Double-sampling regression repair (Tamhane 1978). A did group 1 and the shared nights s of group 2, B did s and rest. p values, or with true: share of 95% intervals that hold it."""
    x, y = c[:, a, q], c[:, b, q]; k, n1 = s.shape[1], g1.shape[1]; g2 = np.concatenate([s, rest], 1); n2 = g2.shape[1]; xs, ys = x[s], y[s]
    dx, dy = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True); ss = (dy ** 2).sum(1); beta = (dx * dy).sum(1) / ss; far = y[g2].mean(1) - ys.mean(1)
    est = x[g1].mean(1) - xs.mean(1) - beta * far + plant; res = ((dx - beta[:, None] * dy) ** 2).sum(1) / (k - 2)
    v1, v2 = x[g1].var(1, ddof=1) / n1, res * (1 / k - 1 / n2 + far ** 2 / ss) + xs.var(1, ddof=1) / n2; se = np.sqrt(v1 + v2); df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (k - 2))
    return 2 * stats.t.sf(abs(est / se), df) if true is None else (abs(est - true) < stats.t.isf(0.025, df) * se).mean()


def part_m(S):
    """The regression repair against subtracting the gap and against leaving out B, on the same splits, and its interval when the groups differ."""
    rows, need = [], []; rng = np.random.default_rng(SEED); N = 30
    for name, c in S.items():                                  # nights the repair needs to keep 70% of the findings that one scorer would make 80% of the time
        for q, m in enumerate(MAIN):
            r2 = np.median([np.corrcoef(c[:, a, q], c[:, b, q])[0, 1] ** 2 for a, b in itertools.combinations(range(c.shape[1]), 2)])
            found = lambda n, k: stats.norm.sf(1.96 - 2.8 / np.sqrt((1 + r2 + (1 - r2) * n * (1 / k + (1 / k - 1 / n) / (k - 3))) / 2))
            need.append({"dataset": name, "measure": m, "r2": r2, **{f"needed_of_{n}": next(k for k in range(4, n + 1) if found(n, k) >= 0.7) for n in (50, 100, 200)}})
    pd.DataFrame(need).to_csv(OUT / "M_nights.csv", index=False, float_format="%.5g"); print("\n== M_nights\n", pd.DataFrame(need).round(3).to_string(index=False))
    for name, c in {**S, "Dreem healthy without two odd nights": np.delete(S["Dreem healthy"], ODD, 0)}.items():
        n, s, _ = c.shape; n1 = n // 2; n2 = n - n1; pairs = list(itertools.permutations(range(s), 2)); wake = c[:, :, 1].mean(1); calm, rest = np.flatnonzero(wake <= np.median(wake)), np.flatnonzero(wake > np.median(wake))
        for q, m in enumerate(MAIN):
            plant = 2.8 * np.sqrt(c[:, :, q].var(0, ddof=1).mean() * (1 / n1 + 1 / n2))
            for k in (10, 20, 40):
                if k > n2 - 2:
                    continue
                r, cov = [], []
                for a, b in pairs:
                    z = rng.permuted(np.tile(np.arange(n), (SPLITS, 1)), axis=1); g1, g2 = z[:, :n1], z[:, n1:]; hit = lambda p: (p < 0.05).mean()
                    r.append((hit(repair_j(c, a, b, q, z, n1, k, plant)), hit(welch(c[g1, a, q] + plant, c[g2[:, :k], a, q])), hit(regression(c, a, b, q, g1, g2[:, :k], g2[:, k:], plant)), hit(regression(c, a, b, q, g1, g2[:, :k], g2[:, k:]))))
                    if k < N - 1:
                        for p1, p2 in ((calm, rest), (rest, calm)):
                            i, j = p1[rng.integers(0, len(p1), (SPLITS, N))], p2[rng.integers(0, len(p2), (SPLITS, N))]
                            cov.append(regression(c, a, b, q, i, j[:, :k], j[:, k:], true=c[p1, a, q].mean() - c[p2, a, q].mean()))
                r = np.array(r); rows.append({"dataset": name, "measure": m, "shared": k, "found_subtract": r[:, 0].mean(), "found_without_B": r[:, 1].mean(), "found_regression": r[:, 2].mean(), "false_regression": r[:, 3].mean(), "false_regression_worst": r[:, 3].max(),
                                              "held": np.mean(cov) if cov else np.nan, "held_worst": min(cov) if cov else np.nan})
    return pd.DataFrame(rows)


def gap_sd(S, skip=None):
    """SD of the gap between the averages of two random scorers, per measure, with night-to-night noise taken out."""
    top, dfs = np.zeros(len(M)), 0
    for name, c in S.items():
        if name != skip:
            n, s, _ = c.shape; mean = c.mean(0).var(0, ddof=1); res = c - c.mean(1, keepdims=True) - c.mean(0, keepdims=True) + c.mean((0, 1)); noise = (res ** 2).sum((0, 1)) / ((n - 1) * (s - 1)) / n
            top += (s - 1) * 2 * np.maximum(mean - noise, 0); dfs += s - 1
    return np.sqrt(top / dfs), dfs


def part_o(S):
    """Does the gap curve predict what happens when the second group's scorer really changes? The curve is built without the dataset it is tested on."""
    rows = []; rng = np.random.default_rng(SEED)
    for name, c in S.items():
        n, k, _ = c.shape; n1 = n // 2; sd, dfs = gap_sd(S, name)
        for q, m in enumerate(MAIN):
            real, said = [], []
            for a, b in itertools.permutations(range(k), 2):
                z = rng.permuted(np.tile(np.arange(n), (SPLITS, 1)), axis=1); g1, g2 = z[:, :n1], z[:, n1:]; x, y, w = c[g1, a, q], c[g2, a, q], c[g2, b, q]
                plant = 2.8 * np.sqrt(c[:, a, q].var(ddof=1) * (1 / n1 + 1 / (n - n1))) * rng.choice([-1, 1], SPLITS)[:, None]; y, w = y + plant, w + plant
                se = np.sqrt(x.var(1, ddof=1) / n1 + y.var(1, ddof=1) / (n - n1)); d, e = y.mean(1) - x.mean(1), w.mean(1) - x.mean(1); hit = welch(x, y) < 0.05
                real.append(1 - ((welch(x, w) < 0.05) & (np.sign(d) == np.sign(e)))[hit].mean()); said.append(stats.t(dfs).cdf((1.96 * se - abs(d)) / sd[q])[hit].mean())
            rows.append({"dataset": name, "measure": m, "really_lost": np.mean(real), "predicted": np.mean(said)})
    return pd.DataFrame(rows)


def part_n(S):
    """The gap curve per measure, and what it means for the significant findings in survey/findings.csv."""
    sd, dfs = gap_sd(S); f = HERE.parent / "results/ipa.csv"; ipa = pd.read_csv(f).set_index("measure").typical if f.exists() else {}
    t = stats.t(dfs); cur = pd.DataFrame([{"measure": m, "gap_sd": sd[q], "typical_gap": sd[q] * t.expect(abs), "half_of_pairs_within": sd[q] * t.ppf(0.75), "nine_in_ten_within": sd[q] * t.ppf(0.95), "df": dfs,
        **{f"sd_without, {d}": gap_sd(S, d)[0][q] for d in S}, "typical_gap_psg_ipa": ipa.get(m, np.nan),
        "measured_pairs_within_half": np.mean([abs(c[:, a, q].mean() - c[:, b, q].mean()) < sd[q] * t.ppf(0.75) for c in S.values() for a, b in itertools.combinations(range(c.shape[1]), 2)])} for q, m in enumerate(M)])
    cur.to_csv(OUT / "N_curve.csv", index=False, float_format="%.5g"); print("\n== N_curve\n", cur.round(2).to_string(index=False))
    f = HERE.parent / "survey/findings.csv"
    if not f.exists():
        return cur
    d = pd.read_csv(f); q = d.measure.map(M.index).to_numpy(); e, se = d["difference"].abs().to_numpy(float), d.se.to_numpy(float)
    over = lambda s, v, k=1.0: stats.t(v).cdf((1.96 * se - e) / s[q] / k); C = "chance_if_different_scorers"
    d[C] = over(sd, dfs); d["chance_reversed"] = stats.t(dfs).cdf((-1.96 * se - e) / sd[q]); d["gap_that_undoes_it"] = np.maximum(e - 1.96 * se, 0); d["chance_half_spread"] = over(sd, dfs, 0.5); d["chance_two_scorers_each"] = over(sd, dfs, np.sqrt(0.5))
    for x in S:
        s, v = gap_sd(S, x); d[f"chance_without, {x}"] = over(s, v)
    d["counted"] = ~(d[["average_1", "average_2"]].abs().min(axis=1) < (sd * t.expect(abs))[q]) & (d.order != "known"); ours, rows = d[d.counted], []
    views = [("main", C, ours), *((n, n, ours) for n in d if n.startswith("chance_") and n not in (C, "chance_reversed")), ("without p limits", C, ours[ours.se_from != "p limit"]), ("with tiny amounts", C, d[d.order != "known"]), *((n, C, g) for n, g in ours.groupby("design"))]
    for name, col, g in views:
        v = g[col]; p = g.assign(v=v).groupby("pmcid").v.agg(["min", "max", "mean", "size"]); none, all_ = p["max"] <= 0.25, p["min"] > 0.25; undone = g.gap_that_undoes_it < (sd * t.ppf(0.75))[g.measure.map(M.index)]
        rows.append({"view": name, "findings": len(v), "under_5": (v < 0.05).sum(), "5_to_25": ((v >= 0.05) & (v <= 0.25)).sum(), "over_25": (v > 0.25).sum(), "mean_chance": v.mean(), "median_chance": v.median(), "mean_per_paper": p["mean"].mean(), "mean_reversed": g.chance_reversed.mean(), "papers": len(p),
                     "papers_all_under_5": (p["max"] < 0.05).sum(), "papers_none_over_25": none.sum(), "papers_some_over_25": (~none & ~all_).sum(), "papers_all_over_25": all_.sum(), "papers_all_over_25_with_one_finding": (all_ & (p["size"] == 1)).sum(), "undone_by_middle_gap": undone.sum(), "papers_undone_by_middle_gap": g[undone].pmcid.nunique()})
    pd.DataFrame(rows).to_csv(OUT / "N_groups.csv", index=False, float_format="%.5g"); print("\n== N_groups\n", pd.DataFrame(rows).round(3).T.to_string(header=False))
    return d.drop(columns=["pmcid", "doi"])


def part_p(S):
    """The repair before and after, on apnea against healthy. A's scores of every apnea night give the right answer."""
    o, h = S["Dreem apnea"], S["Dreem healthy"]; n, k, D = len(o), 20, 1000; rng = np.random.default_rng(SEED); rows = []; m1 = len(h)
    for q, m in enumerate(MAIN[:7]):
        for a, b in itertools.permutations(range(o.shape[1]), 2):
            x, y = o[:, a, q], o[:, b, q]; s = rng.permuted(np.tile(np.arange(n), (D, 1)), axis=1)[:, :k]; xs, ys = x[s], y[s]
            dx, dy = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True); ss = (dy ** 2).sum(1); beta = (dx * dy).sum(1) / ss; far = y.mean() - ys.mean(1)
            mean2 = xs.mean(1) + beta * far; res = ((dx - beta[:, None] * dy) ** 2).sum(1) / (k - 2); v2 = res * (1 / k - 1 / n + far ** 2 / ss) + xs.var(1, ddof=1) / n
            wrong = []
            for t in range(h.shape[1]):
                g = h[:, t, q]; v1 = g.var(ddof=1) / m1; said = lambda e, w, d: np.sign(e) * (2 * stats.t.sf(abs(e) / np.sqrt(v1 + w), (v1 + w) ** 2 / (v1 ** 2 / (m1 - 1) + w ** 2 / d)) < 0.05)
                truth = said(x.mean() - g.mean(), x.var(ddof=1) / n, n - 1)
                wrong.append([float(said(y.mean() - g.mean(), y.var(ddof=1) / n, n - 1) != truth), (said(mean2 - g.mean(), v2, k - 2) != truth).mean(), (said(xs.mean(1) - g.mean(), xs.var(1, ddof=1) / k, k - 1) != truth).mean()])
            w = np.mean(wrong, 0); rows.append({"measure": m, "scorer_a": a + 1, "scorer_b": b + 1, "right_mean": x.mean(), "error_before": abs(y.mean() - x.mean()), "error_after": abs(mean2 - x.mean()).mean(), "error_after_95": np.percentile(abs(mean2 - x.mean()), 95), "error_without_b": abs(xs.mean(1) - x.mean()).mean(), "wrong_before": w[0], "wrong_after": w[1], "wrong_without_b": w[2]})
    d = pd.DataFrame(rows); d["better"] = d.error_after < d.error_before; d["halved"] = d.error_after <= d.error_before / 2
    r = d.groupby("measure", sort=False).agg({**{c: "mean" for c in ("error_before", "error_after", "error_after_95", "error_without_b", "wrong_before", "wrong_after", "wrong_without_b")}, "better": "sum", "halved": "sum"}).reset_index()
    r.to_csv(OUT / "P_summary.csv", index=False, float_format="%.5g"); print("\n== P_summary\n", r.round(3).to_string(index=False)); return d


def isruc():
    """ISRUC-Sleep cohort I, 100 people with sleep disorders, two scorers. Used only to test the repair rules."""
    code = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}; out = []
    for i in range(1, 101):
        two = [[code.get(v, -1) for v in (DATA / f"isruc/{i}_{s}.txt").read_text().split()] for s in (1, 2)]; n = min(map(len, two)); out.append(np.array([two[0][:n], two[1][:n]]))
    return cube(out)


def part_q(S):
    """Rules for the repair, found on Dreem apnea and Wearanize+ and tested on ISRUC-Sleep. The supplement lists the pass marks."""
    D, err, rate = 1000, [], []; rng = np.random.default_rng(SEED)
    for name, c in {"Dreem apnea": S["Dreem apnea"], "Wearanize+": S["Wearanize+"], "ISRUC-Sleep": isruc()}.items():
        n, p, _ = c.shape; n1 = n // 2; wake = c[:, :, 1].mean(1); calm, rest = np.flatnonzero(wake <= np.median(wake)), np.flatnonzero(wake > np.median(wake)); print(name, c.shape)
        for q, m in enumerate(MAIN[:7]):
            for a, b in itertools.permutations(range(p), 2):
                x, y = c[:, a, q], c[:, b, q]; gap = abs(x.mean() - y.mean()); base = {"dataset": name, "measure": m, "scorer_a": a + 1, "scorer_b": b + 1, "gap": gap}
                for k in (10, 20, 30, 40, 60):
                    if k <= n - 5:
                        s = rng.permuted(np.tile(np.arange(n), (D, 1)), axis=1)[:, :k]; xs, ys = x[s], y[s]; dx, dy = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True); ss = (dy ** 2).sum(1); beta = (dx * dy).sum(1) / ss; far = y.mean() - ys.mean(1)
                        e = xs.mean(1) + beta * far - x.mean(); se = np.sqrt(((dx - beta[:, None] * dy) ** 2).sum(1) / (k - 2) * (1 / k - 1 / n + far ** 2 / ss)); err.append({**base, "shared": k, "error_after": abs(e).mean(), "claimed_se": se.mean(), "real_se": np.sqrt((e ** 2).mean())})
                z = rng.permuted(np.tile(np.arange(n), (D, 1)), axis=1); g1, g2 = z[:, :n1], z[:, n1:]; k = 20; sd = x.std(ddof=1); cc = np.concatenate([c, c]); cc[n:, a, q] += sd / 2; quarter = np.concatenate([c, c]); quarter[n:, a, q] += sd / 4
                f = lambda g, c=c: regression(c, a, b, q, g1, g[:, :k], g[:, k:]); sig = lambda v: (v < 0.05).mean(); easy = np.take_along_axis(g2, np.argsort(abs(x[g2] - y[g2]), 1), 1); quiet = np.take_along_axis(g2, np.argsort(wake[g2], 1), 1)
                fixed, none = f(g2), welch(x[g1], y[g2]); d = x[g2[:, :k]] - y[g2[:, :k]]; clear = 2 * stats.t.sf(abs(d.mean(1)) / d.std(1, ddof=1) * np.sqrt(k), k - 1) < 0.05
                held = [regression(c, a, b, q, i, j[:, :k], j[:, k:], true=x[p1].mean() - x[p2].mean()) for p1, p2 in ((calm, rest), (rest, calm)) for i, j in [(p1[rng.integers(0, len(p1), (D, 30))], p2[rng.integers(0, len(p2), (D, 30))])]]
                rate.append({**base, "no_repair": sig(none), "repair": sig(fixed), "repair_if_gap_clear": sig(np.where(clear, fixed, none)), "easiest_nights": sig(f(easy)), "calmest_nights": sig(f(quiet)), "drift_quarter_sd": sig(f(g2 + n, quarter)), "drift_half_sd": sig(f(g2 + n, cc)), "held": np.mean(held)})
    e, r = pd.DataFrame(err), pd.DataFrame(rate); e["gap_in_se"] = e.gap / e.claimed_se; e["better"] = e.error_after < e.gap; r.to_csv(OUT / "Q_rates.csv", index=False, float_format="%.5g"); rows = []
    for name, v in e.groupby("dataset", sort=False):
        w = r[r.dataset == name]; by = w.groupby("measure").mean(numeric_only=True); big, small = v[v.gap_in_se > 1], v[v.gap_in_se <= 1]
        rows.append({"dataset": name, "Q1 false, lowest measure": by.repair.min(), "Q1 false, highest measure": by.repair.max(), "Q1 false, worst direction": w.repair.max(), "Q2 cases with gap over 1 SE": len(big), "Q2 share better": big.better.mean(), "cases with gap up to 1 SE": len(small), "share better there": small.better.mean(),
                     "Q3 largest error in SE": (v.error_after / v.claimed_se).max(), "Q4 largest real/claimed SE from 20": (v.real_se / v.claimed_se)[v.shared >= 20].max(), "Q5 held, lowest measure": by.held.min(), "no repair, mean": w.no_repair.mean(), "no repair, highest measure": by.no_repair.max(), "gated, mean": w.repair_if_gap_clear.mean(), "gated, highest measure": by.repair_if_gap_clear.max(), "repair, mean": w.repair.mean(),
                     "easiest, measures over 10%": (by.easiest_nights > 0.1).sum(), "calmest, measures over 10%": (by.calmest_nights > 0.1).sum(), "quarter SD drift, measures over 10%": (by.drift_quarter_sd > 0.1).sum(), "half SD drift, measures over 10%": (by.drift_half_sd > 0.1).sum()})
    out = pd.DataFrame(rows); out.to_csv(OUT / "Q_summary.csv", index=False, float_format="%.5g"); print("\n== Q_summary\n", out.set_index("dataset").T.round(3).to_string()); return e


def both_sides(new1, old1, s1, new2, old2, s2, plant=0.0, true=None):
    """A referee rescored nights s1 of group 1 and s2 of group 2. new: referee's values, old: the original scorer's, splits x people. p values, or the share of intervals that hold true."""
    out = []
    for new, old, k in ((new1, old1, s1), (new2, old2, s2)):
        n = old.shape[1]; xs, ys = new[:, :k], old[:, :k]; dx, dy = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True); ss = (dy ** 2).sum(1); beta = (dx * dy).sum(1) / ss; far = old.mean(1) - ys.mean(1)
        out.append((xs.mean(1) + beta * far, ((dx - beta[:, None] * dy) ** 2).sum(1) / (k - 2) * (1 / k - 1 / n + far ** 2 / ss) + xs.var(1, ddof=1) / n, k - 2))
    (m1, v1, d1), (m2, v2, d2) = out; e, se, df = m1 - m2 + plant, np.sqrt(v1 + v2), (v1 + v2) ** 2 / (v1 ** 2 / d1 + v2 ** 2 / d2)
    return 2 * stats.t.sf(abs(e / se), df) if true is None else (abs(e - true) < stats.t.isf(0.025, df) * se).mean()


def part_r(S):
    """One referee rescores random nights of both groups."""
    D, k, N, rows, rng = 1000, 20, 30, [], np.random.default_rng(SEED); one = []
    for name, c in {"Dreem apnea": S["Dreem apnea"], "Wearanize+": S["Wearanize+"], "ISRUC-Sleep": isruc()}.items():
        n, p, _ = c.shape; n1 = n // 2; wake = c[:, :, 1].mean(1); calm, rest = np.flatnonzero(wake <= np.median(wake)), np.flatnonzero(wake > np.median(wake))
        jobs = [("third person", *t) for t in itertools.permutations(range(p), 3)] + [("drifted first scorer", a, b, a) for a, b in itertools.permutations(range(p), 2)] + [("drifted and noisy first scorer", *t) for t in itertools.permutations(range(p), 3)]
        for q, m in enumerate(MAIN[:7]):
            for setting, a, b, r in jobs:
                A, B, C = c[:, a, q], c[:, b, q], c[:, r, q]; sd = A.std(ddof=1)
                if setting != "third person":
                    C = C - C.mean() + A.mean() + sd / 2
                z = rng.permuted(np.tile(np.arange(n), (D, 1)), axis=1); g1, g2 = z[:, :n1], z[:, n1:]; plant = 2.8 * np.sqrt(C.var(ddof=1) * (1 / n1 + 1 / (n - n1))); hit = lambda v: (v < 0.05).mean(); held = []
                for i, j in ((calm, rest), (rest, calm)):
                    x, y = i[rng.integers(0, len(i), (D, N))], j[rng.integers(0, len(j), (D, N))]; held.append(both_sides(C[x], A[x], k, C[y], B[y], k, true=C[i].mean() - C[j].mean()))
                w = np.zeros((2 * n, 2, 1)); w[:n, 0, 0], w[n:, 0, 0], w[:n, 1, 0], w[n:, 1, 0] = A, C, B, B
                rows.append({"dataset": name, "setting": setting, "measure": m, "scorer_1": a + 1, "scorer_2": b + 1, "referee": r + 1, "no_repair": hit(welch(A[g1], B[g2])), "false_one_side": hit(regression(w, 0, 1, 0, g1, g2[:, :k] + n, g2[:, k:] + n)), "false_both": hit(both_sides(C[g1], A[g1], k, C[g2], B[g2], k)), "held": np.mean(held),
                             "found_both": hit(both_sides(C[g1], A[g1], k, C[g2], B[g2], k, plant)), "found_only_referee_nights": hit(welch(C[g1[:, :k]] + plant, C[g2[:, :k]])), "found_all_by_referee": hit(welch(C[g1] + plant, C[g2]))})
            for a, b in itertools.permutations(range(p), 2):
                x, y = c[:, a, q], c[:, b, q]
                for u in (10, 20, 30, 40):
                    s = rng.permuted(np.tile(np.arange(n), (D, 1)), axis=1)[:, :u]; xs, ys = x[s], y[s]; dx, dy = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True); ss = (dy ** 2).sum(1); be = (dx * dy).sum(1) / ss; far = y.mean() - ys.mean(1)
                    e = abs(xs.mean(1) + be * far - x.mean()); se = np.sqrt(((dx - be[:, None] * dy) ** 2).sum(1) / (u - 2) * (1 / u - 1 / n + far ** 2 / ss)).mean(); g = abs(x.mean() - y.mean()); one.append({"dataset": name, "gap_in_se": g / se, "single_worse": (e > g).mean()})
    o = pd.DataFrame(one); o["gap"] = pd.cut(o.gap_in_se, [0, 1, 1.5, 2, 3, 1000], labels=["under 1", "1 to 1.5", "1.5 to 2", "2 to 3", "over 3"]); t = o.groupby("gap", observed=True).single_worse.agg(["size", "mean", "max"]).reset_index(); t.to_csv(OUT / "R_single.csv", index=False, float_format="%.5g"); print(t.round(3).to_string(index=False))
    d = pd.DataFrame(rows); by = d.groupby(["dataset", "setting", "measure"], sort=False).mean(numeric_only=True); g = by.groupby(["dataset", "setting"], sort=False)
    out = pd.DataFrame({"no_repair": g.no_repair.mean(), "one_side_mean": g.false_one_side.mean(), "both_lowest": g.false_both.min(), "both_highest": g.false_both.max(), "both_worst": d.groupby(["dataset", "setting"], sort=False).false_both.max(), "held_lowest": g.held.min(), "found_both": g.found_both.mean(), "found_only_referee": g.found_only_referee_nights.mean(), "found_all": g.found_all_by_referee.mean()}).reset_index()
    out.to_csv(OUT / "R_summary.csv", index=False, float_format="%.5g"); print("\n== R_summary\n", out.round(3).to_string(index=False)); return d


LABS = {"tst": (388.4, 400.8, 158), "efficiency": (84.8, 86.6, 147), "waso": (43.8, 52.6, 94), "n1_share": (7.3, 8.5, 104), "n2_share": (50.2, 52.6, 104), "n3_share": (19.0, 21.8, 107), "rem_share": (18.5, 19.6, 108)}     # Boulos 2019, table 2: 95% interval and number of healthy groups


def wider(e, se, sd, v, df=50):
    """p value once the spread between scorers (sd, with v degrees of freedom) is added to the standard error."""
    a, b = np.square(se), sd ** 2
    return 2 * stats.t.sf(np.abs(e) / np.sqrt(a + b), (a + b) ** 2 / (a ** 2 / df + b ** 2 / v))


def part_s(S):
    """Published findings whose groups had different scorers, with the scorer spread added to the margin of error."""
    rng, D, rows = np.random.default_rng(SEED), 2000, []; spread = lambda m: (LABS[m][1] - LABS[m][0]) / 3.92 * np.sqrt(LABS[m][2])
    for name, c in {**S, "ISRUC-Sleep": isruc()}.items():
        sd, v = gap_sd(S, name if name in S else None); n, p, _ = c.shape; n1 = n // 2
        for m in ("tst", "waso", "n1", "n2", "n3", "rem", "efficiency", "n1_share", "n2_share", "n3_share", "rem_share"):
            q, r = M.index(m), []
            for a, b in itertools.permutations(range(p), 2):
                z = rng.permuted(np.tile(np.arange(n), (D, 1)), axis=1); x, y = c[:, a, q][z[:, :n1]], c[:, b, q][z[:, n1:]]; e, se = x.mean(1) - y.mean(1), np.sqrt(x.var(1, ddof=1) / n1 + y.var(1, ddof=1) / (n - n1)); r.append([(2 * stats.t.sf(abs(e / se), n - 2) < 0.05).mean(), (wider(e, se, sd[q], v, n - 2) < 0.05).mean(), (wider(e, se, spread(m) * np.sqrt(2), 90, n - 2) < 0.05).mean() if m in LABS else np.nan])
            rows.append({"dataset": name, "measure": m, "false_before": np.mean(r, 0)[0], "false_after": np.mean(r, 0)[1], "false_after_lab": np.mean(r, 0)[2], "worst_pair_lab": np.max(r, 0)[2], "worst_pair_after": np.max(r, 0)[1]})
    k = pd.DataFrame(rows); k.to_csv(OUT / "S_check.csv", index=False, float_format="%.5g"); print("\n== S_check\n", k.groupby("dataset", sort=False).agg({"false_before": "mean", "false_after": ["mean", "max"], "worst_pair_after": "max", "false_after_lab": ["mean", "max"], "worst_pair_lab": "max"}).round(3).to_string())
    d = pd.read_csv(HERE.parent / "survey/different_scorers.csv"); sd, v = gap_sd(S); d["difference"] = d.average_2 - d.average_1; norm = d.against == "norms"
    d["scorer_spread"] = d.measure.map(lambda m: sd[M.index(m)]) * np.where(norm, np.sqrt(0.5), 1); other = ~d.compared_with.str.contains(r"\bown\b"); lab = d.measure.map(spread).where(other); d["lab_spread"] = lab * np.where(norm, 1, np.sqrt(2))
    d["p_before"] = wider(d.difference, d.se, 0 * d.se, v, 30); d["p_scorer"] = wider(d.difference, d.se, d.scorer_spread, v, 30); d["p_lab"] = wider(d.difference, d.se, d.lab_spread, 90, 30); t = stats.t.isf(0.025, v)
    d["half_interval_after"] = 2.1 * np.hypot(d.se, d.scorer_spread); d["verdict"] = np.select([(d.p_scorer < 0.05) & (d.p_lab < 0.05), d.p_scorer < 0.05], ["holds", "holds for the scorer only"], "no longer supported")
    return d.drop(columns=["pmcid", "doi", "se_from"])


def part_u(S):
    """Added after an outside review: nights to rescore when a referee does both groups, false findings at 50 per half with the noise taken out of the gap, and how the chances in part N depend on the spread."""
    rng = np.random.default_rng(SEED); need, proj = [], []; D = 1000; sets = {**S, "ISRUC-Sleep": isruc()}
    for name, c in sets.items():
        n, s, _ = c.shape
        for q, m in enumerate(MAIN[:7]):
            pairs = list(itertools.permutations(range(s), 2)); r2 = np.mean([np.corrcoef(c[:, a, q], c[:, b, q])[0, 1] for a, b in itertools.combinations(range(s), 2)]) ** 2
            found = lambda N, k: stats.norm.sf(1.96 - 2.8 / np.sqrt(r2 + (1 - r2) * N * (1 / k + (1 / k - 1 / N) / (k - 3)))); r = {"dataset": name, "measure": m, "r2": r2}
            for N in (50, 100, 200):
                k = next(k for k in range(4, N + 1) if found(N, k) >= 0.7); r[f"needed_of_{N}"] = k; r[f"found_with_20_of_{N}"] = found(N, 20)
                if N < 200:                                        # check by simulation: B scored everything, A rescored k (or 20) nights of each group
                    for tag, u in (("needed", k), ("20", 20)):
                        hit = []
                        for a, b in pairs:
                            z = rng.integers(0, n, (D, 2 * N)); g1, g2 = z[:, :N], z[:, N:]; A, B = c[:, a, q], c[:, b, q]; plant = 2.8 * np.sqrt(A.var(ddof=1) * 2 / N); hit.append((both_sides(A[g1], B[g1], u, A[g2], B[g2], u, plant) < 0.05).mean())
                        r[f"simulated_{tag}_of_{N}"] = np.mean(hit)
            r.update({f"referee_only_of_{N}": next(k for k in range(1, N + 1) if stats.norm.sf(1.96 - 2.8 * np.sqrt(k / N)) >= 0.7) for N in (50, 100, 200)}); need.append(r)
    for name, c in S.items():
        n, s, _ = c.shape
        for q, m in enumerate(MAIN[:7]):
            x = c[:, :, q]; res = x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean(); mean = x.mean(0).var(ddof=1); noise = (res ** 2).sum() / ((n - 1) * (s - 1)) / n; keep = np.sqrt(max(mean - noise, 0) / mean); w = c.copy(); w[:, :, q] = x - (1 - keep) * (x.mean(0) - x.mean())
            f = lambda c: np.mean([false_rate(c, a, b, q, rng, 50, 50, 1.0, True) for a, b in itertools.permutations(range(s), 2)]); proj.append({"dataset": name, "measure": m, "share_of_gap_kept": keep, "as_measured": f(c), "noise_removed": f(w)})
    few = []                                                   # is there a smallest safe number of nights? groups 1 and 2 by different scorers, a referee who isn't either of them (or who has changed by half an SD)
    for name in ("Dreem apnea", "Wearanize+", "ISRUC-Sleep"):
        c = sets[name]; n, s, _ = c.shape; n1 = n // 2; jobs = list(itertools.permutations(range(s), 3)) if s > 2 else [(0, 1, 0), (1, 0, 1), (0, 0, 1), (1, 1, 0)]
        for q, m in enumerate(MAIN[:7]):
            for k in (5, 8, 10, 15, 20, 25, 40):
                if k <= n1:
                    v = []
                    for a, b, r in jobs:
                        z = rng.permuted(np.tile(np.arange(n), (4000 if s == 2 else 1000, 1)), axis=1); g1, g2 = z[:, :n1], z[:, n1:]; A, B, C = c[:, a, q], c[:, b, q], c[:, r, q]; v.append((both_sides(C[g1], A[g1], k, C[g2], B[g2], k) < 0.05).mean())
                    few.append({"dataset": name, "measure": m, "nights_per_group": k, "false": np.mean(v), "worst_job": max(v)})
    t = pd.DataFrame(few).groupby(["dataset", "nights_per_group"], sort=False).agg(lowest=("false", "min"), highest=("false", "max"), worst_job=("worst_job", "max")).reset_index(); few = t
    sd, dfs = gap_sd(S); d = pd.read_csv(HERE.parent / "results/N.csv"); d = d[d.counted.astype(bool)]; i = d.measure.map(M.index).to_numpy(); lo, hi = np.sqrt(dfs / stats.chi2.isf([0.025, 0.975], dfs)); rows = []
    for tag, z in (("low end of the spread", lo), ("as estimated", 1.0), ("high end of the spread", hi)):
        v = stats.t(dfs).cdf((1.96 * d.se - d["difference"].abs()) / (sd[i] * z)); rows.append({"spread": tag, "times": z, "all": v.mean(), **{k: v[(d.design == k).to_numpy()].mean() for k in d.design.unique()}})
    for nm, r in (("nights", need), ("projection", proj), ("spread", rows), ("few_nights", few)):
        pd.DataFrame(r).to_csv(OUT / f"U_{nm}.csv", index=False, float_format="%.5g"); print(f"\n== U_{nm}\n", pd.DataFrame(r).round(3).to_string(index=False))
    return pd.DataFrame(need)


def part_v(S):
    """Healthy people against published normal values (Boulos 2019, table 2, shares of total sleep), once per scorer. The design many patient studies use."""
    norm = {"18-34": {"n1_share": (6.0, 5.3, 6.7), "n2_share": (51.3, 49.6, 52.9), "n3_share": (21.4, 20.0, 22.8), "rem_share": (19.8, 18.8, 20.8)},
            "35-49": {"n1_share": (8.0, 6.9, 9.2), "n2_share": (52.2, 50.6, 53.8), "n3_share": (20.4, 18.5, 22.2), "rem_share": (19.3, 18.2, 20.3)}}
    rows = []
    for name, ages in (("Dreem healthy", ("18-34", "35-49")), ("Wearanize+", ("18-34",))):
        c = S[name]
        for age in ages:
            for m, (mid, lo, hi) in norm[age].items():
                for k in range(c.shape[1]):
                    x = 100 * c[:, k, MAIN.index(m[:-6])] / c[:, k, MAIN.index("tst")]; se = np.hypot(x.std(ddof=1) / np.sqrt(len(x)), (hi - lo) / 3.92)
                    rows.append({"dataset": name, "ages": age, "measure": m, "normal": mid, "scorer": k + 1, "average": x.mean(), "difference": x.mean() - mid, "p": 2 * stats.t.sf(abs(x.mean() - mid) / se, len(x) - 1)})
    return pd.DataFrame(rows)


def agreement(S):
    """Cohen's kappa per pair over all pieces, and the time shift at which two scorers match best."""
    def kappa(a, b):
        k = (a >= 0) & (b >= 0); a, b = a[k], b[k]; po = (a == b).mean(); pe = sum((a == s).mean() * (b == s).mean() for s in range(5)); return (po - pe) / (1 - pe)
    d = json.load(open(DATA / "wearanize/Manual_sleep_scores_2_sets.json")).values(); num = lambda x: np.array([-1 if v is None or v != v or v not in (0, 1, 2, 3, 4) else int(v) for v in x])
    sets = {"Wearanize+": [np.array([num(v["ManualScores_1"]), num(v["ManualScores_2"])]) for v in d if v.get("ManualScores_1") and v.get("ManualScores_2") and len(v["ManualScores_1"]) == len(v["ManualScores_2"])]}
    for name, w in (("Dreem healthy", "dodh"), ("Dreem apnea", "dodo")):
        dirs = sorted((DATA / "dreem-scores/scorers" / w).iterdir()); sets[name] = [np.array([json.load(open(x / f.name)) for x in dirs]) for f in sorted(dirs[0].glob("*.json"))]
    def lean(i, j):
        """Per stage: net difference as a share of all epochs that only one of the two gave this stage. 0 is fully balanced, 1 fully one-sided."""
        z = [n[[i, j]][:, (n >= 0).all(0)] for n in nights]; one = lambda s, a, b: sum(((n[a] == s) & (n[b] != s)).sum() for n in z)
        return {f"lean_{m}": abs(one(s, 0, 1) - one(s, 1, 0)) / (one(s, 0, 1) + one(s, 1, 0)) for s, m in enumerate(("wake", "n1", "n2", "n3", "rem"))}
    rows = []
    for name, nights in sets.items():
        for i, j in itertools.combinations(range(len(nights[0])), 2):
            best = [max((0, -1, 1, -2, 2), key=lambda s: kappa(n[i][max(0, s):n.shape[1] + min(0, s)], n[j][max(0, -s):n.shape[1] + min(0, -s)])) for n in nights]
            al = [(n[i][max(0, s):n.shape[1] + min(0, s)], n[j][max(0, -s):n.shape[1] + min(0, -s)]) for n, s in zip(nights, best)]
            gap = np.mean([((x > 0) & (y >= 0)).sum() / 2 - ((y > 0) & (x >= 0)).sum() / 2 for x, y in al])
            sl = np.array([[(n[x] > 0)[(n[i] >= 0) & (n[j] >= 0)].sum() for x in (i, j)] for n in nights]); more = (sl[:, 0] > sl[:, 1]).sum()
            rows.append({"dataset": name, "pair": f"{i+1}-{j+1}", "nights": len(nights), "kappa": kappa(np.concatenate([n[i] for n in nights]), np.concatenate([n[j] for n in nights])), "nights_best_when_shifted": sum(b != 0 for b in best), "kappa_when_shifted": kappa(*(np.concatenate(z) for z in zip(*al))), "sleep_gap_when_shifted": gap, "nights_first_scored_more_sleep": more, **lean(i, j)})
    return pd.DataFrame(rows)


def ipa():
    import mne
    rows = []; code = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}; f = DATA / "psg-ipa"; nights = []
    for n in range(1, 6):
        one = []
        for way, s in itertools.product(("manual", "semiauto"), range(1, 13)):
            a = mne.read_annotations(f / f"SN{n}_SleepStages_{way}_scorer{s}.edf"); st = np.full(3000, -1)
            for o, du, x in zip(a.onset, a.duration, a.description):
                w = x.split()[-1].upper().replace("SLEEP STAGE ", "")
                if w in code:
                    st[int(round(o / 30)):int(round((o + du) / 30))] = code[w]
            one.append(st)
        nights.append(np.array(one))
    both = cube(nights); one, two = both[:, :12], both[:, 12:]; rep = []                      # the same people, the same nights, a second time
    for q, m in enumerate(MAIN):
        x, y = one[:, :, q].mean(0), two[:, :, q].mean(0)
        rep.append({"measure": m, "nights": len(both), "correlation_between_passes": np.corrcoef(x, y)[0, 1], "same_person_moved": abs(x - y).mean(), "two_people_apart": np.mean([abs(i - j) for i, j in itertools.combinations(x, 2)])})
    pd.DataFrame(rep).to_csv(OUT / "ipa_repeat.csv", index=False, float_format="%.5g"); print(pd.DataFrame(rep).round(2).to_string(index=False))
    c = cube([n[:12] for n in nights])
    for q, m in enumerate(MAIN):
        mean = c[:, :, q].mean(0)
        rows.append({"measure": m, "nights": len(c), "typical": np.mean([abs(a - b) for a, b in itertools.combinations(mean, 2)]), "furthest": np.ptp(mean), "lowest": mean.min(), "highest": mean.max()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    want = sys.argv[1:] or ["A", "B", "C", "D", "F", "G", "H", "J", "L", "M", "agreement", "ipa", "N", "O", "P", "Q", "R", "U", "V"]   # E, I and S are no longer behind the paper, run them by name
    OUT.mkdir(exist_ok=True); S = {k: f() for k, f in SETS.items()}
    names = [f.stem[:8] for f in sorted((DATA / "dreem-scores/scorers/dodh/scorer_1").glob("*.json"))]
    assert len(names) == len(S["Dreem healthy"]); ODD[:] = [names.index("095d6e40"), names.index("aa160c78")]
    print({k: v.shape for k, v in S.items()})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    for w in want:
        r = ipa() if w == "ipa" else {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e, "F": part_f, "G": part_g, "H": part_h, "I": part_i, "J": part_j, "L": part_l, "M": part_m, "N": part_n, "O": part_o, "P": part_p, "Q": part_q, "R": part_r, "S": part_s, "U": part_u, "V": part_v, "agreement": agreement}[w](S)
        r.to_csv(OUT / f"{w}.csv", index=False, float_format="%.5g"); print(f"\n== {w}\n", r.round(3).to_string(index=False))
