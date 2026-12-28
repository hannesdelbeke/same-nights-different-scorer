#!/usr/bin/env python3
"""Written by a separate AI that saw only the text of an earlier, longer version of the paper, kept unchanged apart from this note.
The columns marked ms are the numbers of that version. Its total sleep row in part 6 was then corrected in the paper.

Independent recalculation of 'Same Nights, Different Scorer', from the methods text only.
Usage: python3 recalc.py DATA_FOLDER      (reads files only; numpy, pandas, scipy)"""
import json
import sys
import time
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

T0 = time.time()
RNG = np.random.default_rng(20261228)
ROOT = Path(sys.argv[1])
MEAS = ["Total sleep", "WASO", "N1", "N2", "N3", "REM", "Efficiency"]
ALPHA = 0.05
pd.set_option("display.width", 220, "display.max_columns", 40)


# ------------------------------------------------------------------ loading
def clean(seq, mapping):
    """Any label list -> int array, -1 for everything that is not a stage."""
    out = np.full(len(seq), -1, dtype=int)
    for i, v in enumerate(seq):
        try:
            out[i] = mapping.get(float(v), -1)
        except (TypeError, ValueError):
            pass
    return out


STD = {0.0: 0, 1.0: 1, 2.0: 2, 3.0: 3, 4.0: 4}
ISR = {0.0: 0, 1.0: 1, 2.0: 2, 3.0: 3, 5.0: 4}


def common(arrs):
    """Stack scorers, cut to the shortest, keep epochs that everybody labelled."""
    n = min(map(len, arrs))
    a = np.stack([x[:n] for x in arrs])
    return a[:, (a >= 0).all(axis=0)]


def load_dreem(name):
    dirs = [ROOT / "dreem-scores" / "scorers" / name / f"scorer_{i}" for i in range(1, 6)]
    names = sorted(set.intersection(*[{p.name for p in d.glob("*.json")} for d in dirs]))
    return [common([clean(json.loads((d / f).read_text()), STD) for d in dirs]) for f in names]


def load_wearanize():
    raw = json.loads((ROOT / "wearanize" / "Manual_sleep_scores_2_sets.json").read_text())
    nights = []
    for person in raw.values():
        if not isinstance(person, dict):
            continue
        a, b = person.get("ManualScores_1"), person.get("ManualScores_2")
        if not isinstance(a, list) or not isinstance(b, list) or not a or len(a) != len(b):
            continue
        c = common([clean(a, STD), clean(b, STD)])
        if c.shape[1] >= 480:
            nights.append(c)
    return nights


def load_isruc():
    nights = []
    for i in range(1, 101):
        ps = [ROOT / "isruc" / f"{i}_{s}.txt" for s in (1, 2)]
        if all(p.exists() for p in ps):
            nights.append(common([clean(p.read_text(errors="replace").split(), ISR) for p in ps]))
    return nights


def measures(h):
    asleep = np.flatnonzero(h > 0)
    tst = len(asleep) / 2
    waso = np.sum(h[asleep[0]:asleep[-1] + 1] == 0) / 2 if len(asleep) else 0.0
    return [tst, waso] + [np.sum(h == s) / 2 for s in (1, 2, 3, 4)] + [200 * tst / len(h)]


NIGHTS = {"Dreem healthy": load_dreem("dodh"), "Dreem apnea": load_dreem("dodo"),
          "Wearanize+": load_wearanize(), "ISRUC": load_isruc()}
# X[dataset] has shape (scorers, nights, 7 measures)
X = {d: np.array([[measures(h) for h in night] for night in ns]).transpose(1, 0, 2)
     for d, ns in NIGHTS.items()}
MAIN3 = ["Dreem healthy", "Dreem apnea", "Wearanize+"]


# --------------------------------------------------------------- statistics
# A group summary is (mean, V, W): V = variance of the mean, W = sum(V_i^2 / df_i),
# so that Satterthwaite df = (V1 + V2)^2 / (W1 + W2). Axis 1 = nights.
def plain(x):
    n = x.shape[1]
    v = x.var(axis=1, ddof=1) / n
    return x.mean(axis=1), v, v * v / (n - 1)


def regress_from_sums(ym, xm, sxx, sxy, syy, k, xall_mean, xall_var, n):
    sxx = np.maximum(sxx, 1e-9)
    b = sxy / sxx
    s2 = np.maximum(syy - b * sxy, 0) / (k - 2)
    gap = xall_mean - xm
    v_line = s2 * (1 / k + gap ** 2 / sxx)      # residual error + slope error, k-2 df
    v_all = b ** 2 * xall_var / n               # sampling of the whole group, n-1 df
    return ym + b * gap, v_line + v_all, v_line ** 2 / (k - 2) + v_all ** 2 / (n - 1)


def repaired(y, x, xall):
    """Regression estimator for double sampling: y, x on shared nights, xall on all."""
    ym, xm = y.mean(axis=1), x.mean(axis=1)
    dy, dx = y - ym[:, None], x - xm[:, None]
    return regress_from_sums(ym, xm, (dx * dx).sum(1), (dx * dy).sum(1), (dy * dy).sum(1),
                             y.shape[1], xall.mean(axis=1), xall.var(axis=1, ddof=1),
                             xall.shape[1])


def conclusion(g1, g2):
    """+1 / -1 significant with that direction (g2 - g1), 0 not significant."""
    diff, v = g2[0] - g1[0], np.maximum(g1[1] + g2[1], 1e-12)
    df = v ** 2 / np.maximum(g1[2] + g2[2], 1e-300)
    p = 2 * special.stdtr(df, -np.abs(diff) / np.sqrt(v))
    return np.sign(diff) * (p < ALPHA)


def rate(g1, g2):
    return (conclusion(g1, g2) != 0).mean(axis=0)


def split(n, reps):
    """Random halves; with an odd number the second half is the larger one."""
    order = np.argsort(RNG.random((reps, n)), axis=1)
    return order[:, :n // 2], order[:, n // 2:]


def pc(v):
    return "-" if v is None else f"{100 * v:.0f}%"


def title(s):
    print(f"\n=== {s}   [{time.time() - T0:.0f}s]")


def show(rows, cols):
    print(pd.DataFrame(rows, columns=cols).to_string(index=False))


print("Nights and scorers used:",
      "; ".join(f"{d}: {x.shape[1]} nights x {x.shape[0]}" for d, x in X.items()))
print("Every 'ms' column is the number in the manuscript.")

# ------------------------------------------------------------------ 1. gaps
title("1. Table A1: gap between two scorers' averages (min; efficiency in points)")
MS_A1 = {"Dreem healthy": ([11, 10, 9, 17, 16, 12], [24, 23, 18, 41, 36, 24]),
         "Dreem apnea": ([12, 9, 20, 19, 20, 5], [20, 18, 36, 45, 41, 9]),
         "Wearanize+": ([37, 28, 8, 16, 14, 15], None)}
rows = []
for d, x in X.items():
    avg = x.mean(axis=1)
    g = np.array([np.abs(avg[a] - avg[b]) for a, b in combinations(range(len(x)), 2)])
    typ, far = MS_A1.get(d, (None, None))
    for j, m in enumerate(MEAS):
        rows.append([d, m, f"{g[:, j].mean():.1f}", typ[j] if typ and j < 6 else "-",
                     f"{g[:, j].max():.1f}" if len(g) > 1 else "-",
                     far[j] if far and j < 6 else "-"])
show(rows, ["dataset", "measure", "typical", "ms", "furthest", "ms"])

# -------------------------------------------------------- 2. false findings
title("2. Table A2: false findings in random halves")
MS_A2 = {"Dreem healthy": ([5, 4, 4, 6, 4, 5, 4], [7, 6, 10, 19, 13, 14, 7]),
         "Dreem apnea": ([5, 5, 5, 5, 5, 5, 5], [8, 9, 70, 24, 43, 7, 10]),
         "Wearanize+": ([5, 5, 6, 5, 5, 5, 4], [64, 97, 79, 29, 63, 69, 99])}


def halves(x, reps=4000):
    i1, i2 = split(x.shape[1], reps)
    s1 = [plain(s[i1]) for s in x]
    s2 = [plain(s[i2]) for s in x]
    one = np.mean([rate(s1[a], s2[a]) for a in range(len(x))], axis=0)
    two = np.array([rate(s1[a], s2[b]) for a, b in permutations(range(len(x)), 2)])
    return one, two


FF = {d: halves(x) for d, x in X.items()}
rows = []
for d in MAIN3:
    one, two = FF[d]
    for j, m in enumerate(MEAS):
        rows.append([d, m, pc(one[j]), f"{MS_A2[d][0][j]}%", pc(two[:, j].mean()),
                     f"{MS_A2[d][1][j]}%", f"{pc(two[:, j].min())} to {pc(two[:, j].max())}"])
show(rows, ["dataset", "measure", "one scorer", "ms", "two scorers", "ms", "range over pairs"])

# --------------------------------------------------------------- 3. Table I
title("3. Table I: apnea against healthy, 20 of 55 apnea nights rescored")
MS_1 = [(11.5, 4.7, 12, 14, 16), (8.7, 3.5, 0, 6, 16), (19.6, 2.2, 76, 9, 20),
        (18.8, 6.9, 40, 10, 14), (20.4, 5.5, 58, 19, 15), (4.9, 2.6, 20, 14, 16),
        (2.4, 1.0, 28, 16, 14)]
xo, xh = X["Dreem apnea"], X["Dreem healthy"]
healthy = [plain(s[None]) for s in xh]
apnea = [plain(s[None]) for s in xo]
draw = np.argsort(RNG.random((2000, xo.shape[1])), axis=1)[:, :20]
eb, ea, wb, wa = [], [], [], []
for a, b in permutations(range(5), 2):          # a = first scorer (the target), b = second
    fix = repaired(xo[a][draw], xo[b][draw], xo[b][None])
    eb.append(np.abs(apnea[b][0] - apnea[a][0])[0])
    ea.append(np.abs(fix[0] - apnea[a][0]).mean(axis=0))
    for h in healthy:
        target = conclusion(h, apnea[a])
        wb.append((conclusion(h, apnea[b]) != target)[0])
        wa.append((conclusion(h, fix) != target).mean(axis=0))
eb, ea, wb, wa = map(np.array, (eb, ea, wb, wa))
rows = [[m, f"{eb[:, j].mean():.1f}", MS_1[j][0], f"{ea[:, j].mean():.1f}", MS_1[j][1],
         pc(wb[:, j].mean()), f"{MS_1[j][2]}%", pc(wa[:, j].mean()), f"{MS_1[j][3]}%",
         f"{(ea[:, j] < eb[:, j]).sum()}/20", f"{MS_1[j][4]}/20"] for j, m in enumerate(MEAS)]
show(rows, ["measure", "err before", "ms", "err after", "ms", "wrong before", "ms",
            "wrong after", "ms", "improved", "ms"])


# ---------------------------------------------------------- 4 and 5. repairs
def one_group(xa, xb, reps, k=20, shift=0.0):
    """a did group 1; b did group 2; a (possibly drifted) rescored k of group 2."""
    i1, i2 = split(xa.shape[0], reps)
    s = i2[:, :k]
    return rate(plain(xa[i1]), repaired(xa[s] + shift, xb[s], xb[i2]))


def both_groups(xa, xb, xr, reps, k=20):
    """a did group 1; b did group 2; referee r rescored k nights of each."""
    i1, i2 = split(xa.shape[0], reps)
    s1, s2 = i1[:, :k], i2[:, :k]
    return rate(repaired(xr[s1], xa[s1], xa[i1]), repaired(xr[s2], xb[s2], xb[i2]))


title("4. ISRUC: false findings without repair and with 20 shared nights in one group")
xi = X["ISRUC"]
fixed = np.mean([one_group(xi[a], xi[b], 5000) for a, b in ((0, 1), (1, 0))], axis=0)
ms_none = ["about 5%", "about 5%", "66%", "20%", "14%", "about 5%", "about 5%"]
show([[m, pc(FF["ISRUC"][1][:, j].mean()), ms_none[j], pc(fixed[j]), "4 to 6%"]
      for j, m in enumerate(MEAS)], ["measure", "no repair", "ms", "20 shared", "ms"])

title("5a. Both groups rescored (20 each) by a third person, Dreem apnea, all 60 ordered trios")
trio = np.array([both_groups(xo[a], xo[b], xo[r], 1000) for a, b, r in permutations(range(5), 3)])
show([[m, f"{100 * trio[:, j].mean():.1f}%", "5%", f"{100 * trio[:, j].max():.1f}%"]
      for j, m in enumerate(MEAS)], ["measure", "false findings", "ms", "worst trio"])
print("(Each single trio has 1,000 splits, so 'worst trio' includes about 1.4 points of"
      " simulation error up or down.)")

title("5b. Table III: first scorer's new scores shifted by half an SD, 20 nights per group")
MS_3 = {"Dreem apnea": (24, 40, 5), "Wearanize+": (71, 55, 5), "ISRUC": (18, 61, 5)}
rows = []
for d, ms in MS_3.items():
    x = X[d]
    prs = list(permutations(range(len(x)), 2))
    reps = 10000 // len(prs)
    second, both = [], []
    for a, b in prs:
        shift = 0.5 * x[a].std(axis=0, ddof=1)
        second.append(one_group(x[a], x[b], reps, shift=shift))
        both.append(both_groups(x[a], x[b], x[a] + shift, reps))
    second, both = np.mean(second, axis=0), np.mean(both, axis=0)
    rows.append([d, pc(FF[d][1].mean()), f"{ms[0]}%", pc(second.mean()), f"{ms[1]}%",
                 f"{100 * both.mean():.1f}%", f"{ms[2]}%",
                 f"{100 * both.min():.1f} to {100 * both.max():.1f}%"])
show(rows, ["dataset", "no repair", "ms", "2nd group rescored", "ms", "both rescored", "ms",
            "both: range over measures"])


# -------------------------------------------------------------- 6. Table IV
# Formula. With correlation r between referee and original scorer (unit SD), the repaired
# mean of a group has variance (1-r^2)*[1/k + (1/k-1/n)/(k-3)] + r^2/n; the middle term is
# the expected cost of estimating the slope for normal data. Power from the noncentral t.
def t_power(ncp, df):
    return stats.nct.sf(stats.t.ppf(1 - ALPHA / 2, df), df, ncp)


def effect80(n):
    """Difference in SD units that one scorer finds 80% of the time, n per group."""
    return optimize.brentq(lambda e: t_power(e * np.sqrt(n / 2), 2 * n - 2) - 0.8, 0.01, 3)


def formula_power(r, n, k):
    k = np.asarray(k, float)
    v1 = (1 - r * r) * (1 / k + (1 / k - 1 / n) / (k - 3))
    v2 = r * r / n
    v = 2 * (v1 + v2)
    df = v ** 2 / (2 * (v1 ** 2 / (k - 2) + v2 ** 2 / (n - 1)))
    return t_power(effect80(n) / np.sqrt(v), df)


def formula_k(r, n):
    ks = np.arange(5, n + 1)
    return int(ks[np.argmax(formula_power(r, n, ks) >= 0.70)])


def sim_power(x, js, n, total=6000):
    """Power for a grid of k. b scored both groups, a is the referee. Running sums give
    every k from the same draws. The true difference is added on the referee's scale; adding
    it to b's scores too would change nothing, as each group has its own regression line."""
    ks = np.unique(np.round(np.linspace(5, n, min(n - 4, 60))).astype(int))
    kk = ks[None, :, None].astype(float)
    prs = list(permutations(range(len(x)), 2))
    reps = total // len(prs)
    power, single = np.zeros((len(ks), len(js))), np.zeros(len(js))
    for a, b in prs:
        ya = x[a][:, js] - x[a][:, js].mean(axis=0)
        xb = x[b][:, js] - x[b][:, js].mean(axis=0)
        delta = effect80(n) * ya.std(axis=0)
        fix, full = [], []
        for add in (0.0, delta):
            idx = RNG.integers(0, x.shape[1], (reps, n))
            yy, xx = ya[idx], xb[idx]

            def run(z):
                return np.cumsum(z, axis=1)[:, ks - 1]

            ym, xm = run(yy) / kk, run(xx) / kk
            g = regress_from_sums(ym, xm, run(xx * xx) - kk * xm ** 2, run(xx * yy) - kk * xm * ym,
                                  run(yy * yy) - kk * ym ** 2, kk, xx.mean(axis=1)[:, None],
                                  xx.var(axis=1, ddof=1)[:, None], n)
            fix.append((g[0] + add, g[1], g[2]))
            f = plain(yy)
            full.append((f[0] + add, f[1], f[2]))
        power += (conclusion(*fix) > 0).mean(axis=0) / len(prs)
        single += (conclusion(*full) > 0).mean(axis=0) / len(prs)
    return ks, power, single


def crossing(ks, pw, level=0.70):
    """Nights where simulated power passes the level (midpoint of first and last crossing)."""
    ok = pw >= level
    if not ok[-1]:
        return np.nan
    if ok.all():
        return float(ks[0])

    def at(i):
        if i == 0:
            return float(ks[0])
        return ks[i - 1] + (level - pw[i - 1]) / (pw[i] - pw[i - 1]) * (ks[i] - ks[i - 1])

    return (at(int(np.argmax(ok))) + at(int(np.flatnonzero(~ok)[-1]) + 1)) / 2


title("6. Table IV: nights of each group to rescore for 70% power (one scorer would have 80%)")
MS_4 = {("N3", 50): "29 to 39", ("N3", 100): "57 to 77", ("N3", 200): "113 to 153",
        ("N1", 50): "33 to 40", ("N1", 100): "64 to 79", ("N1", 200): "128 to 156",
        ("Total sleep", 50): "9 to 18", ("Total sleep", 100): "16 to 34",
        ("Total sleep", 200): "30 to 67"}
JS = [4, 2, 0]
SIZES = (50, 100, 200)
corr = {d: np.mean([[np.corrcoef(x[a][:, j], x[b][:, j])[0, 1] for j in JS]
                    for a, b in combinations(range(len(x)), 2)], axis=0) for d, x in X.items()}
sims = {(d, n): sim_power(x, JS, n) for d, x in X.items() for n in SIZES}
rows, detail = [], []
for q, j in enumerate(JS):
    for n in SIZES:
        fk, sk = [], []
        for d in X:
            ks, pw, single = sims[d, n]
            k_f, k_s = formula_k(corr[d][q], n), crossing(ks, pw[:, q])
            fk.append(k_f)
            sk.append(k_s)
            detail.append([MEAS[j], n, d, f"{corr[d][q]:.2f}", k_f,
                           "over n" if np.isnan(k_s) else int(np.ceil(k_s)),
                           pc(np.interp(k_f, ks, pw[:, q])), pc(single[q])])
        good = [int(np.ceil(s)) for s in sk if not np.isnan(s)]
        s_txt = (f"{min(good)} to {max(good)}" if good else "none") + \
                ("" if len(good) == len(sk) else " (some over n)")
        rows.append([MEAS[j], n, f"{min(fk)} to {max(fk)}", s_txt, MS_4[MEAS[j], n]])
show(rows, ["measure", "n per group", "formula", "simulation", "ms"])
print("\nPer dataset (r = mean correlation over scorer pairs):")
show(detail, ["measure", "n", "dataset", "r", "k formula", "k simulation",
              "sim power at formula k", "sim power one scorer"])
only = []
for n in SIZES:
    ks = np.arange(5, n + 1)
    only.append(int(ks[np.argmax(t_power(effect80(n) * np.sqrt(ks / 2), 2 * ks - 2) >= 0.70)]))
print(f"\nOnly the referee's nights, formula: {only}   ms: [40, 79, 158]")
for j, ms in ((0, "61 to 73%"), (4, "25 to 43%")):
    q = JS.index(j)
    f = [float(formula_power(corr[d][q], 100, 20)) for d in X]
    s = [np.interp(20, sims[d, 100][0], sims[d, 100][1][:, q]) for d in X]
    print(f"Power with 20 of 100 nights, {MEAS[j]}: formula {pc(min(f))} to {pc(max(f))}, "
          f"simulation {pc(min(s))} to {pc(max(s))}   ms: {ms}")

# ------------------------------------------------------------- 7. gap curve
title("7. Gap curve (three datasets pooled, noise removed, t curve)")
MS_7 = {"N3": (14, 37), "Total sleep": (12, 31)}


def habit_variance(x):
    """Variance of scorers' averages minus the part due to scorer-by-night variation."""
    s, n, _ = x.shape
    res = x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) \
        + x.mean(axis=(0, 1), keepdims=True)
    noise = (res ** 2).sum(axis=(0, 1)) / ((s - 1) * (n - 1))
    return x.mean(axis=1).var(axis=0, ddof=1) - noise / n


w = np.array([len(X[d]) - 1 for d in MAIN3])
df9 = int(w.sum())
pooled = (w[:, None] * np.array([habit_variance(X[d]) for d in MAIN3])).sum(axis=0) / df9
gap_sd = np.sqrt(2 * np.maximum(pooled, 0))
q50, q90 = stats.t.ppf([0.75, 0.95], df9)
show([[m, f"{gap_sd[j]:.1f}", f"{q50 * gap_sd[j]:.1f}", MS_7.get(m, ("-", "-"))[0],
       f"{q90 * gap_sd[j]:.1f}", MS_7.get(m, ("-", "-"))[1]] for j, m in enumerate(MEAS)],
     ["measure", "curve scale", "half within", "ms", "nine in ten within", "ms"])
lo, hi = np.sqrt(df9 / stats.chi2.ppf([0.975, 0.025], df9))
print(f"Degrees of freedom: {df9} (ms: 9). Spread that fits them: {lo:.2f} to {hi:.2f} times"
      " the estimate (ms: 0.69 to 1.83)")

# ----------------------------------------------------------------- 8. kappa
title("8. Cohen's kappa, five stages, commonly scored epochs")


def kappa(tab):
    n = tab.sum()
    po, pe = np.trace(tab) / n, (tab.sum(0) * tab.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


MS_8 = {"Dreem healthy": "0.71 (0.63 to 0.77)", "Dreem apnea": "0.69 (0.64 to 0.73)",
        "Wearanize+": "0.70", "ISRUC": "-"}
rows = []
for d, nights in NIGHTS.items():
    pool, per_night = [], []
    for a, b in combinations(range(len(nights[0])), 2):
        tabs = np.array([np.bincount(h[a] * 5 + h[b], minlength=25).reshape(5, 5)
                         for h in nights])
        pool.append(kappa(tabs.sum(axis=0)))
        per_night.append(np.nanmean([kappa(t) for t in tabs]))
    rows.append([d, f"{np.mean(pool):.2f} ({min(pool):.2f} to {max(pool):.2f})",
                 f"{np.mean(per_night):.2f} ({min(per_night):.2f} to {max(per_night):.2f})",
                 MS_8[d]])
show(rows, ["dataset", "all epochs pooled (pairs)", "mean of nights (pairs)", "ms"])
print("(The text does not say whether kappa is pooled or averaged per night; both are shown.)")
print(f"\nDone in {time.time() - T0:.0f}s")
