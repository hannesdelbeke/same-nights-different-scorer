#!/usr/bin/env python3
"""Repair a group comparison whose two groups were scored by different people.

python repair.py table.csv        One row per night (one night per person), one sleep measure. Two kinds of table:

Both groups rescored (advised). Columns: group (1 or 2), original, referee.
  One person, the referee, rescored random nights of each group, mixed and without knowing the group. Leave referee empty for the other nights.
Second group rescored. Columns: group (1 or 2), scorer_a, scorer_b.
  A did all of group 1, B all of group 2, and A also scored random nights of group 2. Leave the rest empty.
  Only valid if A still scores as before, which is hard to check. A changed habit gave 40 to 61% false findings in our tests.

Rules, tested in the paper:
  1. Decide on the repair before looking at the gap. Repairing only when the gap looks clear brings false findings back.
  2. Pick the nights at random. 20 per group is a cautious lower limit against false findings, finding real differences takes more (Table S6 of the supplement). Never pick the easy nights, and never drop a night because the scorers disagree.
  3. If one person can rescore everybody, do that instead and use an ordinary test. Not for the same people under two conditions.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats


def repair(group, a, b):
    """Difference (group 2 minus group 1) as scorer A would have found it, with 95% interval and p."""
    group, a, b = np.asarray(group), np.asarray(a, float), np.asarray(b, float)
    one, two = a[group == 1], group == 2; both = two & np.isfinite(a); rest = two & ~np.isfinite(a)
    if set(group.tolist()) != {1, 2}:
        raise ValueError("the group column must hold 1 and 2, both present, and nothing else")
    if len(one) < 2 or np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("needs at least 2 people in group 1, and no infinite values")
    if np.isnan(one).any() or np.isnan(b[two]).any() or both.sum() < 4 or rest.sum() == 1:
        raise ValueError("needs A for all of group 1, B for all of group 2, A for at least 4 nights of group 2, and not exactly one night left unshared")
    n1, n2, k = len(one), two.sum(), both.sum(); da, db = a[both] - a[both].mean(), b[both] - b[both].mean(); ss = (db ** 2).sum()
    if ss == 0:
        raise ValueError("scorer_b gave the same value on every shared night, so the repair can't work")
    slope, gap = (da * db).sum() / ss, a[both] - b[both]                           # how A's value moves with B's, from the shared nights
    far = b[two].mean() - b[both].mean(); mean2 = a[both].mean() + slope * far       # group 2 as A would have scored it (double-sampling regression estimator)
    res = ((da - slope * db) ** 2).sum() / (k - 2); v1, v2 = one.var(ddof=1) / n1, res * (1 / k - 1 / n2 + far ** 2 / ss) + a[both].var(ddof=1) / n2
    est, se = mean2 - one.mean(), np.sqrt(v1 + v2); df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (k - 2)); h = stats.t.isf(0.025, df) * se
    naive = b[two].mean() - one.mean()
    return {"unrepaired": naive, "gap_a_minus_b": gap.mean(), "repair_se": np.sqrt(res * (1 / k - 1 / n2 + far ** 2 / ss)), "slope": slope, "shared_nights": int(k), "repaired": est, "lo": est - h, "hi": est + h, "p": 2 * stats.t.sf(abs(est / se), df)}


def repair_both(group, original, referee):
    """Difference (group 2 minus group 1) on the referee's scale, with 95% interval and p."""
    group, o, r = np.asarray(group), np.asarray(original, float), np.asarray(referee, float); parts = []
    if set(group.tolist()) != {1, 2} or not np.isfinite(o).all() or np.isinf(r).any():
        raise ValueError("needs groups 1 and 2, the original score of every night, and no infinite values")
    for g in (1, 2):
        x, y = r[group == g], o[group == g]; s = np.isfinite(x); k, n = s.sum(), len(y)
        if k < 4:
            raise ValueError("needs at least 4 rescored nights in each group")
        dx, dy = x[s] - x[s].mean(), y[s] - y[s].mean(); ss = (dy ** 2).sum()
        if ss == 0:
            raise ValueError("the original scorer gave the same value on every rescored night of a group, so the repair can't work")
        slope, far = (dx * dy).sum() / ss, y.mean() - y[s].mean()
        parts.append((x[s].mean() + slope * far, ((dx - slope * dy) ** 2).sum() / (k - 2) * (1 / k - 1 / n + far ** 2 / ss) + x[s].var(ddof=1) / n, k - 2, k))
    (m1, v1, d1, k1), (m2, v2, d2, k2) = parts; est, se = m2 - m1, np.sqrt(v1 + v2); df = (v1 + v2) ** 2 / (v1 ** 2 / d1 + v2 ** 2 / d2); h = stats.t.isf(0.025, df) * se
    return {"unrepaired": o[group == 2].mean() - o[group == 1].mean(), "rescored_1": int(k1), "rescored_2": int(k2), "repaired": est, "lo": est - h, "hi": est + h, "p": 2 * stats.t.sf(abs(est / se), df)}


if __name__ == "__main__":
    t = pd.read_csv(sys.argv[1])
    if "referee" in t:
        out = repair_both(t.group, t.original, t.referee)
        for k, v in out.items():
            print(f"{k:15} {v:.4g}")
        for g in (1, 2):
            if out[f"rescored_{g}"] < min(20, (t.group == g).sum()):
                print(f"warning: fewer than 20 rescored nights in group {g}")
        sys.exit()
    for k, v in repair(t.group, t.scorer_a, t.scorer_b).items():
        print(f"{k:15} {v:.4g}")
    s = t[(t.group == 2) & t.scorer_a.notna()]; gap = s.scorer_a - s.scorer_b; far = (gap - gap.median()).abs(); odd = far > 5 * max(far.median(), 1e-9)
    if len(s) < 20:
        print("warning: fewer than 20 shared nights. In our tests with 10, false findings reached 8% for one measure, and one failed scoring can spoil the result")
    for i in gap[odd].index:
        print(f"check line {i + 2} for a clear mistake such as a scoring that stopped halfway (never drop it only because A and B disagree): A minus B is {gap[i]:.4g}, against a median of {gap.median():.4g}")
