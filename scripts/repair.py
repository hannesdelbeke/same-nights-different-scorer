#!/usr/bin/env python3
"""Repair a group comparison whose two groups were scored by different people.

python repair.py table.csv        columns: group (1 or 2), scorer_a, scorer_b. One row per night (one night per person), one sleep measure.
Scorer A did all of group 1, scorer B all of group 2, and A also scored some randomly chosen nights of group 2.
Leave scorer_b empty for group 1, and scorer_a empty for the nights of group 2 that A didn't score.
If A can score all of group 2, do that instead: an ordinary test on A's scores is then better. Not for the same people under two conditions.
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
    return {"unrepaired": naive, "gap_a_minus_b": gap.mean(), "slope": slope, "shared_nights": int(k), "repaired": est, "lo": est - h, "hi": est + h, "p": 2 * stats.t.sf(abs(est / se), df)}


if __name__ == "__main__":
    t = pd.read_csv(sys.argv[1])
    for k, v in repair(t.group, t.scorer_a, t.scorer_b).items():
        print(f"{k:15} {v:.4g}")
    s = t[(t.group == 2) & t.scorer_a.notna()]; gap = s.scorer_a - s.scorer_b; far = (gap - gap.median()).abs(); odd = far > 5 * max(far.median(), 1e-9)
    if len(s) < 20:
        print("warning: fewer than 20 shared nights. In our tests with 10, false findings reached 8% for one measure, and one failed scoring can spoil the result")
    for i in gap[odd].index:
        print(f"check line {i + 2} for a failed scoring: A minus B is {gap[i]:.4g}, against a median of {gap.median():.4g}")
