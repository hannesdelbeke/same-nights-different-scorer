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
    n1, n2, k = len(one), two.sum(), both.sum(); gap = a[both] - b[both]
    parts = [-one / n1, b[both] / n2 + gap / k, b[rest] / n2]                     # what each night adds to the estimate
    parts = [p for p in parts if len(p)]; v = [len(p) * p.var(ddof=1) for p in parts]
    est, se = sum(p.sum() for p in parts), np.sqrt(sum(v)); df = sum(v) ** 2 / sum(x ** 2 / (len(p) - 1) for x, p in zip(v, parts)); h = stats.t.isf(0.025, df) * se
    naive = b[two].mean() - one.mean()
    return {"unrepaired": naive, "gap_a_minus_b": gap.mean(), "shared_nights": int(k), "repaired": est, "lo": est - h, "hi": est + h, "p": 2 * stats.t.sf(abs(est / se), df)}


if __name__ == "__main__":
    t = pd.read_csv(sys.argv[1])
    for k, v in repair(t.group, t.scorer_a, t.scorer_b).items():
        print(f"{k:15} {v:.4g}")
    s = t[(t.group == 2) & t.scorer_a.notna()]; gap = s.scorer_a - s.scorer_b; far = (gap - gap.median()).abs(); odd = far > 5 * max(far.median(), 1e-9)
    if len(s) < 10:
        print("warning: fewer than 10 shared nights, so one failed scoring can spoil the result")
    for i in gap[odd].index:
        print(f"check line {i + 2} for a failed scoring: A minus B is {gap[i]:.4g}, against a median of {gap.median():.4g}")
