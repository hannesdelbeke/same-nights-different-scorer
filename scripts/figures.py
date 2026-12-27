#!/usr/bin/env python3
"""Draw the three figures. python figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import human_scorers as h

OUT = h.HERE.parent / "figures"; OUT.mkdir(exist_ok=True)
BLUE, INK, SOFT, GRID = "#257de0", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
S = {k: f() for k, f in h.SETS.items()}


def save(f, name):
    f.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); f.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight"); plt.close(f)


# 1: the apnea night whose spread in N3 is the median one, chosen by rule and not by eye
c = S["Dreem apnea"]; spread = np.ptp(c[:, :, 4], axis=1); n = int(np.argsort(spread)[len(spread) // 2])
dirs = sorted((h.DATA / "dreem-scores/scorers/dodo").iterdir()); rec = sorted(dirs[0].glob("*.json"))[n].name
f, ax = plt.subplots(5, 1, figsize=(6.7, 4.3), sharex=True)
LEVEL = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
m = np.array([json.load(open(d / rec)) for d in dirs]); m = m[:, (m >= 0).all(0)]
for s, a in enumerate(ax):
    y = np.array([LEVEL[int(v)] for v in m[s]]); t = np.arange(len(y)) / 120
    a.step(t, y, color=SOFT, lw=0.7, where="post"); a.fill_between(t, -0.35, 0.35, where=y == 0, step="post", color=BLUE, lw=0)
    a.set_yticks(range(5), ["N3", "N2", "N1", "REM", "Wake"], fontsize=6.5); a.set_ylim(-0.5, 4.4); a.tick_params(length=0)
    a.set_title(f"Scorer {s+1}: {c[n, s, 4]:.0f} min of deep sleep (N3), {c[n, s, 0]:.0f} min of sleep", loc="left", fontsize=8.5, color=INK, pad=2)
ax[-1].set_xlabel("Hours of recording"); f.tight_layout(h_pad=0.6); save(f, "one_night_five_scorers")
print("night", rec[:8], "N3", c[n, :, 4], "sleep", c[n, :, 0], "spread", spread[n], "median spread", np.median(spread))

# 2: each scorer's average against the average of all scorers of the same nights
f, ax = plt.subplots(1, 3, figsize=(6.7, 2.1), sharex=True, sharey=True)
for a, (q, name) in zip(ax, ((0, "Total sleep"), (2, "N1"), (4, "Deep sleep (N3)"))):
    a.axvline(0, color=SOFT, lw=0.8)
    for y, (k, c) in enumerate(S.items()):
        v = c[:, :, q].mean(0); v = v - v.mean(); a.plot([v.min(), v.max()], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        a.scatter(v, [y] * len(v), s=42, color=BLUE, edgecolor="white", lw=1, zorder=3)
        a.text(v.max() + 3, y, f"{np.ptp(v):.0f}", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(3), [f"{k}\n{len(c)} nights" for k, c in S.items()]); a.set_ylim(2.5, -0.5); a.set_title(name, loc="left", fontsize=9); a.tick_params(length=0); a.grid(axis="x", color=GRID, lw=0.5); a.set_axisbelow(True)
ax[1].set_xlabel("Minutes above or below the average of the scorers"); f.tight_layout(w_pad=1); save(f, "scorer_averages")

# 3: apnea against healthy, 25 ways
r = pd.read_csv(h.OUT / "C_all_25.csv"); names = [("tst", "Total sleep"), ("waso", "Wake after onset"), ("rem", "REM"), ("n1", "N1"), ("n2", "N2"), ("n3", "Deep sleep (N3)")]
f, a = plt.subplots(figsize=(6.7, 2.9)); a.axvline(0, color=SOFT, lw=0.8); rng = np.random.default_rng(1)
for y, (k, name) in enumerate(names):
    d = r[r.measure == k].sort_values("difference"); j = y + np.tile([-0.2, 0, 0.2], 9)[:25]; sig = (d.p < 0.05).to_numpy()
    a.scatter(d.difference[sig], j[sig], s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=3, label="p < 0.05" if not y else None)
    a.scatter(d.difference[~sig], j[~sig], s=22, facecolor="white", edgecolor=SOFT, lw=0.9, zorder=2, label="not significant" if not y else None)
a.set_yticks(range(6), [n for _, n in names]); a.set_ylim(5.6, -0.6); a.tick_params(length=0); a.grid(axis="x", color=GRID, lw=0.5); a.set_axisbelow(True)
a.set_xlabel("Apnea minus healthy, minutes per night"); a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2); save(f, "apnea_healthy_25_ways")
