#!/usr/bin/env python3
"""Draw the six figures. python figures.py"""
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


# 1: the apnea night whose spread in N3 is the median one. Two nights tie, so of those the one whose spread in total sleep is closer to the median
c = S["Dreem apnea"]; spread = np.ptp(c[:, :, 4], axis=1); ts = np.ptp(c[:, :, 0], axis=1); n = int(np.lexsort((abs(ts - np.median(ts)), abs(spread - np.median(spread))))[0])
dirs = sorted((h.DATA / "dreem-scores/scorers/dodo").iterdir()); rec = sorted(dirs[0].glob("*.json"))[n].name
f, ax = plt.subplots(5, 1, figsize=(6.7, 4.0), sharex=True)
LEVEL = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
m = np.array([json.load(open(d / rec)) for d in dirs]); m = m[:, (m >= 0).all(0)]
for s, a in enumerate(ax):
    y = np.array([LEVEL[int(v)] for v in m[s]]); t = np.arange(len(y)) / 120
    a.step(t, y, color=SOFT, lw=0.7, where="post"); a.fill_between(t, -0.35, 0.35, where=y == 0, step="post", color=BLUE, lw=0)
    a.set_yticks(range(5), ["N3", "N2", "N1", "REM", "Wake"], fontsize=6.5); a.set_ylim(-0.5, 4.4); a.tick_params(length=0)
    a.set_title(f"Scorer {s+1}: {c[n, s, 4]:.0f} min of deep sleep (N3), {c[n, s, 0]:.0f} min of sleep", loc="left", fontsize=8.5, color=INK, pad=2)
ax[-1].set_xlabel("Hours of recording"); f.tight_layout(h_pad=0.6); save(f, "one_night_five_scorers")
print("night", rec[:8], "N3", c[n, :, 4], "sleep", c[n, :, 0], "spread", spread[n], "median spread", np.median(spread), "sleep spread", ts[n], "median", np.median(ts))

# 2: each scorer's average against the average of all scorers of the same nights
f, ax = plt.subplots(1, 3, figsize=(6.7, 2.1), sharex=True, sharey=True)
for a, (q, name) in zip(ax, ((0, "Total sleep"), (2, "Lightest sleep (N1)"), (4, "Deep sleep (N3)"))):
    a.axvline(0, color=SOFT, lw=0.8)
    for y, (k, c) in enumerate(S.items()):
        v = c[:, :, q].mean(0); v = v - v.mean(); a.plot([v.min(), v.max()], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        a.scatter(v, [y] * len(v), s=42, color=BLUE, edgecolor="white", lw=1, zorder=3)
        a.text(v.max() + 3, y, f"{np.ptp(v):.0f}", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(3), [f"{k}\n{len(c)} nights" for k, c in S.items()]); a.set_ylim(2.5, -0.5); a.set_title(name, loc="left", fontsize=9); a.tick_params(length=0); a.grid(axis="x", color=GRID, lw=0.5); a.set_axisbelow(True)
ax[1].set_xlabel("Minutes above or below the average of the scorers"); f.tight_layout(w_pad=1); save(f, "scorer_averages")

# 3: apnea against healthy, 25 ways
r = pd.read_csv(h.OUT / "C_all_25.csv"); names = [("tst", "Total sleep"), ("n1", "Lightest sleep (N1)"), ("n3", "Deep sleep (N3)")]
f, a = plt.subplots(figsize=(6.7, 2.1)); a.axvline(0, color=SOFT, lw=0.8); rng = np.random.default_rng(1)
for y, (k, name) in enumerate(names):
    d = r[r.measure == k].sort_values("difference"); j = y + np.tile([-0.2, 0, 0.2], 9)[:25]; sig = (d.p < 0.05).to_numpy()
    a.scatter(d.difference[sig], j[sig], s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=3, label="significant (p < 0.05)" if not y else None)
    a.scatter(d.difference[~sig], j[~sig], s=22, facecolor="white", edgecolor=SOFT, lw=0.9, zorder=2, label="not significant" if not y else None)
a.set_yticks(range(3), [n for _, n in names]); a.set_ylim(2.5, -0.5); a.tick_params(length=0); a.grid(axis="x", color=GRID, lw=0.5); a.set_axisbelow(True)
a.set_xlabel("← less in the apnea group      minutes per night      more in the apnea group →"); a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2); save(f, "apnea_healthy_25_ways")

# 4: false findings with a different scorer per half, before and after the repair (20 shared nights, 10 in the small healthy set)
b = pd.read_csv(h.OUT / "B.csv"); b = b[~b.projected].set_index(["dataset", "measure"]); j = pd.read_csv(h.OUT / "M.csv").set_index(["dataset", "measure", "shared"]).false_regression
f, ax = plt.subplots(1, 3, figsize=(6.7, 2.2), sharex=True, sharey=True)
for a, (k, name) in zip(ax, (("tst", "Total sleep"), ("n1", "Lightest sleep (N1)"), ("n3", "Deep sleep (N3)"))):
    a.axvline(5, color=SOFT, lw=0.8, ls=(0, (3, 2)))
    for y, d in enumerate(S):
        x0 = 100 * b.loc[(d, k), "two_scorers"]; x1 = 100 * j.get((d, k, 20), j.get((d, k, 10)))
        a.plot([x1, x0], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round"); a.scatter(x0, y, s=48, color=BLUE, edgecolor="white", lw=1, zorder=3, label="Different scorer per half" if not y else None)
        a.scatter(x1, y, s=34, facecolor="white", edgecolor=INK, lw=1.1, zorder=4, label="After the repair" if not y else None); a.text(x0 + 5, y, f"{x0:.0f}%", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(3), ["Dreem healthy", "Dreem apnea", "Wearanize+"]); a.set_ylim(2.5, -0.5); a.set_xlim(0, 100); a.set_xticks([0, 50, 100], ["0%", "50%", "100%"]); a.set_title(name, loc="left", fontsize=9); a.tick_params(length=0)
ax[1].set_xlabel("Share of random splits with a false finding (dashed line: 5%, expected by chance)"); f.tight_layout(w_pad=1, rect=(0, 0, 1, 0.92))
f.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, handletextpad=0.2); save(f, "false_findings_repaired")

# 5: the gap curve for deep sleep with the measured pairs under it, and how easily the significant findings of the survey would be lost
from scipy import stats
sd, dof = h.gap_sd(S); q = 4; t = stats.t(dof); x = np.linspace(-60, 60, 400); f, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
half = sd[q] * t.ppf(0.75); a.fill_between(x, t.pdf(x / sd[q]), where=abs(x) <= half, color=BLUE, alpha=0.25, lw=0); a.plot(x, t.pdf(x / sd[q]), color=BLUE, lw=1.6)
g = np.array([c[:, i, q].mean() - c[:, k, q].mean() for c in S.values() for i in range(c.shape[1]) for k in range(i)]); a.scatter(np.r_[g, -g], np.full(2 * len(g), -0.025), s=9, color=INK, alpha=0.45, lw=0)
a.text(0, 0.13, f"half of all pairs:\nwithin {half:.0f} min", ha="center", fontsize=7.5); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("Gap between two scorers' averages, min of deep sleep"); a.set_title("How far apart two scorers are", loc="left", fontsize=9)
d = pd.read_csv(h.OUT / "N.csv"); v = d[d.counted].chance_if_different_scorers.clip(upper=0.4999); b.hist(100 * v, bins=np.arange(0, 51, 5), color=BLUE, edgecolor="white", lw=1)
b.set_xlabel("Chance of losing significance, %"); b.set_ylabel(f"Findings, of {len(v)}"); b.set_title("If the groups had different scorers", loc="left", fontsize=9); b.tick_params(length=0); b.grid(axis="y", color=GRID, lw=0.5); b.set_axisbelow(True); f.tight_layout(w_pad=2); save(f, "gap_curve")

# 6: when the repair lowers the error. One dot per measure, ordered pair of scorers and number of shared nights
e = pd.read_csv(h.OUT / "Q.csv"); f, ax = plt.subplots(1, 3, figsize=(6.7, 2.3), sharex=True, sharey=True); g = np.array([0.02, 60])
for a, (name, v) in zip(ax, e.groupby("dataset", sort=False)):
    a.fill_between(g, g, 60, color=GRID, alpha=0.55, lw=0); a.plot(g, g, color=SOFT, lw=0.9, ls=(0, (3, 2))); a.axvline(1, color=SOFT, lw=0.8)
    a.scatter(v.gap_in_se.clip(lower=0.03), v.error_after / v.claimed_se, s=8, color=BLUE, alpha=0.5, lw=0); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.025, 50); a.set_ylim(0.25, 40); a.tick_params(length=0, which="both"); a.minorticks_off()
    a.set_xticks([0.1, 1, 10], ["0.1", "1", "10"]); a.set_yticks([1, 10], ["1", "10"]); a.set_title(name + (", the test" if name.startswith("ISRUC") else ""), loc="left", fontsize=9)
ax[0].text(0.035, 14, "error got larger", fontsize=7.5, color=SOFT); ax[0].text(3, 0.32, "error got smaller", fontsize=7.5, color=SOFT); ax[0].set_ylabel("Error after the repair"); ax[1].set_xlabel("True gap between the two scorers (both in the repair's standard errors)"); f.tight_layout(w_pad=1); save(f, "repair_rule")

# 4b: the same without the repair, for the short paper
b = pd.read_csv(h.OUT / "B.csv"); b = b[~b.projected].set_index(["dataset", "measure"])
f, ax = plt.subplots(1, 3, figsize=(6.7, 2.0), sharex=True, sharey=True)
for a, (k, name) in zip(ax, (("n3", "Deep sleep (N3)"), ("n1", "Lightest sleep (N1)"), ("tst", "Total sleep"))):
    v = [100 * b.loc[(d, k), "two_scorers"] for d in S]; a.barh(range(3), v, height=0.5, color=BLUE, zorder=2); a.axvline(5, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=3)
    for y, x in enumerate(v): a.text(x + 2.5, y, f"{x:.0f}%", va="center", fontsize=8, color=INK)
    a.set_yticks(range(3), ["Dreem healthy", "Dreem apnea", "Wearanize+"]); a.set_ylim(2.5, -0.5); a.set_xlim(0, 100); a.set_xticks([0, 50, 100], ["0%", "50%", "100%"]); a.set_title(name, loc="left", fontsize=9); a.tick_params(length=0)
ax[1].set_xlabel("Share of random splits with a false finding (dashed line: 5%, expected by chance)"); f.tight_layout(w_pad=1); save(f, "false_findings")

# 7: healthy people against published normal values, once per scorer
v = pd.read_csv(h.OUT / "V.csv"); v = v[((v.dataset == "Dreem healthy") & (v.ages == "35-49")) | (v.dataset == "Wearanize+")]
f, ax = plt.subplots(1, 2, figsize=(6.7, 2.1), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.28})
for a, (d, m, name, band) in zip(ax, (("Dreem healthy", "n3_share", "Deep sleep, 25 healthy adults", (18.5, 22.2)), ("Wearanize+", "n1_share", "Lightest sleep, 96 healthy adults", (5.3, 6.7)))):
    r = v[(v.dataset == d) & (v.measure == m)]; a.axvspan(*band, color=GRID, lw=0); a.axvline(r.normal.iloc[0], color=SOFT, lw=0.9)
    for y, (_, x) in enumerate(r.iterrows()):
        s = x.p < 0.05; a.scatter(x.average, y, s=44, color=BLUE if s else "white", edgecolor="white" if s else INK, lw=1, zorder=3); a.text(x.average, y - 0.27, f"{x.average:.0f}%", ha="center", fontsize=7.5, color=INK)
    a.set_yticks(range(len(r)), [f"Scorer {k}" for k in r.scorer]); a.set_ylim(len(r) - 0.5, -0.8); a.set_title(name, loc="left", fontsize=9); a.tick_params(length=0); a.set_xlabel("Share of total sleep, %")
ax[0].set_xlim(10, 26); ax[1].set_xlim(3, 12); save(f, "against_normal_values")
