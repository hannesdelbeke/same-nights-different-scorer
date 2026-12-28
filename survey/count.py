#!/usr/bin/env python3
"""Count Table 1 of the paper from sample.csv, with 95% Wilson intervals. Writes ../results/K.csv"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = [r for r in csv.DictReader(open(HERE / "sample.csv", encoding="utf-8")) if r["eligible"] == "yes"]; n, z = len(R), 1.96
with open(HERE.parent / "results/K.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["item", "papers", "of", "percent", "lo", "hi"])
    for k in ("scorers_stated", "allocation_known", "said_outright", "blind_stated", "agreement_reported"):
        x = sum(int(r[k]) for r in R); p = x / n; m = (p + z * z / 2 / n) / (1 + z * z / n); h = z * (p * (1 - p) / n + z * z / 4 / n / n) ** 0.5 / (1 + z * z / n)
        w.writerow([k, x, n, *(round(100 * v, 1) for v in (p, m - h, m + h))]); print(k, x, "of", n)
