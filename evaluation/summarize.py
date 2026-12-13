"""Validate and aggregate saved evaluation scores using the standard library."""
import csv
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean


def summarize():
    with Path(__file__).with_name("scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {"numeric": 135, "descriptive": 55, "compare": 10}
    if Counter(row["qtype"] for row in rows) != groups or len({r["qid"] for r in rows}) != 200:
        raise ValueError("Check question IDs and type counts")
    print("metric              overall numeric descriptive compare")
    for metric in list(rows[0])[2:]:
        values = [float(r[metric]) for r in rows]
        if not all(isfinite(x) and 0 <= x <= 1 for x in values):
            raise ValueError(metric)
        averages = [fmean(values)] + [
            fmean(float(r[metric]) for r in rows if r["qtype"] == group) for group in groups
        ]
        print(f"{metric:20}", "  ".join(f"{x:.4f}" for x in averages))


if __name__ == "__main__":
    summarize()
