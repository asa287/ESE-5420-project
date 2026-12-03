"""Reproduce the paired precision gains reported at rho=0.9 using saved refits."""

import csv
import random
from pathlib import Path
from statistics import mean, quantiles

RESULTS = Path(__file__).resolve().parents[1] / "analysis_results/simulation_replicates.csv"


def report_gain(rows, method):
    pairs = {}
    for row in rows:
        if float(row["rho"]) != 0.9:
            continue
        if row["setting"] not in (f"{method}_min", f"{method}_1se"):
            continue
        replicate = int(row["replicate"])
        pair = pairs.setdefault(replicate, {})
        if row["setting"] in pair:
            raise ValueError(f"Duplicate setting in replicate {replicate}")
        pair[row["setting"]] = float(row["precision"])

    if len(pairs) != 30 or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError(f"Expected 30 complete paired datasets for {method}")
    gains = [
        pairs[i][f"{method}_1se"] - pairs[i][f"{method}_min"]
        for i in sorted(pairs)
    ]
    rng = random.Random(5420)
    draws = [mean(rng.choices(gains, k=len(gains))) for _ in range(2000)]
    percentiles = quantiles(draws, n=1000, method="inclusive")
    print(f"{method}: {mean(gains):.3f} (95% CI {percentiles[24]:.3f}, {percentiles[974]:.3f})")


if __name__ == "__main__":
    with RESULTS.open(newline="") as source:
        rows = list(csv.DictReader(source))
    for method in ("lasso", "elastic_net"):
        report_gain(rows, method)
