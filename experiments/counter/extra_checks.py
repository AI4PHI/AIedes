"""Extra Counter comparisons from saved predictions (no training).

1. ar_inputs.csv: the autoregressive Counter with the published daily climate
   inputs (90 daily values) and with weekly inputs (13 weekly means), scored at
   new traps (published trap folds) and at new sites (site folds), next to the
   observed-history and climate-only Counters. Trap folds: seed-averaged
   predictions on the 5,036 rows of Table 2. Site folds: from
   site_validation_weekly.py (results/site_validation/weekly_autoregressive.csv).
2. neighbour_baseline.csv: on trap folds, how well the mean count of training
   traps of the same site group in the same week predicts a held-out trap.

    PYTHONPATH=src python -m experiments.counter.extra_checks

Inputs: results/trap_validation/predictions.csv (site_validation.py --folds trap),
results/autoregressive_weekly_jobs/ (autoregressive_weekly_map.py train),
results/site_validation/weekly_autoregressive.csv, results/evaluation/reconstruction_predictions.csv.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from AIedes.evaluation.counter_eval import compute_metrics_from_arrays

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "extra_checks"
METRICS = ["r2", "log_r2", "accuracy"]
SEEDS = range(1, 6)


def scores(target, prediction):
    values = compute_metrics_from_arrays(np.asarray(target), np.asarray(prediction))
    return {m: values[m] for m in METRICS}


def trap_fold_table():
    """Published trap folds: one held-out trap at a monitored site."""
    table = pd.read_csv(RESULTS / "trap_validation/predictions.csv").set_index("row_id")
    weekly = []
    for path in sorted(RESULTS.glob("autoregressive_weekly_jobs/weekly_seed*_fold*/fold*/test_predictions.csv")):
        frame = pd.read_csv(path)
        frame["seed"] = int(re.search(r"seed(\d+)", str(path)).group(1))
        weekly.append(frame)
    weekly = pd.concat(weekly).groupby("row_id").agg(target=("target", "first"), prediction=("prediction", "mean"),
                                                     seeds=("seed", "nunique"))
    table = table.join(weekly, rsuffix="_weekly")
    if not (table.seeds == len(SEEDS)).all() or not np.allclose(table.target, table.target_weekly, atol=1e-3):
        raise ValueError("weekly autoregressive predictions do not cover every trap-fold row with five seeds")
    cohort = table[table.table2_cohort]
    published = lambda name: cohort[[f"{name}:published:seed{s}" for s in SEEDS]].mean(axis=1)
    models = {"observed_history": published("observed_history"), "climate_only": published("climate_only"),
              "autoregressive_daily": published("autoregressive"), "autoregressive_weekly": cohort.prediction}
    return [dict(target="new trap (trap folds)", model=name, n=len(cohort), **scores(cohort.target, p))
            for name, p in models.items()]


def site_fold_table():
    """Site folds: a held-out site. Published configurations, dropout 0.2 as published for the weekly model."""
    weekly = pd.read_csv(RESULTS / "site_validation/weekly_autoregressive.csv").pivot(
        index="model", columns="metric", values="value")
    metrics = pd.read_csv(RESULTS / "site_validation/metrics.csv")
    published = metrics[metrics.selection.eq("published") & metrics.scope.eq("pooled")].pivot(
        index="model", columns="metric", values="value")
    rows = {"observed_history": published.loc["observed_history"], "climate_only": weekly.loc["climate_only"],
            "autoregressive_daily": weekly.loc["autoregressive_daily"],
            "autoregressive_weekly": weekly.loc["autoregressive_weekly_dropout0.2"]}
    return [dict(target="new site (site folds)", model=name, n=5036,  # Table 2 rows, as in site_validation.py
                  **{m: row[m] for m in METRICS})
            for name, row in rows.items()]


def neighbour_baseline():
    """Mean count of training traps in the same site group and week, versus the Counters."""
    table = pd.read_csv(RESULTS / "trap_validation/predictions.csv")
    dates = pd.read_csv(RESULTS / "evaluation/reconstruction_predictions.csv", usecols=["row_id", "date"])
    table = table.merge(dates, on="row_id", how="left")
    table = table[table.table2_cohort].reset_index(drop=True)
    pairs = table[["row_id", "id_trap", "site_group", "fold", "date", "target"]]
    pairs = pairs.merge(pairs, on=["site_group", "date"], suffixes=("", "_other"))
    pairs = pairs[pairs.fold != pairs.fold_other]  # the other trap is in training for this row
    table["neighbour"] = table.row_id.map(pairs.groupby("row_id").target_other.mean())
    covered = table[table.neighbour.notna()]
    rows = []
    for name in ["observed_history", "climate_only", "autoregressive"]:
        prediction = covered[[f"{name}:published:seed{s}" for s in SEEDS]].mean(axis=1)
        rows.append(dict(model=name, n=len(covered), n_cohort=len(table), **scores(covered.target, prediction)))
    rows.append(dict(model="neighbour_mean", n=len(covered), n_cohort=len(table),
                     **scores(covered.target, covered.neighbour)))
    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ar_inputs = pd.DataFrame(trap_fold_table() + site_fold_table())
    ar_inputs.to_csv(OUTPUT / "ar_inputs.csv", index=False, float_format="%.4f")
    neighbour = neighbour_baseline()
    neighbour.to_csv(OUTPUT / "neighbour_baseline.csv", index=False, float_format="%.4f")
    print(ar_inputs.round(3).to_string(index=False), "\n")
    print(neighbour.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
