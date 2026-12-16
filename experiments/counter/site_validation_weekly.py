"""Extra check, added after the first site-validation scores: weekly autoregressive models.

The published autoregressive model uses 90 daily values per climate variable and
the published climate-only model 13 weekly means, so comparing them mixes two
effects. Here the autoregressive model also gets weekly means. With dropout 0 it
differs from the published climate-only model only by the predicted egg lags.

These models take no part in the selection in site_validation.py, whose rules
were fixed beforehand. Run after it, on the same folds:

    python -m experiments.counter.site_validation_weekly
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

from AIedes.experiment_runner import run_jobs
from AIedes.utils.counter_experiment import read_json
from experiments.counter import site_validation as sv

WEEKLY = [sv.with_id(dict(sv.DEFAULT_CANDIDATE, weekly=True, dropout=dropout)) for dropout in (0.0, 0.2)]
sv.AUTOREGRESSIVE = sv.AUTOREGRESSIVE + WEEKLY  # so that sv.execute() trains them recursively


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    workers = parser.parse_args().workers
    os.nice(19)
    config = sv.load_protocol(sv.HERE / "config.json")
    frame = pd.read_pickle(sv.OUTPUT / "data_audit/observations.pkl")
    published = {c["id"]: c for c in sv.grid(config) + sv.AUTOREGRESSIVE}
    reference = sv.make_job(sv.OUTPUT, published[sv.PUBLISHED["climate_only"]], [1], 1, config, None)
    experiment_id = read_json(f"{reference['folder']}/done.json")["experiment_id"]
    job = lambda c, held_out, seed: sv.make_job(sv.OUTPUT, c, held_out, seed, config, experiment_id)

    tests = lambda c: [job(c, [fold], seed) for fold in sv.FOLDS for seed in config["final_seeds"]]
    screening = [job(c, pair, config["screen_seed"]) for c in WEEKLY for pair in itertools.combinations(sv.FOLDS, 2)]
    run_jobs([j for c in WEEKLY for j in tests(c)] + screening, sv.OUTPUT, workers, job_function=sv.execute)

    models = {"climate_only": published[sv.PUBLISHED["climate_only"]],
              "autoregressive_daily": published[sv.PUBLISHED["autoregressive"]],
              **{f"autoregressive_weekly_dropout{c['dropout']}": c for c in WEEKLY}}
    for name, candidate in models.items():  # mean of the five seeds
        frame[name] = pd.concat([sv.read_fit(j) for j in tests(candidate)]).groupby(level=0).mean()
    cohort = frame[frame.table2_cohort].reset_index(drop=True)
    score = lambda rows, name: np.array([sv.compute_metrics_from_arrays(rows.weeklyRates, rows[name])[m]
                                         for m in sv.METRICS], float)
    sites = list(cohort.groupby("site_group").indices.values())
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = [cohort.iloc[np.concatenate([sites[i] for i in rng.integers(len(sites), size=len(sites))])]
             for _ in range(config["bootstrap_samples"])]
    validation = sv.score_screening(frame, screening).groupby("config_id")[["r2", "log_r2"]].mean()
    records = []
    for name, candidate in models.items():
        difference = np.array([score(rows, name) - score(rows, "climate_only") for rows in draws])
        low, high = np.nanquantile(difference, [.025, .975], axis=0)
        for i, metric in enumerate(sv.METRICS):
            records.append(dict(model=name, config_id=candidate["id"], metric=metric, value=score(cohort, name)[i],
                                difference_from_climate_only=score(cohort, name)[i] - score(cohort, "climate_only")[i],
                                ci_low=low[i], ci_high=high[i],
                                **{f"fold{f}": score(cohort[cohort.fold.eq(f)], name)[i] for f in sv.FOLDS}))
    table = pd.DataFrame(records)
    table.to_csv(sv.OUTPUT / "weekly_autoregressive.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
    print("Validation scores (mean over fold pairs):\n", validation.round(3).to_string())


if __name__ == "__main__":
    main()
