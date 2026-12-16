"""Site validation repeated with early stopping, to limit overfitting.

site_validation.py trains every model for 3,000 epochs, as in the paper. Here the
number of epochs is chosen together with the configuration, using only the four
folds that are not the test fold. The test models then train for that number of
epochs on all four folds, so no training site is lost to a stopping set.

- Epochs: 25, 50, 100, 200, 400, 700, 1,000, or 3,000 (no early stopping).
- Configurations: the 516 of the paper; for the autoregressive model, the two of
  the paper and the two with weekly climate means (site_validation_weekly.py).
- Choice: highest mean of validation R2 and log-R2. Epochs alone are also chosen
  for the published configurations.

This analysis was designed after seeing the 3,000-epoch scores on the same test
folds, so it is exploratory. Run after the other two scripts:

    python -m experiments.counter.site_validation_early_stopping screen
    python -m experiments.counter.site_validation_early_stopping test
"""
import argparse
import itertools
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from AIedes.experiment_runner import run_jobs
from AIedes.models.counter_models import predict_counter_rates
from AIedes.train import counter_jobs
from AIedes.utils.counter_experiment import mark_complete, read_json
from experiments.counter import site_validation as sv
from experiments.counter import site_validation_weekly  # noqa: F401  (adds the weekly autoregressive models)

CHECKPOINTS = [25, 50, 100, 200, 400, 700, 1000]
FULL = 3000
METRICS = sv.METRICS


class Stop(Exception):
    """Raised by the checkpoint callback to end training."""


def fit_with_checkpoints(frame, job):
    """Predictions for the held-out rows at each checkpoint, up to job["epochs"].

    The settings are those of the 3,000-epoch fit, so a checkpoint is exactly
    that fit interrupted early.
    """
    candidate, config, seed = job["candidate"], job["config"], job["seed"]
    out = frame.fold.isin(job["held_out"]).to_numpy()
    train, held_out = np.flatnonzero(~out), np.flatnonzero(out)
    stats = sv.fit_counter_preprocessing(frame, train, candidate)
    features = sv.transform_counter_features(frame, candidate, stats)
    recursive = candidate in sv.AUTOREGRESSIVE
    if recursive:
        features, _, slices = sv.value_only_features(features, candidate)
    saved = {}

    def checkpoint(model, epoch, *_):
        if epoch in CHECKPOINTS:
            if recursive:
                with sv.torch.no_grad():
                    saved[epoch] = sv.recursive_rollout(model, features, frame, held_out, stats, slices)[0].numpy()
            else:
                saved[epoch] = predict_counter_rates(model, features[held_out])
        if epoch >= job["epochs"]:
            raise Stop

    try:
        if recursive:
            sv.fit_autoregressive(frame, train, held_out, candidate, config, seed, callback=checkpoint)
        else:
            sv.fit_counter_candidate(frame, train, None, candidate, config, seed,
                                     epochs=config["max_epochs"], epoch_callback=checkpoint)
    except Stop:
        pass
    return pd.DataFrame({"row_id": held_out, **{str(e): p for e, p in saved.items()}})


def execute(job):
    started, folder = time.monotonic(), Path(job["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    fit_with_checkpoints(counter_jobs._FRAME, job).to_csv(folder / "predictions.csv", index=False)
    mark_complete(folder, job["experiment_id"], ["predictions.csv"])
    return str(folder), "trained", time.monotonic() - started


class Experiment:
    def __init__(self, workers):
        self.workers = workers
        self.config = sv.load_protocol(sv.HERE / "config.json")
        self.frame = pd.read_pickle(sv.OUTPUT / "data_audit/observations.pkl")
        self.candidates = {c["id"]: c for c in sv.AUTOREGRESSIVE + sv.grid(self.config)}
        any_fit = next((sv.OUTPUT / "fits").glob("*_without1_seed1/done.json"))
        self.experiment_id = read_json(any_fit)["experiment_id"]

    def job(self, config_id, held_out, seed, epochs):
        job = sv.make_job(sv.OUTPUT, self.candidates[config_id], held_out, seed, self.config, self.experiment_id)
        if epochs != FULL:  # 3,000-epoch fits come from the other two scripts
            job.update(folder=f"{job['folder']}_epochs{epochs}", epochs=epochs)
        return job

    def run(self, jobs):
        run_jobs([j for j in jobs if "epochs" in j], sv.OUTPUT, self.workers, job_function=execute)
        run_jobs([j for j in jobs if "epochs" not in j], sv.OUTPUT, self.workers, job_function=sv.execute)

    def screening_jobs(self, epochs):
        return [self.job(i, pair, 1, epochs) for i in self.candidates for pair in itertools.combinations(sv.FOLDS, 2)]

    def score(self):
        """Validation R2 and log-R2 of every configuration, number of epochs and fold pair."""
        target, fold, records = self.frame.weeklyRates, self.frame.fold, []
        for short, full in zip(self.screening_jobs(CHECKPOINTS[-1]), self.screening_jobs(FULL)):
            sv.complete(short["folder"], self.experiment_id)
            table = pd.read_csv(Path(short["folder"]) / "predictions.csv", index_col="row_id")
            table[str(FULL)] = sv.read_fit(full)
            for test, validation in itertools.permutations(short["held_out"]):
                part = table[fold.loc[table.index].eq(validation)]
                for epochs in part:
                    scores = sv.compute_metrics_from_arrays(target.loc[part.index], part[epochs])
                    records.append((short["candidate"]["id"], int(epochs), test, validation, scores["r2"], scores["log_r2"]))
        return pd.DataFrame(records, columns=["config_id", "epochs", "test_fold", "validation_fold", "r2", "log_r2"])

    def select(self, scores):
        """Best configuration and epochs for each model and test fold; also epochs for the published configuration."""
        kind = lambda c: ("autoregressive" if c in sv.AUTOREGRESSIVE else
                          "observed_history" if c["lags"] else "climate_only")
        kinds = {i: kind(c) for i, c in self.candidates.items()}
        chosen = []
        for fold, rows in scores.groupby("test_fold"):
            table = rows.groupby(["config_id", "epochs"])[["r2", "log_r2"]].mean().reset_index()
            table["score"] = (table.r2 + table.log_r2) / 2
            table["kind"] = table.config_id.map(kinds)
            table = table.sort_values(["score", "config_id", "epochs"], ascending=[False, True, True])
            for model in sv.MODELS:
                of_kind = table[table.kind.eq(model)]
                for selection, options in (("nested", of_kind),
                                           ("published", of_kind[of_kind.config_id.eq(sv.PUBLISHED[model])])):
                    best = options.iloc[0]
                    c = self.candidates[best.config_id]
                    chosen.append(dict(test_fold=fold, model=model, selection=selection, config_id=best.config_id,
                                       epochs=best.epochs, loss=c["loss"],
                                       input_variables=sv.metadata(c)["input_variables"],
                                       window=c["window"], widths=str(c["widths"]), dropout=c["dropout"],
                                       validation_r2=best.r2, validation_log_r2=best.log_r2))
        return pd.DataFrame(chosen)

    def test(self, selected):
        tests = lambda r: [self.job(r.config_id, [r.test_fold], seed, r.epochs) for seed in self.config["final_seeds"]]
        jobs = {j["folder"]: j for r in selected.itertuples() for j in tests(r)}
        self.run(list(jobs.values()))

        def read(job):
            if "epochs" not in job:
                return sv.read_fit(job)
            sv.complete(job["folder"], self.experiment_id)
            table = pd.read_csv(Path(job["folder"]) / "predictions.csv", index_col="row_id")
            return table[str(job["epochs"])]

        data = self.frame[["row_id", "id_trap", "site_group", "fold", "table2_cohort"]].assign(target=self.frame.weeklyRates)
        for (model, selection), rows in selected.groupby(["model", "selection"]):
            for k, seed in enumerate(self.config["final_seeds"]):
                data[f"{model}:{selection}:seed{seed}"] = pd.concat(
                    [read(tests(r)[k]) for r in rows.itertuples()]).reindex(data.row_id).to_numpy()
        if data.isna().any().any():
            raise ValueError("Some rows have no prediction")
        return data

    def report(self, data):
        """Scores with early stopping, next to the 3,000-epoch ones, with paired site-bootstrap intervals."""
        before = pd.read_csv(sv.OUTPUT / "predictions.csv")
        mean = lambda table, name: table[[f"{name}:seed{s}" for s in self.config["final_seeds"]]].mean(axis=1)
        pairs = [f"{m}:{s}" for m in sv.MODELS for s in ("nested", "published")]
        for name in pairs:
            data[name], data[f"{name}:full"] = mean(data, name), mean(before, name)
        cohort = data[data.table2_cohort].reset_index(drop=True)
        score = lambda rows, name: np.array([sv.compute_metrics_from_arrays(rows.target, rows[name])[m] for m in METRICS], float)
        sites = list(cohort.groupby("site_group").indices.values())
        rng = np.random.default_rng(self.config["bootstrap_seed"])
        draws = [cohort.iloc[np.concatenate([sites[i] for i in rng.integers(len(sites), size=len(sites))])]
                 for _ in range(self.config["bootstrap_samples"])]
        records = []
        for name in pairs:
            now, full = score(cohort, name), score(cohort, f"{name}:full")
            samples = np.array([score(rows, name) for rows in draws])
            change = samples - np.array([score(rows, f"{name}:full") for rows in draws])
            low, high = np.nanquantile(samples, [.025, .975], axis=0)
            change_low, change_high = np.nanquantile(change, [.025, .975], axis=0)
            folds = [score(cohort[cohort.fold.eq(f)], name) for f in sv.FOLDS]
            for i, metric in enumerate(METRICS):
                records.append(dict(model=name.split(":")[0], selection=name.split(":")[1], metric=metric,
                                    epochs_3000=full[i], early_stopping=now[i], ci_low=low[i], ci_high=high[i],
                                    change=now[i] - full[i], change_low=change_low[i], change_high=change_high[i],
                                    **{f"fold{f}": v[i] for f, v in zip(sv.FOLDS, folds)}))
        return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["screen", "test"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    os.nice(19)
    experiment, output = Experiment(args.workers), sv.OUTPUT
    if args.command == "screen":
        experiment.run(experiment.screening_jobs(CHECKPOINTS[-1]))
        return
    scores = experiment.score()
    scores.to_csv(output / "early_stopping_screening.csv", index=False, float_format="%.5f")
    selected = experiment.select(scores)
    selected.to_csv(output / "early_stopping_selected.csv", index=False, float_format="%.5f")
    print(selected.round(3).to_string(index=False), flush=True)
    data = experiment.test(selected)
    data.to_csv(output / "early_stopping_predictions.csv", index=False, float_format="%.5f")
    table = experiment.report(data)
    table.to_csv(output / "early_stopping_metrics.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
