"""Counter validation at new monitoring sites, with nested model selection.

The published evaluation keeps every trap in one fold, but traps of one site can
be in different folds, and the configuration was chosen on those same folds.
Here whole sites are kept together and the configuration is chosen again for
each test fold F, without using F:

1. Screening: every configuration is trained without two folds {F, G}. Its score
   on G helps to choose for F, and its score on F helps to choose for G. Five
   folds give ten pairs, so ten fits per configuration.
2. Test: the configuration chosen for F is trained on the other four folds with
   five seeds. The mean of the five predictions is scored on F.

The published configurations are tested on the same folds for comparison. All
training settings are the published ones (config.json).

With --folds trap, the same nested procedure runs on the published trap folds
(data/balanced_seed42.json), so the paper's scores can be compared with scores
whose configuration was chosen without the test fold.

    python -m experiments.counter.site_validation split    # write data/site_folds.csv
    python -m experiments.counter.site_validation train    # all fits; resumable
    python -m experiments.counter.site_validation report   # tables; no training
    python -m experiments.counter.site_validation train --folds trap   # same, on trap folds
"""
import argparse
import itertools
import os
from pathlib import Path
import time

# One thread per fit: many small networks run in parallel instead.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from AIedes.data_loader.counter_data_loader import fit_counter_preprocessing, transform_counter_features
from AIedes.data_loader.counter_splits import balanced, bins, load_manifest
from AIedes.evaluation.counter_eval import compute_metrics_from_arrays
from AIedes.evaluation.counter_reconstruction import observed_prediction
from AIedes.experiment_runner import run_jobs
from AIedes.models.counter_models import counter_candidate_model
from AIedes.train import counter_jobs
from AIedes.train.counter_autoregressive import recursive_rollout, train_counter_autoregressive_minibatch
from AIedes.train.counter_autoregressive_experiment import DEFAULT_CANDIDATE, value_only_features
from AIedes.train.counter_protocol import grid, load_protocol, metadata, with_id
from AIedes.train.counter_train import fit_counter_candidate
from AIedes.utils.counter_experiment import FIELDS, complete, digest, identity, mark_complete, write_json
from AIedes.utils.counter_losses import FrequencyWeightedLoss, compute_bin_weights

HERE = Path(__file__).resolve().parent
SITE_FOLDS = HERE / "data/site_folds.csv"
COHORT = HERE / "results/evaluation/reconstruction_predictions.csv"  # the 5,036 rows of Table 2
OUTPUT = HERE / "results/site_validation"
OUTPUTS = {"site": OUTPUT, "trap": HERE / "results/trap_validation"}

FOLDS = range(1, 6)
MODELS = ("observed_history", "autoregressive", "climate_only")
METRICS = ["r2", "log_r2", "rmse", "accuracy"]
AUTOREGRESSIVE = [with_id(dict(DEFAULT_CANDIDATE, widths=widths)) for widths in ([64], [64, 32])]
PUBLISHED = {"observed_history": "8bec14a3ec4c", "climate_only": "450f9e361ceb",
             "autoregressive": AUTOREGRESSIVE[1]["id"]}


# --- Data and folds ---------------------------------------------------------

def build_site_folds(data, seed=42):
    """Join traps sharing a locationID or an ERA5-Land cell, then balance five folds."""
    cell = [f"{lat:.1f},{lon:.1f}" for lat, lon in
            zip(data.decimalLatitude.astype(float), data.decimalLongitude.astype(float))]
    # Connected components of the graph linking each site to its 0.1-degree cells.
    site_code, cell_code = pd.factorize(data.locationID)[0], pd.factorize(pd.Series(cell))[0]
    n_sites, n_nodes = site_code.max() + 1, site_code.max() + cell_code.max() + 2
    graph = coo_matrix((np.ones(len(data)), (site_code, n_sites + cell_code)), shape=(n_nodes, n_nodes))
    group = connected_components(graph, directed=False)[1][site_code]
    # balanced() keeps whatever is called "id_trap" together: pass the site group.
    rows = pd.DataFrame({"id_trap": group, "country": data.country.to_numpy(),
                         "weeklyRates": data.weeklyRates.to_numpy()})
    rows["positive"], rows["rate_bin"] = rows.weeklyRates.gt(0), bins(rows.weeklyRates)
    fold = balanced(rows, len(FOLDS), seed)[0] + 1
    table = pd.DataFrame({"id_trap": data.id_trap.to_numpy(), "country": data.country.to_numpy(),
                          "locationID": data.locationID.to_numpy(), "era5_land_cell": cell,
                          "site_group": group, "fold": fold})
    return table.drop_duplicates("id_trap").sort_values("id_trap").reset_index(drop=True)


def load_rows(config, site_folds=SITE_FOLDS, folds="site"):
    """Observations in their original order, with their frozen site or trap fold.

    site_group is always kept: the bootstrap resamples whole site groups."""
    columns = ["id_trap", "end_date", "weeklyRates", "prev1_rates", "prev2_rates",
               "samplingEffort Days", "locationID"] + FIELDS
    frame = pd.read_pickle(config["weekly_data"])[columns].reset_index(drop=True)
    table = pd.read_csv(site_folds).set_index("id_trap")
    if not table.index.is_unique or set(table.index) != set(frame.id_trap):
        raise ValueError("site_folds.csv must list every trap once")
    for unit in ("site_group", "locationID", "era5_land_cell"):
        if not table.groupby(unit).fold.nunique().eq(1).all():
            raise ValueError(f"A {unit} is split across folds")
    frame["row_id"] = np.arange(len(frame))
    frame["site_group"] = frame.id_trap.map(table.site_group)
    if folds == "site":
        frame["fold"] = frame.id_trap.map(table.fold)
    else:  # the published trap folds, checked against the dataset by load_manifest()
        frame["fold"] = load_manifest(config["split_manifest"], config["weekly_data"])[0]["outer_test_fold"]
    cohort = pd.read_csv(COHORT, usecols=["row_id"]).row_id
    frame["table2_cohort"] = frame.row_id.isin(cohort)
    return frame


# --- Fits (one CPU each) ----------------------------------------------------

def make_job(output, candidate, held_out, seed, config, experiment_id):
    name = f"{candidate['id']}_without{''.join(map(str, held_out))}_seed{seed}"
    return dict(folder=str(Path(output) / "fits" / name), candidate=candidate, held_out=list(held_out),
                seed=seed, config=config, experiment_id=experiment_id)


def fit_autoregressive(frame, train, held_out, candidate, config, seed, callback=None):
    """Same steps as the published runner, counter_autoregressive_experiment._run_fold."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    stats = fit_counter_preprocessing(frame, train, candidate)
    features, _, slices = value_only_features(transform_counter_features(frame, candidate, stats), candidate)
    targets = frame.weeklyRates.to_numpy(dtype=np.float32)
    weights = compute_bin_weights(targets[train], config["weight_bins"], empty_bins_zero=True)
    criterion = FrequencyWeightedLoss(config["weight_bins"], weights.tolist(), "cpu", log_loss=True, right=True)
    model = counter_candidate_model(candidate, features.shape[1])
    model, _ = train_counter_autoregressive_minibatch(
        model, features, targets, frame, train, stats, slices, criterion, epochs=config["max_epochs"],
        learning_rate=candidate["learning_rate"], batch_size=config["batch_size"],
        scheduler_end_factor=config["scheduler_end_factor"], callback=callback)
    with torch.no_grad():
        prediction, _ = recursive_rollout(model, features, frame, held_out, stats, slices)
    return prediction.cpu().numpy()


def fit_feedforward(frame, train, held_out, candidate, config, seed):
    package, _, _ = fit_counter_candidate(frame, train, None, candidate, config, seed,
                                          epochs=config["max_epochs"])
    model = counter_candidate_model(candidate, package["input_dim"])
    model.load_state_dict(package["state_dict"])
    return observed_prediction(model, package, frame.iloc[held_out])


def predict_held_out(frame, job):
    """Train on the folds not held out and predict the held-out rows."""
    out = frame.fold.isin(job["held_out"]).to_numpy()
    train, held_out = np.flatnonzero(~out), np.flatnonzero(out)
    fit = fit_autoregressive if job["candidate"] in AUTOREGRESSIVE else fit_feedforward
    prediction = fit(frame, train, held_out, job["candidate"], job["config"], job["seed"])
    return pd.DataFrame({"row_id": held_out, "prediction": prediction})


def execute(job):
    """Run one fit in a worker; run_jobs() skips it if it is already complete."""
    started = time.monotonic()
    folder = Path(job["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    predict_held_out(counter_jobs._FRAME, job).to_csv(folder / "predictions.csv", index=False)
    mark_complete(folder, job["experiment_id"], ["predictions.csv"])
    return str(folder), "trained", time.monotonic() - started


def read_fit(job):
    complete(job["folder"], job["experiment_id"])
    return pd.read_csv(Path(job["folder"]) / "predictions.csv").set_index("row_id").prediction


# --- Selection --------------------------------------------------------------

def score_screening(frame, jobs):
    """Two rows per fit: each held-out fold is scored on behalf of the other one."""
    records = []
    for job in jobs:
        prediction = read_fit(job)
        for test, validation in itertools.permutations(job["held_out"]):
            rows = frame.loc[frame.fold.eq(validation)]
            scores = compute_metrics_from_arrays(rows.weeklyRates, prediction.loc[rows.row_id])
            records.append(dict(metadata(job["candidate"]), widths=str(job["candidate"]["widths"]),
                                autoregressive=job["candidate"] in AUTOREGRESSIVE, test_fold=test,
                                validation_fold=validation, **{m: scores[m] for m in METRICS}))
    return pd.DataFrame(records)


def select(screening):
    """Choose one configuration per model and test fold; ties go to the lowest config_id."""
    chosen = []
    for fold, rows in screening.groupby("test_fold"):
        info = ["config_id", "autoregressive", "loss", "lag_order", "input_variables", "widths", "dropout"]
        table = rows.groupby(info)[["r2", "log_r2"]].mean().reset_index()
        table = table.sort_values(["r2", "config_id"], ascending=[False, True])
        recursive, ordinary = table[table.autoregressive], table[~table.autoregressive]
        best_per_loss = ordinary.drop_duplicates("loss")
        ordinary = ordinary[ordinary.loss.eq(best_per_loss.loc[best_per_loss.log_r2.idxmax(), "loss"])]
        for model, options in (("observed_history", ordinary), ("autoregressive", recursive),
                               ("climate_only", ordinary[ordinary.lag_order.eq(0)])):
            chosen.append(dict(test_fold=fold, model=model, published=options.config_id.iloc[0] == PUBLISHED[model],
                               **options.iloc[0].rename({"r2": "validation_r2", "log_r2": "validation_log_r2"})))
    return pd.DataFrame(chosen)


# --- Pipeline ---------------------------------------------------------------

def train(output, config, candidates, workers, folds="site"):
    output = Path(output)
    frame = load_rows(config, folds=folds)
    fold_file = SITE_FOLDS if folds == "site" else config["split_manifest"]
    inputs = {"weekly_data": digest(config["weekly_data"]), f"{folds}_folds": digest(fold_file),
              "epochs": config["max_epochs"], "seeds": config["final_seeds"]}
    experiment_id = identity(inputs)
    (output / "data_audit").mkdir(parents=True, exist_ok=True)  # where run_jobs() looks for the rows
    frame.to_pickle(output / "data_audit/observations.pkl")

    lookup = {c["id"]: c for c in candidates + AUTOREGRESSIVE}
    job = lambda i, held_out, seed: make_job(output, lookup[i], held_out, seed, config, experiment_id)
    screening = [job(i, pair, config["screen_seed"]) for i in lookup for pair in itertools.combinations(FOLDS, 2)]
    tests = lambda i, fold: [job(i, [fold], seed) for seed in config["final_seeds"]]
    published = [j for i in PUBLISHED.values() for fold in FOLDS for j in tests(i, fold)]
    # The slow autoregressive fits start first, then the published configurations.
    queue = sorted(published + screening, key=lambda j: j["candidate"] not in AUTOREGRESSIVE)
    run_jobs(queue, output, workers, job_function=execute)

    scores = score_screening(frame, screening)
    scores.to_csv(output / "screening.csv", index=False, float_format="%.6f")
    selected = select(scores)
    selected.to_csv(output / "selected.csv", index=False, float_format="%.6f")
    choice = selected.set_index(["model", "test_fold"]).config_id
    run_jobs([j for (_, fold), i in choice.items() for j in tests(i, fold)], output, workers, job_function=execute)

    predictions = frame[["row_id", "id_trap", "site_group", "fold", "table2_cohort"]].copy()
    predictions["target"] = frame.weeklyRates
    for model in MODELS:
        for kind in ("nested", "published"):
            for k, seed in enumerate(config["final_seeds"]):
                ids = {f: choice[model, f] if kind == "nested" else PUBLISHED[model] for f in FOLDS}
                predictions[f"{model}:{kind}:seed{seed}"] = pd.concat(
                    [read_fit(tests(ids[f], f)[k]) for f in FOLDS]).reindex(frame.row_id).to_numpy()
    if predictions.isna().any().any():
        raise ValueError("Some rows have no prediction")
    predictions.to_csv(output / "predictions.csv", index=False, float_format="%.5f")
    write_json(output / "provenance.json", dict(inputs, experiment_id=experiment_id, torch=torch.__version__,
                                                numpy=np.__version__, pandas=pd.__version__))


def report(output, config):
    """All tables, from predictions.csv alone."""
    output = Path(output)
    data = pd.read_csv(output / "predictions.csv")
    seeds = config["final_seeds"]
    names = [f"{model}:{kind}" for model in MODELS for kind in ("nested", "published")]
    for name in names:
        data[name] = data[[f"{name}:seed{s}" for s in seeds]].mean(axis=1)
    score = lambda rows, name: np.array([compute_metrics_from_arrays(rows.target, rows[name])[m] for m in METRICS], float)

    cohort = data[data.table2_cohort].reset_index(drop=True)
    sites = list(cohort.groupby("site_group").indices.values())
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = [cohort.iloc[np.concatenate([sites[i] for i in rng.integers(len(sites), size=len(sites))])]
             for _ in range(config["bootstrap_samples"])]
    sampled = {name: np.array([score(rows, name) for rows in draws]) for name in names}
    interval = lambda values: dict(zip(("ci_low", "ci_high"), np.nanquantile(values, [.025, .975], axis=0)))

    def record(scope, values, ci=None):
        ci = ci or {"ci_low": [None] * 4, "ci_high": [None] * 4}
        return [dict(scope=scope, metric=m, value=values[i], ci_low=ci["ci_low"][i], ci_high=ci["ci_high"][i])
                for i, m in enumerate(METRICS)]

    scopes = [("pooled", cohort)] + [(f"fold{f}", cohort[cohort.fold.eq(f)]) for f in FOLDS]
    metrics, differences = [], []
    for name in names:
        model, kind = name.split(":")
        rows = [r for scope, part in scopes
                for r in record(scope, score(part, name), interval(sampled[name]) if scope == "pooled" else None)]
        rows += record("pooled_all_rows", score(data, name))
        rows += [r for s in seeds for r in record(f"pooled_seed{s}", score(cohort, f"{name}:seed{s}"))]
        metrics += [dict(model=model, selection=kind, **r) for r in rows]
    for kind in ("nested", "published"):
        a, b = f"autoregressive:{kind}", f"climate_only:{kind}"
        rows = [r for scope, part in scopes
                for r in record(scope, score(part, a) - score(part, b),
                                interval(sampled[a] - sampled[b]) if scope == "pooled" else None)]
        rows += [r for s in seeds for r in record(f"pooled_seed{s}", score(cohort, f"{a}:seed{s}") - score(cohort, f"{b}:seed{s}"))]
        differences += [dict(difference="autoregressive - climate_only", selection=kind, **r) for r in rows]
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(differences).to_csv(output / "differences.csv", index=False, float_format="%.4f")

    lines = [r"Mode & $R^2$ [95\% CI] & log-$R^2$ [95\% CI] & RMSE & Acc. \\", r"\midrule"]
    for model, label in zip(MODELS, ("Observed history", "Dedicated autoregressive", "Climate only")):
        t = metrics.query("model == @model and selection == 'nested' and scope == 'pooled'").set_index("metric")
        cell = lambda m: f"{t.value[m]:.3f} [{t.ci_low[m]:.3f}, {t.ci_high[m]:.3f}]"
        lines.append(f"{label} & {cell('r2')} & {cell('log_r2')} & {t.value['rmse']:.2f} & {t.value['accuracy']:.3f}" + r" \\")
    (output / "table.tex").write_text("\n".join([r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", *lines,
                                                 r"\bottomrule", r"\end{tabular}", ""]))
    print(metrics.query("scope == 'pooled'").pivot_table(index=["model", "selection"], columns="metric", values="value")
          [METRICS].round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["split", "train", "report"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--folds", choices=list(OUTPUTS), default="site",
                        help="site: new monitoring sites (default); trap: the published trap folds")
    parser.add_argument("--output", type=Path, help="default: results/site_validation or results/trap_validation")
    parser.add_argument("--smoke", action="store_true", help="two-epoch technical check; needs its own --output")
    args = parser.parse_args()
    config = load_protocol(HERE / "config.json")
    candidates = grid(config)
    if args.output is None:
        args.output = OUTPUTS[args.folds]
    if args.smoke:
        if args.output in OUTPUTS.values():
            parser.error("--smoke needs its own --output")
        config.update(max_epochs=2, final_seeds=[1, 2], bootstrap_samples=20)
        extra = [next(c["id"] for c in candidates if c["loss"] == loss) for loss in ("WMSE", "ZINB")]
        candidates = [c for c in candidates if c["id"] in [*PUBLISHED.values(), *extra]]
    if args.command == "split" and args.folds == "trap":
        parser.error("the trap folds are the published ones (config.json: split_manifest)")
    if args.command == "split":
        table = build_site_folds(pd.read_pickle(config["weekly_data"]).reset_index(drop=True))
        table.to_csv(SITE_FOLDS, index=False)
        rows = load_rows(config)
        rows["positive"] = rows.weeklyRates.gt(0)
        rows["positive_group"] = rows.site_group.where(rows.positive)
        print(rows.groupby("fold").agg(site_groups=("site_group", "nunique"), sites=("locationID", "nunique"),
                                       traps=("id_trap", "nunique"), rows=("row_id", "size"),
                                       positive_rows=("positive", "sum"), positive_site_groups=("positive_group", "nunique")))
    elif args.command == "train":
        os.nice(19)
        train(args.output, config, candidates, args.workers, args.folds)
    else:
        report(args.output, config)


if __name__ == "__main__":
    main()
