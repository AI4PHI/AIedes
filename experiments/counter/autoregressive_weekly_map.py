"""Europe map from the autoregressive Counter with weekly climate inputs (exploratory).

The published map (Fig. 7) uses the dedicated autoregressive model with 90 daily
climate values. At new sites the same model with 13 weekly means transfers
better (site_validation_weekly.py). This script checks whether the map depends
on that choice: it trains the weekly model exactly as the published one
(same runner, trap folds, seeds and epochs; only "weekly" changes) and projects it.

    python -m experiments.counter.autoregressive_weekly_map train      # 25 fits, resumable
    python -m experiments.counter.autoregressive_weekly_map project    # Europe 2020, then the map

The projection reuses the published one (AIedes.projection.counter_autoregressive_projection):
same climate file, dates, start from zero eggs, 7- and 14-day recursive lags and
25-member ensemble. Only the climate inputs differ: each member averages the 90
daily values into the 13 weekly means it was trained on. check_features()
verifies this averaging against the training pipeline before any projection.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOBS = HERE / "results/autoregressive_weekly_jobs"
PROJECTION = HERE / "results/europe_projection_autoregressive_weekly"
FOLDS, SEEDS = range(1, 6), range(1, 6)


def candidate():
    from AIedes.train.counter_autoregressive_experiment import DEFAULT_CANDIDATE
    return dict(DEFAULT_CANDIDATE, weekly=True)  # dropout 0.2 and [64, 32], as published


def train_one(fold, seed):
    """One fold and seed, with the published runner and settings (run_autoregressive.sh)."""
    from AIedes.train.counter_autoregressive_experiment import run_autoregressive_experiment
    run_autoregressive_experiment(
        HERE / "data/eggs_y_norm_7days.pkl", HERE / "data/balanced_seed42.json",
        JOBS / f"weekly_seed{seed}_fold{fold}", candidate=candidate(), folds=[fold],
        workers=1, threads_per_worker=1, epochs=3000, batch_size=64, seed=seed, report_every=50)


def train(workers):
    """All 25 fits, one process and one CPU each; finished fits are skipped by the runner."""
    (JOBS / "logs").mkdir(parents=True, exist_ok=True)

    def launch(job):
        fold, seed = job
        with open(JOBS / "logs" / f"weekly_seed{seed}_fold{fold}.log", "w") as log:
            command = [sys.executable, "-m", "experiments.counter.autoregressive_weekly_map",
                       "train-one", "--fold", str(fold), "--seed", str(seed)]
            return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode

    jobs = [(fold, seed) for seed in SEEDS for fold in FOLDS]
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(launch, jobs))
    failed = [job for job, code in zip(jobs, codes) if code]
    if failed:
        raise SystemExit(f"Failed (fold, seed): {failed}; see {JOBS / 'logs'}")
    print(f"Completed {len(jobs)} weekly autoregressive fits in {JOBS}")


# --- Projection -------------------------------------------------------------

def load_members():
    from AIedes.projection.counter_autoregressive_projection import load_projection_model
    loaded = [load_projection_model(JOBS / f"weekly_seed{seed}_fold{fold}" / f"fold{fold}" / "model.pt")
              for fold in FOLDS for seed in SEEDS]
    packages = [package for _, package in loaded]
    for package in packages:
        if (package["candidate"] != candidate() or package["feature_names"] != packages[0]["feature_names"]
                or package["feature_slices"] != {"p1zn": (39, 40), "p2zn": (40, 41)}):
            raise ValueError("Unexpected weekly autoregressive package")
    return [model for model, _ in loaded], packages


def weekly_matrix(names):
    """(90, 13) matrix averaging one field's 90 daily values into its weekly means."""
    matrix = np.zeros((90, len(names)), dtype=np.float32)
    for column, name in enumerate(names):
        first, last = (int(day) for day in name.split("offsets")[1].split(".."))
        matrix[89 + first:90 + last, column] = 1 / (last - first + 1)
    return matrix


def climate_features(raw, packages):
    """Raw (cells, 270) daily climate -> normalized weekly features (members, cells, 39)."""
    from AIedes.projection.counter_autoregressive_projection import normalization_arrays
    from AIedes.utils.counter_experiment import FIELDS
    mean, std, _, _ = normalization_arrays(packages)
    names = packages[0]["feature_names"]
    blocks = []
    for k, field in enumerate(FIELDS):
        weekly = raw[:, 90 * k:90 * (k + 1)] @ weekly_matrix([n for n in names if n.startswith(f"{field}:")])
        blocks.append((weekly[None] - mean[:, None, k, None]) / std[:, None, k, None])
    return np.concatenate(blocks, axis=2).astype(np.float32)


def check_features(packages, rows=500):
    """The weekly averaging above must give the training pipeline's own features."""
    from AIedes.data_loader.counter_data_loader import transform_counter_features
    from AIedes.train.counter_autoregressive_experiment import value_only_features
    from AIedes.utils.counter_experiment import FIELDS
    frame = pd.read_pickle(HERE / "data/eggs_y_norm_7days.pkl").reset_index(drop=True).iloc[:rows]
    raw = np.concatenate([np.stack(frame[field].to_numpy()) for field in FIELDS], axis=1).astype(np.float32)
    ours = climate_features(raw, packages)
    for member, package in enumerate(packages):
        reference = value_only_features(transform_counter_features(frame, package["candidate"], package["stats"]),
                                        package["candidate"])[0][:, :39]
        if not np.allclose(ours[member], reference, atol=1e-4):
            raise ValueError(f"Weekly features differ from the training pipeline (member {member})")


def project_band(payload):
    """Recursive projection of one latitude band, as in the published projection."""
    import torch
    import xarray as xr
    from AIedes.projection import counter_autoregressive_projection as published
    from AIedes.projection.counter_projection import valid_projection_mask
    climate_path, start, end, band = payload
    torch.set_num_threads(1)
    models, packages = load_members()
    parameters = published.stacked_parameters(packages)
    _, _, lag_mean, lag_std = published.normalization_arrays(packages)
    with xr.open_dataset(climate_path) as source:
        ds = source.sortby("time").isel(latitude=slice(*band)).load()
    dates = pd.date_range(start, end, freq="D")
    valid = valid_projection_mask(ds, dates)
    time_index = pd.DatetimeIndex(ds.time.values)
    shape = (len(dates), ds.sizes["latitude"], ds.sizes["longitude"])
    mean_map, sd_map = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
    history = np.zeros((len(packages), 14, int(valid.sum())), np.float32)
    for position, date in enumerate(dates):
        raw = published.raw_climate_window(ds, int(time_index.get_loc(date)), valid)
        features = np.concatenate([climate_features(raw, packages),
                                   np.zeros((len(packages), len(raw), 2), np.float32)], axis=2)
        for lag in (1, 2):  # zero eggs until the 7- or 14-day prediction exists
            previous = history[:, (position - 7 * lag) % 14] if position >= 7 * lag else 0.0
            features[:, :, 38 + lag] = (previous - lag_mean[:, lag - 1, None]) / lag_std[:, lag - 1, None]
        prediction = published.batched_forward(parameters, features)
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError(f"Invalid prediction on {date.date()}")
        history[:, position % 14] = prediction
        for target, values in ((mean_map, prediction.mean(0)), (sd_map, prediction.std(0))):
            flat = target[position].reshape(-1)
            flat[np.flatnonzero(valid)] = values
    return band[0], mean_map, sd_map, ds.latitude.values, ds.longitude.values


def project(workers):
    import torch
    import xarray as xr
    from AIedes.models.counter_models import predict_counter_rates
    from AIedes.projection import counter_autoregressive_projection as published
    from AIedes.projection.counter_projection import (DEFAULT_CLIMATE, DEFAULT_END, DEFAULT_START,
                                                      plot_monthly_map, save_dataset)
    models, packages = load_members()
    check_features(packages)
    test = np.random.default_rng(42).normal(size=(len(packages), 8, 41)).astype(np.float32)
    fast = published.batched_forward(published.stacked_parameters(packages), test)
    if not all(np.allclose(fast[i], predict_counter_rates(m, test[i]), atol=2e-5) for i, m in enumerate(models)):
        raise ValueError("Batched inference differs from the models")
    with xr.open_dataset(DEFAULT_CLIMATE) as source:
        count = source.sizes["latitude"]
    bands = [(int(c[0]), int(c[-1]) + 1) for c in np.array_split(np.arange(count), workers)]
    with ProcessPoolExecutor(workers) as pool:
        parts = sorted(pool.map(project_band, [(DEFAULT_CLIMATE, DEFAULT_START, DEFAULT_END, b) for b in bands]),
                       key=lambda part: part[0])
    dates = pd.date_range(DEFAULT_START, DEFAULT_END, freq="D")
    daily = xr.Dataset(
        {"weekly_rate": (("time", "latitude", "longitude"), np.concatenate([p[1] for p in parts], axis=1)),
         "ensemble_sd": (("time", "latitude", "longitude"), np.concatenate([p[2] for p in parts], axis=1))},
        coords={"time": dates, "latitude": np.concatenate([p[3] for p in parts]), "longitude": parts[0][4]},
        attrs={"target_units": "eggs_per_week", "model": "autoregressive_64_32_weekly_climate",
               "ensemble_members": str(len(packages)), "recursive_lag_days": "7,14",
               "startup": "raw zero egg-laying rate until each 7/14-day recursive lag becomes available"})
    PROJECTION.mkdir(parents=True, exist_ok=True)
    save_dataset(daily, PROJECTION / "predictions_2020_daily.nc")
    save_dataset(daily.resample(time="7D", origin=dates[0], label="right", closed="right").mean(),
                 PROJECTION / "predictions_2020_weekly.nc")
    plot_monthly_map(daily, PROJECTION / "weekly_rates_map.png", PROJECTION / "weekly_rates_map.pdf")
    print(published.distribution_summary(daily))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "train-one", "project"])
    parser.add_argument("--workers", type=int, default=25, help="parallel fits, or latitude bands")
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    if args.command == "train-one":
        train_one(args.fold, args.seed)
    elif args.command == "project":
        os.nice(19)
        project(args.workers)
    else:
        os.nice(19)
        train(args.workers)


if __name__ == "__main__":
    main()
