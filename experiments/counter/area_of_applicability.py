"""Area of applicability of the Counter maps (Meyer & Pebesma, 2021).

A map cell on a given date is inside the area of applicability when its climate
is not more dissimilar from the training observations than the training
observations are from each other across validation folds.

- Predictors: 90-day temperature, dew point and precipitation, as 13 weekly
  means each (39 values; the daily values carry the same information but make
  distances noisy). Each predictor is standardized with the training mean and
  standard deviation; all predictors have equal weight. The recursive egg
  inputs are produced by the model itself and are not part of the comparison.
- Dissimilarity index (DI): distance to the nearest training observation,
  divided by the mean distance between training observations.
- Threshold: DI of each training observation to the nearest observation in the
  other site folds (data/site_folds.csv), as for new sites; the threshold is the
  largest of these values below the upper quartile + 1.5 x interquartile range.

    python -m experiments.counter.area_of_applicability     # writes results/area_of_applicability/

Outputs: aoa_2020.nc (every assessed date; large, not in Git), aoa_2020_monthly.nc
(share of assessed dates inside, per month; used by the map) and summary.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from AIedes.data_loader.counter_data_loader import counter_feature_names
from AIedes.projection.counter_projection import DEFAULT_CLIMATE, DEFAULT_END, DEFAULT_START, valid_projection_mask
from AIedes.utils.counter_experiment import FIELDS

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results/area_of_applicability"
GRID_VARIABLES = ["2m_temperature_mean", "2m_dewpoint_temperature_mean", "total_precipitation_sum"]  # = FIELDS


def weekly_matrix():
    """(90, 13) matrix that averages 90 daily values into the Counter's 13 weekly means."""
    names = counter_feature_names(dict(fields=["x"], window=90, weekly=True, lags=False))
    matrix = np.zeros((90, len(names)), np.float32)
    for column, name in enumerate(names):
        first, last = (int(day) for day in name.split("offsets")[1].split(".."))
        matrix[89 + first:90 + last, column] = 1 / (last - first + 1)
    return matrix


def nearest_distance(points, reference, chunk=4096):
    """Euclidean distance from each point to its nearest reference point."""
    reference = torch.from_numpy(reference)
    out = [torch.cdist(torch.from_numpy(points[i:i + chunk]), reference).min(1).values
           for i in range(0, len(points), chunk)]
    return torch.cat(out).numpy() if out else np.empty(0, np.float32)


def training_predictors():
    frame = pd.read_pickle(HERE / "data/eggs_y_norm_7days.pkl").reset_index(drop=True)
    folds = pd.read_csv(HERE / "data/site_folds.csv").set_index("id_trap").fold
    weekly = weekly_matrix()
    values = np.concatenate([np.stack(frame[f].to_numpy()).astype(np.float32) @ weekly for f in FIELDS], axis=1)
    return values, frame.id_trap.map(folds).to_numpy()


def write_monthly(data):
    """Share of the assessed dates of each month on which a cell is inside."""
    share = data.inside.resample(time="1ME").mean().rename("inside_share")
    share.attrs = {"description": "share of assessed dates inside the area of applicability", **data.attrs}
    share.to_dataset().to_netcdf(OUTPUT / "aoa_2020_monthly.nc",
                                 encoding={"inside_share": {"zlib": True, "complevel": 9, "dtype": "float32"}})
    return share


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--step-days", type=int, default=7, help="days between assessed dates")
    parser.add_argument("--monthly-only", action="store_true", help="only rewrite aoa_2020_monthly.nc from aoa_2020.nc")
    args = parser.parse_args()
    if args.monthly_only:
        with xr.open_dataset(OUTPUT / "aoa_2020.nc") as data:
            write_monthly(data.load())
        return
    torch.set_num_threads(args.threads)

    train, fold = training_predictors()
    mean, std = train.mean(0), train.std(0)
    train = ((train - mean) / std).astype(np.float32)
    pairs = torch.pdist(torch.from_numpy(train))
    mean_distance = float(pairs.mean())
    train_di = np.empty(len(train), np.float32)
    for f in np.unique(fold):
        train_di[fold == f] = nearest_distance(train[fold == f], train[fold != f]) / mean_distance
    q1, q3 = np.quantile(train_di, [.25, .75])
    threshold = float(train_di[train_di <= q3 + 1.5 * (q3 - q1)].max())

    weekly = weekly_matrix()
    with xr.open_dataset(DEFAULT_CLIMATE) as source:
        grid = source[GRID_VARIABLES].sortby("time").load()
    days = pd.date_range(DEFAULT_START, DEFAULT_END, freq="D")
    dates = days[::args.step_days]
    valid = valid_projection_mask(grid, days)
    time_index = pd.DatetimeIndex(grid.time.values)
    shape = (len(dates), grid.sizes["latitude"], grid.sizes["longitude"])
    di_map = np.full(shape, np.nan, np.float32)
    for k, date in enumerate(dates):
        end = int(time_index.get_loc(date))
        window = [grid[v].isel(time=slice(end - 89, end + 1)).values.reshape(90, -1).T[valid] for v in GRID_VARIABLES]
        points = np.concatenate([w.astype(np.float32) @ weekly for w in window], axis=1)
        di = nearest_distance(((points - mean) / std).astype(np.float32), train) / mean_distance
        di_map[k].reshape(-1)[np.flatnonzero(valid)] = di
        print(f"{date.date()}: {np.mean(di <= threshold):.1%} of land cells inside", flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = xr.Dataset({"dissimilarity_index": (("time", "latitude", "longitude"), di_map),
                       "inside": (("time", "latitude", "longitude"),
                                  np.where(np.isfinite(di_map), di_map <= threshold, np.nan).astype(np.float32))},
                      coords={"time": dates, "latitude": grid.latitude.values, "longitude": grid.longitude.values},
                      attrs={"threshold": threshold, "method": "Meyer & Pebesma (2021), equal weights, site folds"})
    data.to_netcdf(OUTPUT / "aoa_2020.nc")
    monthly = write_monthly(data)
    summary = {"threshold": threshold, "mean_training_distance": mean_distance,
               "training_di_quantiles": dict(zip(["q25", "q50", "q75", "max"],
                                                 np.quantile(train_di, [.25, .5, .75, 1]).round(4).tolist())),
               "land_fraction_inside_by_month": {str(t.dt.month.item()): float(monthly.sel(time=t).mean())
                                                 for t in monthly.time}}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
