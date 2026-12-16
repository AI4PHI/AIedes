"""The paper's Classifier applied to every cell of the CORDEX grid (2011-2020 climatology).

The paper evaluates the Classifier only on the cells that have an ECDC label.
The Counter map (Fig. 7) needs a presence mask on the whole map, so here the
five saved Classifier models (paper_results/models/main_outer_test/seed_*.pt)
predict every CORDEX EUR-11 cell; nothing is trained. The climatology is built
as in the datasets repository (Aedes-Albopictus-datasets, copernicus.py):
monthly means over 2011-2020, temperature in degC, precipitation in mm/month.
As a check, the climatology must reproduce the features stored in the
labelled dataset, and the models must reproduce their saved outer-test
probabilities.

    PYTHONPATH=src python experiments/classifier/europe_classifier_map.py \
        --cordex-dir ../Aedes-Albopictus-datasets/data/classifier/data/inputs

Writes paper_results/europe_projection/classifier_presence_2011_2020.nc and summary.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.spatial import cKDTree

from AIedes.train.classificator_train import build_model

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "paper_results"
OUTPUT = RESULTS / "europe_projection"
RUN = "EUR-11_MPI-M-MPI-ESM-LR_rcp45_r1i1p1_SMHI-RCA4_v1a_mon_201101-202012.nc"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODELS = RESULTS / "models/main_outer_test"


def presence_probability(features):
    """Mean probability of the five saved Classifier models."""
    probabilities = []
    for path in sorted(MODELS.glob("seed_*.pt")):
        package = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(len(package["features"]), 1e-3, hidden_layers=package["layers"],
                            device="cpu", verbose=False)[0]
        model.load_state_dict({k: torch.as_tensor(v) for k, v in package["state_dict"].items()})
        model.eval()
        scaled = (features[package["features"]].to_numpy(np.float32) - package["scaler"]["mean"]) / package["scaler"]["std"]
        with torch.no_grad():
            probabilities.append(torch.sigmoid(model(torch.from_numpy(scaled)).squeeze(1)).numpy())
    return np.mean(probabilities, axis=0)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def climatology(cordex_dir):
    """(rlat, rlon) grid with 2D lat/lon and the 24 Classifier features."""
    tas = xr.open_dataset(cordex_dir / f"tas_{RUN}").tas
    pr = xr.open_dataset(cordex_dir / f"pr_{RUN}").pr
    total = pr * 86400 * pr.time.dt.days_in_month  # kg m-2 s-1 -> mm per month
    temperature = tas.groupby("time.month").mean("time") - 273.15
    precipitation = total.groupby("time.month").mean("time")
    features = {}
    for index, name in enumerate(MONTHS):
        features[f"temp_{name}_C"] = temperature.isel(month=index).values.ravel()
        features[f"precip_{name}_mm"] = precipitation.isel(month=index).values.ravel()
    frame = pd.DataFrame(features)
    return tas.lat.values, tas.lon.values, frame


def check_against_dataset(lat, lon, frame):
    """The labelled cells must have the same climate as the grid cell they come from."""
    labelled = pd.read_csv(RESULTS / "input/copernicus_classifier_prepared.csv.gz")
    tree = cKDTree(np.c_[lat.ravel(), lon.ravel()])
    distance, nearest = tree.query(labelled[["latitude", "longitude"]].to_numpy())
    columns = [c for c in frame.columns]
    difference = np.abs(frame.iloc[nearest][columns].to_numpy() - labelled[columns].to_numpy())
    return dict(labelled_cells=len(labelled), max_location_offset_deg=float(distance.max()),
                max_temperature_difference_C=float(difference[:, 0::2].max()),
                max_precipitation_difference_mm=float(difference[:, 1::2].max())), labelled, nearest


def check_models():
    """The saved models must give back their saved outer-test probabilities."""
    saved = pd.read_csv(RESULTS / "main_outer_test_predictions.csv")
    labelled = pd.read_csv(RESULTS / "input/copernicus_classifier_prepared.csv.gz").set_index("row_id")
    again = presence_probability(labelled.loc[saved.row_id])
    return float(np.abs(again - saved.probability_ensemble.to_numpy()).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cordex-dir", type=Path, required=True)
    args = parser.parse_args()
    lat, lon, frame = climatology(args.cordex_dir)
    climate_check, labelled, nearest = check_against_dataset(lat, lon, frame)
    if climate_check["max_temperature_difference_C"] > 1e-3 or climate_check["max_precipitation_difference_mm"] > 1e-2:
        raise ValueError(f"Climatology differs from the labelled dataset: {climate_check}")
    model_check = check_models()
    if model_check > 1e-5:
        raise ValueError(f"Saved models do not reproduce their outer-test probabilities ({model_check})")

    valid = frame.notna().all(axis=1).to_numpy()
    probability = np.full(len(frame), np.nan, np.float32)
    probability[valid] = presence_probability(frame[valid])
    probability = probability.reshape(lat.shape)

    on_labels = probability.ravel()[nearest] >= 0.5
    labels = labelled.target_presence.to_numpy().astype(bool)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"presence_probability": (("rlat", "rlon"), probability)},
               coords={"lat": (("rlat", "rlon"), lat), "lon": (("rlat", "rlon"), lon)},
               attrs={"description": "Mean presence probability of the five Classifier models of the paper "
                                     "(main_outer_test) on the CORDEX EUR-11 2011-2020 monthly climatology; "
                                     "presence where >= 0.5"}).to_netcdf(OUTPUT / "classifier_presence_2011_2020.nc")
    summary = {"climate_check": climate_check, "max_outer_test_probability_difference": model_check,
               "grid_cells": int(valid.sum()), "presence_cells": int((probability >= 0.5).sum()),
               "agreement_with_labels_on_labelled_cells": float((on_labels == labels).mean()),
               "inputs": {name: sha256(args.cordex_dir / f"{name}_{RUN}") for name in ("tas", "pr")}}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
