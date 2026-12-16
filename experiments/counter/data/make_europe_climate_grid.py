"""Daily ERA5-Land climate grid of Europe for 2020, the input of the Counter maps.

Joins three daily files made by the datasets repository (Aedes-Albopictus-datasets,
data/counter/input_data/climate/processed/europe/daily/2020): mean 2 m temperature,
mean 2 m dew point and total precipitation, on the 0.1 degree ERA5-Land grid.

    python experiments/counter/data/make_europe_climate_grid.py --source DIR

Writes experiments/counter/data/europe_copernicus_data_2020.nc (about 340 MB, not in Git).
"""
import argparse
from pathlib import Path

import xarray as xr

FILES = {"2m_temperature_mean": "2m_temperature_daily_stats_2020.nc",
         "2m_dewpoint_temperature_mean": "2m_dewpoint_temperature_daily_stats_2020.nc",
         "total_precipitation_sum": "total_precipitation_daily_cum_2020.nc"}
OUTPUT = Path(__file__).resolve().parent / "europe_copernicus_data_2020.nc"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="folder with the three daily files")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    grid = xr.merge([xr.open_dataset(args.source / name)[[variable]] for variable, name in FILES.items()], compat="no_conflicts")
    grid.attrs = {"source": "Aedes-Albopictus-datasets/data/counter/input_data/climate/processed/europe/daily/2020",
                  "variables": "ERA5-Land daily temperature/dewpoint means and precipitation sums"}
    grid.to_netcdf(args.output, encoding={v: {"zlib": True, "complevel": 4} for v in FILES})
    print(f"written {args.output}")


if __name__ == "__main__":
    main()
