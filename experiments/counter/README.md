# AIedes-Counter

Weekly egg-laying rate at an ovitrap from the previous 90 days of ERA5-Land climate,
trained on 5,129 AIMSurv observations from 387 traps (2020). Commands run from the
repository root with `PYTHONPATH=src`; long runs use one CPU per fit and can be
stopped and restarted (finished fits are reused).

## Data (`data/`)

| File | Content | Origin |
|---|---|---|
| `AIMSurv_albopictus_2020_era5_land.pkl` | AIMSurv records with ERA5-Land climate | JRC dataset (see the root README); not in Git |
| `eggs_y_norm_7days.pkl`, `eggs_y_norm.pkl` | Weekly observations used for training; all dated records with climate, for the recursive evaluation | `python experiments/counter/data/dataset_source_code/create_eggs_dataset.py`; not in Git |
| `eggs_y_norm_7days_vectorNet.pkl` | 280 VectorNet collections (Lazio, 2021), external validation | in Git |
| `balanced_seed42.json` | The five trap folds (each trap in one fold) | in Git |
| `site_folds.csv` | The five site folds (65 groups of traps sharing a `locationID` or an ERA5-Land cell) | `python -m experiments.counter.site_validation split` |
| `europe_copernicus_data_2020.nc` | Daily ERA5-Land grid of Europe, 2020, for the maps | `python experiments/counter/data/make_europe_climate_grid.py --source DIR`, with DIR the folder `data/counter/input_data/climate/processed/europe/daily/2020` of the datasets repository; not in Git |

## Main experiment (Figs. 3, 5, 6; Table 2; SI Figs. S3-S6, Table S1)

```bash
experiments/counter/run_experiment.sh --dry-run     # check inputs, print the plan
experiments/counter/run_experiment.sh --output DIR  # full run
```

Protocol (`config.json`, checked by `AIedes.train.counter_protocol`): 516 configurations
(inputs, climate window 30/60/90 days, daily or weekly values, four architectures, dropout
0/0.2/0.4, losses WMSE/WMSLE/ZINB), fixed 3,000 epochs, five trap folds. The selected
configurations are retrained with five seeds; all fits are kept. Stages can be run one by
one with `--stage prepare|paper|windows|select|replicate|supplement|deploy|evaluate|figures`.
A full run must use a new `--output` folder: the runner refuses to mix code or data versions.

Results of the paper run are in `results/` (small tables in Git, checkpoints not):

| Folder | Content |
|---|---|
| `experiment.json`, `grid.json` | Protocol, input checksums, package versions, configurations |
| `data_audit/` | Fold membership, observations, climate coverage, rows usable for recursive prediction |
| `selection/` | Scores of every configuration; selected models |
| `evaluation/` | Out-of-fold predictions of the observed-history, recursive and climate-only models (5,036-row cohort of Table 2) |
| `reports/` | Tables (CSV/TeX): `performance_cohorts` (Table 2), `best_per_loss` (SI Table S1), VectorNet predictions and metrics |
| `export/outer1-5/` | The models of the paper: observed history (`8bec14a3ec4c`) and climate only (`450f9e361ceb`), five seeds per fold |
| `figures/` | Figures (`make_figures --regenerate` redraws them from the saved results) |

```bash
python -m experiments.counter.img_for_paper.make_figures --regenerate
```

## Dedicated autoregressive model (Table 2, SI Table S2)

Trained with its own predictions as previous counts, starting from zero.

```bash
MAX_JOBS=25 experiments/counter/run_autoregressive.sh             # [64,32]: the paper's model
WIDTHS=64 MAX_JOBS=25 experiments/counter/run_autoregressive.sh   # [64]: SI Table S2
python experiments/counter/report_autoregressive.py --architecture 64_32
python experiments/counter/report_autoregressive.py --architecture 64
```

The 50 models and their held-out predictions are in `results/autoregressive_jobs/`.

## Europe map (Fig. 7)

1. Projection with the 25 autoregressive models (daily from 1 April 2020, recursive, starting from zero eggs):

   ```bash
   python -m AIedes.projection.counter_autoregressive_projection \
     --jobs-root experiments/counter/results/autoregressive_jobs --architecture 64_32 \
     --output experiments/counter/results/europe_projection_autoregressive_64_32 --spatial-workers 32 --threads 1
   ```

2. Area of applicability (Meyer & Pebesma, 2021), threshold from the site folds:
   `python -m experiments.counter.area_of_applicability`.
3. Classifier on every CORDEX cell: `python experiments/classifier/europe_classifier_map.py --cordex-dir DIR`.
4. Map: `python experiments/counter/img_for_paper/make_masked_map.py` (writes `paper/img/weekly_rates_map_masked.png`).

Steps 1-3 need the climate grids; their small outputs are in Git
(`predictions_2020_autoregressive_all_folds_monthly.nc`, `aoa_2020_monthly.nc`,
`classifier_presence_2011_2020.nc`), so step 4 runs from Git alone.
`img_for_paper/make_autoregressive_map.py` draws the same map without masks.

## Validation at new sites (nested selection)

In the main experiment each trap is in one fold, but traps of the same site can be in
different folds, and the configurations were chosen on the same folds that are scored.
`site_validation.py` keeps whole sites together and chooses the configuration again for
each test fold, using only the other four folds:

- screening: every configuration is trained without two folds {F, G}; its score on G is
  used to choose for F (ten fold pairs);
- test: the chosen configuration is trained on the four other folds with five seeds; the
  mean prediction is scored on F. The paper's configurations are scored on the same folds.

```bash
./reproduce.sh site-validation   # site folds: train, then tables
./reproduce.sh trap-validation   # the same nested selection on the paper's trap folds
./reproduce.sh site-tables       # tables only, from the saved predictions (also trap-tables)
```

Tables in `results/site_validation/` and `results/trap_validation/`: `screening.csv`,
`selected.csv`, `predictions.csv`, `metrics.csv` (5,036 rows of Table 2, 95% site-bootstrap
intervals), `differences.csv` (autoregressive minus climate only), `table.tex`, `provenance.json`.
In these tables `selection` is `nested` (chosen without the test fold) or `published`
(the paper's configuration).

Further analyses on the same folds:

| Script | Content |
|---|---|
| `site_validation_weekly.py` | Autoregressive model with 13 weekly climate means instead of 90 daily values (site folds) |
| `autoregressive_weekly_map.py train` / `project` | The same weekly-input model on the trap folds (25 fits) and its Europe projection |
| `site_validation_early_stopping.py` | Number of epochs chosen with the configuration (exploratory) |
| `extra_checks.py` (`./reproduce.sh extra-checks`) | `results/extra_checks/`: daily vs weekly inputs at new traps and new sites; mean of the neighbouring training traps as a baseline |

## VectorNet

See `vectornet/README.md`.

## Tests

```bash
./reproduce.sh check
experiments/counter/run_experiment.sh --smoke --output /tmp/counter-smoke   # synthetic data, 2 epochs
```
