# AIedes-Classifier

Presence or absence of *Ae. albopictus* in each 12.5 km grid cell from the 2011-2020
monthly means of temperature and precipitation (CORDEX EUR-11, MPI-ESM-LR / SMHI-RCA4).
Labels: ECDC/EFSA VectorNet maps (NUTS3), filtered by fixed climatic suitability limits.
Commands run from the repository root with `PYTHONPATH=src`; each fit uses one CPU thread.

## Full run (Figs. 2 and 4, SI Fig. S1, Classifier numbers in the text)

```bash
AIEDES_JOBS=32 experiments/classifier/run_all_paper_results.sh
```

Input: `data/ecdc_albopictus_cordex_2020.zip` (in Git). An existing `paper_results/` is
moved to a dated backup first. The run:

1. checks the data and builds the climate-filtered target (`paper_pipeline/prepare_classifier_data.py`);
2. makes a stratified 80/20 split;
3. compares 14 architectures and two input sets by five-fold validation inside the 80%;
4. scores five seeds of the selected model ([50,50,50], monthly temperature and
   precipitation) on the untouched 20%;
5. out-of-fold predictions on every cell for the selected network and the
   no-hidden-layer (logistic) model: five random folds, and five folds of whole NUTS3
   regions, five seeds each;
6. draws the figures into `paper/img/`.

Feature scaling is fitted on the training rows of each fit. Finished fits are saved in
`paper_results/checkpoints/` (not in Git), so the run can be restarted.

## Results (`paper_results/`)

| File | Content |
|---|---|
| `selected_configuration.json`, `inner_validation_*.csv` | Architecture and input selection |
| `main_outer_test_*` | Untouched 20% test |
| `models/main_outer_test/seed_*.pt` | The five models of the paper (weights, inputs, scaling) |
| `main_random_oof_map_*` | Random out-of-fold predictions and metrics (Fig. 4) |
| `nuts3_*` | NUTS3 held-out-region predictions, metrics and split (SI) |

Figures only:

```bash
python experiments/classifier/img_for_paper/make_classifier_comparison_map.py --evaluation random   # Fig. 4
python experiments/classifier/img_for_paper/make_classifier_comparison_map.py --evaluation nuts3    # SI Fig. S1
python experiments/classifier/img_for_paper/make_combined_loss_acc.py                              # Fig. 2
```

## Further analyses (no training unless stated)

| Command | Output | Content |
|---|---|---|
| `python experiments/classifier/unmasked_cells_metrics.py` | `paper_results/unmasked_cells_metrics.csv` | Metrics on all cells and on the 41,056 cells not changed by the climate mask (SI) |
| see below (training) | `paper_results_era5_land/` | The whole run with ERA5-Land instead of CORDEX (SI) |
| `python experiments/classifier/europe_classifier_map.py --cordex-dir DIR` | `paper_results/europe_projection/` | Presence probability on every CORDEX cell, the mask of Fig. 7 |

ERA5-Land run, with `data/ecdc_albopictus_era5_land_2020.zip` (the ERA5-Land table of the
datasets repository; 1,502 labelled cells without an ERA5-Land land value are dropped):

```bash
python experiments/classifier/paper_pipeline/prepare_classifier_data.py \
  --source experiments/classifier/data/ecdc_albopictus_era5_land_2020.zip \
  --output-dir experiments/classifier/paper_results_era5_land/input --drop-missing-climate
python experiments/classifier/run_paper_experiments.py --stage all --jobs 25 \
  --data experiments/classifier/paper_results_era5_land/input/copernicus_classifier_prepared.csv.gz \
  --output-dir experiments/classifier/paper_results_era5_land
```

`europe_classifier_map.py` needs the CORDEX monthly files `tas_*` and `pr_*` for 2011-2020
(folder `data/classifier/data/inputs` of the datasets repository). It checks that its
climatology reproduces the features of the labelled cells and that the models reproduce
their saved test probabilities.

The comparison with WorldClim variables (SI Fig. S2) is in `worldclim_comparison/`.
