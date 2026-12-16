# AIedes

Neural-network models of the presence and abundance of *Aedes albopictus* in Europe:

- **AIedes-Classifier**: presence or absence on a 12.5 km grid, from the 2011-2020 monthly
  climatology of temperature and precipitation (CORDEX).
- **AIedes-Counter**: weekly egg-laying rate at an ovitrap, from the previous 90 days of
  ERA5-Land temperature, dew point and precipitation, with or without previous egg counts.

This repository contains the code, the saved models and the result tables of the paper.
The library is in `src/AIedes`; the analyses are in `experiments/classifier` and
`experiments/counter`, each with its own README.

## Installation

```bash
conda env create -f environment.yml
conda activate aiedes-env
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the build for your hardware
pip install -e .
```

The results were produced with Python 3.12 and PyTorch 2.6 on CPUs, one thread per fit.

## Data

The datasets are published by the European Commission, Joint Research Centre:
*Harmonised climate and Aedes albopictus arboviral vector mosquito surveillance datasets
for the European continent*, doi:[10.2905/e4e68952-a02f-460d-8f85-eb630742741d](https://doi.org/10.2905/e4e68952-a02f-460d-8f85-eb630742741d).

| File | Use | Where |
|---|---|---|
| `ecdc_albopictus_cordex_2020.zip` | Classifier | in the repository (`experiments/classifier/data/`) |
| `AIMSurv_albopictus_2020_era5_land.pkl` | Counter | download into `experiments/counter/data/`, then run `python experiments/counter/data/dataset_source_code/create_eggs_dataset.py` |
| `eggs_y_norm_7days_vectorNet.pkl` | Counter, external validation | in the repository (`experiments/counter/data/`) |

The Europe maps also need gridded climate files (see `experiments/counter/README.md`).

## Paper results

Commands run from the repository root with `PYTHONPATH=src`. "Saved" means the result
can be redrawn from files in the repository, without training.

| Result | Command | Saved |
|---|---|---|
| Fig. 1 (workflow) | `python experiments/img_for_paper/render_figure.py` | yes |
| Fig. 2, Fig. 4, SI Fig. S1; Classifier numbers in the text | `experiments/classifier/run_all_paper_results.sh` (full run), or the figure scripts in `experiments/classifier/README.md` | yes |
| Fig. 3, Fig. 5, Fig. 6, SI Figs. S3-S6; SI Table S1 | `experiments/counter/run_experiment.sh` (full run), then `python -m experiments.counter.img_for_paper.make_figures --regenerate` | yes |
| Table 2 | `experiments/counter/results/reports/performance_cohorts.csv` and `python experiments/counter/report_autoregressive.py` | yes |
| SI Table S2 (autoregressive architectures) | `experiments/counter/run_autoregressive.sh`, then `report_autoregressive.py --architecture 64_32` and `--architecture 64` | yes |
| Fig. 7 (Europe map) | see "Europe map" in `experiments/counter/README.md` | yes |
| VectorNet validation | `experiments/counter/vectornet/README.md` | yes |
| Counter at new sites, nested selection | `./reproduce.sh site-validation`, `./reproduce.sh trap-validation` (tables only: `site-tables`, `trap-tables`) | yes |
| Classifier on ERA5-Land, masked cells, CORDEX vs ERA5-Land | `experiments/classifier/README.md` | yes |
| SI Fig. S2 (WorldClim) | `experiments/classifier/worldclim_comparison/README.md` | models only |

`./reproduce.sh check` runs the automatic tests; `./reproduce.sh extra-checks` recomputes
the additional comparison tables.

## Citation

If you use this code, please cite the paper and the datasets above.

## License

See `LICENSE`.
