# Classifier with WorldClim variables (SI figure)

This folder holds the comparison between the AIedes-Classifier and the logistic
model of Zardini et al. (2024), both using WorldClim bioclimatic variables
(Supporting Information, figure `comparison_lg_aiedes_worldClim.png`). The
analysis is unchanged from the first version of the paper and uses its code.

| File | Content |
|---|---|
| `data/1_ecdc_presence_absence.ipynb` | ECDC/EFSA presence-absence map by NUTS3 region, from `data/20230828_VectorFlatFileGDB.gdb.zip` |
| `data/21_create_final_database_all_bio_var.ipynb` | Joins that map with the WorldClim variables on the 1 km WorldClim grid; writes `data/albopictus_presence_absence_ecdc_world_clim_all_bio.zip` |
| `data/aedes_suitability.py` | Climatic suitability rules used by the notebooks |
| `run_exp_estim.py`, `run_exp.sh` | Training of the networks for each architecture and input set (`temp_tp`: monthly temperature and precipitation; `4Bio`: four bioclimatic variables) |
| `results/*.pkl` | Saved metrics and models of those runs |
| `img/comparison_lg_aiedes_worldClim.ipynb` | Figure: logistic model and the `4Bio` network, with their metrics |

The joined WorldClim table (`albopictus_presence_absence_ecdc_world_clim_all_bio.zip`)
is not in the repository: it is rebuilt by the two notebooks in `data/` from the
ECDC file and the WorldClim 2.1 rasters at 30 arc-seconds (`wc2.1_30s_tavg_*.tif`,
`wc2.1_30s_bio_*.tif`, placed in `data/world_clim/`), which must be downloaded
separately. With that table, the figure notebook redraws the figure from the
saved models in `results/`, without retraining. Run the notebooks from their own
folder, with the package installed (`pip install -e .`).
