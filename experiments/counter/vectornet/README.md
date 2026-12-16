# Counter on the VectorNet traps (Lazio, 2021)

External validation on the 280 VectorNet collections from 40 traps, which are
never used for training or selection. No model is trained here.

```bash
# Observed-history model (main text): scatter and the split before / from 1 September
PYTHONPATH=src python experiments/counter/vectornet/scatter/plot_vectornet_scatter.py

# Dedicated autoregressive model: the 25 [64,32] models, previous rates predicted recursively from zero
PYTHONPATH=src python experiments/counter/vectornet/autoregressive/evaluate_vectornet_autoregressive.py
PYTHONPATH=src python experiments/counter/vectornet/scatter/plot_vectornet_scatter.py \
  --input experiments/counter/vectornet/autoregressive/results/vectornet_autoregressive_predictions.csv \
  --output experiments/counter/vectornet/autoregressive/results/plots
```

The first command reads `results/reports/vectornet_predictions.csv` (made by the
Counter experiment) and writes `scatter/results/`. Metrics are computed on the raw
and the `log1p` scale, separately before and from 1 September 2021.
