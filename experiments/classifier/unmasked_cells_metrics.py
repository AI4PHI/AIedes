"""Classifier scores with and without the cells reassigned to absence by the climate mask.

Cells reported as present by surveillance but set to absence because their climate is
unsuitable (4,668 cells) are a deterministic function of the predictors. This script
scores the saved out-of-fold predictions (random split and NUTS3 blocked) on all cells
and on the cells not affected by the mask (SI table). Nothing is trained.

    python experiments/classifier/unmasked_cells_metrics.py [--results-dir DIR]

Writes DIR/unmasked_cells_metrics.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PREDICTIONS = {"random": "main_random_oof_map_predictions.csv", "nuts3": "nuts3_held_region_predictions.csv"}


def scores(observed, predicted):
    tp = int(((predicted == 1) & (observed == 1)).sum())
    tn = int(((predicted == 0) & (observed == 0)).sum())
    fp = int(((predicted == 1) & (observed == 0)).sum())
    fn = int(((predicted == 0) & (observed == 1)).sum())
    return dict(n=len(observed), accuracy=(tp + tn) / len(observed), sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp), csi=tp / (tp + fn + fp))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=HERE / "paper_results")
    args = parser.parse_args()
    labels = pd.read_csv(args.results_dir / "input/copernicus_classifier_prepared.csv.gz",
                         usecols=["row_id", "surveillance_presence", "target_presence"]).set_index("row_id")
    masked = (labels.surveillance_presence == 1) & (labels.target_presence == 0)
    rows = []
    for evaluation, filename in PREDICTIONS.items():
        table = pd.read_csv(args.results_dir / filename)
        table_masked = table.row_id.map(masked).to_numpy(bool)
        observed = table.target_presence.to_numpy(int)
        for model, column in (("aiedes", "nn_probability"), ("logistic", "logistic_probability")):
            predicted = (table[column].to_numpy() >= 0.5).astype(int)
            for cells, keep in (("all", slice(None)), ("unmasked", ~table_masked)):
                rows.append(dict(evaluation=evaluation, model=model, cells=cells,
                                 **scores(observed[keep], predicted[keep])))
            rows.append(dict(evaluation=evaluation, model=model, cells="masked_predicted_absent",
                             n=int(table_masked.sum()), accuracy=float((predicted[table_masked] == 0).mean())))
    result = pd.DataFrame(rows)
    result.to_csv(args.results_dir / "unmasked_cells_metrics.csv", index=False, float_format="%.4f")
    print(f"masked cells: {int(masked.sum())} of {len(masked)}")
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
