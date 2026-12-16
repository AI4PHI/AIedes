"""Checks for the new-site validation: no leakage, and the same training as the paper."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from AIedes.train.counter_protocol import grid, load_protocol
from experiments.counter import site_validation as sv

CONFIG = load_protocol(sv.HERE / "config.json")
HAS_DATA = Path(CONFIG["weekly_data"]).is_file()


def fake_screening(noise_fold=None):
    """Random validation scores; the scores on noise_fold are reversed and inflated."""
    rng = np.random.default_rng(0)
    rows = []
    for c in grid(CONFIG)[::10] + [c for c in grid(CONFIG) if c["id"] in sv.PUBLISHED.values()] + sv.AUTOREGRESSIVE:
        for test, validation in itertools.permutations(sv.FOLDS, 2):
            score = rng.uniform() * (-1e6 if validation == noise_fold else 1)
            rows.append(dict(sv.metadata(c), widths=str(c["widths"]), autoregressive=c in sv.AUTOREGRESSIVE,
                             test_fold=test, validation_fold=validation, r2=score, log_r2=score))
    return pd.DataFrame(rows)


class SelectionTests(unittest.TestCase):
    def test_published_configurations_are_in_the_search(self):
        searched = {c["id"] for c in grid(CONFIG) + sv.AUTOREGRESSIVE}
        self.assertEqual(len(searched), 518)
        self.assertTrue(set(sv.PUBLISHED.values()) <= searched)

    def test_choice_for_a_fold_ignores_scores_on_that_fold(self):
        for fold in sv.FOLDS:
            a, b = (sv.select(fake_screening(noise)) for noise in (None, fold))
            same = a.config_id.eq(b.config_id)
            self.assertTrue(same[a.test_fold.eq(fold)].all())
            self.assertFalse(same.all())

    def test_choice_respects_each_model_definition(self):
        chosen = sv.select(fake_screening()).set_index(["model", "test_fold"])
        self.assertEqual(len(chosen), 15)
        self.assertTrue(chosen.loc["climate_only"].lag_order.eq(0).all())
        self.assertTrue(chosen.loc["autoregressive"].config_id.isin([c["id"] for c in sv.AUTOREGRESSIVE]).all())
        self.assertTrue((chosen.loc["climate_only"].loss == chosen.loc["observed_history"].loss).all())


@unittest.skipUnless(HAS_DATA, "the Counter dataset is not installed")
class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(CONFIG, max_epochs=2)
        cls.frame = sv.load_rows(cls.config)

    def test_frozen_folds_can_be_rebuilt(self):
        rebuilt = sv.build_site_folds(pd.read_pickle(self.config["weekly_data"]).reset_index(drop=True))
        pd.testing.assert_frame_equal(rebuilt, pd.read_csv(sv.SITE_FOLDS), check_dtype=False)
        self.assertEqual(rebuilt.site_group.nunique(), 65)
        self.assertEqual(int(self.frame.table2_cohort.sum()), 5036)

    def test_trap_folds_are_the_published_ones(self):
        published = pd.read_csv(sv.HERE / "results/evaluation/main_predictions.csv", usecols=["row_id", "outer_group"])
        traps = sv.load_rows(self.config, folds="trap")
        self.assertTrue((traps.fold.to_numpy() == published.sort_values("row_id").outer_group.to_numpy()).all())
        self.assertTrue(traps.drop(columns="fold").equals(self.frame.drop(columns="fold")))

    def test_held_out_egg_counts_do_not_change_the_predictions(self):
        # Lags of held-out rows are legitimate inputs, so only the target is altered.
        altered = self.frame.copy()
        altered.loc[altered.fold.isin([1, 2]), "weeklyRates"] = 1e6
        published = {c["id"]: c for c in grid(CONFIG)}
        for candidate in (published[sv.PUBLISHED["observed_history"]], sv.AUTOREGRESSIVE[1]):
            job = sv.make_job("unused", candidate, (1, 2), 1, self.config, "test")
            a, b = sv.predict_held_out(self.frame, job), sv.predict_held_out(altered, job)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(len(a), int(self.frame.fold.isin([1, 2]).sum()))

    def test_autoregressive_fit_matches_the_published_runner(self):
        folds = json.loads(Path(self.config["split_manifest"]).read_text())["outer_test_fold"]
        job = sv.make_job("unused", sv.AUTOREGRESSIVE[1], [1], 1, self.config, "test")
        ours = sv.predict_held_out(self.frame.assign(fold=folds), job)
        with tempfile.TemporaryDirectory() as folder:
            # A separate process: PyTorch cannot fork workers after training here.
            subprocess.run([sys.executable, "-m", "AIedes.train.counter_autoregressive_experiment",
                            "--input", self.config["weekly_data"], "--split-manifest", self.config["split_manifest"],
                            "--output", folder, "--fold", "1", "--epochs", "2"], check=True, capture_output=True)
            theirs = pd.read_csv(Path(folder) / "fold1/test_predictions.csv")
        np.testing.assert_array_equal(ours.row_id, theirs.row_id)
        np.testing.assert_allclose(ours.prediction, theirs.prediction, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
