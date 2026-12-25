import unittest

import pandas as pd
from scipy.stats import binom

from marling.config import RESULTS


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.table = pd.read_csv(RESULTS / "simulation_based_calibration.csv")

    def test_three_models_with_enough_replicates(self):
        self.assertEqual(set(self.table["model"]), {"ordinal", "observation", "logistic"})
        self.assertGreaterEqual(self.table["replicates"].min(), 200)

    def test_rank_uniformity_after_multiplicity_adjustment(self):
        self.assertGreater(self.table["holm_adjusted_p"].min(), 0.05)

    def test_interval_coverage(self):
        level = 0.05 / len(self.table)
        for _, row in self.table.iterrows():
            count = int(row["replicates"])
            low, high = binom.ppf([level / 2, 1 - level / 2], count, row["expected_coverage_90"])
            with self.subTest(model=row["model"], quantity=row["quantity"]):
                self.assertTrue(low <= round(row["coverage_90"] * count) <= high)

    def test_main_fits_converged(self):
        table = pd.read_csv(RESULTS / "convergence_diagnostics.csv")
        self.assertEqual(table["divergences"].max(), 0)
        self.assertLess(table["rhat_max"].max(), 1.05)
        self.assertGreater(table["ess_bulk_total"].min(), 400)
        self.assertGreater(table["ess_tail_total"].min(), 400)

    def test_importance_sampling_agrees(self):
        table = pd.read_csv(RESULTS / "importance_sampling_check.csv")
        gap = (table["p_L2plus_importance"] - table["p_L2plus_nuts"]).abs()
        error = (table["standard_error_L2plus"] ** 2 + table["nuts_error_L2plus"] ** 2) ** 0.5
        self.assertTrue((gap < 3 * error).all())

    def test_predictive_checks_are_not_extreme(self):
        table = pd.read_csv(RESULTS / "posterior_predictive_checks.csv")
        self.assertTrue(table["predictive_p"].between(0.05, 0.95).all())


if __name__ == "__main__":
    unittest.main()
