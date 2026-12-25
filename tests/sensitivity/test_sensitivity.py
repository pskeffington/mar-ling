import unittest

import numpy as np
import pandas as pd

from marling.config import RESULTS


class SensitivityTest(unittest.TestCase):
    def setUp(self):
        self.summary = pd.read_csv(RESULTS / "sensitivity_summary.csv")

    def test_documentation_bias_moves_estimates_in_one_direction(self):
        part = self.summary[self.summary["scenario"].str.startswith("documentation slope")].copy()
        part["slope"] = part["scenario"].str.split().str[-1].astype(float)
        part = part.sort_values("slope")
        self.assertTrue(np.all(np.diff(part["p_L2plus"]) < 0))
        self.assertTrue(np.all(np.diff(part["p_L0"]) > 0))

    def test_probabilities_are_valid_and_nested(self):
        full = self.summary[self.summary["p_L0"].notna()]
        self.assertTrue((full["p_L2plus"] >= full["p_L3plus"]).all())
        self.assertTrue((full["p_L3plus"] >= full["p_L4"]).all())
        self.assertTrue(full[["p_L0", "p_L2plus", "p_L3plus", "p_L4"]].stack().between(0, 1).all())

    def test_only_the_flagged_scenario_diverged(self):
        diverged = self.summary[self.summary["divergences"] > 0]["scenario"].tolist()
        self.assertEqual(diverged, ["sceptical"])

    def test_primary_estimate_lies_inside_comparison_group_limits(self):
        bounds = pd.read_csv(RESULTS / "identification_bounds.csv")
        row = bounds[(bounds["scenario"] == "base_all") & (bounds["estimand"] == "P(L>=2)")].iloc[0]
        reference = self.summary[self.summary["scenario"] == "primary model"].iloc[0]
        self.assertTrue(row["lower_bound"] <= reference["p_L2plus"] <= row["upper_bound"])

    def test_benchmark_grid_is_complete(self):
        grid = pd.read_csv(RESULTS / "benchmark_replication.csv")
        self.assertEqual(len(grid), 3 * 21 * 99)
        self.assertTrue(np.allclose(grid[grid["dependence"] == 0]["posterior"], grid[grid["dependence"] == 0]["prior"]))


if __name__ == "__main__":
    unittest.main()
