import math
import unittest

import numpy as np

from marling.config import LEVEL_PRIORS, ORDINAL_PREDICTORS
from marling.ingestion import load_marcion, load_population
from marling.ordinal_core import level_probabilities
from marling.preprocessing import (
    apply_witness_scenario,
    draw_marcion_covariates,
    functional_share_within_interval,
    interval_bounds,
    select_population,
    stratified_level_table,
)
from models.dependency_network import model as network
from models.evidence_aggregation import model as aggregation
from models.hierarchical import model as hierarchical
from models.logistic import model as logistic
from models.observation import model as observation
from models.ordinal import model as ordinal
from models.partial_identification import model as partial


class GradientTest(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        frame = select_population(load_population())
        rng = np.random.default_rng(1)
        builders = {
            "ordinal": ordinal.build(frame), "hierarchical": hierarchical.build(frame),
            "observation": observation.build(frame), "fixed slope": observation.build(frame, fixed_slope=0.5),
            "logistic": logistic.build(frame),
        }
        for name, model in builders.items():
            theta = 0.7 * rng.normal(size=model.dimension)
            _, gradient = model(theta)
            numeric = np.empty_like(theta)
            for index in range(theta.size):
                step = np.zeros_like(theta)
                step[index] = 1e-6
                numeric[index] = (model(theta + step)[0] - model(theta - step)[0]) / 2e-6
            with self.subTest(model=name):
                self.assertLess(np.max(np.abs(gradient - numeric)), 1e-5)


class LevelTest(unittest.TestCase):
    def setUp(self):
        self.frame = select_population(load_population())

    def test_priors_are_distributions(self):
        for weights in LEVEL_PRIORS.values():
            self.assertAlmostEqual(sum(weights), 1.0)

    def test_level_probabilities_sum_to_one(self):
        rng = np.random.default_rng(2)
        model = observation.build(self.frame)
        theta = model.draw_prior(200, rng)
        covariates = draw_marcion_covariates(load_marcion(), 200, rng)
        matrix = np.column_stack([covariates[name] for name in ORDINAL_PREDICTORS])
        for silent in (False, True):
            values = level_probabilities(model, theta, matrix, None, rng, silent)
            np.testing.assert_allclose(values.sum(axis=1), 1.0)

    def test_neutral_prior_gives_even_odds_at_functional_level(self):
        self.assertAlmostEqual(sum(LEVEL_PRIORS["neutral"][2:]), 0.5)

    def test_stratified_levels_stay_inside_ranges_and_match_weights(self):
        low, high = interval_bounds(self.frame)
        table = stratified_level_table(low, high, 1, 4000, np.random.default_rng(3))
        lows = np.array([item[0] for item in table])
        self.assertTrue(np.all(lows >= low) and np.all(lows <= high))
        row = int(np.flatnonzero((low == 1) & (high == 3))[0])
        self.assertAlmostEqual(np.mean(lows[:, row] == 1), 0.25 / (0.25 + 2 / 6), delta=0.002)

    def test_functional_share(self):
        share = functional_share_within_interval(np.array([1, 2, 0]), np.array([3, 4, 1]))
        np.testing.assert_allclose(share, [4 / 7, 1.0, 0.0])

    def test_witness_scenarios_only_change_named_inputs(self):
        marcion = load_marcion()
        for scenario, updates in marcion["witness_exclusion"].items():
            changed = apply_witness_scenario(marcion, scenario)["predictors"]
            for name, value in marcion["predictors"].items():
                self.assertEqual(changed[name], updates.get(name, value))


class AggregationTest(unittest.TestCase):
    def test_benchmark_products(self):
        products = {name: math.prod(values) for name, values in aggregation.benchmark_table().items()}
        self.assertAlmostEqual(products["conservative"], 1.584)
        self.assertAlmostEqual(products["central"], 7.28)
        self.assertAlmostEqual(products["strong"], 25.92)

    def test_posterior_formula(self):
        self.assertAlmostEqual(aggregation.posterior_probability(0.5, math.log(7.28)), 7.28 / 8.28)
        self.assertAlmostEqual(aggregation.posterior_probability(0.3, math.log(7.28), 0.0), 0.3)


class NetworkTest(unittest.TestCase):
    def test_wealth_and_travel_add_nothing_once_parents_are_known(self):
        parameters = network.draw_parameters(2000, np.random.default_rng(4))
        result = network.evidence_likelihoods(parameters)
        np.testing.assert_allclose(result["joint_parents"], result["joint_all"], rtol=1e-9)

    def test_joint_ratio_matches_direct_posterior_odds(self):
        parameters = network.draw_parameters(500, np.random.default_rng(5))
        result = network.evidence_likelihoods(parameters)
        direct = network.latin_probability(parameters, 1, 1, 1, 1)
        prior = result["prevalence"]
        np.testing.assert_allclose(direct / (1 - direct), result["joint_parents"] * prior / (1 - prior), rtol=1e-9)


class IdentificationTest(unittest.TestCase):
    def test_bounds_by_hand(self):
        low, high = interval_bounds(load_population())
        bounds = partial.threshold_bounds(low, high)
        self.assertEqual(bounds[2], (6 / 28, 26 / 28))
        self.assertEqual(partial.level_bounds(low, high)[0], (0.0, 15 / 28))

    def test_selection_adjustment(self):
        self.assertAlmostEqual(float(partial.selection_adjusted_share(6, 2, 1.0)), 0.75)
        self.assertAlmostEqual(float(partial.selection_adjusted_share(6, 2, 3.0)), 0.5)

    def test_shapley_values_sum_to_width(self):
        box = {"comparison_share": [0.3, 0.7], "dependence": [0.0, 1.0], "first": [0.5, 2.0], "shift": [0.8, 1.5]}
        centre = {"comparison_share": 0.5, "dependence": 0.5, "first": 1.0, "shift": 1.0}
        contribution, width = partial.shapley_width(box, centre, ("shift",))
        lower, upper = partial.parameter_box_bounds(box, ("shift",))
        self.assertAlmostEqual(sum(contribution.values()), upper - lower)
        self.assertAlmostEqual(width, upper - lower)

    def test_box_bounds_match_brute_force(self):
        box = {"comparison_share": [0.3, 0.7], "dependence": [0.0, 1.0], "first": [0.5, 2.0], "second": [0.9, 4.0]}
        values = []
        for share in np.linspace(0.3, 0.7, 9):
            for weight in np.linspace(0, 1, 9):
                for first in np.linspace(0.5, 2.0, 9):
                    for second in np.linspace(0.9, 4.0, 9):
                        odds = share / (1 - share) * (first * second) ** weight
                        values.append(odds / (1 + odds))
        lower, upper = partial.parameter_box_bounds(box)
        self.assertAlmostEqual(lower, min(values))
        self.assertAlmostEqual(upper, max(values))


if __name__ == "__main__":
    unittest.main()
