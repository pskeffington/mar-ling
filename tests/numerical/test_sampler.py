import unittest

import numpy as np

from marling.diagnostics import bulk_ess, mcse_mean, rhat, tail_ess
from marling.sampler import sample
from models.logistic.model import LogisticModel


class SamplerTest(unittest.TestCase):
    def test_correlated_gaussian(self):
        covariance = np.array([[1.0, 0.8, 0.0], [0.8, 2.0, 0.3], [0.0, 0.3, 0.5]])
        precision, centre = np.linalg.inv(covariance), np.array([1.0, -2.0, 0.5])

        def target(position):
            residual = position - centre
            return -0.5 * residual @ precision @ residual, -precision @ residual

        draws, statistics = sample(target, 3, chains=4, warmup=500, draws=1500, seed=11)
        flat = draws.reshape(-1, 3)
        np.testing.assert_allclose(flat.mean(axis=0), centre, atol=0.08)
        np.testing.assert_allclose(np.cov(flat.T), covariance, atol=0.15)
        self.assertEqual(sum(item["divergences"] for item in statistics), 0)
        self.assertLess(max(rhat(draws[:, :, index]) for index in range(3)), 1.01)

    def test_logistic_posterior_matches_grid_integration(self):
        design = np.array([[0.0], [0.0], [1.0], [1.0], [1.0], [0.0], [1.0], [1.0]])
        outcome = np.array([0, 1, 1, 1, 0, 0, 1, 1])
        model = LogisticModel(design, outcome)
        axis = np.linspace(-7, 7, 401)
        density = np.array([[model(np.array([first, second]))[0] for second in axis] for first in axis])
        weight = np.exp(density - density.max())
        weight /= weight.sum()
        exact = np.array([np.sum(weight.sum(axis=1) * axis), np.sum(weight.sum(axis=0) * axis)])
        spread = np.sqrt(np.array([np.sum(weight.sum(axis=1) * axis**2), np.sum(weight.sum(axis=0) * axis**2)]) - exact**2)
        draws, _ = sample(model, 2, chains=4, warmup=600, draws=2500, seed=12)
        flat = draws.reshape(-1, 2)
        np.testing.assert_allclose(flat.mean(axis=0), exact, atol=0.05)
        np.testing.assert_allclose(flat.std(axis=0), spread, atol=0.05)

    def test_runs_are_reproducible(self):
        def target(position):
            return -0.5 * position @ position, -position

        first, _ = sample(target, 2, chains=2, warmup=100, draws=100, seed=13)
        second, _ = sample(target, 2, chains=2, warmup=100, draws=100, seed=13)
        np.testing.assert_array_equal(first, second)


class DiagnosticsTest(unittest.TestCase):
    def test_independent_draws(self):
        values = np.random.default_rng(14).normal(size=(4, 2000))
        self.assertLess(rhat(values), 1.01)
        self.assertAlmostEqual(bulk_ess(values) / 8000, 1.0, delta=0.15)
        self.assertGreater(tail_ess(values), 5000)
        self.assertAlmostEqual(mcse_mean(values), 1 / np.sqrt(8000), delta=0.002)

    def test_autocorrelated_draws(self):
        rng, correlation = np.random.default_rng(15), 0.7
        noise = rng.normal(size=(4, 20000)) * np.sqrt(1 - correlation**2)
        values = np.empty_like(noise)
        values[:, 0] = rng.normal(size=4)
        for step in range(1, values.shape[1]):
            values[:, step] = correlation * values[:, step - 1] + noise[:, step]
        expected = values.size * (1 - correlation) / (1 + correlation)
        self.assertAlmostEqual(bulk_ess(values) / expected, 1.0, delta=0.1)

    def test_separated_chains_are_flagged(self):
        values = np.random.default_rng(16).normal(size=(4, 500))
        values[0] += 3
        self.assertGreater(rhat(values), 1.2)


if __name__ == "__main__":
    unittest.main()
