import numpy as np
from scipy.special import expit

from marling.config import ORDINAL_PREDICTORS
from marling.preprocessing import design_matrix, interval_bounds


class LogisticModel:
    def __init__(self, design, outcome, intercept_sd=1.5, coefficient_sd=1.0):
        self.design = np.column_stack([np.ones(len(design)), design])
        self.outcome = np.asarray(outcome, float)
        self.dimension = self.design.shape[1]
        self.prior_sd = np.concatenate([[intercept_sd], np.full(self.dimension - 1, coefficient_sd)])

    def __call__(self, theta):
        predictor = self.design @ theta
        value = np.sum(self.outcome * predictor - np.logaddexp(0, predictor))
        value += -0.5 * np.sum((theta / self.prior_sd) ** 2)
        gradient = self.design.T @ (self.outcome - expit(predictor)) - theta / self.prior_sd**2
        return value, gradient


def classified_subset(frame, coding="base"):
    low, high = interval_bounds(frame, coding)
    classified = (low >= 2) | (high < 2)
    return frame[classified].reset_index(drop=True), (low[classified] >= 2).astype(int)


def build(frame, coding="base", predictors=ORDINAL_PREDICTORS, **options):
    subset, outcome = classified_subset(frame, coding)
    return LogisticModel(design_matrix(subset, predictors), outcome, **options)


def functional_probability(theta, covariates):
    return expit(theta[:, 0] + np.sum(theta[:, 1:] * covariates, axis=1))
