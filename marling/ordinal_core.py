import numpy as np
from scipy.special import expit

from marling.config import LEVEL_PRIORS, N_LEVELS, PRIOR_CONCENTRATION


class OrdinalModel:
    def __init__(self, design, low, high, level_weights=None, concentration=PRIOR_CONCENTRATION,
                 coefficient_mean=0.0, coefficient_sd=1.0, groups=None, group_scale=0.5,
                 selection=False, documented=None, prominence=None,
                 slope_mean=0.0, slope_sd=1.0, fixed_slope=None):
        self.design = np.asarray(design, float)
        self.rows, self.coefficients = self.design.shape
        self.cuts = N_LEVELS - 1
        levels = np.arange(N_LEVELS)
        self.centred_levels = levels - 2.0
        self.inside = ((levels[None, :] >= low[:, None]) & (levels[None, :] <= high[:, None])).astype(float)
        weights = np.asarray(LEVEL_PRIORS["neutral"] if level_weights is None else level_weights, float)
        self.level_weights = weights / weights.sum()
        self.concentration = concentration
        self.alpha = concentration * self.level_weights
        self.coefficient_mean = np.broadcast_to(np.asarray(coefficient_mean, float), (self.coefficients,))
        self.coefficient_sd = np.broadcast_to(np.asarray(coefficient_sd, float), (self.coefficients,))
        self.groups = [] if groups is None else [(np.asarray(index), int(size)) for index, size in groups]
        self.group_scale = group_scale
        self.selection = selection
        self.fixed_slope = fixed_slope
        self.slope_mean, self.slope_sd = slope_mean, slope_sd
        if selection:
            self.documented = np.asarray(documented, float)
            self.prominence = np.asarray(prominence, float)
        self.layout = {}
        position = 0
        self.layout["cuts"] = slice(position, position + self.cuts)
        position += self.cuts
        self.layout["coefficients"] = slice(position, position + self.coefficients)
        position += self.coefficients
        for number, (_, size) in enumerate(self.groups):
            self.layout[f"group{number}"] = slice(position, position + size)
            position += size
            self.layout[f"log_sd{number}"] = position
            position += 1
        if selection:
            self.layout["selection_intercept"] = position
            self.layout["selection_prominence"] = position + 1
            position += 2
            if fixed_slope is None:
                self.layout["selection_slope"] = position
                position += 1
        self.dimension = position

    def ordered_cuts(self, free):
        return free[0] + np.concatenate([[0.0], np.cumsum(np.exp(free[1:]))])

    def linear_predictor(self, theta):
        predictor = self.design @ theta[self.layout["coefficients"]]
        for number, (index, _) in enumerate(self.groups):
            scale = np.exp(theta[self.layout[f"log_sd{number}"]])
            predictor = predictor + scale * theta[self.layout[f"group{number}"]][index]
        return predictor

    def selection_parameters(self, theta):
        slope = self.fixed_slope if self.fixed_slope is not None else theta[self.layout["selection_slope"]]
        return theta[self.layout["selection_intercept"]], slope, theta[self.layout["selection_prominence"]]

    def __call__(self, theta):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value, gradient = self.log_density_and_gradient(theta)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return -np.inf, np.zeros(self.dimension)
        return value, gradient

    def log_density_and_gradient(self, theta):
        gradient = np.zeros(self.dimension)
        free = theta[self.layout["cuts"]]
        increments = np.exp(free[1:])
        cuts = self.ordered_cuts(free)
        predictor = self.linear_predictor(theta)
        cumulative = expit(cuts[None, :] - predictor[:, None])
        density = cumulative * (1 - cumulative)
        padded = np.concatenate([np.zeros((self.rows, 1)), cumulative, np.ones((self.rows, 1))], axis=1)
        probability = np.diff(padded, axis=1)
        weight = self.inside
        if self.selection:
            intercept, slope, prominence_effect = self.selection_parameters(theta)
            reveal = expit(
                intercept + slope * self.centred_levels[None, :] + prominence_effect * self.prominence[:, None]
            )
            weight = np.where(self.documented[:, None] == 1, self.inside * reveal, 1 - reveal)
        likelihood = np.sum(probability * weight, axis=1)
        value = np.sum(np.log(likelihood))
        ratio = weight / likelihood[:, None]
        contrast = density * (ratio[:, :-1] - ratio[:, 1:])
        cut_gradient = contrast.sum(axis=0)
        predictor_gradient = -contrast.sum(axis=1)
        if self.selection:
            slope_factor = reveal * (1 - reveal)
            signed = np.where(self.documented[:, None] == 1, self.inside * slope_factor, -slope_factor)
            base = probability * signed / likelihood[:, None]
            gradient[self.layout["selection_intercept"]] += base.sum()
            gradient[self.layout["selection_prominence"]] += np.sum(base * self.prominence[:, None])
            value += -0.5 * (intercept / 1.5) ** 2 - 0.5 * prominence_effect**2
            gradient[self.layout["selection_intercept"]] += -intercept / 1.5**2
            gradient[self.layout["selection_prominence"]] += -prominence_effect
            if self.fixed_slope is None:
                position = self.layout["selection_slope"]
                standardised = (slope - self.slope_mean) / self.slope_sd
                gradient[position] += np.sum(base * self.centred_levels[None, :]) - standardised / self.slope_sd
                value += -0.5 * standardised**2
        anchor = expit(cuts)
        anchor_density = anchor * (1 - anchor)
        anchor_probability = np.diff(np.concatenate([[0.0], anchor, [1.0]]))
        value += np.sum((self.alpha - 1) * np.log(anchor_probability)) + np.sum(np.log(anchor_density))
        prior_ratio = (self.alpha - 1) / anchor_probability
        cut_gradient = cut_gradient + anchor_density * (prior_ratio[:-1] - prior_ratio[1:]) + (1 - 2 * anchor)
        value += np.sum(free[1:])
        reversed_sum = np.cumsum(cut_gradient[::-1])[::-1]
        gradient[self.layout["cuts"]] = np.concatenate(
            [[reversed_sum[0]], reversed_sum[1:] * increments + 1.0]
        )
        coefficients = theta[self.layout["coefficients"]]
        standardised = (coefficients - self.coefficient_mean) / self.coefficient_sd
        value += -0.5 * np.sum(standardised**2)
        gradient[self.layout["coefficients"]] = self.design.T @ predictor_gradient - standardised / self.coefficient_sd
        for number, (index, size) in enumerate(self.groups):
            raw = theta[self.layout[f"group{number}"]]
            log_sd = theta[self.layout[f"log_sd{number}"]]
            scale = np.exp(log_sd)
            grouped = np.bincount(index, weights=predictor_gradient, minlength=size)
            value += -0.5 * np.sum(raw**2) - 0.5 * (scale / self.group_scale) ** 2 + log_sd
            gradient[self.layout[f"group{number}"]] = scale * grouped - raw
            gradient[self.layout[f"log_sd{number}"]] = scale * np.sum(grouped * raw) - (scale / self.group_scale) ** 2 + 1.0
        return value, gradient

    def draw_prior(self, size, rng):
        theta = np.zeros((size, self.dimension))
        levels = rng.dirichlet(self.alpha, size)
        cumulative = np.clip(np.cumsum(levels, axis=1)[:, :-1], 1e-12, 1 - 1e-12)
        cuts = np.log(cumulative) - np.log1p(-cumulative)
        theta[:, self.layout["cuts"]] = np.column_stack(
            [cuts[:, 0], np.log(np.maximum(np.diff(cuts, axis=1), 1e-12))]
        )
        theta[:, self.layout["coefficients"]] = rng.normal(
            self.coefficient_mean, self.coefficient_sd, (size, self.coefficients)
        )
        for number, (_, group_size) in enumerate(self.groups):
            theta[:, self.layout[f"group{number}"]] = rng.normal(size=(size, group_size))
            theta[:, self.layout[f"log_sd{number}"]] = np.log(np.abs(rng.normal(size=size)) * self.group_scale + 1e-12)
        if self.selection:
            theta[:, self.layout["selection_intercept"]] = rng.normal(0, 1.5, size)
            theta[:, self.layout["selection_prominence"]] = rng.normal(0, 1, size)
            if self.fixed_slope is None:
                theta[:, self.layout["selection_slope"]] = rng.normal(self.slope_mean, self.slope_sd, size)
        return theta


def level_probabilities(model, theta, covariates, group_choice=None, rng=None, silent=False, prominence=1.0):
    free = theta[:, model.layout["cuts"]]
    cuts = free[:, [0]] + np.concatenate(
        [np.zeros((len(theta), 1)), np.cumsum(np.exp(free[:, 1:]), axis=1)], axis=1
    )
    predictor = np.sum(theta[:, model.layout["coefficients"]] * covariates, axis=1)
    for number in range(len(model.groups)):
        scale = np.exp(theta[:, model.layout[f"log_sd{number}"]])
        choice = None if group_choice is None else group_choice[number]
        if choice is None:
            effect = rng.normal(size=len(theta))
        else:
            effect = theta[:, model.layout[f"group{number}"]][np.arange(len(theta)), choice]
        predictor = predictor + scale * effect
    cumulative = expit(cuts - predictor[:, None])
    probability = np.diff(
        np.concatenate([np.zeros((len(theta), 1)), cumulative, np.ones((len(theta), 1))], axis=1), axis=1
    )
    if silent and model.selection:
        slope = (
            np.full(len(theta), model.fixed_slope)
            if model.fixed_slope is not None
            else theta[:, model.layout["selection_slope"]]
        )
        reveal = expit(
            theta[:, [model.layout["selection_intercept"]]]
            + slope[:, None] * model.centred_levels[None, :]
            + theta[:, [model.layout["selection_prominence"]]] * prominence
        )
        probability = probability * (1 - reveal)
        probability = probability / probability.sum(axis=1, keepdims=True)
    return probability
