import copy

import numpy as np

from marling.config import LEVEL_PRIORS, N_LEVELS


INTERVAL_COLUMNS = {
    "base": ("level_low", "level_high"),
    "strict": ("strict_low", "strict_high"),
    "liberal": ("liberal_low", "liberal_high"),
}


def resolve_level_prior(level_prior):
    return LEVEL_PRIORS[level_prior] if isinstance(level_prior, str) else list(level_prior)


def add_group_indicators(population):
    frame = population.copy()
    frame["trade_shipping"] = (frame["occupation_group"] == "trade_shipping").astype(int)
    frame["author_teacher"] = (
        (frame["occupation_group"] == "author_teacher") | (frame["x6_literary_activity"] == 1)
    ).astype(int)
    return frame


def select_population(population, window_only=False, drop_ids=()):
    frame = add_group_indicators(population)
    if window_only:
        frame = frame[frame["within_50_200"] == 1]
    if drop_ids:
        frame = frame[~frame["person_id"].isin(drop_ids)]
    return frame.reset_index(drop=True)


def interval_bounds(frame, coding="base"):
    low_name, high_name = INTERVAL_COLUMNS[coding]
    return frame[low_name].to_numpy(int), frame[high_name].to_numpy(int)


def informative_mask(low, high):
    return ~((low == 0) & (high == N_LEVELS - 1))


def design_matrix(frame, predictors):
    return frame[list(predictors)].fillna(0).to_numpy(float)


def category_index(values):
    labels = sorted(set(values))
    lookup = {label: position for position, label in enumerate(labels)}
    return np.array([lookup[value] for value in values]), labels


def functional_share_within_interval(low, high, weights=None):
    weights = np.asarray(LEVEL_PRIORS["neutral"] if weights is None else weights, float)
    levels = np.arange(N_LEVELS)
    inside = (levels[None, :] >= low[:, None]) & (levels[None, :] <= high[:, None])
    mass = inside * weights[None, :]
    return mass[:, 2:].sum(axis=1) / mass.sum(axis=1)


def stratified_level_table(low, high, batches, batch_size, rng, weights=None):
    weights = np.asarray(LEVEL_PRIORS["neutral"] if weights is None else weights, float)
    informative = np.flatnonzero(informative_mask(low, high))
    tables = []
    for _ in range(batches):
        lows, highs = np.tile(low, (batch_size, 1)), np.tile(high, (batch_size, 1))
        for row in informative:
            levels = np.arange(low[row], high[row] + 1)
            boundaries = np.cumsum(weights[levels]) / weights[levels].sum()
            uniforms = (rng.permutation(batch_size) + rng.random(batch_size)) / batch_size
            chosen = levels[np.minimum(np.searchsorted(boundaries, uniforms), len(levels) - 1)]
            lows[:, row] = highs[:, row] = chosen
        tables.extend(zip(lows, highs))
    return tables


def draw_quantity(specification, size, rng):
    kind = specification["distribution"]
    if kind == "beta":
        return rng.beta(specification["a"], specification["b"], size)
    if kind == "fixed":
        return np.full(size, float(specification["value"]))
    if kind == "triangular":
        return rng.triangular(
            specification["low"], specification["mode"], specification["high"], size
        )
    raise ValueError(kind)


def apply_witness_scenario(marcion, scenario):
    updated = copy.deepcopy(marcion)
    updated["predictors"].update(marcion["witness_exclusion"][scenario])
    return updated


def draw_marcion_covariates(marcion, size, rng, overrides=None):
    specification = marcion["predictors"]
    sinope = draw_quantity(specification["origin_sinope"], size, rng)
    exposed_if_sinope = draw_quantity(specification["colonial_exposure_given_sinope"], size, rng)
    exposed_if_other = draw_quantity(specification["colonial_exposure_given_other"], size, rng)
    colonial_probability = sinope * exposed_if_sinope + (1 - sinope) * exposed_if_other
    covariates = {
        "x2_colonial_exposure": rng.random(size) < colonial_probability,
        "trade_shipping": rng.random(size)
        < draw_quantity(specification["trade_shipping"], size, rng),
        "author_teacher": rng.random(size)
        < draw_quantity(specification["author_teacher"], size, rng),
        "x9_rome_residence": rng.random(size)
        < draw_quantity(specification["rome_residence"], size, rng),
        "roman_service_post": rng.random(size)
        < draw_quantity(specification["roman_service_post"], size, rng),
        "wealth": rng.random(size) < draw_quantity(specification["wealth"], size, rng),
    }
    covariates = {name: value.astype(float) for name, value in covariates.items()}
    for name, value in (overrides or {}).items():
        covariates[name] = np.full(size, float(value))
    return covariates
