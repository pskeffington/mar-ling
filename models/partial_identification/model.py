import itertools
import math

import numpy as np
from scipy.stats import beta

from marling.config import N_LEVELS


def threshold_bounds(low, high):
    return {k: (float(np.mean(low >= k)), float(np.mean(high >= k))) for k in range(N_LEVELS)}


def level_bounds(low, high):
    return {
        k: (float(np.mean((low == k) & (high == k))), float(np.mean((low <= k) & (high >= k))))
        for k in range(N_LEVELS)
    }


def sampling_extended(lower_count, upper_count, total, level=0.95):
    tail = (1 - level) / 2
    lower = 0.0 if lower_count == 0 else beta.ppf(tail, lower_count, total - lower_count + 1)
    upper = 1.0 if upper_count == total else beta.ppf(1 - tail, upper_count + 1, total - upper_count)
    return float(lower), float(upper)


def selection_adjusted_share(proficient, not_proficient, ratio):
    odds = proficient / not_proficient / np.asarray(ratio, float)
    return odds / (1 + odds)


def log_odds(probability):
    return math.log(probability / (1 - probability))


def extreme_log_odds(box, side, additive):
    pick = min if side == "lower" else max
    base = pick(log_odds(value) for value in box["comparison_share"])
    scaled = sum(
        pick(math.log(value) for value in limits)
        for name, limits in box.items()
        if name not in ("comparison_share", "dependence") and name not in additive
    )
    shift = sum(pick(math.log(value) for value in box[name]) for name in additive if name in box)
    return base + shift + pick(weight * scaled for weight in box["dependence"])


def parameter_box_bounds(box, additive=()):
    return tuple(
        1 / (1 + math.exp(-extreme_log_odds(box, side, additive))) for side in ("lower", "upper")
    )


def collapse(box, names, centre):
    return {name: ([centre[name]] * 2 if name in names else limits) for name, limits in box.items()}


def shapley_width(box, centre, additive=()):
    names = list(box)
    widths = {}

    def width(free):
        key = frozenset(free)
        if key not in widths:
            fixed = [name for name in names if name not in key]
            lower, upper = parameter_box_bounds(collapse(box, fixed, centre), additive)
            widths[key] = upper - lower
        return widths[key]

    count = len(names)
    contribution = {}
    for name in names:
        others = [other for other in names if other != name]
        total = 0.0
        for size in range(count):
            factor = math.factorial(size) * math.factorial(count - size - 1) / math.factorial(count)
            for subset in itertools.combinations(others, size):
                total += factor * (width(subset + (name,)) - width(subset))
        contribution[name] = total
    return contribution, width(tuple(names))
