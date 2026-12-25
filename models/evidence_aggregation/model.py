import numpy as np

from marling.preprocessing import functional_share_within_interval, informative_mask, interval_bounds


GROUPS = {
    "maritime_and_commercial": "trade_shipping",
    "education_and_literary": "author_teacher",
    "roman_residence": "x9_rome_residence",
    "roman_post": "roman_service_post",
}


def epigraphic_odds_ratio(inscriptions, colony_id, control_id, size, rng):
    colony = inscriptions.set_index("corpus_id").loc[colony_id]
    control = inscriptions.set_index("corpus_id").loc[control_id]
    colony_share = rng.beta(
        colony["n_latin"] + colony["n_bilingual"] + 0.5, colony["n_greek"] + 0.5, size
    )
    control_share = rng.beta(
        control["n_latin"] + control["n_bilingual"] + 0.5, control["n_greek"] + 0.5, size
    )
    return colony_share / (1 - colony_share) * (1 - control_share) / control_share


def group_likelihood_ratios(frame, size, rng, coding="base"):
    low, high = interval_bounds(frame, coding)
    keep = informative_mask(low, high)
    functional = functional_share_within_interval(low[keep], high[keep])
    outcome = rng.random((size, keep.sum())) < functional[None, :]
    ratios = {}
    for group, column in GROUPS.items():
        present = frame[column].fillna(0).to_numpy(float)[keep]
        present_true = outcome @ present
        absent_true = outcome @ (1 - present)
        present_false = present.sum() - present_true
        absent_false = (1 - present).sum() - absent_true
        share_true = rng.beta(present_true + 0.5, absent_true + 0.5)
        share_false = rng.beta(present_false + 0.5, absent_false + 0.5)
        ratios[group] = (share_true / share_false, (1 - share_true) / (1 - share_false))
    return ratios


def marcion_likelihood_ratios(frame, inscriptions, covariates, size, rng, coding="base",
                              colony_id="C02", control_id="C08"):
    ratios = group_likelihood_ratios(frame, size, rng, coding)
    transfer = rng.random(size)
    exposed = epigraphic_odds_ratio(inscriptions, colony_id, control_id, size, rng) ** transfer
    result = {
        "roman_colonial_exposure": np.where(covariates["x2_colonial_exposure"] == 1, exposed, 1.0)
    }
    for group, column in GROUPS.items():
        present, absent = ratios[group]
        result[group] = np.where(covariates[column] == 1, present, absent)
    result["silence_on_latin"] = np.exp(rng.uniform(np.log(0.5), np.log(1.1), size))
    return result


def posterior_probability(prior, log_ratio, dependence=1.0):
    return 1 / (1 + (1 - prior) / prior * np.exp(-dependence * log_ratio))


def benchmark_table():
    return {
        "conservative": [1.1, 1.2, 1.0, 1.2],
        "central": [1.4, 2.0, 1.3, 2.0],
        "strong": [1.8, 3.0, 1.6, 3.0],
    }
