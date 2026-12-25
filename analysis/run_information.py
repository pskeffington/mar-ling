import numpy as np
import pandas as pd

from analysis.engine import checkpoint, describe, draws_path, fit, functional, generator, predict_marcion, prior_predictive
from marling.config import N_LEVELS, RESULTS
from marling.ingestion import load_marcion, load_population
from marling.preprocessing import select_population
from models.observation import model as observation


def entropy(probability, axis=-1):
    probability = np.clip(probability, 1e-15, 1)
    return -np.sum(probability * np.log2(probability), axis=axis)


def binary_entropy(value):
    return entropy(np.stack([value, 1 - np.asarray(value)], axis=-1))


def comparator_gain(levels, count, rng, simulations=600):
    current = levels.mean(axis=0)
    log_levels = np.log(np.clip(levels, 1e-12, 1))
    level_entropy, functional_entropy, widths = [], [], []
    upper = functional(levels)
    order = np.argsort(upper)
    for truth in rng.integers(0, len(levels), simulations):
        counts = rng.multinomial(count, levels[truth] / levels[truth].sum())
        log_weight = log_levels @ counts
        weight = np.exp(log_weight - log_weight.max())
        weight /= weight.sum()
        updated = weight @ levels
        level_entropy.append(entropy(updated))
        functional_entropy.append(binary_entropy(updated[2:].sum()))
        cumulative = np.cumsum(weight[order])
        widths.append(upper[order][np.searchsorted(cumulative, 0.975).clip(max=len(order) - 1)]
                      - upper[order][np.searchsorted(cumulative, 0.025)])
    return {
        "gain_levels_bits": float(entropy(current) - np.mean(level_entropy)),
        "gain_functional_bits": float(binary_entropy(current[2:].sum()) - np.mean(functional_entropy)),
        "expected_interval_width": float(np.mean(widths)),
    }


def testimony_gain(probability, reliability):
    says_yes = probability * reliability + (1 - probability) * (1 - reliability)
    after_yes = probability * reliability / says_yes
    after_no = probability * (1 - reliability) / (1 - says_yes)
    remaining = says_yes * binary_entropy(after_yes) + (1 - says_yes) * binary_entropy(after_no)
    return float(binary_entropy(probability) - remaining), float(after_yes), float(after_no)


def binned_gain(levels, driver, bins=20):
    edges = np.quantile(driver, np.linspace(0, 1, bins + 1))
    position = np.clip(np.searchsorted(edges, driver, side="right") - 1, 0, bins - 1)
    upper = functional(levels)
    remaining, between = 0.0, 0.0
    for number in range(bins):
        chosen = position == number
        share = chosen.mean()
        remaining += share * entropy(levels[chosen].mean(axis=0))
        between += share * (upper[chosen].mean() - upper.mean()) ** 2
    return float(entropy(levels.mean(axis=0)) - remaining), float(between / upper.var())


def information_rows(levels, theta, model, sensitivity, rng):
    rows = []
    for count in (1, 5, 10, 25, 50):
        rows.append({"source": f"{count} further comparable people with known level",
                     **comparator_gain(levels, count, rng)})
    probability = float(functional(levels).mean())
    for reliability in (0.6, 0.75, 0.9, 0.95):
        gain, after_yes, after_no = testimony_gain(probability, reliability)
        rows.append({"source": f"direct statement about Marcion's Latin, reliability {reliability}",
                     "gain_functional_bits": gain, "p_L2plus_if_positive": after_yes, "p_L2plus_if_negative": after_no})
    slope = theta[:, model.layout["selection_slope"]]
    gain, share = binned_gain(levels, slope)
    rows.append({"source": "knowing how strongly skill affected survival of evidence", "gain_levels_bits": gain,
                 "variance_share_L2plus": share})
    geographic = sensitivity[sensitivity["test"] == "geographic"].set_index("scenario")["p_L2plus"]
    without, with_city = geographic["probability of Sinope 0.0"], geographic["probability of Sinope 1.0"]
    weight = 2 / 3
    combined = weight * with_city + (1 - weight) * without
    rows.append({"source": "settling whether Marcion came from Sinope",
                 "gain_functional_bits": float(binary_entropy(combined) - weight * binary_entropy(with_city)
                                               - (1 - weight) * binary_entropy(without)),
                 "p_L2plus_if_positive": with_city, "p_L2plus_if_negative": without})
    return pd.DataFrame(rows)


def evidence_steps(frame, marcion, primary):
    base = fit("ordinal", frame, "imputed", seed=900, predictors=[], batches=5, batch_size=8)
    rng = generator(901)
    prior = functional(prior_predictive(base, marcion, rng))
    group = functional(predict_marcion(base, marcion, rng))
    with np.load(draws_path("ordinal_precision")) as stored:
        predictors = functional(stored["levels"].astype(float))
    steps = [("starting assumption", prior), ("add the comparison group", group),
             ("add Marcion's circumstances", predictors), ("allow for uneven records and silence", primary)]
    rows, previous = [], None
    for label, values in steps:
        mean = float(values.mean())
        rows.append({"step": label, **{f"p_L2plus_{key}": value for key, value in describe(values).items()},
                     "change": 0.0 if previous is None else mean - previous})
        previous = mean
    return pd.DataFrame(rows)


def main():
    frame, marcion = select_population(load_population()), load_marcion()
    with np.load(draws_path("observation_precision")) as stored:
        levels, theta = stored["levels"].astype(float), stored["theta"].astype(float)
    levels = levels / levels.sum(axis=1, keepdims=True)
    model = observation.build(frame)
    sensitivity = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    table = information_rows(levels, theta, model, sensitivity, generator(902))
    table.insert(1, "current_entropy_levels_bits", float(entropy(levels.mean(axis=0))))
    table.insert(2, "current_entropy_functional_bits", float(binary_entropy(functional(levels).mean())))
    table.to_csv(RESULTS / "expected_information_gain.csv", index=False, float_format="%.5f")
    evidence_steps(frame, marcion, functional(levels)).to_csv(
        RESULTS / "evidence_steps.csv", index=False, float_format="%.5f"
    )
    checkpoint("M08_reporting", {"entropy_levels_bits": float(entropy(levels.mean(axis=0))),
                                 "maximum_entropy_bits": float(np.log2(N_LEVELS))})


if __name__ == "__main__":
    main()
