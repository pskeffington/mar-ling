import numpy as np
import pandas as pd

from analysis.engine import checkpoint, describe, generator, write_log
from marling.config import RESULTS
from marling.ingestion import load_inscriptions, load_marcion, load_population
from marling.preprocessing import draw_marcion_covariates, select_population
from models.dependency_network import model as network
from models.evidence_aggregation import model as aggregation
from models.logistic.model import classified_subset

DRAWS = 1_000_000
CHUNK = 100_000


def aggregation_draws(frame, inscriptions, marcion, rng, coding="base", size=DRAWS, **options):
    blocks = []
    for _ in range(size // CHUNK):
        covariates = draw_marcion_covariates(marcion, CHUNK, rng)
        blocks.append(aggregation.marcion_likelihood_ratios(
            frame, inscriptions, covariates, CHUNK, rng, coding, **options
        ))
    return {name: np.concatenate([block[name] for block in blocks]) for name in blocks[0]}


def ratio_table(ratios):
    rows = []
    for name, values in ratios.items():
        rows.append({"evidence_group": name, **describe(values),
                     "share_above_one": float(np.mean(values > 1)),
                     "q10": np.quantile(values, 0.10), "q90": np.quantile(values, 0.90)})
    return pd.DataFrame(rows)


def network_analysis(frame, rng, size=200_000):
    parameters = network.draw_parameters(size, rng)
    subset, outcome = classified_subset(frame)
    records = [
        (row["x2_colonial_exposure"], row["trade_shipping"], row["author_teacher"],
         row["x9_rome_residence"], result)
        for (_, row), result in zip(subset.fillna(0).iterrows(), outcome)
    ]
    weight = network.importance_weights(parameters, records)
    likelihoods = network.evidence_likelihoods(parameters)
    chosen = rng.choice(size, size=size, p=weight)
    marginal = {name: np.log(values[chosen]) for name, values in likelihoods["marginal"].items()}
    joint = np.log(likelihoods["joint_parents"][chosen])
    joint_all = np.log(likelihoods["joint_all"][chosen])
    four = sum(marginal[name] for name in network.PARENTS_OF_LATIN)
    six = sum(marginal.values())
    prevalence = likelihoods["prevalence"][chosen]
    rows = [{"quantity": f"log_ratio_{name}", **describe(values)} for name, values in marginal.items()]
    rows += [
        {"quantity": "log_ratio_joint_four_parents", **describe(joint)},
        {"quantity": "log_ratio_joint_all_six", **describe(joint_all)},
        {"quantity": "sum_of_four_marginals", **describe(four)},
        {"quantity": "sum_of_six_marginals", **describe(six)},
        {"quantity": "prevalence_L2plus", **describe(prevalence)},
    ]
    usable_four, usable_six = four > 0.5, six > 0.5
    dependence_four = joint[usable_four] / four[usable_four]
    dependence_six = joint_all[usable_six] / six[usable_six]
    rows += [
        {"quantity": "dependence_exponent_four", **describe(dependence_four)},
        {"quantity": "dependence_exponent_six", **describe(dependence_six)},
        {"quantity": "pooled_dependence_four", **dict.fromkeys(("mean", "q025", "median", "q975"), float(joint.mean() / four.mean()))},
        {"quantity": "pooled_dependence_six", **dict.fromkeys(("mean", "q025", "median", "q975"), float(joint_all.mean() / six.mean()))},
    ]
    covariates = draw_marcion_covariates(load_marcion(), size, rng)
    predictor = parameters["intercept"][chosen] + np.sum(
        parameters["effects"][chosen] * np.column_stack([
            covariates["x2_colonial_exposure"], covariates["trade_shipping"],
            covariates["author_teacher"], covariates["x9_rome_residence"],
        ]), axis=1
    )
    probability = 1 / (1 + np.exp(-predictor))
    rows.append({"quantity": "marcion_L2plus", **describe(probability)})
    effective = 1 / np.sum(weight**2)
    return pd.DataFrame(rows), float(joint_all.mean() / six.mean()), float(joint.mean() / four.mean()), effective


def benchmark_grid():
    rows = []
    priors = np.round(np.arange(0.01, 1.0, 0.01), 2)
    exponents = np.round(np.arange(0, 1.0001, 0.05), 2)
    for case, values in aggregation.benchmark_table().items():
        total = float(np.sum(np.log(values)))
        for exponent in exponents:
            posterior = aggregation.posterior_probability(priors, total, exponent)
            rows.extend({"case": case, "combined_ratio": np.exp(total), "dependence": exponent,
                         "prior": prior, "posterior": value} for prior, value in zip(priors, posterior))
    return pd.DataFrame(rows)


def main():
    frame = select_population(load_population())
    inscriptions, marcion = load_inscriptions(), load_marcion()
    ratios = aggregation_draws(frame, inscriptions, marcion, generator(101))
    table = ratio_table(ratios)
    table.to_csv(RESULTS / "likelihood_ratios.csv", index=False, float_format="%.5f")
    logs = {name: np.log(values) for name, values in ratios.items()}
    network_table, pooled_six, pooled_four, effective = network_analysis(frame, generator(102))
    network_table.to_csv(RESULTS / "dependency_network.csv", index=False, float_format="%.5f")
    benchmark_groups = ["roman_colonial_exposure", "maritime_and_commercial", "education_and_literary", "roman_residence"]
    four = sum(logs[name] for name in benchmark_groups)
    everything = sum(logs.values())
    rng = generator(103)
    settings = {
        "four benchmark groups, independent": (four, 1.0),
        "four benchmark groups, network exponent": (four, pooled_four),
        "four benchmark groups, exponent uniform": (four, rng.random(DRAWS)),
        "all groups, independent": (everything, 1.0),
        "all groups, network exponent": (everything, pooled_four),
        "all groups, exponent uniform": (everything, rng.random(DRAWS)),
    }
    rows = []
    for label, (total, exponent) in settings.items():
        combined = np.exp(exponent * total)
        for prior in (0.25, 0.5, 0.75):
            posterior = aggregation.posterior_probability(prior, total, exponent)
            rows.append({"setting": label, "prior": prior, **describe(posterior),
                         "combined_ratio_median": np.median(combined),
                         "combined_ratio_q025": np.quantile(combined, 0.025),
                         "combined_ratio_q975": np.quantile(combined, 0.975),
                         "monte_carlo_error": posterior.std() / np.sqrt(DRAWS)})
    pd.DataFrame(rows).to_csv(RESULTS / "evidence_aggregation.csv", index=False, float_format="%.5f")
    grid = benchmark_grid()
    grid.to_csv(RESULTS / "benchmark_replication.csv", index=False, float_format="%.6f")
    comparison = []
    benchmark = aggregation.benchmark_table()
    for position, name in enumerate(benchmark_groups):
        values = ratios[name]
        comparison.append({
            "evidence_group": name,
            **{case: benchmark[case][position] for case in benchmark},
            "derived_median": np.median(values), "derived_q025": np.quantile(values, 0.025),
            "derived_q975": np.quantile(values, 0.975),
            "share_of_draws_above_central": float(np.mean(values > benchmark["central"][position])),
            "share_of_draws_below_one": float(np.mean(values < 1)),
        })
    combined = np.exp(four)
    comparison.append({
        "evidence_group": "combined_four", **{case: float(np.prod(benchmark[case])) for case in benchmark},
        "derived_median": np.median(combined), "derived_q025": np.quantile(combined, 0.025),
        "derived_q975": np.quantile(combined, 0.975),
        "share_of_draws_above_central": float(np.mean(combined > np.prod(benchmark["central"]))),
        "share_of_draws_below_one": float(np.mean(combined < 1)),
    })
    pd.DataFrame(comparison).to_csv(RESULTS / "benchmark_comparison.csv", index=False, float_format="%.5f")
    write_log("run_aggregation", {"draws": DRAWS, "network_draws": 200_000,
                                  "network_effective_draws": effective,
                                  "pooled_dependence_four": pooled_four, "pooled_dependence_six": pooled_six})
    checkpoint("M07_benchmark", {"combined_ratios": {case: float(np.prod(values)) for case, values in benchmark.items()}})


if __name__ == "__main__":
    main()
