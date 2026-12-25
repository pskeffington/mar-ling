import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chisquare, kstest

from analysis.engine import checkpoint, draws_path, fit, functional, generator, write_log
from marling.config import LEVEL_PRIORS, N_LEVELS, ORDINAL_PREDICTORS, RESULTS, SEED
from marling.ingestion import load_marcion, load_population
from marling.ordinal_core import OrdinalModel, level_probabilities
from marling.preprocessing import (
    draw_marcion_covariates,
    functional_share_within_interval,
    informative_mask,
    interval_bounds,
    resolve_level_prior,
    select_population,
    stratified_level_table,
)
from marling.sampler import sample
from models.logistic.model import LogisticModel, functional_probability
from models.observation import model as observation

PARTS = RESULTS / "validation_parts"
PARTITIONS = [
    [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],
    [(0, 1), (2, 4)],
    [(0, 0), (1, 3), (4, 4)],
    [(0, 1), (2, 3), (4, 4)],
]
PROFILE = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
RETAINED = 99


def coarsen(levels, rng):
    low, high = np.empty_like(levels), np.empty_like(levels)
    for row, level in enumerate(levels):
        for first, last in PARTITIONS[rng.integers(len(PARTITIONS))]:
            if first <= level <= last:
                low[row], high[row] = first, last
    return low, high


def simulate_levels(model, theta, rng):
    cuts = model.ordered_cuts(theta[model.layout["cuts"]])
    cumulative = expit(cuts[None, :] - model.linear_predictor(theta)[:, None])
    return (rng.random(model.rows)[:, None] > cumulative).sum(axis=1)


def calibration_replicate(kind, frame, number):
    rng = generator(500 + ["ordinal", "observation", "logistic"].index(kind), number)
    design = frame[ORDINAL_PREDICTORS].fillna(0).to_numpy(float)
    size = len(frame)
    full_low, full_high = np.zeros(size, int), np.full(size, N_LEVELS - 1)
    if kind == "logistic":
        template = LogisticModel(design, np.zeros(size))
        truth = rng.normal(size=template.dimension) * template.prior_sd
        model = LogisticModel(design, rng.random(size) < expit(template.design @ truth))

        def quantities(theta):
            return np.column_stack([theta, functional_probability(theta, np.tile(PROFILE, (len(theta), 1)))])

        names = ["intercept", *ORDINAL_PREDICTORS, "functional_profile"]
    else:
        prominence = frame["prominence"].to_numpy(float)
        options = dict(selection=True, documented=np.ones(size), prominence=prominence) if kind == "observation" else {}
        template = OrdinalModel(design, full_low, full_high, **options)
        truth = template.draw_prior(1, rng)[0]
        levels = simulate_levels(template, truth, rng)
        low, high = coarsen(levels, rng)
        if kind == "observation":
            intercept, slope, effect = template.selection_parameters(truth)
            reveal = expit(intercept + slope * (levels - 2.0) + effect * prominence)
            documented = (rng.random(size) < reveal).astype(float)
            low, high = np.where(documented == 1, low, 0), np.where(documented == 1, high, N_LEVELS - 1)
            options["documented"] = documented
        model = OrdinalModel(design, low, high, **options)

        def quantities(theta):
            probability = level_probabilities(model, theta, np.tile(PROFILE, (len(theta), 1)))
            columns = [theta[:, model.layout["coefficients"]], functional(probability), probability[:, 0]]
            if kind == "observation":
                columns.append(theta[:, model.layout["selection_slope"]])
            return np.column_stack(columns)

        names = [*ORDINAL_PREDICTORS, "functional_profile", "none_profile"]
        if kind == "observation":
            names.append("selection_slope")
    draws, statistics = sample(model, model.dimension, chains=1, warmup=250, draws=4 * RETAINED,
                               seed=[SEED, 600, number], target_accept=0.9)
    thinned = quantities(draws[0, ::4])
    reference = quantities(truth[None, :])[0]
    ranks = np.sum(thinned < reference[None, :], axis=0)
    return dict(zip(names, ranks)), statistics[0]["divergences"]


def run_calibration(kind, start, stop):
    frame = select_population(load_population())
    rows = []
    for number in range(start, stop):
        ranks, divergences = calibration_replicate(kind, frame, number)
        rows.append({"model": kind, "replicate": number, "divergences": divergences, **ranks})
    pd.DataFrame(rows).to_csv(PARTS / f"sbc_{kind}_{start:04d}.csv", index=False)


def summarise_calibration():
    rows, everything = [], []
    for kind in ("ordinal", "observation", "logistic"):
        paths = sorted(PARTS.glob(f"sbc_{kind}_*.csv"))
        if not paths:
            continue
        table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        everything.append(table)
        for name in [column for column in table.columns if column not in ("model", "replicate", "divergences")]:
            ranks = table[name].to_numpy(float)
            counts = np.histogram(ranks, bins=10, range=(-0.5, RETAINED + 0.5))[0]
            jittered = (ranks + 0.5) / (RETAINED + 1)
            rows.append({"model": kind, "quantity": name, "replicates": len(ranks),
                         "chi_square_p": chisquare(counts).pvalue, "ks_p": kstest(jittered, "uniform").pvalue,
                         "mean_rank": ranks.mean(), "expected_mean_rank": RETAINED / 2,
                         "coverage_90": np.mean((ranks >= 5) & (ranks <= 94)), "expected_coverage_90": 0.90,
                         "replicates_with_divergence": int((table["divergences"] > 0).sum())})
    result = pd.DataFrame(rows)
    order = np.argsort(result["chi_square_p"].to_numpy())
    adjusted = np.empty(len(result))
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(result) - position) * result["chi_square_p"].iloc[index]))
        adjusted[index] = running
    result["holm_adjusted_p"] = adjusted
    result.to_csv(RESULTS / "simulation_based_calibration.csv", index=False, float_format="%.5f")
    pd.concat(everything).to_csv(RESULTS / "sbc_ranks.csv", index=False)
    return result


def predictive_checks():
    frame = select_population(load_population())
    model = observation.build(frame)
    with np.load(draws_path("observation_precision")) as stored:
        theta = stored["theta"].astype(float)
    rng = generator(520)
    chosen = theta[rng.choice(len(theta), 5000, replace=False)]
    low, high = interval_bounds(frame)
    documented = frame["documented"].to_numpy(int)
    prominence = frame["prominence"].to_numpy(int)
    author = frame["author_teacher"].to_numpy(int)
    share = functional_share_within_interval(low, high)
    observed_functional = (rng.random((5000, len(frame))) < share[None, :]) & (documented[None, :] == 1)
    simulated = {name: [] for name in ("documented", "documented_prominent", "documented_authors",
                                       "documented_functional")}
    for parameters in chosen:
        levels = simulate_levels(model, parameters, rng)
        intercept, slope, effect = model.selection_parameters(parameters)
        reveal = expit(intercept + slope * (levels - 2.0) + effect * prominence)
        shown = rng.random(len(frame)) < reveal
        simulated["documented"].append(shown.sum())
        simulated["documented_prominent"].append((shown & (prominence == 1)).sum())
        simulated["documented_authors"].append((shown & (author == 1)).sum())
        simulated["documented_functional"].append((shown & (levels >= 2)).sum())
    observed = {
        "documented": np.full(5000, documented.sum()),
        "documented_prominent": np.full(5000, (documented & prominence).sum()),
        "documented_authors": np.full(5000, (documented & author).sum()),
        "documented_functional": observed_functional.sum(axis=1),
    }
    rows = []
    for name, values in simulated.items():
        values = np.array(values)
        rows.append({"statistic": name, "observed": observed[name].mean(), "replicated_mean": values.mean(),
                     "replicated_q025": np.quantile(values, 0.025), "replicated_q975": np.quantile(values, 0.975),
                     "predictive_p": np.mean(values > observed[name]) + 0.5 * np.mean(values == observed[name])})
    pd.DataFrame(rows).to_csv(RESULTS / "posterior_predictive_checks.csv", index=False, float_format="%.4f")


def held_out_score(kind, predictors, frame, row, seed):
    person = frame.iloc[row]
    reduced = frame.drop(index=row).reset_index(drop=True)
    options = {} if predictors is None else {"predictors": predictors}
    result = fit(kind, reduced, "imputed", seed=seed, batches=2, batch_size=5, warmup=200, draws=150, **options)
    model, theta = result["model"], result["theta"]
    matrix = np.tile(person[result["predictors"]].fillna(0).to_numpy(float), (len(theta), 1))
    choice = None
    if model.groups:
        choice = [np.full(len(theta), labels.index(value)) if value in labels else None
                  for labels, value in ((model.region_labels, person["region"]),
                                        (model.occupation_labels, person["occupation_group"]))]
    probability = level_probabilities(model, theta, matrix, choice, generator(seed, 9))
    if model.selection:
        reveal = expit(theta[:, [model.layout["selection_intercept"]]]
                       + theta[:, [model.layout["selection_slope"]]] * model.centred_levels[None, :]
                       + theta[:, [model.layout["selection_prominence"]]] * person["prominence"])
        probability = probability * reveal
        probability = probability / probability.sum(axis=1, keepdims=True)
    low, high = int(person["level_low"]), int(person["level_high"])
    return float(np.log(probability[:, low:high + 1].sum(axis=1).mean()))


COMPARED = {
    "intercept only": ("ordinal", []),
    "ordinal, five predictors": ("ordinal", None),
    "hierarchical": ("hierarchical", None),
    "observation": ("observation", None),
}


def run_cross_validation(selected):
    frame = select_population(load_population())
    low, high = interval_bounds(frame)
    rows = np.flatnonzero(informative_mask(low, high))
    weights = np.array(LEVEL_PRIORS["neutral"])
    for label in selected:
        kind, predictors = COMPARED[label]
        records = []
        for row in rows:
            score = held_out_score(kind, predictors, frame, row, 700 + 40 * list(COMPARED).index(label) + int(row))
            baseline = float(np.log(weights[low[row]:high[row] + 1].sum()))
            records.append({"model": label, "person_id": frame.loc[row, "person_id"],
                            "log_score": score, "neutral_baseline": baseline})
        pd.DataFrame(records).to_csv(PARTS / f"loo_{label.replace(' ', '_').replace(',', '')}.csv", index=False)


def summarise_cross_validation():
    table = pd.concat([pd.read_csv(path) for path in sorted(PARTS.glob("loo_*.csv"))], ignore_index=True)
    table.to_csv(RESULTS / "cross_validation_scores.csv", index=False, float_format="%.5f")
    wide = table.pivot(index="person_id", columns="model", values="log_score")
    baseline = table.groupby("person_id")["neutral_baseline"].first()
    wide["neutral guess"] = baseline
    reference = wide["intercept only"]
    rows = []
    for name in wide.columns:
        difference = wide[name] - reference
        rows.append({"model": name, "held_out_log_score": wide[name].sum(),
                     "standard_error": np.sqrt(len(wide)) * wide[name].std(ddof=1),
                     "difference_from_intercept_only": difference.sum(),
                     "difference_standard_error": np.sqrt(len(wide)) * difference.std(ddof=1),
                     "people_scored": len(wide)})
    pd.DataFrame(rows).sort_values("held_out_log_score", ascending=False).to_csv(
        RESULTS / "model_comparison.csv", index=False, float_format="%.4f"
    )


def log_likelihood(model, theta):
    free = theta[:, model.layout["cuts"]]
    cuts = free[:, [0]] + np.concatenate([np.zeros((len(theta), 1)), np.cumsum(np.exp(free[:, 1:]), axis=1)], axis=1)
    predictor = theta[:, model.layout["coefficients"]] @ model.design.T
    cumulative = expit(cuts[:, None, :] - predictor[:, :, None])
    edges = np.concatenate([np.zeros((*predictor.shape, 1)), cumulative, np.ones((*predictor.shape, 1))], axis=2)
    probability = np.diff(edges, axis=2)
    reveal = expit(theta[:, model.layout["selection_intercept"]][:, None, None]
                   + theta[:, model.layout["selection_slope"]][:, None, None] * model.centred_levels[None, None, :]
                   + theta[:, model.layout["selection_prominence"]][:, None, None] * model.prominence[None, :, None])
    weight = np.where(model.documented[None, :, None] == 1, model.inside[None] * reveal, 1 - reveal)
    return np.log(np.sum(probability * weight, axis=2)).sum(axis=1)


def importance_check(level_prior, seed, tables=20, chunks=8, chunk_size=20_000):
    frame, marcion = select_population(load_population()), load_marcion()
    low, high = interval_bounds(frame)
    rng = generator(seed)
    none, upper, sizes = [], [], []
    weights = resolve_level_prior(level_prior)
    for imputed in stratified_level_table(low, high, 1, tables, rng, weights):
        model = observation.build(frame, level_prior=level_prior, imputed=imputed)
        log_weight, first, second = [], [], []
        for _ in range(chunks):
            theta = model.draw_prior(chunk_size, rng)
            log_weight.append(log_likelihood(model, theta))
            covariates = draw_marcion_covariates(marcion, chunk_size, rng)
            matrix = np.column_stack([covariates[name] for name in ORDINAL_PREDICTORS])
            levels = level_probabilities(model, theta, matrix, None, rng, silent=True)
            first.append(levels[:, 0])
            second.append(functional(levels))
        log_weight = np.concatenate(log_weight)
        normalised = np.exp(log_weight - log_weight.max())
        normalised /= normalised.sum()
        none.append(np.sum(normalised * np.concatenate(first)))
        upper.append(np.sum(normalised * np.concatenate(second)))
        sizes.append(1 / np.sum(normalised**2))
    return {"level_prior": level_prior, "p_L0_importance": np.mean(none), "p_L2plus_importance": np.mean(upper),
            "standard_error_L2plus": np.std(upper, ddof=1) / np.sqrt(tables),
            "smallest_effective_size": min(sizes), "prior_draws": tables * chunks * chunk_size}


def run_importance():
    summary = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    primary = summary[(summary["test"] == "reference") & (summary["scenario"] == "primary model")].iloc[0]
    sceptical = summary[summary["scenario"] == "sceptical"].iloc[0]
    rows = []
    for number, (name, sampled) in enumerate((("neutral", primary), ("sceptical", sceptical))):
        row = importance_check(name, 530 + number)
        row.update({"p_L0_nuts": sampled["p_L0"], "p_L2plus_nuts": sampled["p_L2plus"],
                    "nuts_error_L2plus": sampled["mcse_L2plus"]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "importance_sampling_check.csv", index=False, float_format="%.5f")


def main(arguments):
    PARTS.mkdir(parents=True, exist_ok=True)
    mode = arguments[0] if arguments else "all"
    if mode == "all":
        for path in PARTS.glob("*.csv"):
            path.unlink()
    started = time.time()
    if mode in ("all", "sbc"):
        kinds = [arguments[1]] if len(arguments) > 1 else ["ordinal", "observation", "logistic"]
        start, stop = (int(arguments[2]), int(arguments[3])) if len(arguments) > 3 else (0, 200)
        for kind in kinds:
            run_calibration(kind, start, stop)
    if mode in ("all", "ppc"):
        predictive_checks()
    if mode in ("all", "loo"):
        run_cross_validation([list(COMPARED)[int(item)] for item in arguments[1:]] or list(COMPARED))
    if mode in ("all", "importance"):
        run_importance()
    if mode in ("all", "combine"):
        calibration = summarise_calibration()
        summarise_cross_validation()
        write_log("run_validation", {"calibrated_quantities": len(calibration),
                                     "smallest_holm_p": float(calibration["holm_adjusted_p"].min())})
        checkpoint("M05_validation", {"calibrated_quantities": len(calibration)})
    print(mode, round(time.time() - started, 1))


if __name__ == "__main__":
    main(sys.argv[1:])
