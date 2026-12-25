import json

import numpy as np
import pandas as pd

from analysis.engine import checkpoint, draws_path
from marling.config import LEVEL_LABELS, LOGS, N_LEVELS, ORDINAL_PREDICTORS, RESULTS
from marling.diagnostics import bulk_ess, mcse_mean, rhat, tail_ess
from marling.ingestion import load_population
from marling.preprocessing import select_population
from models.observation import model as observation

MODELS = {
    "observation_imputed": "E observation, fixed-weight ranges (primary)",
    "observation_interval": "E observation, interval likelihood",
    "ordinal_imputed": "C ordinal, fixed-weight ranges",
    "ordinal_interval": "C ordinal, interval likelihood",
    "hierarchical_imputed": "C hierarchical, fixed-weight ranges",
    "hierarchical_interval": "C hierarchical, interval likelihood",
}
PRECISION_SETS = {
    "observation_imputed": "observation_precision",
    "ordinal_imputed": "ordinal_precision",
    "hierarchical_imputed": "hierarchical_precision",
}
ESTIMANDS = {
    "no_functional_latin_L0": lambda p: p[:, 0],
    "below_functional_L0_L1": lambda p: p[:, :2].sum(axis=1),
    "elementary_or_better_L1plus": lambda p: p[:, 1:].sum(axis=1),
    "commercial_or_better_L2plus": lambda p: p[:, 2:].sum(axis=1),
    "literary_or_better_L3plus": lambda p: p[:, 3:].sum(axis=1),
    "independent_composition_L4": lambda p: p[:, 4],
}


def relative_information(posterior, prior):
    posterior, prior = np.asarray(posterior), np.asarray(prior)
    return float(np.sum(posterior * np.log2(posterior / prior)))


def parameter_diagnostics(name, chains):
    imputations, chain_count, draws, dimension = chains.shape
    rows = []
    for parameter in range(dimension):
        values = chains[:, :, :, parameter]
        rhats = [rhat(block) for block in values]
        bulks = [bulk_ess(block) for block in values]
        tails = [tail_ess(block) for block in values]
        errors = [mcse_mean(block) for block in values]
        between = values.mean(axis=(1, 2)).var(ddof=1) / imputations if imputations > 1 else 0.0
        rows.append({
            "model": name, "quantity": f"theta_{parameter:02d}", "blocks": imputations,
            "chains_per_block": chain_count, "draws_per_chain": draws,
            "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "rhat_max": max(rhats), "ess_bulk_min": min(bulks), "ess_bulk_total": sum(bulks),
            "ess_tail_min": min(tails), "ess_tail_total": sum(tails),
            "mcse_within": float(np.sqrt(np.sum(np.square(errors))) / imputations),
            "mcse_with_imputation": float(np.sqrt(np.sum(np.square(errors)) / imputations**2 + between)),
        })
    return rows


def level_rows(name, label, levels, prior):
    points, intervals = [], []
    prior_mean, posterior_mean = prior.mean(axis=0), levels.mean(axis=0)
    for level in range(N_LEVELS):
        points.append({"model": name, "description": label, "estimand": f"P(L={level})",
                       "level": LEVEL_LABELS[level], "prior": prior_mean[level],
                       "posterior": posterior_mean[level]})
    for level in range(N_LEVELS):
        values = levels[:, level]
        intervals.append({"model": name, "estimand": f"P(L={level})", "mean": values.mean(),
                          "median": np.median(values), "q025": np.quantile(values, 0.025),
                          "q25": np.quantile(values, 0.25), "q75": np.quantile(values, 0.75),
                          "q975": np.quantile(values, 0.975)})
    for estimand, function in ESTIMANDS.items():
        values, before = function(levels), function(prior)
        points.append({"model": name, "description": label, "estimand": estimand, "level": "",
                       "prior": before.mean(), "posterior": values.mean()})
        intervals.append({"model": name, "estimand": estimand, "mean": values.mean(),
                          "median": np.median(values), "q025": np.quantile(values, 0.025),
                          "q25": np.quantile(values, 0.25), "q75": np.quantile(values, 0.75),
                          "q975": np.quantile(values, 0.975)})
    return points, intervals, relative_information(posterior_mean, prior_mean)


def coefficient_learning():
    model = observation.build(select_population(load_population()))
    with np.load(draws_path("observation_precision")) as stored:
        theta = stored["theta"].astype(float)
    columns = dict(zip(ORDINAL_PREDICTORS, theta[:, model.layout["coefficients"]].T))
    columns["documentation_slope"] = theta[:, model.layout["selection_slope"]]
    rows = [{"parameter": name, "prior_mean": 0.0, "prior_sd": 1.0, "posterior_mean": values.mean(),
             "posterior_sd": values.std(ddof=1), "q025": np.quantile(values, 0.025),
             "q975": np.quantile(values, 0.975), "variance_reduction": 1 - values.var(ddof=1)}
            for name, values in columns.items()]
    pd.DataFrame(rows).to_csv(RESULTS / "parameter_learning.csv", index=False, float_format="%.5f")


def main():
    coefficient_learning()
    points, intervals, diagnostics, gain = [], [], [], []
    for name, label in MODELS.items():
        with np.load(draws_path(name)) as stored:
            chains = stored["chains"].astype(float)
            levels = stored["levels"].astype(float)
            prior = stored["prior_levels"].astype(float)
        diagnostics.extend(parameter_diagnostics(name, chains))
        shape = chains.shape[:3]
        precise = PRECISION_SETS.get(name)
        for estimand in ("no_functional_latin_L0", "commercial_or_better_L2plus"):
            series = ESTIMANDS[estimand](levels).reshape(shape)
            blocks = [rhat(block) for block in series]
            between = series.mean(axis=(1, 2)).var(ddof=1) / shape[0] if shape[0] > 1 else 0.0
            errors = [mcse_mean(block) for block in series]
            diagnostics.append({
                "model": name, "quantity": estimand, "blocks": shape[0], "chains_per_block": shape[1],
                "draws_per_chain": shape[2], "mean": series.mean(), "sd": series.std(ddof=1),
                "rhat_max": max(blocks), "ess_bulk_min": min(bulk_ess(b) for b in series),
                "ess_bulk_total": sum(bulk_ess(b) for b in series),
                "ess_tail_min": min(tail_ess(b) for b in series),
                "ess_tail_total": sum(tail_ess(b) for b in series),
                "mcse_within": np.sqrt(np.sum(np.square(errors))) / shape[0],
                "mcse_with_imputation": np.sqrt(np.sum(np.square(errors)) / shape[0] ** 2 + between),
            })
        if precise is not None:
            with np.load(draws_path(precise)) as stored:
                levels = stored["levels"].astype(float)
                prior = stored["prior_levels"].astype(float)
        point_rows, interval_rows, bits = level_rows(name, label, levels, prior)
        points.extend(point_rows)
        intervals.extend(interval_rows)
        gain.append({"model": name, "relative_information_bits": bits})
    with np.load(draws_path("logistic")) as stored:
        functional = stored["functional"].astype(float)
        before = stored["prior_functional"].astype(float)
        diagnostics.extend(parameter_diagnostics("logistic", stored["chains"].astype(float)))
    points.append({"model": "logistic", "description": "B logistic on classified people",
                   "estimand": "commercial_or_better_L2plus", "level": "",
                   "prior": before.mean(), "posterior": functional.mean()})
    intervals.append({"model": "logistic", "estimand": "commercial_or_better_L2plus",
                      "mean": functional.mean(), "median": np.median(functional),
                      "q025": np.quantile(functional, 0.025), "q25": np.quantile(functional, 0.25),
                      "q75": np.quantile(functional, 0.75), "q975": np.quantile(functional, 0.975)})
    share = np.array([functional.mean(), 1 - functional.mean()])
    prior_share = np.array([before.mean(), 1 - before.mean()])
    gain.append({"model": "logistic", "relative_information_bits": relative_information(share, prior_share)})
    pd.DataFrame(points).to_csv(RESULTS / "posterior_probabilities.csv", index=False, float_format="%.5f")
    pd.DataFrame(intervals).to_csv(RESULTS / "credible_intervals.csv", index=False, float_format="%.5f")
    table = pd.DataFrame(diagnostics)
    failures = []
    for name in table["model"].unique():
        with open(LOGS / f"fit_{name}.json", encoding="utf-8") as handle:
            record = json.load(handle)
        table.loc[table["model"] == name, "divergences"] = record["divergences"]
        table.loc[table["model"] == name, "max_depth_hits"] = record["max_depth_hits"]
        if record["divergences"]:
            failures.append(name)
    table.to_csv(RESULTS / "convergence_diagnostics.csv", index=False, float_format="%.5f")
    pd.DataFrame(gain).to_csv(RESULTS / "information_gain.csv", index=False, float_format="%.5f")
    precision = []
    for name in PRECISION_SETS.values():
        with open(LOGS / f"fit_{name}.json", encoding="utf-8") as handle:
            record = json.load(handle)
        precision.append({"run": name, **{key: record[key] for key in (
            "imputations", "draws", "divergences", "mcse_functional", "mcse_none")}})
    pd.DataFrame(precision).to_csv(RESULTS / "precision_runs.csv", index=False, float_format="%.5f")
    checkpoint("M04_model_fits", {"models": list(MODELS) + ["logistic"], "models_with_divergences": failures,
                                  "worst_rhat": float(table["rhat_max"].max())})


if __name__ == "__main__":
    main()
