import sys
import time

import numpy as np
import pandas as pd

from analysis.engine import (
    batch_error,
    checkpoint,
    draws_path,
    fit,
    functional,
    generator,
    literary,
    predict_marcion,
    write_log,
)
from analysis.run_aggregation import aggregation_draws
from marling.config import LEVEL_PRIORS, ORDINAL_PREDICTORS, RESULTS
from marling.ingestion import load_inscriptions, load_marcion, load_population
from marling.preprocessing import apply_witness_scenario, draw_marcion_covariates, select_population
from models.evidence_aggregation.model import posterior_probability
from models.observation import model as observation

REFIT = dict(batches=4, batch_size=6, warmup=250, draws=160)
PARTS = RESULTS / "sensitivity_parts"


def summary(test, scenario, levels, batches):
    upper, reading = functional(levels), literary(levels)
    return {
        "test": test, "scenario": scenario,
        "p_L0": levels[:, 0].mean(), "p_L0_q025": np.quantile(levels[:, 0], 0.025),
        "p_L0_q975": np.quantile(levels[:, 0], 0.975),
        "p_L2plus": upper.mean(), "p_L2plus_q025": np.quantile(upper, 0.025),
        "p_L2plus_q975": np.quantile(upper, 0.975), "p_L3plus": reading.mean(),
        "p_L4": levels[:, 4].mean(), "mcse_L2plus": batch_error(upper, batches),
    }


def stored_primary(frame):
    with np.load(draws_path("observation_precision")) as stored:
        theta = stored["theta"].astype(float)
    return {"kind": "observation", "model": observation.build(frame), "predictors": list(ORDINAL_PREDICTORS),
            "theta": theta}


def reuse_tests(frame, marcion):
    result = stored_primary(frame)
    rows = []

    def add(test, scenario, key, specification=marcion, overrides=None, silent=None, covariates=None):
        levels = predict_marcion(result, specification, generator(200, key), overrides, silent, covariates=covariates)
        rows.append(summary(test, scenario, levels, 10))

    add("reference", "primary model", 0)
    for number, scenario in enumerate(marcion["witness_exclusion"]):
        if scenario != "none":
            add("witness exclusion", scenario, 0, apply_witness_scenario(marcion, scenario))
    for number, name in enumerate(ORDINAL_PREDICTORS):
        for value in (0, 1):
            add("predictor set by hand", f"{name}={value}", 0, overrides={name: value})
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        fixed = apply_witness_scenario(marcion, "none")
        fixed["predictors"]["origin_sinope"] = {"distribution": "fixed", "value": value}
        add("geographic", f"probability of Sinope {value}", 0, fixed)
    for label, trade, author in (("sailor or shipmaster only", 1, 0), ("author only", 0, 1),
                                 ("shipmaster and author", 1, 1), ("neither", 0, 0)):
        add("occupational", label, 0, overrides={"trade_shipping": trade, "author_teacher": author})
    add("silence", "silence on Latin ignored", 0, silent=False)
    size = len(result["theta"])
    for scale in (5, 10, 20):
        for years in (2, 5, 10, 15, 22):
            covariates = draw_marcion_covariates(marcion, size, generator(200, 0))
            covariates["x9_rome_residence"] = np.full(size, (1 - np.exp(-years / scale)) / (1 - np.exp(-22 / scale)))
            add("chronological", f"{years} years in Rome, learning scale {scale}", 0, covariates=covariates)
    return rows


def dependency_test(frame, inscriptions, marcion):
    ratios = aggregation_draws(frame, inscriptions, marcion, generator(210), size=400_000)
    logs = {name: np.log(values) for name, values in ratios.items()}
    total = sum(logs.values())
    variants = {
        "each fact counted once": total,
        "shipping counted twice (Rhodon and Tertullian)": total + logs["maritime_and_commercial"],
        "Rome counted three times": total + 2 * logs["roman_residence"],
        "shipping dropped": total - logs["maritime_and_commercial"],
    }
    rows = []
    for label, value in variants.items():
        posterior = posterior_probability(0.5, value)
        rows.append({"test": "source dependency (aggregation model, even prior)", "scenario": label,
                     "p_L2plus": posterior.mean(), "p_L2plus_q025": np.quantile(posterior, 0.025),
                     "p_L2plus_q975": np.quantile(posterior, 0.975),
                     "mcse_L2plus": posterior.std() / np.sqrt(posterior.size)})
    return rows


def prior_with_none(share):
    rest = np.array(LEVEL_PRIORS["neutral"][1:])
    return [share, *((1 - share) * rest / rest.sum())]


def refit_plan(population):
    base = select_population(population)
    officials = tuple(base.loc[base["roman_service_post"] == 1, "person_id"])
    plan = [("reference", "short refit", base, {})]
    plan += [("prior on levels", name, base, {"level_prior": name, "target_accept": accept})
             for name, accept in (("uniform", 0.9), ("sceptical", 0.99), ("favourable", 0.9))]
    plan += [("prior on levels", f"prior P(L=0) = {share}", base, {"level_prior": prior_with_none(share)})
             for share in (0.4, 0.6, 0.8)]
    plan += [("coding of ranges", name, base, {"coding": name}) for name in ("strict", "liberal")]
    plan += [
        ("dates", "only people active AD 50-200", select_population(population, True), {}),
        ("duplicate witness", "Lycian envoy removed", select_population(population, drop_ids=("P10",)), {}),
        ("comparison group", "Roman office-holders removed", select_population(population, drop_ids=officials), {}),
    ]
    plan += [("preservation bias", f"documentation slope {slope}", base, {"fixed_slope": slope})
             for slope in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    plan += [
        ("coefficient prior", "sd 0.5", base, {"coefficient_sd": 0.5}),
        ("coefficient prior", "sd 2", base, {"coefficient_sd": 2.0}),
        ("coefficient prior", "mean 0.5", base, {"coefficient_mean": 0.5}),
    ]
    plan += [("predictor removed", name, base, {"predictors": [other for other in ORDINAL_PREDICTORS if other != name]})
             for name in ORDINAL_PREDICTORS]
    plan += [("preservation bias", f"documentation slope {slope}", base, {"fixed_slope": slope})
             for slope in (1.5, 2.0)]
    plan += [("dates and preservation bias", f"AD 50-200 only, documentation slope {slope}",
              select_population(population, True), {"fixed_slope": slope}) for slope in (0.0, 0.5, 1.0)]
    return plan


def run_refits(population, marcion, start, stop):
    rows = []
    for number, (test, scenario, frame, options) in enumerate(refit_plan(population)):
        if not start <= number < stop:
            continue
        started = time.time()
        result = fit("observation", frame, "imputed", seed=300 + number, **REFIT, **options)
        levels = predict_marcion(result, marcion, generator(400 + number))
        row = summary(test, scenario, levels, REFIT["batches"])
        row["divergences"] = sum(item["divergences"] for item in result["statistics"])
        row["people"], row["seconds"] = len(frame), time.time() - started
        rows.append(row)
    return rows


def combine():
    table = pd.concat([pd.read_csv(path) for path in sorted(PARTS.glob("*.csv"))], ignore_index=True)
    table.to_csv(RESULTS / "sensitivity_summary.csv", index=False, float_format="%.5f")
    reference = table[(table["test"] == "reference") & (table["scenario"] == "primary model")].iloc[0]
    witness = table[table["test"] == "witness exclusion"].copy()
    witness["change_L2plus"] = witness["p_L2plus"] - reference["p_L2plus"]
    witness["change_L0"] = witness["p_L0"] - reference["p_L0"]
    columns = ["scenario", "p_L0", "change_L0", "p_L2plus", "p_L2plus_q025", "p_L2plus_q975", "change_L2plus"]
    witness[columns].to_csv(RESULTS / "witness_ablation.csv", index=False, float_format="%.5f")
    short = table[(table["test"] == "reference") & (table["scenario"] == "short refit")].iloc[0]
    removed = table[table["test"] == "predictor removed"].copy()
    removed["change_L2plus"] = removed["p_L2plus"] - short["p_L2plus"]
    manual = table[table["test"] == "predictor set by hand"].copy()
    manual["change_L2plus"] = manual["p_L2plus"] - reference["p_L2plus"]
    pd.concat([removed, manual])[
        ["test", "scenario", "p_L0", "p_L2plus", "p_L2plus_q025", "p_L2plus_q975", "change_L2plus", "mcse_L2plus"]
    ].to_csv(RESULTS / "predictor_ablation.csv", index=False, float_format="%.5f")
    write_log("run_sensitivity", {"scenarios": len(table), "divergences": float(table["divergences"].sum())})
    checkpoint("M05_sensitivity", {"scenarios": len(table)})


def main(arguments):
    PARTS.mkdir(parents=True, exist_ok=True)
    population, marcion = load_population(), load_marcion()
    mode = arguments[0] if arguments else "all"
    if mode == "all":
        for path in PARTS.glob("*.csv"):
            path.unlink()
    if mode in ("all", "reuse"):
        frame = select_population(population)
        rows = reuse_tests(frame, marcion) + dependency_test(frame, load_inscriptions(), marcion)
        pd.DataFrame(rows).to_csv(PARTS / "00_reuse.csv", index=False)
    if mode in ("all", "refit"):
        count = len(refit_plan(population))
        start, stop = (int(arguments[1]), int(arguments[2])) if len(arguments) > 2 else (0, count)
        rows = run_refits(population, marcion, start, stop)
        pd.DataFrame(rows).to_csv(PARTS / f"{start + 1:02d}_refit.csv", index=False)
    if mode in ("all", "combine"):
        combine()


if __name__ == "__main__":
    main(sys.argv[1:])
