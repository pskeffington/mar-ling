import sys
import time

import numpy as np

from analysis.engine import (
    batch_error,
    draws_path,
    fit,
    functional,
    generator,
    predict_marcion,
    prior_predictive,
    write_log,
)
from marling.config import ORDINAL_PREDICTORS
from marling.ingestion import load_marcion, load_population
from marling.preprocessing import draw_marcion_covariates, select_population
from marling.sampler import sample
from models.logistic import model as logistic

JOBS = {
    "observation_imputed": ("observation", "imputed", dict(batches=5, batch_size=8, chains=2, warmup=400, draws=400)),
    "observation_interval": ("observation", "interval", dict(chains=4, warmup=1500, draws=1500, target_accept=0.99)),
    "ordinal_imputed": ("ordinal", "imputed", dict(batches=5, batch_size=8, chains=2, warmup=400, draws=400)),
    "ordinal_interval": ("ordinal", "interval", dict(chains=4, warmup=1500, draws=1500, target_accept=0.99)),
    "hierarchical_imputed": ("hierarchical", "imputed", dict(batches=5, batch_size=6, chains=2, warmup=400, draws=400, target_accept=0.95)),
    "hierarchical_interval": ("hierarchical", "interval", dict(chains=4, warmup=1500, draws=1500, target_accept=0.99)),
}


PRECISION = {
    "observation_precision": ("observation", dict(batches=10, batch_size=15)),
    "ordinal_precision": ("ordinal", dict(batches=10, batch_size=15)),
    "hierarchical_precision": ("hierarchical", dict(batches=10, batch_size=12, target_accept=0.95)),
}


def run_precision(name, position, frame, marcion):
    kind, options = PRECISION[name]
    started = time.time()
    result = fit(kind, frame, "imputed", seed=50 + position, **options)
    rng = generator(60 + position)
    levels = predict_marcion(result, marcion, rng)
    prior = prior_predictive(result, marcion, rng)
    np.savez_compressed(
        draws_path(name), theta=result["theta"].astype(np.float32), levels=levels.astype(np.float32),
        prior_levels=prior[:20000].astype(np.float32)
    )
    write_log(f"fit_{name}", {
        "seconds": time.time() - started, "draws": len(result["theta"]), "batches": options["batches"],
        "imputations": options["batches"] * options["batch_size"],
        "divergences": sum(item["divergences"] for item in result["statistics"]),
        "max_depth_hits": sum(item["max_depth_hits"] for item in result["statistics"]),
        "mcse_functional": batch_error(functional(levels), options["batches"]),
        "mcse_none": batch_error(levels[:, 0], options["batches"]),
    })


def run_job(name, position, frame, marcion):
    kind, treatment, options = JOBS[name]
    started = time.time()
    result = fit(kind, frame, treatment, seed=10 + position, **options)
    rng = generator(20 + position)
    levels = predict_marcion(result, marcion, rng)
    prior = prior_predictive(result, marcion, rng)
    np.savez_compressed(
        draws_path(name), chains=result["chains"].astype(np.float32), levels=levels.astype(np.float32),
        prior_levels=prior[:20000].astype(np.float32)
    )
    write_log(f"fit_{name}", {
        "seconds": time.time() - started,
        "draws": len(result["theta"]),
        "divergences": sum(item["divergences"] for item in result["statistics"]),
        "max_depth_hits": sum(item["max_depth_hits"] for item in result["statistics"]),
        "mean_step_size": np.mean([item["step_size"] for item in result["statistics"]]),
        "mean_tree_depth": np.mean([item["mean_depth"] for item in result["statistics"]]),
    })


def run_logistic(frame, marcion):
    started = time.time()
    model = logistic.build(frame)
    chains, statistics = sample(model, model.dimension, chains=4, warmup=1000, draws=2500, seed=[1, 77])
    theta = chains.reshape(-1, model.dimension)
    rng = generator(31)

    def predict(parameters):
        covariates = draw_marcion_covariates(marcion, len(parameters), rng)
        matrix = np.column_stack([covariates[name] for name in ORDINAL_PREDICTORS])
        return logistic.functional_probability(parameters, matrix)

    prior = rng.normal(size=(20000, model.dimension)) * model.prior_sd
    np.savez_compressed(
        draws_path("logistic"), chains=chains[None].astype(np.float32), functional=predict(theta).astype(np.float32),
        prior_functional=predict(prior).astype(np.float32)
    )
    write_log("fit_logistic", {
        "seconds": time.time() - started, "draws": len(theta), "records": int(len(model.outcome)),
        "proficient_records": int(model.outcome.sum()),
        "divergences": sum(item["divergences"] for item in statistics),
        "max_depth_hits": sum(item["max_depth_hits"] for item in statistics),
        "mean_step_size": np.mean([item["step_size"] for item in statistics]),
        "mean_tree_depth": np.mean([item["mean_depth"] for item in statistics]),
    })


def main(selected=None):
    frame = select_population(load_population())
    marcion = load_marcion()
    for position, name in enumerate(JOBS):
        if selected is None or name in selected:
            run_job(name, position, frame, marcion)
    for position, name in enumerate(PRECISION):
        if selected is None or name in selected:
            run_precision(name, position, frame, marcion)
    if selected is None or "logistic" in selected:
        run_logistic(frame, marcion)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
