import json
import time

import numpy as np

from marling.config import CHECKPOINTS, HIERARCHICAL_PREDICTORS, LOGS, ORDINAL_PREDICTORS, RESULTS, SEED
from marling.ordinal_core import level_probabilities
from marling.preprocessing import (
    draw_marcion_covariates,
    interval_bounds,
    resolve_level_prior,
    stratified_level_table,
)
from marling.sampler import sample
from models.hierarchical import model as hierarchical
from models.observation import model as observation
from models.ordinal import model as ordinal

BUILDERS = {
    "ordinal": (ordinal.build, ORDINAL_PREDICTORS, False),
    "hierarchical": (hierarchical.build, HIERARCHICAL_PREDICTORS, False),
    "observation": (observation.build, ORDINAL_PREDICTORS, True),
}


def generator(*key):
    return np.random.default_rng(np.random.SeedSequence([SEED, *key]))


def fit(kind, frame, treatment, seed, coding="base", level_prior="neutral", predictors=None,
        batches=6, batch_size=8, chains=1, warmup=300, draws=150, target_accept=0.9,
        **options):
    builder, default_predictors, _ = BUILDERS[kind]
    predictors = list(default_predictors if predictors is None else predictors)
    if treatment == "interval":
        model = builder(frame, coding=coding, level_prior=level_prior, predictors=predictors, **options)
        kept, statistics = sample(model, model.dimension, chains, warmup, draws, seed=[SEED, seed],
                                  target_accept=target_accept)
        return {"kind": kind, "model": model, "predictors": predictors, "chains": kept[None],
                "theta": kept.reshape(-1, model.dimension), "statistics": statistics}
    rng = generator(seed, 1)
    low, high = interval_bounds(frame, coding)
    table = stratified_level_table(low, high, batches, batch_size, rng, resolve_level_prior(level_prior))
    blocks, statistics = [], []
    for number, imputed in enumerate(table):
        model = builder(frame, coding=coding, level_prior=level_prior, predictors=predictors,
                        imputed=imputed, **options)
        kept, information = sample(model, model.dimension, chains, warmup, draws,
                                   seed=[SEED, seed, number], target_accept=target_accept)
        blocks.append(kept)
        statistics.extend(information)
    chains_array = np.array(blocks)
    return {"kind": kind, "model": model, "predictors": predictors, "chains": chains_array,
            "theta": chains_array.reshape(-1, model.dimension), "statistics": statistics}


def group_choices(model, size, rng, occupation_weight=0.5):
    if not model.groups:
        return None
    region = np.full(size, model.region_labels.index("Pontus"))
    author = model.occupation_labels.index("author_teacher")
    trader = model.occupation_labels.index("trade_shipping")
    return [region, np.where(rng.random(size) < occupation_weight, trader, author)]


def predict_marcion(result, marcion, rng, overrides=None, silent=None, theta=None, covariates=None):
    theta = result["theta"] if theta is None else theta
    size = len(theta)
    if covariates is None:
        covariates = draw_marcion_covariates(marcion, size, rng, overrides)
    matrix = np.array([covariates[name] for name in result["predictors"]]).reshape(-1, size).T
    silent = BUILDERS[result["kind"]][2] if silent is None else silent
    return level_probabilities(
        result["model"], theta, matrix, group_choices(result["model"], size, rng), rng, silent
    )


def prior_predictive(result, marcion, rng, size=40000):
    return predict_marcion(result, marcion, rng, theta=result["model"].draw_prior(size, rng))


def batch_error(values, batches):
    means = np.asarray(values).reshape(batches, -1).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(batches))


def describe(values):
    return {
        "mean": float(np.mean(values)),
        "q025": float(np.quantile(values, 0.025)),
        "median": float(np.median(values)),
        "q975": float(np.quantile(values, 0.975)),
    }


def functional(probability):
    return probability[:, 2:].sum(axis=1)


def literary(probability):
    return probability[:, 3:].sum(axis=1)


def write_log(name, payload):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"{name}.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)


def checkpoint(name, payload):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    payload = {"milestone": name, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
    with open(CHECKPOINTS / f"{name}.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)


def draws_path(name):
    folder = RESULTS / "posterior_draws"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}.npz"
