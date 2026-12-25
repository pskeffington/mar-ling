import itertools

import numpy as np
from scipy.special import expit

NODES = ["colonial", "occupation", "wealth", "travel", "rome", "education"]
EDGES = [
    ("Sinope origin", "Colonial exposure"),
    ("Shipping", "Wealth"),
    ("Shipping", "Travel"),
    ("Wealth", "Education"),
    ("Wealth", "Rome residence"),
    ("Travel", "Rome residence"),
    ("Colonial exposure", "Latin >= L2"),
    ("Shipping", "Latin >= L2"),
    ("Education", "Latin >= L2"),
    ("Rome residence", "Latin >= L2"),
    ("Latin >= L2", "Surviving evidence"),
    ("Education", "Surviving evidence"),
]
PARENTS_OF_LATIN = ["colonial", "occupation", "education", "rome"]


def draw_parameters(size, rng):
    return {
        "colonial": rng.beta(3, 7, size),
        "occupation": rng.beta(3, 7, size),
        "wealth": np.stack([rng.beta(3, 7, size), rng.beta(6, 4, size)]),
        "travel": np.stack([rng.beta(5, 5, size), rng.beta(18, 2, size)]),
        "education": np.stack([rng.beta(3, 7, size), rng.beta(6, 4, size)]),
        "rome": np.stack(
            [rng.beta(1, 15, size), rng.beta(4, 8, size), rng.beta(2, 10, size), rng.beta(6, 6, size)]
        ),
        "intercept": rng.normal(-0.8, 0.8, size),
        "effects": rng.normal(0.5, 0.6, (size, 4)),
    }


def latin_probability(parameters, colonial, occupation, education, rome):
    state = np.array([colonial, occupation, education, rome], float)
    return expit(parameters["intercept"] + parameters["effects"] @ state)


def importance_weights(parameters, records):
    log_weight = np.zeros(len(parameters["intercept"]))
    for colonial, occupation, education, rome, outcome in records:
        probability = latin_probability(parameters, colonial, occupation, education, rome)
        log_weight += np.log(probability if outcome == 1 else 1 - probability)
    weight = np.exp(log_weight - log_weight.max())
    return weight / weight.sum()


def bernoulli(probability, value):
    return probability if value == 1 else 1 - probability


def evidence_likelihoods(parameters):
    size = len(parameters["intercept"])
    joint = {}
    for state in itertools.product([0, 1], repeat=len(NODES)):
        value = dict(zip(NODES, state))
        weight = bernoulli(parameters["colonial"], value["colonial"]) * bernoulli(
            parameters["occupation"], value["occupation"]
        )
        weight = weight * bernoulli(parameters["wealth"][value["occupation"]], value["wealth"])
        weight = weight * bernoulli(parameters["travel"][value["occupation"]], value["travel"])
        weight = weight * bernoulli(parameters["education"][value["wealth"]], value["education"])
        weight = weight * bernoulli(
            parameters["rome"][2 * value["wealth"] + value["travel"]], value["rome"]
        )
        latin = latin_probability(
            parameters, value["colonial"], value["occupation"], value["education"], value["rome"]
        )
        joint[state] = (weight * latin, weight * (1 - latin))
    total_true = sum(pair[0] for pair in joint.values())
    total_false = sum(pair[1] for pair in joint.values())

    def ratio(selected):
        positions = [NODES.index(node) for node in selected]
        numerator, denominator = np.zeros(size), np.zeros(size)
        for state, (true_mass, false_mass) in joint.items():
            if all(state[position] == 1 for position in positions):
                numerator += true_mass
                denominator += false_mass
        return numerator / total_true / (denominator / total_false)

    return {
        "marginal": {node: ratio([node]) for node in NODES},
        "joint_parents": ratio(PARENTS_OF_LATIN),
        "joint_all": ratio(NODES),
        "prevalence": total_true / (total_true + total_false),
    }
