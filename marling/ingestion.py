import json

import pandas as pd

from marling.config import DATA


def load_population():
    return pd.read_csv(DATA / "historical_population.csv")


def load_inscriptions():
    return pd.read_csv(DATA / "linguistic_inscriptions.csv")


def load_geographic_evidence():
    return pd.read_csv(DATA / "geographic_evidence.csv")


def load_marcion():
    with open(DATA / "marcion_predictors.json", encoding="utf-8") as handle:
        return json.load(handle)
