import numpy as np
import pandas as pd

from analysis.engine import checkpoint, draws_path
from marling.config import RESULTS
from marling.ingestion import load_population
from marling.preprocessing import interval_bounds, select_population
from models.evidence_aggregation import model as aggregation
from models.partial_identification import model as partial

SCENARIOS = {
    "base_all": ("base", False),
    "strict_all": ("strict", False),
    "liberal_all": ("liberal", False),
    "base_in_window": ("base", True),
}
ADDITIVE = ("selection_shift", "silence_on_latin")


def comparison_bounds(population):
    rows = []
    for scenario, (coding, window_only) in SCENARIOS.items():
        frame = select_population(population, window_only)
        low, high = interval_bounds(frame, coding)
        total = len(frame)
        targets = {f"P(L>={k})": (np.sum(low >= k), np.sum(high >= k)) for k in range(1, 5)}
        targets["P(L=0)"] = (np.sum(high == 0), np.sum(low == 0))
        targets["P(L<2)"] = (np.sum(high < 2), np.sum(low < 2))
        for level in range(1, 5):
            targets[f"P(L={level})"] = (
                np.sum((low == level) & (high == level)), np.sum((low <= level) & (high >= level))
            )
        for target, (certain, possible) in targets.items():
            extended = partial.sampling_extended(int(certain), int(possible), total)
            rows.append({"scenario": scenario, "estimand": target, "people": total,
                         "lower_count": int(certain), "upper_count": int(possible),
                         "lower_bound": certain / total, "upper_bound": possible / total,
                         "lower_with_sampling": extended[0], "upper_with_sampling": extended[1]})
    return pd.DataFrame(rows)


def selection_curve(population):
    rows = []
    for scenario, (coding, window_only) in SCENARIOS.items():
        low, high = interval_bounds(select_population(population, window_only), coding)
        proficient, not_proficient = int(np.sum(low >= 2)), int(np.sum(high < 2))
        if not_proficient == 0:
            continue
        for ratio in (0.125, 0.25, 1 / 3, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0):
            rows.append({"scenario": scenario, "proficient": proficient, "not_proficient": not_proficient,
                         "documentation_ratio": ratio,
                         "share_L2plus": float(partial.selection_adjusted_share(proficient, not_proficient, ratio))})
        rows.append({"scenario": scenario, "proficient": proficient, "not_proficient": not_proficient,
                     "documentation_ratio": proficient / not_proficient, "share_L2plus": 0.5})
    return pd.DataFrame(rows)


def marcion_box(ratios, bounds):
    table = ratios.set_index("evidence_group")
    share = bounds[(bounds["scenario"] == "base_all") & (bounds["estimand"] == "P(L>=2)")].iloc[0]
    box = {"comparison_share": [share["lower_bound"], share["upper_bound"]], "dependence": [0.0, 1.0]}
    box["roman_colonial_exposure"] = [1.0, table.loc["roman_colonial_exposure", "q975"]]
    for name in ("maritime_and_commercial", "education_and_literary", "roman_residence", "roman_post"):
        box[name] = [table.loc[name, "q10"], table.loc[name, "q90"]]
    box["silence_on_latin"] = [0.5, 1.1]
    box["selection_shift"] = [1 / 3, 3.0]
    centre = {"comparison_share": 0.75, "dependence": 0.5, "selection_shift": 1.0}
    centre.update({name: table.loc[name, "median"] for name in table.index})
    return box, centre


def named_boxes(box, centre):
    fixed_share = {**box, "comparison_share": [0.75, 0.75]}
    benchmark = aggregation.benchmark_table()
    benchmark_box = {
        "comparison_share": [0.5, 0.5], "dependence": [0.0, 1.0],
        "roman_colonial_exposure": [benchmark["conservative"][0], benchmark["strong"][0]],
        "maritime_and_commercial": [benchmark["conservative"][1], benchmark["strong"][1]],
        "education_and_literary": [benchmark["conservative"][2], benchmark["strong"][2]],
        "roman_residence": [benchmark["conservative"][3], benchmark["strong"][3]],
    }
    return {
        "full parameter box": box,
        "comparison share fixed at 0.75": fixed_share,
        "no predictor information (dependence 0)": {**box, "dependence": [0.0, 0.0]},
        "comparison group only": {
            "comparison_share": box["comparison_share"], "dependence": [0.0, 0.0],
            "silence_on_latin": [1.0, 1.0], "selection_shift": [1.0, 1.0],
        },
        "benchmark ratios with even prior": benchmark_box,
    }


def tipping_points(benchmark_grid):
    with np.load(draws_path("observation_precision")) as stored:
        levels = stored["levels"].astype(float).mean(axis=0)
    current = {"P(L=0)>0.5": (levels[0], 0.5), "P(L>=2)>0.9": (levels[2:].sum(), 0.9),
               "P(L>=3)>0.5": (levels[3:].sum(), 0.5)}
    rows = []
    for target, (value, threshold) in current.items():
        needed = threshold / (1 - threshold) * (1 - value) / value
        rows.append({"target": target, "basis": "multiplier on primary-model odds", "current": value,
                     "threshold": threshold, "required": needed, "met_now": bool(value > threshold)})
    for prior in (0.1, 0.25, 0.5, 0.75):
        rows.append({"target": "P(L>=2)>0.9", "basis": f"combined ratio needed from prior {prior}",
                     "current": prior, "threshold": 0.9, "required": 9 * (1 - prior) / prior, "met_now": False})
        rows.append({"target": "P(L=0)>0.5", "basis": f"combined ratio for L0 needed from prior {prior}",
                     "current": prior, "threshold": 0.5, "required": (1 - prior) / prior, "met_now": False})
    for case in benchmark_grid["case"].unique():
        for exponent in (0.25, 0.5, 0.75, 1.0):
            part = benchmark_grid[(benchmark_grid["case"] == case) & (benchmark_grid["dependence"] == exponent)]
            total = float(part["combined_ratio"].iloc[0]) ** exponent
            rows.append({"target": "P(L>=2)>0.9", "basis": f"benchmark {case}, dependence {exponent}: prior needed",
                         "current": np.nan, "threshold": 0.9, "required": 9 / (9 + total), "met_now": False})
    share = 0.5
    rows.append({"target": "P(L>=2)=0.5 in comparison group",
                 "basis": "how much likelier documentation must be for proficient people",
                 "current": 1.0, "threshold": share, "required": 3.0, "met_now": False})
    rows.append({"target": "P(L>=2)=0.9 in comparison group",
                 "basis": "how much likelier documentation must be for proficient people",
                 "current": 1.0, "threshold": 0.9, "required": 1 / 3, "met_now": False})
    return pd.DataFrame(rows)


def main():
    population = load_population()
    bounds = comparison_bounds(population)
    selection_curve(population).to_csv(RESULTS / "selection_curve.csv", index=False, float_format="%.5f")
    ratios = pd.read_csv(RESULTS / "likelihood_ratios.csv")
    box, centre = marcion_box(ratios, bounds)
    rows = []
    for label, candidate in named_boxes(box, centre).items():
        lower, upper = partial.parameter_box_bounds(candidate, ADDITIVE)
        rows.append({"scenario": label, "estimand": "Marcion P(L>=2)", "people": 1, "lower_count": np.nan,
                     "upper_count": np.nan, "lower_bound": lower, "upper_bound": upper,
                     "lower_with_sampling": np.nan, "upper_with_sampling": np.nan})
    pd.concat([bounds, pd.DataFrame(rows)]).to_csv(
        RESULTS / "identification_bounds.csv", index=False, float_format="%.5f"
    )
    contribution, width = partial.shapley_width(box, centre, ADDITIVE)
    pd.DataFrame([
        {"assumption": name, "lower": box[name][0], "upper": box[name][1], "centre": centre[name],
         "width_contribution": value, "share_of_width": value / width}
        for name, value in sorted(contribution.items(), key=lambda item: -item[1])
    ]).to_csv(RESULTS / "bound_width_contributions.csv", index=False, float_format="%.5f")
    tipping_points(pd.read_csv(RESULTS / "benchmark_replication.csv")).to_csv(
        RESULTS / "tipping_points.csv", index=False, float_format="%.5f"
    )
    checkpoint("M04_partial_identification", {"full_box_width": width})


if __name__ == "__main__":
    main()
