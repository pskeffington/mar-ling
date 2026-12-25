import numpy as np
import pandas as pd

from analysis.engine import checkpoint
from marling.config import RESULTS

MAPPING = {
    "H01 Greek only": ("no_functional_latin_L0", "P(L=0)", "p_L0"),
    "H02 elementary Latin": ("P(L=1)", "P(L=1)", None),
    "H03 commercial Latin": ("P(L=2)", "P(L=2)", None),
    "H04 substantial bilingual skill": ("literary_or_better_L3plus", "P(L>=3)", "p_L3plus"),
    "H05 literary composition": ("independent_composition_L4", "P(L>=4)", "p_L4"),
}
COMPATIBILITY = {
    "H01 Greek only": "Compatible. His quoted words are Greek and no source mentions Latin; Greek contracts were valid and a shipmaster could transact in Greek at Puteoli.",
    "H02 elementary Latin": "Compatible. Matches what is documented for Justin and Lucian at the low end.",
    "H03 commercial Latin": "Compatible. Matches C. Novius Eunus and the fleet soldier Terentianus; no source states it of Marcion.",
    "H04 substantial bilingual skill": "Compatible but unsupported. The documented cases are authors and office-holders.",
    "H05 literary composition": "Compatible only in the sense that nothing excludes it. No Latin work by Marcion is attested.",
    "H06 bilingual associates": "Compatible with every level. No source names an interpreter or translator, so no probability is given.",
}


def crossing(slopes, values, target):
    order = np.argsort(slopes)
    slopes, logits = np.asarray(slopes)[order], np.log(np.asarray(values)[order] / (1 - np.asarray(values)[order]))
    goal = np.log(target / (1 - target))
    for left in range(len(slopes) - 1):
        first, second = logits[left], logits[left + 1]
        if (first - goal) * (second - goal) <= 0 and first != second:
            return float(slopes[left] + (goal - first) / (second - first) * (slopes[left + 1] - slopes[left]))
    return float("nan")


def slope_table(summary, prefix):
    part = summary[summary["scenario"].str.startswith(prefix)].copy()
    part["slope"] = part["scenario"].str.split().str[-1].astype(float)
    return part.sort_values("slope")


def slope_tipping(summary):
    rows = []
    groups = {"all 28 people": slope_table(summary, "documentation slope"),
              "AD 50-200 only": slope_table(summary, "AD 50-200 only, documentation slope")}
    targets = {"P(L=0)>0.5": ("p_L0", 0.5), "P(L>=2)>0.9": ("p_L2plus", 0.9),
               "P(L>=2)<0.5": ("p_L2plus", 0.5), "P(L>=3)>0.5": ("p_L3plus", 0.5)}
    for group, part in groups.items():
        for target, (column, threshold) in targets.items():
            slope = crossing(part["slope"], part[column], threshold)
            rows.append({"target": target, "basis": f"documentation slope at the crossing, {group}",
                         "current": np.nan, "threshold": threshold, "required": slope, "met_now": False,
                         "odds_factor_per_level": np.exp(slope), "grid_low": part["slope"].min(),
                         "grid_high": part["slope"].max()})
    return pd.DataFrame(rows)


def hypothesis_table(points, intervals, bounds, summary):
    primary = points[points["model"] == "observation_imputed"].set_index("estimand")
    spread = intervals[intervals["model"] == "observation_imputed"].set_index("estimand")
    limits = bounds[bounds["scenario"] == "base_all"].set_index("estimand")
    fitted = points[points["model"] != "logistic"]
    rows = []
    for label, (estimand, bound, column) in MAPPING.items():
        across = fitted[fitted["estimand"] == estimand]["posterior"]
        row = {"hypothesis": label, "primary_probability": primary.loc[estimand, "posterior"],
               "lowest_model": across.min(), "highest_model": across.max(),
               "interval_q025": spread["q025"].get(estimand, np.nan), "interval_q975": spread["q975"].get(estimand, np.nan),
               "comparison_group_lower": limits.loc[bound, "lower_bound"],
               "comparison_group_upper": limits.loc[bound, "upper_bound"],
               "odds_multiplier_to_reach_half": (1 - primary.loc[estimand, "posterior"]) / primary.loc[estimand, "posterior"]}
        if column is not None:
            tested = summary[summary[column].notna()]
            row["lowest_scenario"] = tested[column].min()
            row["lowest_scenario_name"] = tested.loc[tested[column].idxmin(), "scenario"]
            row["highest_scenario"] = tested[column].max()
            row["highest_scenario_name"] = tested.loc[tested[column].idxmax(), "scenario"]
        row["compatibility"] = COMPATIBILITY[label]
        rows.append(row)
    rows.append({"hypothesis": "H06 bilingual associates", "compatibility": COMPATIBILITY["H06 bilingual associates"]})
    return pd.DataFrame(rows)


REPORT = (
    ("No functional Latin (L0)", "P(L=0)", "P(L=0)"),
    ("Elementary comprehension, exactly (L1)", "P(L=1)", "P(L=1)"),
    ("Elementary comprehension or better (L1+)", "elementary_or_better_L1plus", "P(L>=1)"),
    ("Commercial Latin, exactly (L2)", "P(L=2)", "P(L=2)"),
    ("Commercial Latin or better (L2+)", "commercial_or_better_L2plus", "P(L>=2)"),
    ("Literary Latin, exactly (L3)", "P(L=3)", "P(L=3)"),
    ("Literary Latin or better (L3+)", "literary_or_better_L3plus", "P(L>=3)"),
    ("Independent Latin composition (L4)", "P(L=4)", "P(L=4)"),
)


def probability_report(points, intervals, bounds):
    primary = points[points["model"] == "observation_imputed"].set_index("estimand")
    spread = intervals[intervals["model"] == "observation_imputed"].set_index("estimand")
    limits = bounds[bounds["scenario"] == "base_all"].set_index("estimand")
    rows = []
    for label, estimand, bound in REPORT:
        rows.append({"estimand": label, "prior": primary.loc[estimand, "prior"],
                     "posterior": primary.loc[estimand, "posterior"], "interval_q025": spread.loc[estimand, "q025"],
                     "interval_q975": spread.loc[estimand, "q975"], "limit_lower": limits.loc[bound, "lower_bound"],
                     "limit_upper": limits.loc[bound, "upper_bound"],
                     "status": "not identified; value holds only under the stated model"})
    return pd.DataFrame(rows)


def main():
    points = pd.read_csv(RESULTS / "posterior_probabilities.csv")
    intervals = pd.read_csv(RESULTS / "credible_intervals.csv")
    bounds = pd.read_csv(RESULTS / "identification_bounds.csv")
    summary = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    hypothesis_table(points, intervals, bounds, summary).to_csv(
        RESULTS / "hypothesis_assessment.csv", index=False, float_format="%.5f"
    )
    probability_report(points, intervals, bounds).to_csv(
        RESULTS / "probability_report.csv", index=False, float_format="%.5f"
    )
    tipping = pd.read_csv(RESULTS / "tipping_points.csv")
    tipping = tipping[~tipping["basis"].str.startswith("documentation slope")]
    pd.concat([tipping, slope_tipping(summary)], ignore_index=True).to_csv(
        RESULTS / "tipping_points.csv", index=False, float_format="%.5f"
    )
    checkpoint("M06_hypotheses", {"hypotheses": 6})


if __name__ == "__main__":
    main()
