import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analysis.engine import draws_path, functional
from marling.config import FIGURE_DPI, FIGURE_WIDTH, FIGURES, OKABE_ITO, RESULTS
from marling.ingestion import load_geographic_evidence, load_inscriptions
from models.dependency_network.model import EDGES

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
})

MODEL_NAMES = {
    "observation_imputed": "Observation model (primary)",
    "observation_interval": "Observation model, interval likelihood",
    "ordinal_imputed": "Ordinal model",
    "ordinal_interval": "Ordinal model, interval likelihood",
    "hierarchical_imputed": "Hierarchical model",
    "hierarchical_interval": "Hierarchical model, interval likelihood",
    "logistic": "Logistic model (8 people)",
}


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=FIGURE_DPI)
    plt.close(figure)


def language_class(text):
    greek, latin = "Greek" in text, "Latin" in text
    if greek and latin:
        return "Greek and Latin"
    return "Greek" if greek else "Latin"


def linguistic_overlay():
    records = load_geographic_evidence()
    records = records[records["ancient_location"] != "Empire-wide"].copy()
    records["class"] = records["language"].map(language_class)
    colours = {"Greek": OKABE_ITO["blue"], "Latin": OKABE_ITO["vermillion"], "Greek and Latin": OKABE_ITO["purple"]}
    figure, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 3.3), width_ratios=[1.25, 1], layout="constrained")
    places = records.groupby(["ancient_location", "longitude", "latitude", "class"]).size().reset_index(name="count")
    offsets = {"Greek": (-0.7, 0), "Latin": (0.7, 0), "Greek and Latin": (0, 0.9)}
    for name, colour in colours.items():
        part = places[places["class"] == name]
        shift = offsets[name]
        left.scatter(part["longitude"] + shift[0], part["latitude"] + shift[1], s=16 + 12 * part["count"],
                     color=colour, alpha=0.8, edgecolor="white", linewidth=0.4, label=name)
    labels = {"Rome": (-1.2, 1.6, "right"), "Sinope": (0, 1.9, "center"), "Puteoli": (1.6, -1.9, "left"),
              "Lugdunum": (0, 1.8, "center"), "Arbeia": (1.6, 0.4, "left"), "Palmyra": (0, 1.8, "center"),
              "Karanis": (0, 1.7, "center"), "Pantikapaion": (1.4, 1.2, "left"), "Hierapolis": (0, -2.4, "center"),
              "Leuke (Achilles' island)": (-1.0, 1.6, "right")}
    for place, (dx, dy, align) in labels.items():
        row = records[records["ancient_location"] == place].iloc[0]
        left.text(row["longitude"] + dx, row["latitude"] + dy, place.split(" (")[0], fontsize=6.5, ha=align)
    left.set(xlabel="Longitude (degrees east)", ylabel="Latitude (degrees north)", xlim=(-6, 46), ylim=(26, 59),
             title="Dated records by language")
    legend = left.legend(loc="upper right", frameon=False, handletextpad=0.2)
    for handle in legend.legend_handles:
        handle.set_sizes([24])
    corpora = load_inscriptions()
    corpora = corpora[corpora["domain"].isin(["public", "private", "all"])].copy()
    corpora["share"] = (corpora["n_latin"] + corpora["n_bilingual"]) / corpora["n_total"]
    corpora["label"] = corpora["ancient_location"] + ", " + corpora["domain"].replace({"all": "all texts"})
    corpora = corpora.iloc[::-1]
    tones = [OKABE_ITO["vermillion"] if value else OKABE_ITO["sky"] for value in corpora["roman_colony"]]
    right.barh(corpora["label"], corpora["share"], color=tones)
    for position, (share, total) in enumerate(zip(corpora["share"], corpora["n_total"])):
        right.text(share + 0.02, position, f"{share:.0%} of {total}", va="center", fontsize=6.5)
    right.set(xlim=(0, 1.05), xlabel="Share containing Latin", title="Inscriptions by city")
    right.legend(handles=[Line2D([], [], marker="s", ls="", color=OKABE_ITO["vermillion"], label="Roman colony"),
                          Line2D([], [], marker="s", ls="", color=OKABE_ITO["sky"], label="not a colony")],
                 loc="lower right", frameon=False)
    save(figure, "linguistic_overlay.png")


def dependency_graph():
    layout = {"Sinope origin": (0, 2), "Colonial exposure": (0, 1), "Shipping": (1.7, 3), "Travel": (2.6, 2),
              "Wealth": (1.05, 2), "Education": (1.0, 1), "Rome residence": (2.45, 1), "Latin >= L2": (1.5, 0),
              "Surviving evidence": (2.9, 0)}
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 3.9), layout="constrained")
    axis.set(xlim=(-0.45, 3.35), ylim=(-0.4, 3.35), title="Assumed dependencies between the evidence groups")
    axis.axis("off")
    boxes = {}
    for node, (x, y) in layout.items():
        colour = {"Latin >= L2": OKABE_ITO["orange"], "Surviving evidence": OKABE_ITO["yellow"]}.get(node, OKABE_ITO["sky"])
        boxes[node] = axis.text(
            x, y, node.replace(">=", "\u2265"), ha="center", va="center", fontsize=8, zorder=3,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": colour, "edgecolor": "#333333", "linewidth": 0.6}
        )
    figure.canvas.draw()
    for start, end in nx.DiGraph(EDGES).edges:
        axis.annotate("", xy=layout[end], xytext=layout[start], zorder=2, arrowprops={
            "arrowstyle": "-|>", "color": "#555555", "linewidth": 1.0, "shrinkA": 1, "shrinkB": 1,
            "patchA": boxes[start].get_bbox_patch(), "patchB": boxes[end].get_bbox_patch(),
        })
    save(figure, "dependency_graph.png")


def posterior_distributions():
    with np.load(draws_path("observation_precision")) as stored:
        levels, prior = stored["levels"], stored["prior_levels"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.9), layout="constrained")
    position = np.arange(5)
    left.bar(position - 0.2, prior.mean(axis=0), 0.38, color=OKABE_ITO["sky"], label="before the data")
    left.bar(position + 0.2, levels.mean(axis=0), 0.38, color=OKABE_ITO["blue"], label="after the data")
    left.set_xticks(position, ["L0\nnone", "L1\nelementary", "L2\ncommercial", "L3\nreading", "L4\nwriting"], fontsize=6.5)
    left.set(ylabel="Probability", title="Marcion's level, primary model", ylim=(0, 0.48))
    left.legend(frameon=False, loc="upper left")
    styles = (("observation_precision", "Observation (primary)", OKABE_ITO["blue"], "-"),
              ("ordinal_precision", "Ordinal", OKABE_ITO["green"], "--"),
              ("hierarchical_precision", "Hierarchical", OKABE_ITO["vermillion"], ":"))
    edges = np.linspace(0, 1, 41)
    for name, label, colour, line in styles:
        with np.load(draws_path(name)) as stored:
            height, _ = np.histogram(functional(stored["levels"]), bins=edges, density=True)
        right.plot((edges[1:] + edges[:-1]) / 2, height, color=colour, ls=line, lw=1.5, label=label)
    right.set(xlabel="Probability of L2 or better", ylabel="Density", title="Uncertainty about that probability",
              xlim=(0, 1), ylim=(0, None))
    right.legend(frameon=False, loc="upper left")
    save(figure, "posterior_distributions.png")


def prior_sensitivity():
    summary = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    figure, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 3.0), layout="constrained")
    order = ["short refit", "uniform", "sceptical", "favourable", "prior P(L=0) = 0.4", "prior P(L=0) = 0.6",
             "prior P(L=0) = 0.8"]
    names = ["neutral", "uniform", "sceptical*", "favourable", "no Latin 0.4", "no Latin 0.6", "no Latin 0.8"]
    part = summary[summary["test"].isin(["reference", "prior on levels"])].set_index("scenario").loc[order]
    position = np.arange(len(order))[::-1]
    left.hlines(position, part["p_L0"], part["p_L2plus"], color="#BBBBBB", lw=1)
    left.scatter(part["p_L0"], position, color=OKABE_ITO["vermillion"], s=22, label="no Latin (L0)", zorder=3)
    left.scatter(part["p_L2plus"], position, color=OKABE_ITO["blue"], s=22, label="L2 or better", zorder=3)
    left.set_yticks(position, names)
    left.set(xlim=(0, 1), ylim=(-0.6, 7.6), xlabel="Posterior probability", title="Starting assumption")
    left.legend(frameon=False, loc="upper center", ncol=2, columnspacing=1.0, handletextpad=0.1)
    left.text(0.98, -0.45, "* this run had divergent transitions", ha="right", fontsize=6)
    slopes = summary[summary["scenario"].str.startswith("documentation slope")].copy()
    slopes["factor"] = np.exp(slopes["scenario"].str.split().str[-1].astype(float))
    slopes = slopes.sort_values("factor")
    for column, colour, label in (("p_L2plus", OKABE_ITO["blue"], "L2 or better"),
                                  ("p_L3plus", OKABE_ITO["green"], "L3 or better"),
                                  ("p_L0", OKABE_ITO["vermillion"], "no Latin (L0)")):
        right.plot(slopes["factor"], slopes[column], marker="o", ms=3.5, lw=1.4, color=colour, label=label)
    right.axhline(0.5, color="#888888", lw=0.7, ls="--")
    right.axvline(1, color="#888888", lw=0.7, ls=":")
    right.set_xscale("log")
    right.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"])
    right.minorticks_off()
    right.set(ylim=(0, 1), xlabel="Factor by which each step up in skill raises\nthe odds of surviving evidence",
              title="Uneven survival of evidence")
    right.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    save(figure, "prior_sensitivity.png")


def probability_heatmap():
    grid = pd.read_csv(RESULTS / "benchmark_replication.csv")
    figure, axes = plt.subplots(1, 3, figsize=(FIGURE_WIDTH, 2.6), sharey=True, layout="constrained")
    for axis, case in zip(axes, ("conservative", "central", "strong")):
        table = grid[grid["case"] == case].pivot(index="dependence", columns="prior", values="posterior")
        image = axis.pcolormesh(table.columns, table.index, table.to_numpy(), cmap="cividis", vmin=0, vmax=1, shading="nearest")
        lines = axis.contour(table.columns, table.index, table.to_numpy(), levels=[0.5, 0.9], colors="white", linewidths=1)
        axis.clabel(lines, fmt="%.1f", fontsize=6.5)
        axis.set(title=f"{case.capitalize()}, ratio {grid[grid['case'] == case]['combined_ratio'].iloc[0]:.3g}", xlabel="Prior P(L \u2265 2)")
    axes[0].set_ylabel("Dependence exponent \u03bb")
    figure.colorbar(image, ax=axes, label="Posterior P(L \u2265 2)", shrink=0.9)
    save(figure, "probability_heatmap.png")


def evidence_contributions():
    steps = pd.read_csv(RESULTS / "evidence_steps.csv")
    witness = pd.read_csv(RESULTS / "witness_ablation.csv")
    summary = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    short = summary[summary["scenario"] == "short refit"].iloc[0]["p_L2plus"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 3.5), layout="constrained")
    position = np.arange(len(steps))[::-1]
    left.hlines(position, steps["p_L2plus_q025"], steps["p_L2plus_q975"], color=OKABE_ITO["sky"], lw=3)
    left.scatter(steps["p_L2plus_mean"], position, color=OKABE_ITO["blue"], s=24, zorder=3)
    for value, spot in zip(steps["p_L2plus_mean"], position):
        left.text(value, spot + 0.17, f"{value:.2f}", ha="center", fontsize=7)
    left.set_yticks(position, ["Starting\nassumption", "+ comparison\ngroup", "+ Marcion's\ncircumstances",
                               "+ uneven records\nand silence"])
    left.set(xlim=(0, 1), ylim=(-0.5, 3.6), xlabel="P(L2 or better)", title="Building up the estimate")
    changes = {}
    for scenario, label in (("without_Rhodon_and_Tertullian", "drop Rhodon and Tertullian"),
                            ("without_Epiphanius", "drop Epiphanius (Sinope)"), ("without_Irenaeus", "drop Irenaeus"),
                            ("without_Justin", "drop Justin")):
        changes[label] = witness.set_index("scenario").loc[scenario, "change_L2plus"]
    names = {"author_teacher": "drop author predictor", "x9_rome_residence": "drop Rome predictor",
             "trade_shipping": "drop shipping predictor", "x2_colonial_exposure": "drop colony predictor",
             "roman_service_post": "drop Roman-post predictor", "only people active AD 50-200": "only AD 50\u2013200",
             "Lycian envoy removed": "drop Lycian envoy", "Roman office-holders removed": "drop office-holders",
             "documentation slope 0.5": "skill favours survival, \u00d71.6 per level",
             "documentation slope -0.5": "skill hinders survival, \u00d70.6 per level"}
    refits = summary[summary["seconds"].notna()].set_index("scenario")
    for scenario, label in names.items():
        changes[label] = refits.loc[scenario, "p_L2plus"] - short
    ordered = sorted(changes.items(), key=lambda item: abs(item[1]))
    values = np.array([value for _, value in ordered])
    right.barh([label for label, _ in ordered], values,
               color=[OKABE_ITO["blue"] if value >= 0 else OKABE_ITO["vermillion"] for value in values])
    right.axvline(0, color="black", lw=0.7)
    right.set(xlabel="Change in P(L2 or better)", title="Effect of single changes", xlim=(-0.25, 0.25))
    right.tick_params(axis="y", labelsize=6.3)
    save(figure, "evidence_contributions.png")


def model_comparison():
    intervals = pd.read_csv(RESULTS / "credible_intervals.csv")
    part = intervals[intervals["estimand"] == "commercial_or_better_L2plus"].set_index("model")
    aggregation = pd.read_csv(RESULTS / "evidence_aggregation.csv")
    aggregation = aggregation[(aggregation["prior"] == 0.5) & (aggregation["setting"] == "all groups, network exponent")].iloc[0]
    network = pd.read_csv(RESULTS / "dependency_network.csv").set_index("quantity").loc["marcion_L2plus"]
    bounds = pd.read_csv(RESULTS / "identification_bounds.csv")
    group = bounds[(bounds["scenario"] == "base_all") & (bounds["estimand"] == "P(L>=2)")].iloc[0]
    box = bounds[bounds["scenario"] == "full parameter box"].iloc[0]
    rows = [(MODEL_NAMES[name], part.loc[name, "mean"], part.loc[name, "q025"], part.loc[name, "q975"]) for name in MODEL_NAMES]
    rows.append(("Evidence aggregation, even prior", aggregation["mean"], aggregation["q025"], aggregation["q975"]))
    rows.append(("Dependency network", network["mean"], network["q025"], network["q975"]))
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 3.4), layout="constrained")
    position = np.arange(len(rows) + 2)[::-1]
    for spot, (_, mean, low, high) in zip(position, rows):
        axis.hlines(spot, low, high, color=OKABE_ITO["blue"], lw=1.6)
        axis.plot(mean, spot, "o", color=OKABE_ITO["blue"], ms=5)
        axis.text(1.03, spot, f"{mean:.2f}", va="center", fontsize=7)
    for spot, limits in zip(position[-2:], (group, box)):
        axis.hlines(spot, limits["lower_bound"], limits["upper_bound"], color=OKABE_ITO["orange"], lw=6, alpha=0.85)
        axis.text(1.03, spot, f"{limits['lower_bound']:.2f}\u2013{limits['upper_bound']:.2f}", va="center", fontsize=7)
    axis.set_yticks(position, [row[0] for row in rows] + ["Limits, comparison-group share", "Limits for Marcion, assumptions free"])
    axis.set(xlim=(0, 1.13), xlabel="P(Marcion had commercial Latin or better)",
             title="Estimates with 95% intervals, and limits without modelling assumptions")
    axis.set_xticks(np.arange(0, 1.01, 0.2))
    save(figure, "model_comparison.png")


def main():
    linguistic_overlay()
    dependency_graph()
    posterior_distributions()
    prior_sensitivity()
    probability_heatmap()
    evidence_contributions()
    model_comparison()


if __name__ == "__main__":
    main()
