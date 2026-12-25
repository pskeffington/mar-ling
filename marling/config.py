from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESEARCH = ROOT / "research"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
EVIDENCE = ROOT / "evidence"
LOGS = EVIDENCE / "execution_logs"
TEST_RESULTS = EVIDENCE / "test_results"
CHECKPOINTS = EVIDENCE / "checkpoints"
MATHEMATICS = ROOT / "mathematics"

SEED = 20261224
N_LEVELS = 5
FUNCTIONAL_LEVEL = 2
LITERARY_LEVEL = 3

LEVEL_PRIORS = {
    "neutral": [0.25, 0.25, 1 / 6, 1 / 6, 1 / 6],
    "uniform": [0.2, 0.2, 0.2, 0.2, 0.2],
    "sceptical": [0.50, 0.20, 0.20, 0.07, 0.03],
    "favourable": [0.10, 0.15, 0.40, 0.25, 0.10],
}
PRIOR_CONCENTRATION = 5.0

LEVEL_LABELS = [
    "L0 none",
    "L1 elementary",
    "L2 commercial",
    "L3 literary reading",
    "L4 composition",
]

ORDINAL_PREDICTORS = [
    "x2_colonial_exposure",
    "trade_shipping",
    "author_teacher",
    "x9_rome_residence",
    "roman_service_post",
]
HIERARCHICAL_PREDICTORS = [
    "x2_colonial_exposure",
    "x9_rome_residence",
    "roman_service_post",
]

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
FIGURE_WIDTH = 6.35
FIGURE_DPI = 300
