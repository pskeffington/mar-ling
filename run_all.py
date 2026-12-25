import sys
import time

import run_tests
from analysis import (
    build_manifest,
    fit_models,
    make_figures,
    run_aggregation,
    run_hypotheses,
    run_identification,
    run_information,
    run_sensitivity,
    run_validation,
    summarise_fits,
)

STEPS = {
    "fit": fit_models.main,
    "summarise": summarise_fits.main,
    "aggregation": run_aggregation.main,
    "identification": run_identification.main,
    "sensitivity": lambda: run_sensitivity.main(["all"]),
    "validation": lambda: run_validation.main(["all"]),
    "hypotheses": run_hypotheses.main,
    "information": run_information.main,
    "figures": make_figures.main,
    "tests": run_tests.main,
    "manifest": build_manifest.main,
}


def main(selected):
    for name in selected or STEPS:
        started = time.time()
        outcome = STEPS[name]()
        print(name, "finished in", round(time.time() - started, 1), "seconds")
        if name == "tests" and outcome:
            return outcome
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
