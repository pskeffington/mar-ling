import json
import sys
import time
import unittest

from marling.config import TEST_RESULTS

GROUPS = ("unit", "numerical", "calibration", "sensitivity")


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def main():
    TEST_RESULTS.mkdir(parents=True, exist_ok=True)
    summary, succeeded = {}, True
    for group in GROUPS:
        started = time.time()
        suite = unittest.defaultTestLoader.discover(f"tests/{group}", top_level_dir=".")
        with open(TEST_RESULTS / f"{group}.txt", "w", encoding="utf-8") as stream:
            result = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=RecordingResult).run(suite)
        summary[group] = {
            "run": result.testsRun, "passed": result.passed, "seconds": round(time.time() - started, 2),
            "failures": [test.id() for test, _ in result.failures], "errors": [test.id() for test, _ in result.errors],
        }
        succeeded &= result.wasSuccessful()
    with open(TEST_RESULTS / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    for group, record in summary.items():
        print(group, record["run"], "run,", len(record["failures"]) + len(record["errors"]), "failed")
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
