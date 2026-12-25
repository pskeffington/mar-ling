import json
import unittest

import numpy as np

from marling.config import DATA, RESEARCH
from marling.ingestion import load_geographic_evidence, load_inscriptions, load_marcion, load_population
from marling.preprocessing import informative_mask, interval_bounds, select_population


class PopulationTest(unittest.TestCase):
    def setUp(self):
        self.population = load_population()

    def test_identifiers_are_unique_and_sourced(self):
        self.assertTrue(self.population["person_id"].is_unique)
        for column in ("source_reference", "original_text", "verification_status"):
            self.assertFalse(self.population[column].isna().any())

    def test_intervals_are_ordered_and_nested(self):
        base_low, base_high = interval_bounds(self.population, "base")
        strict_low, strict_high = interval_bounds(self.population, "strict")
        liberal_low, liberal_high = interval_bounds(self.population, "liberal")
        self.assertTrue(np.all(base_low <= base_high))
        self.assertTrue(np.all((strict_low <= base_low) & (strict_high >= base_high)))
        self.assertTrue(np.all((liberal_low >= base_low) & (liberal_high <= base_high)))

    def test_documented_flag_matches_informative_ranges(self):
        low, high = interval_bounds(self.population)
        self.assertTrue(np.array_equal(informative_mask(low, high).astype(int), self.population["documented"]))

    def test_undocumented_people_are_not_coded_as_zero(self):
        low, high = interval_bounds(self.population)
        hidden = self.population["documented"].to_numpy() == 0
        self.assertTrue(np.all((low[hidden] == 0) & (high[hidden] == 4)))

    def test_window_flag(self):
        inside = (self.population["date_upper"] >= 50) & (self.population["date_lower"] <= 200)
        self.assertTrue(np.array_equal(inside.astype(int), self.population["within_50_200"]))

    def test_marcion_is_not_in_his_own_comparison_group(self):
        self.assertFalse(self.population["name"].str.contains("Marcion").any())
        self.assertEqual(len(select_population(self.population, True)), 23)


class EvidenceTest(unittest.TestCase):
    def test_inscription_counts_add_up(self):
        table = load_inscriptions()
        self.assertTrue(np.array_equal(table[["n_latin", "n_greek", "n_bilingual"]].sum(axis=1), table["n_total"]))

    def test_coordinates_and_dates(self):
        table = load_geographic_evidence()
        self.assertTrue(table["record_id"].is_unique)
        self.assertTrue(table["latitude"].between(20, 60).all() and table["longitude"].between(-10, 50).all())
        self.assertTrue((table["date_lower"] <= table["date_upper"]).all())

    def test_marcion_inputs_cite_registered_sources(self):
        register = (RESEARCH / "primary_source_register.csv").read_text(encoding="utf-8")
        for item in load_marcion()["predictors"].values():
            for source in item["sources"]:
                self.assertIn(f"{source},", register)

    def test_dictionary_covers_population_columns(self):
        with open(DATA / "data_dictionary.json", encoding="utf-8") as handle:
            dictionary = json.load(handle)
        self.assertEqual(set(load_population().columns), set(dictionary["historical_population.csv"]))


if __name__ == "__main__":
    unittest.main()
