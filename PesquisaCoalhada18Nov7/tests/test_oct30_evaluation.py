"""Invariantes do benchmark de 30 de outubro, independentes do candidato."""

import math
import unittest

from coalhada.analysis.oct30_evaluation import HORIZON_MIN, evaluate, load_trials


class OctoberEvaluationTests(unittest.TestCase):
    def test_labels_and_causal_prefixes(self):
        trials = load_trials()
        self.assertEqual({row["name"]: row["cut_min"] for row in trials}, {
            "log2": 15.0, "log3": 17.0, "log4": 18.0, "log5": 17.0,
            "log7": 20.0, "log8": 20.0, "log9": 16.0, "log10": 26.0})
        for row in trials:
            prefix = row["prefix"]
            self.assertLessEqual(float(prefix.time_min.max()), HORIZON_MIN)
            self.assertTrue(prefix.time_min.is_unique)
            self.assertGreater(len(prefix), 10)
            self.assertLess(HORIZON_MIN, row["cut_min"])

    def test_metric_is_finite_and_keeps_all_eight_trials(self):
        mae, rows = evaluate(load_trials())
        self.assertTrue(math.isfinite(mae))
        self.assertEqual(len(rows), 8)
        self.assertAlmostEqual(mae, sum(row["absolute_error_min"] for row in rows) / 8)


if __name__ == "__main__":
    unittest.main()
