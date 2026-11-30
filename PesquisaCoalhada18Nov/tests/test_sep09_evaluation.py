"""Invariantes do avaliador causal de setembro."""

import math
import unittest

from coalhada.analysis.sep09_evaluation import HORIZON_MIN, evaluate, load_trials


class SeptemberEvaluationTests(unittest.TestCase):
    def test_fifteen_held_out_prefixes(self):
        trials = load_trials()
        self.assertEqual(len(trials), 15)
        self.assertEqual(len({row["scenario"] for row in trials}), 15)
        for row in trials:
            prefix = row["prefix"]
            self.assertEqual(list(prefix.columns), ["time_min", "blue"])
            self.assertLessEqual(float(prefix.time_min.max()), HORIZON_MIN)
            self.assertLess(HORIZON_MIN, row["cut_min"])
            self.assertGreater(len(prefix), 5)

    def test_metric_finite_and_uses_all_scenarios(self):
        mae, rows = evaluate(load_trials())
        self.assertTrue(math.isfinite(mae))
        self.assertEqual(len(rows), 15)
        self.assertAlmostEqual(mae, sum(row["absolute_error_min"] for row in rows) / 15)


if __name__ == "__main__":
    unittest.main()
