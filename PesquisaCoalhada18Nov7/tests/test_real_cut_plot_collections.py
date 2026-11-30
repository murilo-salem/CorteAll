"""Ensure displayed cut markers match the held-out workbook references."""

import unittest

import pandas as pd

from coalhada.analysis.real_cut_plot_collections import POLICY, comparison_rows


class CollectionPlotTests(unittest.TestCase):
    def setUp(self):
        self.traces = {1: pd.DataFrame({"time_min": [0, 10, 17, 22], "blue": [1, 2, 3, 4]})}
        self.predictions = pd.DataFrame([{"scenario": 1, "candidate": POLICY,
                                          "actual_cut_min": 22, "alarm_min": 21,
                                          "absolute_error_min": 1}])

    def test_correct_reference_and_signed_error(self):
        row = comparison_rows(self.traces, self.predictions).iloc[0]
        self.assertEqual(row.signed_error_min, -1)

    def test_reject_stale_reference(self):
        stale = self.predictions.copy()
        stale.loc[0, "actual_cut_min"] = 24
        with self.assertRaises(ValueError):
            comparison_rows(self.traces, stale)


if __name__ == "__main__":
    unittest.main()
