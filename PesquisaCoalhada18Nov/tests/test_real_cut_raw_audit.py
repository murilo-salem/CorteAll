"""Source alignment and spreadsheet-time conversion safeguards."""

import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from coalhada.analysis.real_cut_raw_audit import audit, raw_time
from coalhada.data.real_blue import load_traces


class RawAuditTests(unittest.TestCase):
    def test_excel_date_represents_decimal_minute_in_raw_log(self):
        self.assertAlmostEqual(raw_time(datetime(2026, 4, 29)), 29.04)
        self.assertIsNone(raw_time("bad"))

    def test_only_complete_aligned_series_recover_timestamps(self):
        workbook = Path(__file__).resolve().parents[1] / "TestesReais09Setembro.xlsx"
        table, recovered = audit(workbook)
        primary, _ = load_traces(workbook)
        rows = table.set_index("scenario")
        self.assertEqual(int(rows.loc[4, "recovered_timestamps"]), 3)
        self.assertEqual(int(rows.loc[13, "recovered_timestamps"]), 5)
        self.assertTrue(bool(rows.loc[4, "timestamps_consistent_across_matches"]))
        self.assertTrue(bool(rows.loc[13, "timestamps_consistent_across_matches"]))
        self.assertEqual(int(rows.loc[21, "recovered_timestamps"]), 0)
        self.assertFalse(bool(rows.loc[21, "complete_exact_blue_match"]))
        for scenario in primary:
            np.testing.assert_array_equal(primary[scenario].blue, recovered[scenario].blue)


if __name__ == "__main__":
    unittest.main()
