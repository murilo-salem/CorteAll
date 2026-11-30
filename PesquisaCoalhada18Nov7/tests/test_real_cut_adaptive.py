"""Two-stage alarms must not score post-cut commitments as valid predictions."""

import unittest
from unittest.mock import patch

import pandas as pd

from coalhada.analysis.real_cut_adaptive import forecast


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.traces = {
            1: pd.DataFrame({"time_min": [0, 1, 17, 19.5], "blue": [1, 2, 3, 4]}),
            2: pd.DataFrame({"time_min": [0, 1, 17, 25], "blue": [1, 2, 3, 4]}),
        }
        self.spec = {"name": "test", "late": 23.0, "margin": 0.0}

    def test_early_branch_never_requests_future_forecast(self):
        with patch("coalhada.analysis.real_cut_adaptive.predict", return_value={1: 21.0}) as model:
            result = forecast(self.spec, (2,), (1,), self.traces, {})
        self.assertEqual(model.call_count, 1)
        self.assertEqual(result.branch.iloc[0], "early")
        self.assertTrue(bool(result.observable.iloc[0]))

    def test_late_branch_after_cut_is_unobservable(self):
        with patch("coalhada.analysis.real_cut_adaptive.predict", side_effect=[{1: 24.0}, {1: 24.2}]):
            result = forecast(self.spec, (2,), (1,), self.traces, {})
        self.assertFalse(bool(result.observable.iloc[0]))
        self.assertTrue(pd.isna(result.alarm_min.iloc[0]))
        self.assertGreater(result.absolute_error_min.iloc[0], 10)


if __name__ == "__main__":
    unittest.main()
