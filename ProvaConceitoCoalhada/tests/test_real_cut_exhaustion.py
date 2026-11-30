"""Causal replay and baseline checks for late/online cut alarms."""

import unittest

import pandas as pd

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.real_cut_exhaustion import (
    CANDIDATES, candidate_alarms, feature_cache, fit_ridge, fixed_alarm,
    online_alarm, prediction_path,
)
from coalhada.data.real_blue import load_traces


class ExhaustionTests(unittest.TestCase):
    def test_candidate_names_unique(self):
        self.assertEqual(len(CANDIDATES), len(set(CANDIDATES)))

    def test_clock_fires_before_later_reading(self):
        path = pd.DataFrame({"reading_min": [16.0, 16.5, 18.0, 20.5, 21.0],
                             "forecast_min": [20.0, 20.0, 23.0, 24.0, 24.0]})
        self.assertEqual(fixed_alarm(path, 17), (20.0, 17))
        expected = {"advance_only": 20.0, "bounded_revision": 20.5, "confirmed_revision": 20.0}
        for policy, expected_alarm in expected.items():
            alarm, committed, revisions = online_alarm(path, policy)
            self.assertEqual(alarm, expected_alarm)
            self.assertEqual(committed, 17.0)
            self.assertEqual(revisions, int(policy == "bounded_revision"))

    def test_final_reading_not_used_and_baseline_reproduced(self):
        traces, _ = load_traces(ROOT / "TestesReais09Setembro.xlsx")
        frames = feature_cache(traces)
        train = tuple(i for i in traces if i != 22)
        model = fit_ridge(train, traces, frames)
        path = prediction_path(model, traces[22], frames[22])
        self.assertLess(path.reading_min.iloc[-1], traces[22].time_min.iloc[-1])
        self.assertEqual(candidate_alarms(path)["fixed_17"][0], 28.5)


if __name__ == "__main__":
    unittest.main()
