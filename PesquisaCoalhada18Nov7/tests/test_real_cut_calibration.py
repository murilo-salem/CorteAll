"""Checks for data integrity and causal, scenario-held-out cut estimates."""

import unittest
from pathlib import Path

import numpy as np

from coalhada.analysis.real_cut_calibration import (
    FEATURES,
    causal_features,
    online_loso,
    prepare,
    retrospective_loso,
    select_horizons,
)
from coalhada.data.real_blue import load_traces


class RealCutCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workbook = Path(__file__).resolve().parents[1] / "TestesReais09Setembro.xlsx"
        cls.traces, cls.inferred = load_traces(workbook)
        cls.landmarks, cls.prefixes = prepare(cls.traces)

    def test_workbook_series_and_time_quality(self):
        self.assertEqual(len(self.traces), 15)
        self.assertEqual(sum(len(trace) for trace in self.traces.values()), 858)
        self.assertEqual(self.inferred, 8)
        self.assertEqual(set(self.landmarks.loc[self.landmarks["cut_time_inferred"], "scenario"]), {4, 13})
        self.assertEqual(len(self.traces[22]), 56)
        self.assertGreater(float(self.traces[22]["time_min"].iloc[-1]), 29.0)
        self.assertTrue(all(trace["time_min"].is_monotonic_increasing for trace in self.traces.values()))

    def test_features_do_not_change_when_future_readings_arrive(self):
        for trace in self.traces.values():
            full = causal_features(trace)
            for last_index in (5, len(trace) // 2, len(trace) - 2):
                prefix = causal_features(trace.iloc[: last_index + 1])
                np.testing.assert_allclose(prefix[FEATURES], full.loc[:last_index, FEATURES])

    def test_held_out_label_cannot_change_its_own_predictions(self):
        original = online_loso(self.prefixes, self.landmarks)
        changed_prefixes = self.prefixes.copy()
        changed_landmarks = self.landmarks.copy()
        held_out = 1
        changed_prefixes.loc[changed_prefixes["scenario"] == held_out, "cut_proxy_min"] += 10
        changed_prefixes.loc[changed_prefixes["scenario"] == held_out, "remaining_min"] += 10
        changed_landmarks.loc[changed_landmarks["scenario"] == held_out, "cut_proxy_min"] += 10
        changed = online_loso(changed_prefixes, changed_landmarks)
        for column in ("prediction_signal_min", "prediction_median_min"):
            left = original.loc[original["scenario"] == held_out, column]
            right = changed.loc[changed["scenario"] == held_out, column]
            np.testing.assert_allclose(left, right)

        retrospective = retrospective_loso(self.landmarks)
        changed_retrospective = retrospective_loso(changed_landmarks)
        for column in ("prediction_median", "prediction_additive", "prediction_beta", "prediction_ridge_peak"):
            left = retrospective.loc[retrospective["scenario"] == held_out, column]
            right = changed_retrospective.loc[changed_retrospective["scenario"] == held_out, column]
            np.testing.assert_allclose(left, right)

    def test_scored_forecasts_precede_recorded_end(self):
        online = online_loso(self.prefixes, self.landmarks)
        scored = select_horizons(online)
        self.assertEqual(len(scored), 15 * 4)
        self.assertTrue((scored["actual_lead_min"] > 0).all())
        self.assertTrue((online["prediction_signal_min"] >= online["time_min"]).all())


if __name__ == "__main__":
    unittest.main()
