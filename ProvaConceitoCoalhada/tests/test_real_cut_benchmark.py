"""Regression checks for prospective, single-alarm curd-cut validation."""

import unittest
from pathlib import Path

import numpy as np

from coalhada.analysis.real_cut_benchmark import (
    candidates,
    causal_despike,
    causal_features,
    feature_cache,
    fit_candidate,
    nested_validation,
    predict_cut_from_prefix,
    replay_alarm,
    summary_metrics,
)
from coalhada.data.real_blue import load_traces


class RealCutBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workbook = Path(__file__).resolve().parents[1] / "TestesReais09Setembro.xlsx"
        cls.traces, _ = load_traces(workbook)
        cls.cache = feature_cache(cls.traces)

    def test_all_features_are_causal(self):
        for trace in self.traces.values():
            for window in (3, 5, 7):
                full = causal_features(trace, window)
                for stop in (1, 2, 3, len(trace) // 2, len(trace) - 1):
                    prefix = causal_features(trace.iloc[:stop], window)
                    np.testing.assert_allclose(prefix.iloc[-1], full.iloc[stop - 1])

    def test_last_reading_is_only_a_label_and_late_alarm_is_counted(self):
        ids = tuple(self.traces)
        held_out = ids[0]
        for spec in (candidates()[0], next(c for c in candidates() if c["family"] == "ridge")):
            artifact = fit_candidate(spec, ids[1:], self.traces, self.cache)
            frame = self.cache[spec.get("window", 5)][held_out]
            original = replay_alarm(artifact, frame)
            changed = frame.copy()
            changed.loc[changed.index[-1], "time_min"] += 100
            changed.loc[changed.index[-1], "delta_blue"] += 100
            self.assertAlmostEqual(original, replay_alarm(artifact, changed))
            self.assertAlmostEqual(original, predict_cut_from_prefix(self.traces[held_out].iloc[:-1], artifact))

        clock = {"candidate": {"family": "clock", "statistic": "median"}, "fallback_min": 100.0}
        self.assertEqual(replay_alarm(clock, self.cache[5][held_out]), 100.0)

    def test_outer_label_cannot_affect_own_selected_alarm(self):
        ids = tuple(self.traces)[:5]
        subset = {i: self.traces[i] for i in ids}
        specs = candidates()[:4]
        original, _ = nested_validation(specs, subset, feature_cache(subset))
        held_out = ids[0]
        changed = {i: frame.copy() for i, frame in subset.items()}
        changed[held_out].loc[changed[held_out].index[-1], "time_min"] += 10
        second, _ = nested_validation(specs, changed, feature_cache(changed))
        first_row = original.loc[original["scenario"] == held_out].iloc[0]
        second_row = second.loc[second["scenario"] == held_out].iloc[0]
        self.assertEqual(first_row["selected_candidate"], second_row["selected_candidate"])
        self.assertAlmostEqual(first_row["alarm_min"], second_row["alarm_min"])
        self.assertAlmostEqual(first_row["clock_alarm_min"], second_row["clock_alarm_min"])
        self.assertEqual(len(summary_metrics(original)), 4)

    def test_outlier_filter_is_causal(self):
        trace = self.traces[21]
        full, _ = causal_despike(trace, 4.0)
        for stop in (5, len(trace) // 2, len(trace) - 1):
            prefix, _ = causal_despike(trace.iloc[:stop], 4.0)
            np.testing.assert_allclose(prefix["blue"], full["blue"].iloc[:stop])


if __name__ == "__main__":
    unittest.main()
