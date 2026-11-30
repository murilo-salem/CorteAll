"""Cadence rounding keeps alarms causal and respects the decision deadline."""

import unittest

import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_quantized import (
    apply_grid, fit_operational_model, model_spec, predict_live_quantized, specifications,
)


class QuantizedTests(unittest.TestCase):
    def test_rounding_never_schedules_before_deadline(self):
        self.assertEqual(apply_grid(16.8, 17.0, 0.5), 17.0)
        self.assertEqual(apply_grid(29.76, 17.0, 0.5), 30.0)
        self.assertEqual(apply_grid(29.76, 17.0, 0.0), 29.76)

    def test_candidate_names_are_unique(self):
        names = [spec["name"] for spec in specifications()]
        self.assertEqual(len(names), len(set(names)))

    def test_live_alarm_is_not_changed_by_later_readings(self):
        first = pd.DataFrame({"time_min": np.arange(0, 26, .5),
                              "blue": 160 + np.arange(52) / 2})
        second = pd.DataFrame({"time_min": np.arange(0, 30, .5),
                               "blue": 205 + np.arange(60) / 3})
        artifact = fit_operational_model({1: first, 2: second})
        prefix = first.loc[first.time_min < 17]
        before = predict_live_quantized(prefix, artifact)
        self.assertEqual(before.status, "observing")
        committed = predict_live_quantized(prefix, artifact, clock_min=17)
        extended = predict_live_quantized(first.iloc[:-1], artifact)
        self.assertEqual(committed.alarm_min, extended.alarm_min)
        self.assertEqual(committed.committed_at_min, 17)

    def test_saved_model_formula_matches_cross_validation(self):
        from coalhada.analysis.real_cut_advanced import frame_cache, predict
        from coalhada.analysis.real_cut_benchmark import ROOT
        from coalhada.data.real_blue import load_traces

        traces, _ = load_traces(ROOT / "TestesReais09Setembro.xlsx")
        heldout = 22
        train = tuple(i for i in traces if i != heldout)
        expected = apply_grid(predict(model_spec(17), train, (heldout,), traces,
                                      frame_cache(traces), None)[heldout], 17, .5)
        artifact = fit_operational_model({i: traces[i] for i in train})
        prefix = traces[heldout].iloc[:-1]
        measured = predict_live_quantized(prefix, artifact)
        self.assertAlmostEqual(measured.alarm_min, expected)


if __name__ == "__main__":
    unittest.main()
