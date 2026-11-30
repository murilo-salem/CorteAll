"""Causality and incumbent reproducibility for focused cut experiments."""

import unittest

import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_advanced import eligible_index
from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.real_cut_focused import (
    CANDIDATES, feature_frame, fit_predict, history_features,
)
from coalhada.data.real_blue import load_traces


class FocusedTests(unittest.TestCase):
    def test_history_features_are_prefix_invariant(self):
        t = np.arange(0, 21, 0.5)
        trace = pd.DataFrame({"time_min": t, "blue": 160 + t + 4 * np.sin(t / 2)})
        complete = history_features(trace)
        truncated = history_features(trace.iloc[:27])
        pd.testing.assert_frame_equal(complete.iloc[:27].reset_index(drop=True), truncated)

    def test_full_feature_frame_is_prefix_invariant(self):
        t = np.arange(0, 21, 0.5)
        trace = pd.DataFrame({"time_min": t, "blue": 160 + t + 4 * np.sin(t / 2)})
        complete = feature_frame(trace)
        truncated = feature_frame(trace.iloc[:27])
        pd.testing.assert_frame_equal(complete.iloc[:27].reset_index(drop=True), truncated)

    def test_incumbent_matches_saved_loso_predictions(self):
        traces, _ = load_traces(ROOT / "TestesReais09Setembro.xlsx")
        frames = {i: feature_frame(traces[i]) for i in traces if i != 22}
        frames[22] = feature_frame(traces[22].iloc[:eligible_index(traces[22], 17) + 1])
        train = tuple(i for i in traces if i != 22)
        predicted = fit_predict(CANDIDATES[0], train, 22, traces, frames)
        self.assertAlmostEqual(predicted, 28.5)


if __name__ == "__main__":
    unittest.main()
