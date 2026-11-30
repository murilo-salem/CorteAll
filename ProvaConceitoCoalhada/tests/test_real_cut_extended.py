"""Causality and split-integrity tests for the extended cut benchmark."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_extended import (
    augment_trace, build_frame, candidates, evaluate_spec, fit_spec,
    finalize_models, mixup_trace, nested_validation, predict_cut_from_prefix,
    replay_spec, torch,
)
from coalhada.data.real_blue import load_traces


class RealCutExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces, _ = load_traces(Path(__file__).resolve().parents[1] / "TestesReais09Setembro.xlsx")
        cls.frames = {i: build_frame(t, phase=True, rocket=True) for i, t in cls.traces.items()}

    def test_prefix_features_and_replay_ignore_terminal_reading(self):
        trace = self.traces[1]
        full = self.frames[1]
        for stop in (1, 3, 20, len(trace) - 1):
            prefix = build_frame(trace.iloc[:stop], phase=True, rocket=True)
            np.testing.assert_allclose(prefix.iloc[-1], full.iloc[stop - 1])
        spec = next(s for s in candidates() if s["name"] == "rocket")
        artifact = fit_spec(spec, tuple(i for i in self.traces if i != 1), self.traces, self.frames)
        alarm = replay_spec(artifact, trace, full)
        changed = trace.copy()
        changed.loc[changed.index[-1], "blue"] += 100
        changed.loc[changed.index[-1], "time_min"] += 100
        self.assertAlmostEqual(alarm, replay_spec(artifact, changed, build_frame(changed, phase=True, rocket=True)))
        self.assertAlmostEqual(alarm, predict_cut_from_prefix(trace.iloc[:-1], artifact))

    def test_augmentation_causality_and_labels(self):
        trace = self.traces[21]
        for kind in ("amplitude", "noise", "dropout", "time_scale"):
            augmented = augment_trace(trace, kind, 824)
            self.assertTrue(augmented["time_min"].is_monotonic_increasing)
            self.assertGreaterEqual(len(augmented), 4)
            if kind != "time_scale":
                self.assertAlmostEqual(augmented["time_min"].iloc[-1], trace["time_min"].iloc[-1])
            if kind == "time_scale":
                old_duration = trace["time_min"].iloc[-1] - trace["time_min"].iloc[0]
                new_duration = augmented["time_min"].iloc[-1] - augmented["time_min"].iloc[0]
                self.assertGreater(new_duration / old_duration, 0.95)
                self.assertLess(new_duration / old_duration, 1.05)
            for stop in (3, len(augmented) // 2, len(augmented) - 1):
                np.testing.assert_allclose(build_frame(augmented.iloc[:stop]).iloc[-1],
                                           build_frame(augmented).iloc[stop - 1])
        mixed = mixup_trace(self.traces[1], self.traces[2])
        self.assertAlmostEqual(mixed["time_min"].iloc[-1],
                               (self.traces[1]["time_min"].iloc[-1] + self.traces[2]["time_min"].iloc[-1]) / 2)

    def test_outer_label_and_augmentation_cannot_affect_own_alarm(self):
        ids = tuple(self.traces)[:5]
        traces = {i: self.traces[i] for i in ids}
        frames = {i: self.frames[i] for i in ids}
        specs = [candidates()[0], next(s for s in candidates() if s["name"] == "ridge_amplitude")]
        original, _ = nested_validation(specs, traces, frames)
        changed = {i: t.copy() for i, t in traces.items()}
        heldout = ids[0]
        changed[heldout].loc[changed[heldout].index[-1], "time_min"] += 10
        second, _ = nested_validation(specs, changed, {i: build_frame(t) for i, t in changed.items()})
        first_row = original.loc[original["scenario"] == heldout].iloc[0]
        second_row = second.loc[second["scenario"] == heldout].iloc[0]
        self.assertEqual(first_row["selected_candidate"], second_row["selected_candidate"])
        self.assertAlmostEqual(first_row["alarm_min"], second_row["alarm_min"])

    @unittest.skipIf(torch is None, "PyTorch optional")
    def test_tiny_neural_families_produce_finite_alert(self):
        ids = tuple(self.traces)
        for name in ("cnn_none", "gru_none"):
            spec = next(s for s in candidates() if s["name"] == name)
            alarm = evaluate_spec(spec, ids[2:], ids[:1], self.traces, self.frames)[ids[0]]
            self.assertTrue(np.isfinite(alarm))

    def test_worse_extended_selector_keeps_incumbent(self):
        outer = pd.DataFrame({"absolute_error_min": [1.0, 9.0],
                              "original_absolute_error_min": [2.0, 3.0]})
        ranking = pd.DataFrame({"candidate": ["hazard"]})
        with TemporaryDirectory() as directory:
            deployed = finalize_models(outer, ranking, candidates(), self.traces, self.frames, Path(directory))
            self.assertEqual(deployed["name"], "ridge_w5_a1")
            decision = pd.read_csv(Path(directory) / "real_cut_extended_decision.csv")
            self.assertFalse(bool(decision["extended_selector_accepted"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
