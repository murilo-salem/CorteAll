"""Operational clock, causality and augmentation checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_operational import (
    OperationalAlarmSession, empirical_noise_trace, fit_operational_baseline, frame_for, policies, predict_live,
    replay_committed, replay_hazard, training_rows,
)


def trace(times, blue):
    return pd.DataFrame({"time_min": times, "blue": blue, "time_inferred": False})


class OperationalTests(unittest.TestCase):
    def test_committed_alarm_survives_continued_readings(self):
        first = trace(np.arange(0, 11, 0.5), np.arange(22))
        extended = trace(np.arange(0, 21, 0.5), np.arange(42))
        rule = {"mode": "freeze", "deadline": 5.0}
        alarm_one = replay_committed(first, np.full(len(first) - 1, 8.0), rule)
        alarm_two = replay_committed(extended, np.full(len(extended) - 1, 8.0), rule)
        self.assertEqual(alarm_one.alarm_min, 8.0)
        self.assertEqual(alarm_two.alarm_min, 8.0)
        self.assertEqual(alarm_one.committed_at_min, 5.0)

    def test_uncommitted_alarm_is_unobservable(self):
        measured = trace(np.arange(0, 8, 0.5), np.arange(16))
        result = replay_committed(measured, np.full(len(measured) - 1, 100.0),
                                  {"mode": "remaining", "threshold": 2.0})
        self.assertIsNone(result.alarm_min)
        self.assertEqual(result.status, "unobservable")

    def test_hazard_first_positive_cannot_be_postponed(self):
        first = trace(np.arange(0, 10, 0.5), np.arange(20))
        extended = trace(np.arange(0, 20, 0.5), np.arange(40))
        short = replay_hazard(first, np.ones(len(first) - 1), deadline=None, fallback=50.0)
        long = replay_hazard(extended, np.ones(len(extended) - 1), deadline=None, fallback=50.0)
        self.assertEqual(short.alarm_min, 0.75)
        self.assertEqual(long.alarm_min, 0.75)

    def test_clock_deadline_does_not_require_another_reading(self):
        measured = trace([0, 1, 2, 3, 4, 6], [1, 2, 3, 4, 5, 6])
        result = replay_committed(measured, np.full(5, 8.0), {"mode": "freeze", "deadline": 5.0})
        self.assertEqual(result.committed_at_min, 5.0)
        self.assertEqual(result.alarm_min, 8.0)

    def test_features_ignore_future_readings_and_gaps(self):
        measured = trace([0, 0.5, 1, 2.5, 3.0, 4.0], [10, 11, 12, 20, 21, 22])
        full = frame_for(measured, "full")
        prefix = frame_for(measured.iloc[:4], "full")
        np.testing.assert_allclose(full.iloc[3], prefix.iloc[3])
        self.assertAlmostEqual(full.loc[3, "rise_1"], 0.0)
        piecewise = frame_for(measured, "piecewise")
        np.testing.assert_allclose(piecewise.iloc[3], frame_for(measured.iloc[:4], "piecewise").iloc[3])

    def test_empirical_noise_uses_training_prefix_for_scale(self):
        measured = trace(np.arange(0, 8), [2, 2, 3, 3, 4, 4, 5, 5])
        changed = measured.copy()
        changed.loc[7, "blue"] = 10000
        first = empirical_noise_trace(measured, 824)
        second = empirical_noise_trace(changed, 824)
        np.testing.assert_allclose(first.blue.iloc[:-1], second.blue.iloc[:-1])

    def test_duplicate_control_preserves_group_total_weight(self):
        a = trace(np.arange(0, 6), np.arange(6))
        b = trace(np.arange(0, 7), np.arange(7))
        traces = {1: a, 2: b}
        frames = {i: frame_for(t, "base") for i, t in traces.items()}
        spec = {"name": "duplicate", "model": "ridge", "features": "base", "augmentation": "duplicate"}
        x, y, weights = training_rows(spec, (1, 2), traces, frames)
        self.assertEqual(len(x), len(y))
        self.assertAlmostEqual(weights[:6].sum(), len(x) / 2)
        self.assertAlmostEqual(weights[6:].sum(), len(x) / 2)

    def test_all_primary_policies_have_deadlines(self):
        for policy in policies():
            if not policy["name"].endswith("_late"):
                self.assertLessEqual(policy["deadline"], 15.0)

    def test_live_alarm_commits_on_clock_without_new_sample(self):
        a = trace(np.arange(0, 26, 0.5), np.linspace(200, 225, 52))
        b = trace(np.arange(0, 30, 0.5), np.linspace(150, 180, 60))
        artifact = fit_operational_baseline({1: a, 2: b})
        prefix = a.iloc[:30]
        before = predict_live(prefix, artifact)
        self.assertIsNone(before.alarm_min)
        self.assertEqual(before.status, "observing")
        committed = predict_live(prefix, artifact, clock_min=15.0)
        self.assertEqual(committed.committed_at_min, 15.0)
        extended = predict_live(a.iloc[:40], artifact)
        self.assertAlmostEqual(committed.alarm_min, extended.alarm_min)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(artifact, path)
            restored = joblib.load(path)
            self.assertAlmostEqual(predict_live(prefix, restored, clock_min=15.0).alarm_min,
                                   committed.alarm_min)

        session = OperationalAlarmSession(artifact)
        for row in prefix.itertuples(index=False):
            session.ingest(row.time_min, row.blue)
        fixed = session.advance_clock(15.0)
        self.assertAlmostEqual(fixed.alarm_min, committed.alarm_min)
        session.ingest(15.5, 9999.0)
        self.assertAlmostEqual(session.state().alarm_min, fixed.alarm_min)
        with self.assertRaises(ValueError):
            session.ingest(14.75, 12.0)
        self.assertEqual(session.advance_clock(fixed.alarm_min + 0.1).status, "fired")


if __name__ == "__main__":
    unittest.main()
