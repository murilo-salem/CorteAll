"""Advanced search safeguards: grouped trials and causal deadlines."""

import unittest

import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_advanced import candidates, eligible_index, frame_cache, training_indices


class AdvancedTests(unittest.TestCase):
    def setUp(self):
        self.trace = pd.DataFrame({"time_min": np.arange(0, 22, .5),
                                   "blue": 160 + np.linspace(0, 20, 44),
                                   "time_inferred": False})

    def test_deadline_excludes_last_and_future_readings(self):
        index = eligible_index(self.trace, 17)
        self.assertLess(self.trace.time_min.iloc[index], 17)
        self.assertLess(index, len(self.trace) - 1)
        changed = self.trace.copy()
        changed.loc[changed.time_min >= 17, "blue"] = 999
        frames = frame_cache({1: self.trace, 2: changed})
        for representation in ("native", "linear", "pchip"):
            np.testing.assert_allclose(frames[(representation, 1)].iloc[index],
                                       frames[(representation, 2)].iloc[index])

    def test_training_never_uses_final_reading(self):
        for spec in candidates():
            if spec["family"] == "control":
                continue
            indices = training_indices(self.trace, spec)
            self.assertTrue(np.all(indices < len(self.trace) - 1), spec["name"])
        self.assertEqual(len({spec["name"] for spec in candidates()}), len(candidates()))


if __name__ == "__main__":
    unittest.main()
