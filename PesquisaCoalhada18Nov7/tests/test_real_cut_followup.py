"""Causality and label-preservation checks for follow-up experiments."""

import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_followup import _soft_dtw, frame_for, local_augmentation, specifications


def trace():
    return pd.DataFrame({"time_min": [0, .5, 1, 1.5, 3, 3.5, 4, 5, 5.5, 6, 7, 8, 9],
                         "blue": [160, 160, 161, 161, 162, 163, 164, 166, 167, 169, 169, 170, 172]})


class FollowupTests(unittest.TestCase):
    def test_every_feature_family_ignores_future(self):
        measured = trace()
        prefix = measured.iloc[:10]
        for features in ("one_break", "two_break", "bocpd_h8", "bocpd_h15",
                         "interpolate_hold_0.5", "interpolate_linear_0.5",
                         "interpolate_pchip_0.5", "interpolate_linear_1", "interpolate_pchip_1"):
            full = frame_for(measured, features)
            short = frame_for(prefix, features)
            np.testing.assert_allclose(full.iloc[9].to_numpy(), short.iloc[9].to_numpy(),
                                       err_msg=features, rtol=1e-9, atol=1e-9)

    def test_augmentations_keep_cut_label_and_order(self):
        measured = trace()
        for kind in ("local_warp", "amplitude_drift", "block_dropout"):
            changed = local_augmentation(measured, kind, 824)
            self.assertAlmostEqual(float(changed.time_min.iloc[-1]), float(measured.time_min.iloc[-1]))
            self.assertTrue(np.all(np.diff(changed.time_min) > 0))

    def test_soft_dtw_identity_and_specs(self):
        a = np.array([0.0, 0.2, 0.5, 0.7])
        b = np.array([0.0, 0.4, 0.7])
        self.assertLessEqual(_soft_dtw(a, a), _soft_dtw(a, b))
        self.assertTrue(np.isfinite(_soft_dtw(a, a, band=1)))
        names = [spec["name"] for spec in specifications()]
        self.assertEqual(len(names), len(set(names)))

    @unittest.skipUnless(find_spec("torch"), "PyTorch optional")
    def test_cde_controls_use_only_prefix(self):
        from coalhada.analysis.real_cut_cde_check import encode_prefix
        measured = trace()
        before = encode_prefix(measured, 9)
        changed = measured.copy()
        changed.loc[10:, "blue"] = -1000
        after = encode_prefix(changed, 9)
        for left, right in zip(before, after):
            np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
