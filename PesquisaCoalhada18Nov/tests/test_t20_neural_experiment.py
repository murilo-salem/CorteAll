import unittest
from pathlib import Path


try:
    from coalhada.analysis.t20_neural_experiment import load_experiment_data, run_experiment
except ModuleNotFoundError as exc:  # dependencies are installed from coalhada/requirements.txt
    raise unittest.SkipTest(str(exc))


class T20NeuralExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.data = load_experiment_data(root / "Milk.xlsx")

    def test_qc_and_group_eligibility(self):
        self.assertEqual(self.data.excluded_qc, 1)
        self.assertEqual(self.data.excluded_missing_group, 6)
        self.assertTrue((self.data.frame["Time (G'=20Pa)(min)"] >= self.data.frame["Gelation time (min)"]).all())
        self.assertNotIn("ΝΑ", set(self.data.frame["ANIMAL_ID"]))

    def test_grouped_predictions_cover_each_row_once(self):
        predictions, metrics = run_experiment(self.data)
        self.assertEqual(len(predictions), len(self.data.frame))
        self.assertFalse(predictions[["prediction_linear", "prediction_ridge", "prediction_huber", "prediction_mlp"]].isna().any().any())
        self.assertTrue((predictions["fold"] > 0).all())
        expected = {
            "beta_full",
            "beta_per_fold",
            "linear",
            "ridge",
            "huber",
            "hist_gbr",
            "mlp",
            "ridge_jitter_x2",
            "ridge_jitter_x2_clipped",
        }
        self.assertEqual(set(metrics.loc[metrics["scope"] == "out_of_fold", "model"]), expected)


if __name__ == "__main__":
    unittest.main()
