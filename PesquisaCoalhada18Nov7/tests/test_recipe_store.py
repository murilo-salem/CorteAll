"""Recipe isolation, capture validation, persistence, and GUI navigation."""

import tempfile
import tkinter as tk
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_quantized import predict_live_quantized
from coalhada.app import CoalhadaApp, PANEL, draw_trace
from coalhada.recipe_store import RecipeStore, normalize_capture, read_capture_csv


def capture(cut: float, shift: float = 0.0) -> pd.DataFrame:
    times = np.arange(0, cut + .01, .5)
    blue = 170 + shift + 20 / (1 + np.exp(-(times - 10) / 2))
    return pd.DataFrame({"time_min": times, "blue": blue})


class RecipeStoreTests(unittest.TestCase):
    def test_recipe_starts_empty_and_trains_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecipeStore(directory)
            self.assertEqual([r["name"] for r in store.recipes()], ["Receita 1"])
            self.assertFalse(store.recipe_status("receita_1")["trained"])
            with self.assertRaises(ValueError):
                store.model_for("receita_1")
            first = store.add_capture("receita_1", capture(25))
            self.assertEqual(first["capture_count"], 1)
            model = store.model_for("receita_1")
            self.assertEqual(model["recipe_id"], "receita_1")
            self.assertEqual(model["trial_count"], 1)
            prefix = capture(25).loc[lambda frame: frame.time_min < 18]
            self.assertIsNotNone(predict_live_quantized(prefix, model, clock_min=18).alarm_min)
            with self.assertRaisesRegex(ValueError, "já foi adicionada"):
                store.add_capture("receita_1", capture(25))
            store.add_capture("receita_1", capture(26, shift=2))
            self.assertEqual(store.model_for("receita_1")["trial_count"], 2)
            second = store.create_recipe()
            store.add_capture(second["id"], capture(28, shift=20))
            self.assertEqual(store.model_for(second["id"])["recipe_id"], "receita_2")
            self.assertEqual(len(RecipeStore(directory).capture_paths("receita_1")), 2)

    def test_capture_normalization_and_csv_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "capture.csv"
            data = capture(20).rename(columns={"time_min": "t(min)", "blue": "Blue"})
            data["t(min)"] += 70
            data.to_csv(file, index=False)
            normalized = read_capture_csv(file)
            self.assertEqual(normalized.time_min.iloc[0], 0)
            self.assertEqual(normalized.time_min.iloc[-1], 20)
            data.to_csv(file, index=False, sep=";", decimal=",")
            localized = read_capture_csv(file)
            self.assertEqual(localized.time_min.iloc[-1], 20)
            with self.assertRaisesRegex(ValueError, "crescentes"):
                normalize_capture(normalized.iloc[::-1])
            with self.assertRaisesRegex(ValueError, "após 17"):
                normalize_capture(capture(15))

    def test_three_screens_construct(self):
        with tempfile.TemporaryDirectory() as directory:
            try:
                root = tk.Tk()
            except tk.TclError:
                self.skipTest("Servidor gráfico indisponível")
            try:
                root.withdraw()
                store = RecipeStore(directory)
                store.add_capture("receita_1", capture(25))
                app = CoalhadaApp(root, store=store, workbook=Path(directory) / "absent.xlsx")
                app.show_production()
                app.production_recipe.set(next(label for label in app.recipe_choice if "Receita 1" in label))
                app.replay = capture(25)
                app._start_production()
                root.after_cancel(app.after_id)
                app.after_id = None
                app.production_started = time.monotonic() - 18 * 60 / 120
                app._production_tick()
                self.assertIsNotNone(app.production_alarm)
                self.assertEqual(app.production_chart.cget("bg"), PANEL)
                self.assertEqual(len(app.production_chart.find_withtag("cut_marker")), 1)
                app._stop_production()
                app.show_training()
                self.assertEqual(len(app.training_chart.find_withtag("cut_marker")), 1)
                app.show_menu()
                root.update_idletasks()
            finally:
                root.destroy()

    def test_industrial_chart_marks_latest_reading_and_registered_cut(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("Servidor gráfico indisponível")
        try:
            root.withdraw()
            chart = tk.Canvas(root, width=800, height=260)
            draw_trace(chart, [(0.0, 170.0), (15.0, 185.0), (25.0, 190.0)], 25.0,
                       title="TENDÊNCIA / TREINO", status="CAPTURA SALVA",
                       marker_name="CORTE REGISTRADO")
            labels = [chart.itemcget(item, "text") for item in chart.find_all()
                      if chart.type(item) == "text"]
            self.assertTrue(any("CORTE REGISTRADO" in label for label in labels))
            self.assertEqual(len(chart.find_withtag("cut_marker")), 1)
            self.assertEqual(len(chart.find_withtag("latest_reading")), 1)
            self.assertIn("TEMPO DESDE O INÍCIO [min]", labels)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
