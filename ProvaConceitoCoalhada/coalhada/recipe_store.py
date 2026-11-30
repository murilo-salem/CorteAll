"""Capturas independentes e modelos Ridge por receita para a interface local."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.real_cut_quantized import fit_operational_model
from coalhada.data.real_blue import load_traces


def default_data_dir() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "coalhada"


def normalize_capture(frame: pd.DataFrame) -> pd.DataFrame:
    """Exige leituras ordenadas; transforma o primeiro instante em tempo zero."""
    if not {"time_min", "blue"}.issubset(frame.columns):
        raise ValueError("A captura precisa das colunas time_min e blue.")
    data = frame[["time_min", "blue"]].copy().reset_index(drop=True)
    for column in data:
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = data[column].astype(str).str.strip().str.replace(",", ".", regex=False)
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if len(data) < 4 or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("A captura precisa de ao menos quatro leituras numéricas válidas.")
    times = data.time_min.to_numpy(dtype=float)
    if np.any(np.diff(times) <= 0):
        raise ValueError("Os tempos da captura devem ser estritamente crescentes.")
    data["time_min"] = times - times[0]
    if float(data.time_min.iloc[-1]) <= 17:
        raise ValueError("O corte precisa ocorrer após 17 min para a regra atual desta interface.")
    if int(sum(data.time_min < 17)) < 3:
        raise ValueError("São necessárias três leituras antes de 17 min.")
    return data


def read_capture_csv(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    aliases = {"time_min": "time_min", "t(min)": "time_min", "tempo_min": "time_min",
               "blue": "blue", "azul": "blue"}
    columns = {str(column).strip().lower(): column for column in data.columns}
    selected = {}
    for alias, canonical in aliases.items():
        if alias in columns and canonical not in selected:
            selected[canonical] = columns[alias]
    if set(selected) != {"time_min", "blue"}:
        raise ValueError("CSV precisa conter time_min,blue (ou t(min),Blue).")
    return normalize_capture(data.rename(columns={value: key for key, value in selected.items()}))


class RecipeStore:
    """Persiste capturas CSV e somente artefatos treinados localmente."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else default_data_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.root / "recipes.json"
        if not self.catalog_path.exists():
            self._atomic_json(self.catalog_path, {"version": 1, "recipes": [
                {"id": "receita_1", "name": "Receita 1"}]})

    @staticmethod
    def _atomic_json(path: Path, value: dict) -> None:
        temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _catalog(self) -> dict:
        data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("recipes"), list):
            raise ValueError("Catálogo de receitas inválido.")
        return data

    def recipes(self) -> list[dict]:
        return list(self._catalog()["recipes"])

    def _recipe_dir(self, recipe_id: str) -> Path:
        if recipe_id not in {item["id"] for item in self.recipes()}:
            raise ValueError("Receita não encontrada.")
        return self.root / recipe_id

    def create_recipe(self) -> dict:
        catalog = self._catalog()
        numbers = [int(item["id"].split("_")[-1]) for item in catalog["recipes"]]
        number = max(numbers, default=0) + 1
        recipe = {"id": f"receita_{number}", "name": f"Receita {number}"}
        catalog["recipes"].append(recipe)
        self._atomic_json(self.catalog_path, catalog)
        return recipe

    def capture_paths(self, recipe_id: str) -> list[Path]:
        directory = self._recipe_dir(recipe_id) / "captures"
        return sorted(directory.glob("capture_*.csv")) if directory.exists() else []

    @staticmethod
    def _fingerprint(frame: pd.DataFrame) -> str:
        # CSV pode alterar os últimos bits do float sem alterar uma captura.
        values = np.round(frame[["time_min", "blue"]].to_numpy(dtype="float64"), 6)
        return hashlib.sha256(values.tobytes()).hexdigest()

    def add_capture(self, recipe_id: str, frame: pd.DataFrame, *, source: str = "captura") -> dict:
        data = normalize_capture(frame)
        existing = self.capture_paths(recipe_id)
        digest = self._fingerprint(data)
        for path in existing:
            if self._fingerprint(pd.read_csv(path)) == digest:
                raise ValueError("Esta captura já foi adicionada à receita.")
        directory = self._recipe_dir(recipe_id) / "captures"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        name = f"capture_{stamp}_{uuid.uuid4().hex[:8]}.csv"
        destination = directory / name
        temporary = directory / (name + ".tmp")
        try:
            data.to_csv(temporary, index=False)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        artifact = self.train_recipe(recipe_id)
        return {"capture": name, "source": source, "cut_min": float(data.time_min.iloc[-1]),
                "capture_count": artifact["trial_count"], "status": self.recipe_status(recipe_id)}

    def train_recipe(self, recipe_id: str) -> dict:
        paths = self.capture_paths(recipe_id)
        if not paths:
            raise ValueError("Adicione uma captura antes de calibrar a receita.")
        traces = {number: pd.read_csv(path) for number, path in enumerate(paths, start=1)}
        artifact = fit_operational_model(traces)
        artifact.update({"recipe_id": recipe_id, "capture_names": [path.name for path in paths],
                         "trained_at_utc": datetime.now(timezone.utc).isoformat()})
        destination = self._recipe_dir(recipe_id) / "ridge.joblib"
        temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
        try:
            joblib.dump(artifact, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return artifact

    def recipe_status(self, recipe_id: str) -> dict:
        paths = self.capture_paths(recipe_id)
        artifact_path = self._recipe_dir(recipe_id) / "ridge.joblib"
        trained = artifact_path.exists()
        if trained:
            artifact = joblib.load(artifact_path)
            trained = artifact.get("capture_names") == [path.name for path in paths]
        return {"captures": len(paths), "trained": trained,
                "confidence": "exploratório: poucas capturas" if len(paths) < 5 else
                              "ainda requer validação independente"}

    def model_for(self, recipe_id: str) -> dict:
        status = self.recipe_status(recipe_id)
        if not status["trained"]:
            raise ValueError("Esta receita ainda não tem Ridge calibrado; adicione uma captura.")
        return joblib.load(self._recipe_dir(recipe_id) / "ridge.joblib")


def load_general_model() -> dict:
    """Modelo histórico identificado separadamente das receitas do usuário."""
    artifact = ROOT / "coalhada" / "output" / "real_cut_quantized_model.joblib"
    if artifact.exists():
        return joblib.load(artifact)
    workbook = ROOT / "TestesReais09Setembro.xlsx"
    if workbook.exists():
        traces, _ = load_traces(workbook)
        return fit_operational_model(traces)
    raise FileNotFoundError("Modelo geral não encontrado; calibre uma receita no modo Treino.")
