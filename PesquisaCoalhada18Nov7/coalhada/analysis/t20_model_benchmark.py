"""Nested grouped benchmark for T20 prediction with defensible tabular augmentations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from coalhada.analysis.t20_neural_experiment import (
    BETA_BASELINE,
    CATEGORICAL_FEATURES,
    FEATURES,
    GROUP_COLUMN,
    IE_COLUMN,
    NUMERIC_FEATURES,
    RCT_COLUMN,
    TARGET_COLUMN,
    TIME_IE_COLUMN,
    ExperimentData,
    load_experiment_data,
)


RANDOM_STATE = 42


class JitterAugmentedRegressor(BaseEstimator, RegressorMixin):
    """Add measurement-scale Gaussian jitter only during estimator fitting."""

    def __init__(self, estimator: Any, copies: int = 0, time_sigma: float = 0.1, ie_sigma: float = 0.01, random_state: int = RANDOM_STATE):
        self.estimator = estimator
        self.copies = copies
        self.time_sigma = time_sigma
        self.ie_sigma = ie_sigma
        self.random_state = random_state

    def fit(self, x: pd.DataFrame, y: np.ndarray):
        x_augmented = x.copy()
        y_augmented = np.asarray(y, dtype=float).copy()
        if self.copies:
            rng = np.random.RandomState(self.random_state)
            frames = [x_augmented]
            targets = [y_augmented]
            for _ in range(self.copies):
                replica = x.copy()
                for column in (RCT_COLUMN, TIME_IE_COLUMN):
                    replica[column] = replica[column].astype(float) + rng.normal(0, self.time_sigma, len(replica))
                replica[IE_COLUMN] = replica[IE_COLUMN].astype(float) + rng.normal(0, self.ie_sigma, len(replica))
                frames.append(replica)
                targets.append(y_augmented.copy())
            x_augmented = pd.concat(frames, ignore_index=True)
            y_augmented = np.concatenate(targets)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(x_augmented, y_augmented)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(x)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    grid: dict[str, list[Any]]
    augmentation: str = "none"


def preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    return ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)])


def pipeline(model: BaseEstimator) -> Pipeline:
    return Pipeline([("preprocessor", preprocessor()), ("model", model)])


def augmented_pipeline(model: BaseEstimator, copies: int) -> JitterAugmentedRegressor:
    return JitterAugmentedRegressor(pipeline(model), copies=copies)


def model_specs() -> list[ModelSpec]:
    specs = [
        ModelSpec("mean_train", pipeline(DummyRegressor(strategy="mean")), {}),
        ModelSpec("linear", pipeline(LinearRegression()), {}),
        ModelSpec("ridge", pipeline(Ridge()), {"model__alpha": [0.1, 1.0, 10.0, 30.0]}),
        ModelSpec("elastic_net", pipeline(ElasticNet(max_iter=10_000, random_state=RANDOM_STATE)), {"model__alpha": [0.001, 0.01, 0.1], "model__l1_ratio": [0.1, 0.5, 0.9]}),
        ModelSpec("huber", pipeline(HuberRegressor(max_iter=1_000)), {"model__epsilon": [1.35, 1.75, 2.0], "model__alpha": [0.0001, 0.01]}),
        ModelSpec("knn", pipeline(KNeighborsRegressor()), {"model__n_neighbors": [5, 9, 15], "model__weights": ["uniform", "distance"], "model__p": [1, 2]}),
        ModelSpec("svr_rbf", pipeline(SVR(kernel="rbf")), {"model__C": [1.0, 10.0, 30.0], "model__epsilon": [0.1, 0.5], "model__gamma": ["scale", 0.1]}),
        ModelSpec("gaussian_process", pipeline(GaussianProcessRegressor(kernel=RBF() + WhiteKernel(), normalize_y=True, random_state=RANDOM_STATE, n_restarts_optimizer=0)), {}),
        ModelSpec("random_forest", pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)), {"model__n_estimators": [300], "model__max_depth": [None, 4, 8], "model__min_samples_leaf": [1, 3]}),
        ModelSpec("extra_trees", pipeline(ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1)), {"model__n_estimators": [300], "model__max_depth": [None, 4, 8], "model__min_samples_leaf": [1, 3]}),
        ModelSpec("gradient_boosting", pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE)), {"model__n_estimators": [100, 250], "model__learning_rate": [0.03, 0.08], "model__max_depth": [1, 2]}),
        ModelSpec("hist_gradient_boosting", pipeline(HistGradientBoostingRegressor(random_state=RANDOM_STATE)), {"model__learning_rate": [0.03, 0.08], "model__max_leaf_nodes": [7, 15], "model__l2_regularization": [0.0, 1.0]}),
        ModelSpec("mlp", pipeline(MLPRegressor(activation="relu", solver="adam", early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, max_iter=2_000, random_state=RANDOM_STATE)), {"model__hidden_layer_sizes": [(8,), (16, 8), (32, 16)], "model__alpha": [0.001, 0.01], "model__learning_rate_init": [0.001]}),
    ]
    for name, constructor, grid in (
        ("knn", KNeighborsRegressor(), {"estimator__model__n_neighbors": [5, 9, 15], "estimator__model__weights": ["uniform", "distance"], "estimator__model__p": [1, 2]}),
        ("svr_rbf", SVR(kernel="rbf"), {"estimator__model__C": [1.0, 10.0, 30.0], "estimator__model__epsilon": [0.1, 0.5], "estimator__model__gamma": ["scale", 0.1]}),
        ("mlp", MLPRegressor(activation="relu", solver="adam", early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, max_iter=2_000, random_state=RANDOM_STATE), {"estimator__model__hidden_layer_sizes": [(8,), (16, 8), (32, 16)], "estimator__model__alpha": [0.001, 0.01], "estimator__model__learning_rate_init": [0.001]}),
    ):
        for copies in (1, 2):
            specs.append(ModelSpec(f"{name}_jitter_x{copies}", augmented_pipeline(constructor, copies), grid, augmentation=f"jitter_x{copies}"))
    return specs


def _metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = y_true - prediction
    return {
        "r2": float(r2_score(y_true, prediction)),
        "mae_min": float(mean_absolute_error(y_true, prediction)),
        "rmse_min": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "bias_min": float(np.mean(residual)),
        "residual_p05_min": float(np.percentile(residual, 5)),
        "residual_p95_min": float(np.percentile(residual, 95)),
    }


def _best_estimator(spec: ModelSpec, x_train: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray) -> tuple[BaseEstimator, dict[str, Any]]:
    if not spec.grid:
        estimator = clone(spec.estimator).fit(x_train, y_train)
        return estimator, {}
    search = GridSearchCV(
        estimator=clone(spec.estimator),
        param_grid=spec.grid,
        scoring="r2",
        cv=GroupKFold(n_splits=4),
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    search.fit(x_train, y_train, groups=groups_train)
    return search.best_estimator_, search.best_params_


def run_benchmark(data: ExperimentData, n_splits: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nested GroupKFold benchmark with all predictions strictly out-of-fold."""
    frame = data.frame
    x = frame[FEATURES]
    y = frame[TARGET_COLUMN].to_numpy(dtype=float)
    groups = frame[GROUP_COLUMN].to_numpy()
    specs = model_specs()
    predictions: dict[str, np.ndarray] = {"beta": BETA_BASELINE * frame[TIME_IE_COLUMN].to_numpy(dtype=float)}
    for spec in specs:
        predictions[spec.name] = np.full(len(frame), np.nan)
    metrics: list[dict[str, Any]] = []
    choices: list[dict[str, Any]] = []

    for fold, (train, test) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, groups), start=1):
        for spec in specs:
            selected, params = _best_estimator(spec, x.iloc[train], y[train], groups[train])
            predictions[spec.name][test] = selected.predict(x.iloc[test])
            choices.append({"fold": fold, "model": spec.name, "augmentation": spec.augmentation, "best_params": repr(params)})
        for name, values in predictions.items():
            row: dict[str, Any] = {"scope": "fold", "fold": fold, "model": name, "n": len(test)}
            row.update(_metrics(y[test], values[test]))
            metrics.append(row)

    prediction_frame = pd.DataFrame({"row_index": frame.index, "animal_id": groups, "y_true_t20_min": y})
    prediction_frame["fold"] = -1
    for fold, (_, test) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, groups), start=1):
        prediction_frame.loc[test, "fold"] = fold
    for name, values in predictions.items():
        prediction_frame[f"prediction_{name}"] = values
        row = {"scope": "out_of_fold", "fold": "all", "model": name, "n": len(frame)}
        row.update(_metrics(y, values))
        metrics.append(row)
    return prediction_frame, pd.DataFrame(metrics), pd.DataFrame(choices)


def save_outputs(predictions: pd.DataFrame, metrics: pd.DataFrame, choices: pd.DataFrame, output: str | Path) -> None:
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(directory / "t20_benchmark_oof_predictions.csv", index=False)
    metrics.to_csv(directory / "t20_benchmark_metrics.csv", index=False)
    choices.to_csv(directory / "t20_benchmark_selected_params.csv", index=False)
    global_metrics = metrics.query("scope == 'out_of_fold'").sort_values("r2", ascending=False)
    global_metrics.to_csv(directory / "t20_benchmark_ranking.csv", index=False)

    top = global_metrics.head(8)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5))
    left.barh(top["model"], top["r2"], color="#1971c2")
    left.invert_yaxis(); left.set(xlabel="R² out-of-fold", title="Melhores modelos")
    left.grid(axis="x", alpha=0.25)
    best = top.iloc[0]["model"]
    left_y = predictions["y_true_t20_min"]
    right.scatter(left_y, predictions[f"prediction_{best}"], alpha=0.65, color="#1971c2")
    lower, upper = float(left_y.min()), float(left_y.max())
    right.plot([lower, upper], [lower, upper], "k--", linewidth=1)
    right.set(xlabel="T20 observado (min)", ylabel="T20 previsto (min)", title=f"Melhor: {best}")
    right.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(directory / "t20_benchmark_summary.png", dpi=160); plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data = load_experiment_data(root / "Milk.xlsx")
    predictions, metrics, choices = run_benchmark(data)
    save_outputs(predictions, metrics, choices, root / "coalhada" / "output")
    ranking = metrics.query("scope == 'out_of_fold'").sort_values("r2", ascending=False)
    print("BENCHMARK T20 — GroupKFold por animal")
    print(ranking[["model", "r2", "mae_min", "rmse_min"]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
