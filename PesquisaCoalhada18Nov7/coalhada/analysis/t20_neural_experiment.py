"""Grouped out-of-sample experiment for predicting time to G'=20 Pa.

This module deliberately excludes endpoint rheology variables so predictions use
only information available at or near gelation.  It evaluates every estimator
with animal-level GroupKFold splits to avoid repeated-animal leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "Time (G'=20Pa)(min)"
RCT_COLUMN = "Gelation time (min)"
TIME_IE_COLUMN = "Time IΕ (min)"
IE_COLUMN = "IE (min-1)"
GROUP_COLUMN = "ANIMAL_ID"
NUMERIC_FEATURES = [RCT_COLUMN, TIME_IE_COLUMN, IE_COLUMN]
CATEGORICAL_FEATURES = ["Breed", "Farming_System", "Year"]
FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
DERIVED_FEATURES = ["t_ie_minus_rct", "t_ie_over_rct"]
ALL_FEATURES = [*FEATURES, *DERIVED_FEATURES]
BETA_BASELINE = 1.4133588572927531
RANDOM_STATE = 42


@dataclass(frozen=True)
class ExperimentData:
    """Quality-controlled rows eligible for grouped prediction evaluation."""

    frame: pd.DataFrame
    excluded_qc: int
    excluded_missing_group: int


def load_experiment_data(path: str | Path) -> ExperimentData:
    """Read Excel data and apply target/QC/group eligibility rules."""
    frame = pd.read_excel(path, sheet_name="Group4")
    required = [TARGET_COLUMN, RCT_COLUMN, TIME_IE_COLUMN, IE_COLUMN, GROUP_COLUMN, *CATEGORICAL_FEATURES]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    numeric_columns = [TARGET_COLUMN, RCT_COLUMN, TIME_IE_COLUMN, IE_COLUMN]
    data = frame.copy()
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=[TARGET_COLUMN, RCT_COLUMN, TIME_IE_COLUMN, IE_COLUMN])
    valid_temporal_order = data[TARGET_COLUMN] >= data[RCT_COLUMN]
    excluded_qc = int((~valid_temporal_order).sum())
    data = data.loc[valid_temporal_order].copy()

    group_as_string = data[GROUP_COLUMN].astype(str).str.strip()
    valid_group = ~group_as_string.isin({"ΝΑ", "NA", "nan", ""})
    excluded_missing_group = int((~valid_group).sum())
    data = data.loc[valid_group].copy()
    data[GROUP_COLUMN] = group_as_string.loc[valid_group]

    data = _add_derived_features(data)

    if data[GROUP_COLUMN].nunique() < 5:
        raise ValueError("At least five distinct animal IDs are required for GroupKFold.")
    return ExperimentData(
        frame=data.reset_index(drop=True),
        excluded_qc=excluded_qc,
        excluded_missing_group=excluded_missing_group,
    )


def _preprocessor_linear() -> ColumnTransformer:
    """Linear-friendly preprocessor: only the raw features (avoid perfect multicollinearity)."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)]
    )


def _preprocessor_augmented() -> ColumnTransformer:
    """Augmented preprocessor: include derived features for non-linear models."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES + DERIVED_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)]
    )


def _preprocessor() -> ColumnTransformer:
    return _preprocessor_augmented()


def _add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["t_ie_minus_rct"] = out[TIME_IE_COLUMN] - out[RCT_COLUMN]
    safe_rct = out[RCT_COLUMN].where(out[RCT_COLUMN] > 0)
    out["t_ie_over_rct"] = out[TIME_IE_COLUMN] / safe_rct
    return out


class JitterAugmentedRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, estimator: BaseEstimator, copies: int = 0, time_sigma: float = 1.0, ie_sigma: float = 0.05, random_state: int = RANDOM_STATE):
        self.estimator = estimator
        self.copies = copies
        self.time_sigma = time_sigma
        self.ie_sigma = ie_sigma
        self.random_state = random_state

    def fit(self, x: pd.DataFrame, y: np.ndarray):
        rng = np.random.RandomState(self.random_state)
        frames = [x.copy()]
        targets = [np.asarray(y, dtype=float).copy()]
        for _ in range(int(self.copies)):
            replica = x.copy()
            for column in (RCT_COLUMN, TIME_IE_COLUMN):
                replica[column] = replica[column].astype(float) + rng.normal(0, self.time_sigma, len(replica))
            replica[IE_COLUMN] = replica[IE_COLUMN].astype(float) + rng.normal(0, self.ie_sigma, len(replica))
            frames.append(replica)
            targets.append(np.asarray(y, dtype=float).copy())
        augmented_x = pd.concat(frames, ignore_index=True)
        augmented_y = np.concatenate(targets)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(augmented_x, augmented_y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(x)


def _fit_beta_per_fold(t_ie: np.ndarray, t20: np.ndarray) -> float:
    denom = float(np.dot(t_ie, t_ie))
    if denom <= 0:
        return BETA_BASELINE
    return float(np.dot(t_ie, t20) / denom)


def _physical_clip(prediction: np.ndarray, rct: np.ndarray, t_ie: np.ndarray) -> np.ndarray:
    floor = np.maximum(rct, t_ie)
    return np.maximum(prediction, floor)


def _estimators() -> dict[str, object]:
    return {
        "linear": Pipeline([("preprocessor", _preprocessor_linear()), ("model", LinearRegression())]),
        "ridge": Pipeline([("preprocessor", _preprocessor_linear()), ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE))]),
        "huber": Pipeline([("preprocessor", _preprocessor_linear()), ("model", HuberRegressor(epsilon=1.75, alpha=0.0001, max_iter=500))]),
        "hist_gbr": Pipeline(
            [
                ("preprocessor", _preprocessor()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("preprocessor", _preprocessor()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(16, 8),
                        activation="relu",
                        solver="adam",
                        alpha=0.01,
                        learning_rate_init=0.001,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=30,
                        max_iter=2_000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "ridge_jitter_x2": JitterAugmentedRegressor(
            Pipeline([("preprocessor", _preprocessor_linear()), ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE))]),
            copies=2,
        ),
    }


def _metric_row(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = y_true - prediction
    return {
        "r2": float(r2_score(y_true, prediction)),
        "mae_min": float(mean_absolute_error(y_true, prediction)),
        "rmse_min": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "bias_min": float(np.mean(residual)),
        "residual_p05_min": float(np.percentile(residual, 5)),
        "residual_p95_min": float(np.percentile(residual, 95)),
    }


def run_experiment(data: ExperimentData, n_splits: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return out-of-fold predictions and per-fold/global metrics."""
    frame = data.frame
    x = frame[ALL_FEATURES]
    y = frame[TARGET_COLUMN].to_numpy(dtype=float)
    groups = frame[GROUP_COLUMN].to_numpy()
    splitter = GroupKFold(n_splits=n_splits)
    predictions = pd.DataFrame(
        {
            "row_index": frame.index,
            "animal_id": groups,
            "y_true_t20_min": y,
            "fold": -1,
            "rct_min": frame[RCT_COLUMN].to_numpy(dtype=float),
            "t_ie_min": frame[TIME_IE_COLUMN].to_numpy(dtype=float),
            "prediction_beta_full": np.full(len(frame), np.nan),
            "prediction_beta_per_fold": np.full(len(frame), np.nan),
            "prediction_linear": np.nan,
            "prediction_ridge": np.nan,
            "prediction_huber": np.nan,
            "prediction_hist_gbr": np.nan,
            "prediction_mlp": np.nan,
            "prediction_ridge_jitter_x2": np.nan,
        }
    )
    estimators = _estimators()
    metrics: list[dict[str, object]] = []

    beta_per_fold: dict[int, float] = {}

    for fold, (train_index, test_index) in enumerate(splitter.split(x, y, groups), start=1):
        predictions.loc[test_index, "fold"] = fold
        beta_fold = _fit_beta_per_fold(
            frame[TIME_IE_COLUMN].to_numpy(dtype=float)[train_index],
            y[train_index],
        )
        beta_per_fold[fold] = beta_fold
        t_ie_test = frame[TIME_IE_COLUMN].to_numpy(dtype=float)[test_index]
        predictions.loc[test_index, "prediction_beta_full"] = BETA_BASELINE * t_ie_test
        predictions.loc[test_index, "prediction_beta_per_fold"] = beta_fold * t_ie_test
        for name, estimator in estimators.items():
            estimator.fit(x.iloc[train_index], y[train_index])
            predictions.loc[test_index, f"prediction_{name}"] = estimator.predict(x.iloc[test_index])

        rct_test = frame[RCT_COLUMN].to_numpy(dtype=float)[test_index]
        raw_ridge_jitter = predictions.loc[test_index, "prediction_ridge_jitter_x2"].to_numpy(dtype=float)
        predictions.loc[test_index, "prediction_ridge_jitter_x2_clipped"] = _physical_clip(
            raw_ridge_jitter, rct_test, t_ie_test
        )

        for model_name, column in (
            ("beta_full", "prediction_beta_full"),
            ("beta_per_fold", "prediction_beta_per_fold"),
            ("linear", "prediction_linear"),
            ("ridge", "prediction_ridge"),
            ("huber", "prediction_huber"),
            ("hist_gbr", "prediction_hist_gbr"),
            ("mlp", "prediction_mlp"),
            ("ridge_jitter_x2", "prediction_ridge_jitter_x2"),
            ("ridge_jitter_x2_clipped", "prediction_ridge_jitter_x2_clipped"),
        ):
            row: dict[str, object] = {"scope": "fold", "fold": fold, "model": model_name, "n": len(test_index)}
            row.update(_metric_row(y[test_index], predictions.loc[test_index, column].to_numpy(dtype=float)))
            metrics.append(row)

    for model_name, column in (
        ("beta_full", "prediction_beta_full"),
        ("beta_per_fold", "prediction_beta_per_fold"),
        ("linear", "prediction_linear"),
        ("ridge", "prediction_ridge"),
        ("huber", "prediction_huber"),
        ("hist_gbr", "prediction_hist_gbr"),
        ("mlp", "prediction_mlp"),
        ("ridge_jitter_x2", "prediction_ridge_jitter_x2"),
        ("ridge_jitter_x2_clipped", "prediction_ridge_jitter_x2_clipped"),
    ):
        row = {"scope": "out_of_fold", "fold": "all", "model": model_name, "n": len(frame)}
        row.update(_metric_row(y, predictions[column].to_numpy(dtype=float)))
        metrics.append(row)
    predictions["prediction_ridge_jitter_x2_clipped"] = _physical_clip(
        predictions["prediction_ridge_jitter_x2"].to_numpy(dtype=float),
        predictions["rct_min"].to_numpy(dtype=float),
        predictions["t_ie_min"].to_numpy(dtype=float),
    )
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame["beta_per_fold"] = metrics_frame["fold"].map(beta_per_fold).where(metrics_frame["scope"] == "fold")
    return predictions, metrics_frame
    return predictions, pd.DataFrame(metrics)


def save_outputs(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    output_directory: str | Path,
) -> None:
    """Persist numeric outputs and an observed-vs-predicted comparison plot."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "t20_neural_oof_predictions.csv", index=False)
    metrics.to_csv(output / "t20_neural_metrics.csv", index=False)

    fig, axis = plt.subplots(figsize=(7, 6))
    y_true = predictions["y_true_t20_min"]
    lower, upper = float(y_true.min()), float(y_true.max())
    for name, color in (
        ("beta_full", "#6c757d"),
        ("beta_per_fold", "#adb5bd"),
        ("linear", "#f59f00"),
        ("ridge", "#868e96"),
        ("huber", "#7048e8"),
        ("hist_gbr", "#2f9e44"),
        ("mlp", "#1971c2"),
        ("ridge_jitter_x2", "#e03131"),
        ("ridge_jitter_x2_clipped", "#9c36b5"),
    ):
        axis.scatter(y_true, predictions[f"prediction_{name}"], alpha=0.65, s=24, label=name, color=color)
    axis.plot([lower, upper], [lower, upper], "k--", linewidth=1, label="identidade")
    axis.set(xlabel="T20 observado (min)", ylabel="T20 previsto fora de amostra (min)", title="Previsão agrupada por animal")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "t20_neural_observed_vs_predicted.png", dpi=160)
    plt.close(fig)


def format_summary(metrics: pd.DataFrame, data: ExperimentData) -> str:
    """Format an auditable command-line summary using global OOF metrics."""
    global_metrics = metrics.loc[metrics["scope"] == "out_of_fold"].set_index("model")
    lines = [
        "EXPERIMENTO MLP: PREVISAO DE T20",
        f"Amostras avaliadas: {len(data.frame)} | animais: {data.frame[GROUP_COLUMN].nunique()}",
        f"Exclusoes QC: {data.excluded_qc} | IDs ausentes: {data.excluded_missing_group}",
        "Metricas out-of-fold (GroupKFold por animal):",
    ]
    for model in (
        "beta_full",
        "beta_per_fold",
        "linear",
        "ridge",
        "huber",
        "hist_gbr",
        "mlp",
        "ridge_jitter_x2",
        "ridge_jitter_x2_clipped",
    ):
        row = global_metrics.loc[model]
        lines.append(
            f"  {model:24s} R2={row['r2']:.4f} | MAE={row['mae_min']:.3f} min | RMSE={row['rmse_min']:.3f} min"
        )
    return "\n".join(lines)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    data = load_experiment_data(repository / "Milk.xlsx")
    predictions, metrics = run_experiment(data)
    save_outputs(predictions, metrics, repository / "coalhada" / "output")
    print(format_summary(metrics, data))


if __name__ == "__main__":
    main()
