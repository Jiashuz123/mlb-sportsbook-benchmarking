"""Train supervised MLB pre-game win probability models.

This script prefers simple, dependency-light models so it can run in the local
project environment even when scikit-learn is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES_PATH = Path("data/processed/features.csv")
PREDICTIONS_OUTPUT_PATH = Path("outputs/model_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/model_metrics.csv")
IMPORTANCE_OUTPUT_PATH = Path("outputs/feature_importance.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/model_comparison_summary.txt")
BEST_MODEL_OUTPUT_PATH = Path("outputs/best_model.joblib")

EXCLUDED_FEATURE_COLUMNS = {
    "home_win",
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
}

ID_COLUMNS = [
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
    "home_win",
    "elo_home_prob",
]


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Stable logistic sigmoid."""
    values = np.clip(values, -35, 35)
    return 1 / (1 + np.exp(-values))


def calculate_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Calculate accuracy, log loss, and Brier score."""
    y_prob = np.clip(y_prob.astype(float), 1e-15, 1 - 1e-15)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "log_loss": float(
            -(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)).mean()
        ),
        "brier_score": float(((y_prob - y_true) ** 2).mean()),
    }


@dataclass
class LogisticRegressionNumpy:
    """Small logistic regression model trained with batch gradient descent."""

    learning_rate: float = 0.1
    n_iterations: int = 3000
    l2_penalty: float = 0.01

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.mean_ = x_train.mean(axis=0)
        self.std_ = x_train.std(axis=0)
        self.std_[self.std_ == 0] = 1

        x_scaled = self._scale(x_train)
        self.weights_ = np.zeros(x_scaled.shape[1])
        self.intercept_ = float(np.log(y_train.mean() / (1 - y_train.mean())))

        for _ in range(self.n_iterations):
            probabilities = sigmoid(x_scaled @ self.weights_ + self.intercept_)
            error = probabilities - y_train
            weight_gradient = (x_scaled.T @ error) / len(y_train)
            weight_gradient += self.l2_penalty * self.weights_ / len(y_train)
            intercept_gradient = error.mean()

            self.weights_ -= self.learning_rate * weight_gradient
            self.intercept_ -= self.learning_rate * intercept_gradient

    def _scale(self, x_values: np.ndarray) -> np.ndarray:
        return (x_values - self.mean_) / self.std_

    def predict_proba(self, x_values: np.ndarray) -> np.ndarray:
        x_scaled = self._scale(x_values)
        return sigmoid(x_scaled @ self.weights_ + self.intercept_)


@dataclass
class GradientBoostingStumps:
    """Simple gradient boosting classifier using one-level decision trees."""

    n_estimators: int = 120
    learning_rate: float = 0.05
    n_thresholds: int = 20

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, feature_names: list[str]) -> None:
        positive_rate = np.clip(y_train.mean(), 1e-6, 1 - 1e-6)
        self.initial_log_odds_ = float(np.log(positive_rate / (1 - positive_rate)))
        self.stumps_: list[tuple[int, float, float, float]] = []
        self.feature_importances_ = np.zeros(x_train.shape[1])

        raw_predictions = np.full(len(y_train), self.initial_log_odds_)

        for _ in range(self.n_estimators):
            probabilities = sigmoid(raw_predictions)
            residuals = y_train - probabilities
            stump = self._best_stump(x_train, residuals)
            feature_index, threshold, left_value, right_value, improvement = stump

            update = np.where(
                x_train[:, feature_index] <= threshold,
                left_value,
                right_value,
            )
            raw_predictions += self.learning_rate * update
            self.stumps_.append((feature_index, threshold, left_value, right_value))
            self.feature_importances_[feature_index] += improvement

        total_importance = self.feature_importances_.sum()
        if total_importance > 0:
            self.feature_importances_ = self.feature_importances_ / total_importance
        self.feature_names_ = feature_names

    def _best_stump(self, x_train: np.ndarray, residuals: np.ndarray) -> tuple[int, float, float, float, float]:
        base_error = float(np.sum((residuals - residuals.mean()) ** 2))
        best = (0, 0.0, residuals.mean(), residuals.mean(), 0.0)
        best_error = float("inf")

        for feature_index in range(x_train.shape[1]):
            feature_values = x_train[:, feature_index]
            thresholds = np.unique(
                np.quantile(
                    feature_values,
                    np.linspace(0.05, 0.95, self.n_thresholds),
                )
            )

            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                if not left_mask.any() or not right_mask.any():
                    continue

                left_value = residuals[left_mask].mean()
                right_value = residuals[right_mask].mean()
                error = np.sum((residuals[left_mask] - left_value) ** 2)
                error += np.sum((residuals[right_mask] - right_value) ** 2)

                if error < best_error:
                    improvement = max(base_error - float(error), 0.0)
                    best = (
                        feature_index,
                        float(threshold),
                        float(left_value),
                        float(right_value),
                        improvement,
                    )
                    best_error = float(error)

        return best

    def predict_proba(self, x_values: np.ndarray) -> np.ndarray:
        raw_predictions = np.full(len(x_values), self.initial_log_odds_)
        for feature_index, threshold, left_value, right_value in self.stumps_:
            update = np.where(
                x_values[:, feature_index] <= threshold,
                left_value,
                right_value,
            )
            raw_predictions += self.learning_rate * update
        return sigmoid(raw_predictions)


def load_features() -> pd.DataFrame:
    """Load model-ready features."""
    return pd.read_csv(FEATURES_PATH, parse_dates=["game_date"])


def assign_split(features: pd.DataFrame) -> pd.Series:
    """Assign time-based train, validation, and test labels."""
    split = pd.Series(index=features.index, dtype="object")
    split[features["season"].between(2019, 2022)] = "train"
    split[features["season"] == 2023] = "validation"
    split[features["season"] == 2024] = "test"
    return split


def get_feature_columns(features: pd.DataFrame) -> list[str]:
    """Select numeric model features while excluding identifiers and target."""
    candidate_columns = [
        column for column in features.columns if column not in EXCLUDED_FEATURE_COLUMNS
    ]
    return [
        column
        for column in candidate_columns
        if pd.api.types.is_numeric_dtype(features[column])
    ]


def add_metric_row(
    rows: list[dict],
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    """Append one metrics row."""
    rows.append(
        {
            "model_name": model_name,
            "split": split_name,
            **calculate_metrics(y_true, y_prob),
            "n_games": len(y_true),
        }
    )


def build_feature_importance(
    feature_columns: list[str],
    logistic_model: LogisticRegressionNumpy,
    gradient_boosting_model: GradientBoostingStumps,
) -> pd.DataFrame:
    """Create coefficient and feature-importance output."""
    rows = []
    for feature, coefficient in zip(feature_columns, logistic_model.weights_):
        rows.append(
            {
                "model_name": "Logistic Regression",
                "feature": feature,
                "importance_type": "coefficient",
                "value": coefficient,
            }
        )

    for feature, importance in zip(feature_columns, gradient_boosting_model.feature_importances_):
        rows.append(
            {
                "model_name": "Gradient Boosting",
                "feature": feature,
                "importance_type": "feature_importance",
                "value": importance,
            }
        )

    return pd.DataFrame(rows)


def try_save_best_model(best_model_name: str, best_model: object, feature_columns: list[str]) -> str:
    """Save the best model if joblib is available; otherwise report why not."""
    try:
        import joblib
    except ImportError:
        return "Skipped best_model.joblib because joblib is not installed."

    model_package = {
        "model_name": best_model_name,
        "model": best_model,
        "feature_columns": feature_columns,
    }
    joblib.dump(model_package, BEST_MODEL_OUTPUT_PATH)
    return f"Saved best model to {BEST_MODEL_OUTPUT_PATH}"


def train_and_evaluate(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Train models, generate predictions, and calculate metrics."""
    features = features.copy()
    features["split"] = assign_split(features)
    if features["split"].isna().any():
        raise ValueError("Some rows were not assigned to train, validation, or test.")

    feature_columns = get_feature_columns(features)
    train_mask = features["split"] == "train"
    x_train = features.loc[train_mask, feature_columns].to_numpy(dtype=float)
    y_train = features.loc[train_mask, "home_win"].to_numpy(dtype=int)

    logistic_model = LogisticRegressionNumpy()
    logistic_model.fit(x_train, y_train)

    gradient_boosting_model = GradientBoostingStumps()
    gradient_boosting_model.fit(x_train, y_train, feature_columns)

    predictions = features[ID_COLUMNS + ["split"]].copy()
    x_all = features[feature_columns].to_numpy(dtype=float)
    predictions["logistic_prob"] = logistic_model.predict_proba(x_all)
    predictions["gradient_boosting_prob"] = gradient_boosting_model.predict_proba(x_all)

    train_home_win_rate = y_train.mean()
    predictions["naive_train_home_rate_prob"] = train_home_win_rate
    predictions["baseline_50_prob"] = 0.50

    model_probability_columns = {
        "Logistic Regression": "logistic_prob",
        "Gradient Boosting": "gradient_boosting_prob",
        "Elo Baseline": "elo_home_prob",
        "Naive Train Home Rate": "naive_train_home_rate_prob",
        "Baseline 0.50": "baseline_50_prob",
    }

    metric_rows = []
    for split_name in ["train", "validation", "test"]:
        split_data = predictions[predictions["split"] == split_name]
        y_true = split_data["home_win"].to_numpy(dtype=int)
        for model_name, probability_column in model_probability_columns.items():
            add_metric_row(
                metric_rows,
                model_name,
                split_name,
                y_true,
                split_data[probability_column].to_numpy(dtype=float),
            )

    metrics = pd.DataFrame(metric_rows)
    feature_importance = build_feature_importance(
        feature_columns,
        logistic_model,
        gradient_boosting_model,
    )

    validation_metrics = metrics[metrics["split"] == "validation"]
    supervised_validation = validation_metrics[
        validation_metrics["model_name"].isin(["Logistic Regression", "Gradient Boosting"])
    ]
    best_model_name = supervised_validation.sort_values("log_loss").iloc[0]["model_name"]
    best_model = (
        logistic_model
        if best_model_name == "Logistic Regression"
        else gradient_boosting_model
    )
    save_message = try_save_best_model(best_model_name, best_model, feature_columns)

    summary = build_summary(metrics, best_model_name, feature_columns, save_message)
    return predictions, metrics, feature_importance, summary


def build_summary(
    metrics: pd.DataFrame,
    best_model_name: str,
    feature_columns: list[str],
    save_message: str,
) -> str:
    """Build a readable model comparison summary."""
    validation = metrics[metrics["split"] == "validation"].sort_values("log_loss")
    test = metrics[metrics["split"] == "test"].sort_values("log_loss")

    lines = [
        "Model comparison summary",
        "========================",
        "",
        "Splits:",
        "- Train: 2019-2022",
        "- Validation: 2023",
        "- Test: 2024",
        "",
        f"Feature count: {len(feature_columns)}",
        "Feature columns:",
        "\n".join(feature_columns),
        "",
        "Validation metrics:",
        validation.to_string(index=False),
        "",
        "Test metrics:",
        test.to_string(index=False),
        "",
        f"Best supervised model by validation log loss: {best_model_name}",
        save_message,
    ]
    return "\n".join(lines)


def save_outputs(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    summary: str,
) -> None:
    """Save prediction, metric, importance, and summary artifacts."""
    prediction_output_columns = [
        "game_date",
        "season",
        "game_pk",
        "home_team",
        "away_team",
        "home_win",
        "elo_home_prob",
        "logistic_prob",
        "gradient_boosting_prob",
        "split",
    ]

    PREDICTIONS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions[prediction_output_columns].to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    feature_importance.to_csv(IMPORTANCE_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")


def print_report(metrics: pd.DataFrame, summary: str) -> None:
    """Print validation and test metrics clearly."""
    for split_name in ["validation", "test"]:
        print(f"\n{split_name.title()} metrics")
        split_metrics = metrics[metrics["split"] == split_name].sort_values("log_loss")
        print(split_metrics.to_string(index=False))

    best_line = [
        line for line in summary.splitlines() if line.startswith("Best supervised model")
    ][0]
    print(f"\n{best_line}")


def main() -> None:
    """Train supervised models and save comparison artifacts."""
    features = load_features()
    predictions, metrics, feature_importance, summary = train_and_evaluate(features)
    save_outputs(predictions, metrics, feature_importance, summary)
    print_report(metrics, summary)
    print(f"\nSaved predictions to {PREDICTIONS_OUTPUT_PATH}")
    print(f"Saved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved feature importance to {IMPORTANCE_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
