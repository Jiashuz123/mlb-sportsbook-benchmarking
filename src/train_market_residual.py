"""Train first market-residual models for the Kaggle sportsbook benchmark.

The experiment treats sportsbook probability as the base forecast and tests
whether existing pre-game features can add a small, leakage-safe adjustment.
No 2021 labels are used for training, calibration, blend fitting, or model
selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PREDICTIONS_PATH = Path("outputs/kaggle_predictions_with_market.csv")
FEATURES_PATH = Path("data/processed/features_2012_2021_kaggle_benchmark.csv")
PREDICTIONS_OUTPUT_PATH = Path("outputs/market_residual_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/market_residual_metrics.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/market_residual_summary.txt")
CALIBRATION_TABLE_OUTPUT_PATH = Path("outputs/market_residual_calibration_table.csv")

ID_COLUMNS = [
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
    "home_win",
    "split",
]
EXCLUDED_FEATURE_COLUMNS = set(ID_COLUMNS) | {
    "home_score",
    "away_score",
    "market_home_prob",
    "market_away_prob",
    "calibrated_model_prob",
    "calibrated_logistic_prob",
    "platt_calibrated_prob",
    "logistic_prob",
    "gradient_boosting_prob",
}


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Stable logistic sigmoid."""
    return 1 / (1 + np.exp(-np.clip(values, -35, 35)))


def safe_logit(probabilities: pd.Series | np.ndarray) -> np.ndarray:
    """Convert probabilities to logits while avoiding infinities."""
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities))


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


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Calculate Brier Skill Score relative to a reference forecast."""
    if reference_brier == 0:
        return np.nan
    return 1 - (model_brier / reference_brier)


@dataclass
class StandardScaler:
    """Minimal train-only feature standardizer."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> None:
        self.mean_ = values.mean(axis=0)
        self.std_ = values.std(axis=0)
        self.std_[self.std_ == 0] = 1

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise ValueError("Scaler has not been fitted.")
        return (values - self.mean_) / self.std_


@dataclass
class LogisticRegressionNumpy:
    """Small logistic regression model trained with gradient descent."""

    learning_rate: float = 0.05
    n_iterations: int = 2500
    l2_penalty: float = 0.1

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.scaler_ = StandardScaler()
        self.scaler_.fit(x_train)
        x_scaled = self.scaler_.transform(x_train)
        self.weights_ = np.zeros(x_scaled.shape[1])
        positive_rate = np.clip(y_train.mean(), 1e-6, 1 - 1e-6)
        self.intercept_ = float(np.log(positive_rate / (1 - positive_rate)))

        for _ in range(self.n_iterations):
            probabilities = sigmoid(x_scaled @ self.weights_ + self.intercept_)
            error = probabilities - y_train
            weight_gradient = (x_scaled.T @ error) / len(y_train)
            weight_gradient += self.l2_penalty * self.weights_ / len(y_train)
            self.weights_ -= self.learning_rate * weight_gradient
            self.intercept_ -= self.learning_rate * error.mean()

    def predict_proba(self, x_values: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler_.transform(x_values)
        return sigmoid(x_scaled @ self.weights_ + self.intercept_)


@dataclass
class BoundedResidualLogitModel:
    """Learn a bounded adjustment around sportsbook market logit."""

    max_adjustment: float = 0.10
    learning_rate: float = 0.03
    n_iterations: int = 2500
    l2_penalty: float = 5.0

    def fit(self, x_train: np.ndarray, market_logit: np.ndarray, y_train: np.ndarray) -> None:
        self.scaler_ = StandardScaler()
        self.scaler_.fit(x_train)
        x_scaled = self.scaler_.transform(x_train)
        self.weights_ = np.zeros(x_scaled.shape[1])
        self.intercept_ = 0.0

        for _ in range(self.n_iterations):
            raw_adjustment = x_scaled @ self.weights_ + self.intercept_
            tanh_adjustment = np.tanh(raw_adjustment)
            adjustment = self.max_adjustment * tanh_adjustment
            probabilities = sigmoid(market_logit + adjustment)
            error = probabilities - y_train
            adjustment_gradient = error * self.max_adjustment * (1 - tanh_adjustment**2)
            weight_gradient = (x_scaled.T @ adjustment_gradient) / len(y_train)
            weight_gradient += self.l2_penalty * self.weights_ / len(y_train)
            intercept_gradient = adjustment_gradient.mean()
            self.weights_ -= self.learning_rate * weight_gradient
            self.intercept_ -= self.learning_rate * intercept_gradient

    def predict_adjustment(self, x_values: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler_.transform(x_values)
        raw_adjustment = x_scaled @ self.weights_ + self.intercept_
        return self.max_adjustment * np.tanh(raw_adjustment)

    def predict_proba(self, x_values: np.ndarray, market_logit: np.ndarray) -> np.ndarray:
        return sigmoid(market_logit + self.predict_adjustment(x_values))


def assign_split(data: pd.DataFrame) -> pd.Series:
    """Use the Kaggle benchmark split."""
    split = pd.Series("excluded", index=data.index, dtype="object")
    split[data["season"].between(2012, 2018)] = "train"
    split[data["season"] == 2019] = "validation"
    split[data["season"] == 2020] = "excluded_2020"
    split[data["season"] == 2021] = "test"
    return split


def load_and_merge_inputs() -> tuple[pd.DataFrame, list[str]]:
    """Load market predictions and benchmark features."""
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["game_date"])
    features = pd.read_csv(FEATURES_PATH, parse_dates=["game_date"])

    feature_columns = [
        column
        for column in features.columns
        if column not in EXCLUDED_FEATURE_COLUMNS
        and column not in predictions.columns
        and pd.api.types.is_numeric_dtype(features[column])
    ]
    merge_columns = [
        "game_date",
        "season",
        "game_pk",
        "home_team",
        "away_team",
    ]
    data = predictions.merge(
        features[merge_columns + feature_columns],
        on=merge_columns,
        how="left",
        validate="one_to_one",
    )
    data = data[
        data["has_real_market_prob"].fillna(False).astype(bool)
        & ~data["is_synthetic_odds"].fillna(False).astype(bool)
    ].copy()
    data["split"] = assign_split(data)
    data["market_logit"] = safe_logit(data["market_home_prob"])
    data = data.dropna(subset=["market_home_prob", "calibrated_model_prob"] + feature_columns)
    return data.sort_values(["game_date", "game_pk"]).reset_index(drop=True), feature_columns


def choose_full_logistic_model(
    data: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[LogisticRegressionNumpy, float]:
    """Choose full logistic L2 strength on validation log loss."""
    train = data[data["split"] == "train"]
    validation = data[data["split"] == "validation"]
    x_train = train[["market_logit"] + feature_columns].to_numpy(dtype=float)
    y_train = train["home_win"].to_numpy(dtype=int)
    x_validation = validation[["market_logit"] + feature_columns].to_numpy(dtype=float)
    y_validation = validation["home_win"].to_numpy(dtype=int)

    best_model = None
    best_l2 = None
    best_log_loss = float("inf")
    for l2_penalty in [0.0, 0.01, 0.1, 1.0]:
        model = LogisticRegressionNumpy(l2_penalty=l2_penalty)
        model.fit(x_train, y_train)
        metrics = calculate_metrics(y_validation, model.predict_proba(x_validation))
        if metrics["log_loss"] < best_log_loss:
            best_model = model
            best_l2 = l2_penalty
            best_log_loss = metrics["log_loss"]
    return best_model, float(best_l2)


def choose_residual_model(
    data: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[BoundedResidualLogitModel, dict[str, float]]:
    """Choose bounded residual hyperparameters on validation log loss."""
    train = data[data["split"] == "train"]
    validation = data[data["split"] == "validation"]
    x_train = train[feature_columns].to_numpy(dtype=float)
    y_train = train["home_win"].to_numpy(dtype=int)
    market_logit_train = train["market_logit"].to_numpy(dtype=float)
    x_validation = validation[feature_columns].to_numpy(dtype=float)
    y_validation = validation["home_win"].to_numpy(dtype=int)
    market_logit_validation = validation["market_logit"].to_numpy(dtype=float)

    best_model = None
    best_params = {}
    best_log_loss = float("inf")
    for max_adjustment in [0.05, 0.10, 0.20]:
        for l2_penalty in [1.0, 5.0, 10.0]:
            model = BoundedResidualLogitModel(
                max_adjustment=max_adjustment,
                l2_penalty=l2_penalty,
            )
            model.fit(x_train, market_logit_train, y_train)
            metrics = calculate_metrics(
                y_validation,
                model.predict_proba(x_validation, market_logit_validation),
            )
            if metrics["log_loss"] < best_log_loss:
                best_model = model
                best_params = {
                    "max_adjustment": max_adjustment,
                    "l2_penalty": l2_penalty,
                    "validation_log_loss": metrics["log_loss"],
                }
                best_log_loss = metrics["log_loss"]
    return best_model, best_params


def add_predictions(
    data: pd.DataFrame,
    feature_columns: list[str],
    full_model: LogisticRegressionNumpy,
    residual_model: BoundedResidualLogitModel,
) -> pd.DataFrame:
    """Add model probability columns to all benchmark rows."""
    predictions = data.copy()
    full_x = predictions[["market_logit"] + feature_columns].to_numpy(dtype=float)
    residual_x = predictions[feature_columns].to_numpy(dtype=float)
    market_logit = predictions["market_logit"].to_numpy(dtype=float)
    predictions["full_market_logit_model_prob"] = full_model.predict_proba(full_x)
    predictions["residual_adjustment_logit"] = residual_model.predict_adjustment(residual_x)
    predictions["residual_model_prob"] = residual_model.predict_proba(residual_x, market_logit)
    predictions["blend_95_5_prob"] = (
        0.95 * predictions["market_home_prob"] + 0.05 * predictions["calibrated_model_prob"]
    )
    return predictions


def build_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Evaluate benchmark and residual probabilities."""
    rows = []
    model_columns = {
        "Sportsbook Market": "market_home_prob",
        "Standalone Calibrated Model": "calibrated_model_prob",
        "95/5 Blend": "blend_95_5_prob",
        "Market Logit + Features": "full_market_logit_model_prob",
        "Bounded Residual Model": "residual_model_prob",
    }
    for split_name in ["validation", "test"]:
        split_data = predictions[predictions["split"] == split_name]
        y_true = split_data["home_win"].to_numpy(dtype=int)
        market_brier = calculate_metrics(
            y_true,
            split_data["market_home_prob"].to_numpy(dtype=float),
        )["brier_score"]
        for model_name, probability_column in model_columns.items():
            metrics = calculate_metrics(
                y_true,
                split_data[probability_column].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "model_name": model_name,
                    "split": split_name,
                    **metrics,
                    "brier_skill_vs_sportsbook": brier_skill_score(
                        metrics["brier_score"],
                        market_brier,
                    ),
                    "n_games": len(split_data),
                }
            )
    return pd.DataFrame(rows)


def build_calibration_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Build a 10-bucket calibration table for 2021 residual predictions."""
    test = predictions[predictions["split"] == "test"].copy()
    test["probability_bucket"] = pd.cut(
        test["residual_model_prob"],
        bins=[index / 10 for index in range(11)],
        include_lowest=True,
    )
    return (
        test.groupby("probability_bucket", observed=False)
        .agg(
            n_games=("home_win", "size"),
            avg_predicted_probability=("residual_model_prob", "mean"),
            actual_home_win_rate=("home_win", "mean"),
        )
        .reset_index()
    )


def build_summary(
    metrics: pd.DataFrame,
    calibration_table: pd.DataFrame,
    full_l2: float,
    residual_params: dict[str, float],
    feature_columns: list[str],
) -> str:
    """Build an honest experiment summary."""
    validation_metrics = metrics[metrics["split"] == "validation"].sort_values("log_loss")
    test_metrics = metrics[metrics["split"] == "test"].sort_values("log_loss")
    sportsbook_test = test_metrics[test_metrics["model_name"] == "Sportsbook Market"].iloc[0]
    residual_test = test_metrics[test_metrics["model_name"] == "Bounded Residual Model"].iloc[0]
    residual_validation = validation_metrics[
        validation_metrics["model_name"] == "Bounded Residual Model"
    ].iloc[0]
    sportsbook_validation = validation_metrics[
        validation_metrics["model_name"] == "Sportsbook Market"
    ].iloc[0]

    stable_edge = (
        residual_validation["log_loss"] < sportsbook_validation["log_loss"]
        and residual_test["log_loss"] < sportsbook_test["log_loss"]
    )
    conclusion = (
        "The bounded residual model beat the sportsbook on validation and test log loss."
        if stable_edge
        else "Do not claim market-beating performance: the bounded residual model did not beat the sportsbook on both validation and test."
    )

    lines = [
        "Market residual experiment summary",
        "==================================",
        "",
        "Input: Kaggle predictions with market odds plus leakage-safe 2012-2021 features.",
        "Split: train 2012-2018, validation 2019, test 2021; 2020 excluded from final benchmark.",
        "No 2021 labels were used for training, calibration, blend fitting, or model selection.",
        "",
        f"Feature count: {len(feature_columns)}",
        f"Selected full logistic L2 penalty: {full_l2}",
        f"Selected residual params: {residual_params}",
        "",
        "Validation metrics:",
        validation_metrics.to_string(index=False),
        "",
        "2021 test metrics:",
        test_metrics.to_string(index=False),
        "",
        "2021 residual calibration table:",
        calibration_table.to_string(index=False),
        "",
        f"Conclusion: {conclusion}",
    ]
    return "\n".join(lines)


def save_outputs(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    calibration_table: pd.DataFrame,
    summary: str,
) -> None:
    """Save residual experiment artifacts."""
    PREDICTIONS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prediction_columns = ID_COLUMNS + [
        "market_home_prob",
        "calibrated_model_prob",
        "blend_95_5_prob",
        "full_market_logit_model_prob",
        "residual_adjustment_logit",
        "residual_model_prob",
    ]
    predictions[prediction_columns].to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    calibration_table.to_csv(CALIBRATION_TABLE_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")


def main() -> None:
    """Train and evaluate first market-residual model experiment."""
    data, feature_columns = load_and_merge_inputs()
    full_model, full_l2 = choose_full_logistic_model(data, feature_columns)
    residual_model, residual_params = choose_residual_model(data, feature_columns)
    predictions = add_predictions(data, feature_columns, full_model, residual_model)
    metrics = build_metrics(predictions)
    calibration_table = build_calibration_table(predictions)
    summary = build_summary(
        metrics,
        calibration_table,
        full_l2,
        residual_params,
        feature_columns,
    )
    save_outputs(predictions, metrics, calibration_table, summary)
    print(summary)
    print(f"\nSaved predictions to {PREDICTIONS_OUTPUT_PATH}")
    print(f"Saved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved calibration table to {CALIBRATION_TABLE_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
