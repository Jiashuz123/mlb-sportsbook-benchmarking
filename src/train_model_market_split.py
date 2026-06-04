"""Train supervised models for the Kaggle sportsbook benchmark split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from train_model import (
    EXCLUDED_FEATURE_COLUMNS,
    GradientBoostingStumps,
    LogisticRegressionNumpy,
    calculate_metrics,
    get_feature_columns,
)


FEATURES_PATH = Path("data/processed/features.csv")
PREDICTIONS_OUTPUT_PATH = Path("outputs/kaggle_market_split_model_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/kaggle_market_split_model_metrics.csv")

ID_COLUMNS = [
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
    "home_win",
    "elo_home_prob",
]


def assign_market_split(features: pd.DataFrame) -> pd.Series:
    """Assign benchmark splits without using 2021 labels for fitting."""
    split = pd.Series("excluded", index=features.index, dtype="object")
    split[features["season"].between(2012, 2018)] = "train"
    split[features["season"] == 2019] = "validation"
    split[features["season"] == 2020] = "excluded_2020"
    split[features["season"] == 2021] = "test"
    return split


def add_metric_row(
    rows: list[dict],
    model_name: str,
    split_name: str,
    y_true,
    y_prob,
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


def train_market_split(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train models and evaluate them on the market benchmark splits."""
    features = features.copy()
    features["split"] = assign_market_split(features)
    feature_columns = [
        column
        for column in get_feature_columns(features)
        if column not in EXCLUDED_FEATURE_COLUMNS
    ]

    train_data = features[features["split"] == "train"].copy()
    x_train = train_data[feature_columns].to_numpy(dtype=float)
    y_train = train_data["home_win"].to_numpy(dtype=int)

    logistic_model = LogisticRegressionNumpy()
    logistic_model.fit(x_train, y_train)

    gradient_boosting_model = GradientBoostingStumps()
    gradient_boosting_model.fit(x_train, y_train, feature_columns)

    x_all = features[feature_columns].to_numpy(dtype=float)
    predictions = features[ID_COLUMNS + ["split"]].copy()
    predictions["logistic_prob"] = logistic_model.predict_proba(x_all)
    predictions["gradient_boosting_prob"] = gradient_boosting_model.predict_proba(x_all)
    predictions["naive_train_home_rate_prob"] = y_train.mean()
    predictions["baseline_50_prob"] = 0.50

    model_columns = {
        "Logistic Regression": "logistic_prob",
        "Gradient Boosting": "gradient_boosting_prob",
        "Elo Baseline": "elo_home_prob",
        "Naive Train Home Rate": "naive_train_home_rate_prob",
        "Baseline 0.50": "baseline_50_prob",
    }

    metric_rows = []
    for split_name in ["train", "validation", "excluded_2020", "test"]:
        split_data = predictions[predictions["split"] == split_name]
        if split_data.empty:
            continue
        y_true = split_data["home_win"].to_numpy(dtype=int)
        for model_name, probability_column in model_columns.items():
            add_metric_row(
                metric_rows,
                model_name,
                split_name,
                y_true,
                split_data[probability_column].to_numpy(dtype=float),
            )

    return predictions, pd.DataFrame(metric_rows)


def main() -> None:
    """Train market-split models and save outputs."""
    features = pd.read_csv(FEATURES_PATH, parse_dates=["game_date"])
    predictions, metrics = train_market_split(features)
    PREDICTIONS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)

    print("Validation metrics")
    print(metrics[metrics["split"] == "validation"].sort_values("log_loss").to_string(index=False))
    print("\n2021 test metrics")
    print(metrics[metrics["split"] == "test"].sort_values("log_loss").to_string(index=False))
    print(f"\nSaved predictions to {PREDICTIONS_OUTPUT_PATH}")
    print(f"Saved metrics to {METRICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
