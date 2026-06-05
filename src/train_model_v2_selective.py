"""Train v2 selective sportsbook models only when real advanced data exists."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from train_model import LogisticRegressionNumpy, calculate_metrics, get_feature_columns
from train_market_residual import BoundedResidualLogitModel, safe_logit


FEATURES_PATH = Path("data/processed/features_model_v2.csv")
PREDICTIONS_OUTPUT_PATH = Path("outputs/model_v2_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/model_v2_metrics.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/model_v2_summary.txt")

FOLDS = [
    {"fold": 1, "train_start": 2012, "train_end": 2016, "validation": 2017, "test": 2018},
    {"fold": 2, "train_start": 2012, "train_end": 2017, "validation": 2018, "test": 2019},
    {"fold": 3, "train_start": 2012, "train_end": 2018, "validation": 2019, "test": 2021},
]
ADVANCED_SOURCE_COLUMNS = [
    "odds_feature_source",
    "lineup_feature_source",
    "platoon_feature_source",
    "statcast_feature_source",
    "weather_park_feature_source",
    "injury_news_feature_source",
]
EXCLUDE_COLUMNS = {
    "home_win",
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
    "home_starter_name",
    "away_starter_name",
}


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Calculate Brier Skill Score."""
    if reference_brier == 0:
        return np.nan
    return float(1 - model_brier / reference_brier)


def has_real_advanced_group(features: pd.DataFrame) -> tuple[bool, dict]:
    """Return whether any new advanced feature group is real."""
    statuses = {}
    for column in ADVANCED_SOURCE_COLUMNS:
        if column in features.columns:
            values = sorted(str(value) for value in features[column].dropna().unique())
            statuses[column] = values
    real_exists = any(any(value.startswith("real") for value in values) for values in statuses.values())
    return real_exists, statuses


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Select numeric model features while excluding identifiers/evaluation-only fields."""
    columns = []
    for column in get_feature_columns(features):
        if column in EXCLUDE_COLUMNS:
            continue
        if "_evaluation_only" in column:
            continue
        if column.startswith("close_market"):
            continue
        if pd.api.types.is_numeric_dtype(features[column]):
            columns.append(column)
    return columns


def add_metric(rows: list[dict], fold: dict, model_name: str, y_true: np.ndarray, y_prob: np.ndarray, market_prob: np.ndarray) -> None:
    """Append one metric row."""
    metrics = calculate_metrics(y_true, y_prob)
    market_brier = calculate_metrics(y_true, market_prob)["brier_score"]
    rows.append(
        {
            "fold": fold["fold"],
            "test_year": fold["test"],
            "model_name": model_name,
            **metrics,
            "brier_skill_vs_sportsbook": brier_skill_score(metrics["brier_score"], market_brier),
            "n_games": len(y_true),
        }
    )


def skip_outputs(features: pd.DataFrame, statuses: dict) -> None:
    """Write warning outputs when all advanced groups are placeholders."""
    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "status": "skipped",
                "reason": "All advanced feature groups are placeholder or missing. No v2 model was trained.",
            }
        ]
    ).to_csv(METRICS_OUTPUT_PATH, index=False)
    features.head(0).to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    lines = [
        "Model v2 summary",
        "================",
        "",
        "Training skipped.",
        "Reason: all new advanced feature groups are placeholder or missing.",
        "No model-improvement claim can be made from placeholder scaffolding.",
        "",
        "Advanced source statuses:",
    ]
    for column, values in statuses.items():
        lines.append(f"- {column}: {values}")
    SUMMARY_OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def run_training(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Train v2 models if real advanced feature groups exist."""
    columns = feature_columns(features)
    metric_rows = []
    prediction_rows = []
    features = features.sort_values(["game_date", "game_pk"]).reset_index(drop=True)
    for fold in FOLDS:
        train = features[features["season"].between(fold["train_start"], fold["train_end"])].copy()
        validation = features[features["season"] == fold["validation"]].copy()
        test = features[features["season"] == fold["test"]].copy()
        x_train = train[columns].to_numpy(dtype=float)
        y_train = train["home_win"].to_numpy(dtype=int)
        x_validation = validation[columns].to_numpy(dtype=float)
        y_validation = validation["home_win"].to_numpy(dtype=int)
        x_test = test[columns].to_numpy(dtype=float)
        y_test = test["home_win"].to_numpy(dtype=int)

        best_l2 = 1.0
        best_loss = float("inf")
        best_model = None
        for l2 in [0.01, 0.1, 1.0, 5.0]:
            model = LogisticRegressionNumpy(learning_rate=0.1, n_iterations=1500, l2_penalty=l2)
            model.fit(x_train, y_train)
            validation_prob = model.predict_proba(x_validation)
            loss = calculate_metrics(y_validation, validation_prob)["log_loss"]
            if loss < best_loss:
                best_loss = loss
                best_l2 = l2
                best_model = model

        v2_prob = best_model.predict_proba(x_test)
        market_prob = test["market_home_prob"].to_numpy(dtype=float) if "market_home_prob" in test else test["consensus_home_prob"].to_numpy(dtype=float)
        add_metric(metric_rows, fold, "Sportsbook Market", y_test, market_prob, market_prob)
        add_metric(metric_rows, fold, f"V2 Model l2={best_l2}", y_test, v2_prob, market_prob)

        residual = BoundedResidualLogitModel(max_adjustment=0.10, l2_penalty=5.0)
        residual.fit(x_train, safe_logit(train["market_home_prob"].to_numpy(dtype=float)), y_train)
        residual_prob = residual.predict_proba(x_test, safe_logit(market_prob))
        add_metric(metric_rows, fold, "V2 Market Residual", y_test, residual_prob, market_prob)

        out = test[["game_date", "season", "game_pk", "home_team", "away_team", "home_win"]].copy()
        out["fold"] = fold["fold"]
        out["market_home_prob"] = market_prob
        out["v2_model_prob"] = v2_prob
        out["v2_residual_prob"] = residual_prob
        prediction_rows.append(out)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    wins = metrics[(metrics["model_name"].str.contains("V2")) & (metrics["brier_skill_vs_sportsbook"] > 0)]
    summary = "\n".join(
        [
            "Model v2 summary",
            "================",
            "",
            "Training ran because at least one advanced feature group was real.",
            f"Numeric feature count: {len(columns)}",
            f"V2 rows beating sportsbook on Brier Skill Score: {len(wins)}",
            "",
            metrics.to_string(index=False),
            "",
            "No improvement claim should be made unless walk-forward results are stable across folds.",
        ]
    )
    return metrics, predictions, summary


def main() -> None:
    """Train or skip v2 model depending on real advanced feature availability."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"{FEATURES_PATH} not found. Run build_master_feature_table_v2.py first.")
    features = pd.read_csv(FEATURES_PATH, parse_dates=["game_date"])
    real_exists, statuses = has_real_advanced_group(features)
    PREDICTIONS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not real_exists:
        skip_outputs(features, statuses)
        return
    metrics, predictions, summary = run_training(features)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    predictions.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
