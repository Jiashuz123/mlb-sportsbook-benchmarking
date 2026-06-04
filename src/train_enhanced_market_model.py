"""Train enhanced sportsbook benchmark models with pitcher/bullpen features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrate import PlattCalibrator
from train_market_residual import BoundedResidualLogitModel, safe_logit
from train_model import LogisticRegressionNumpy, calculate_metrics, get_feature_columns


FEATURES_PATH = Path("data/processed/features_market_enhanced.csv")
ODDS_PATH = Path("data/processed/kaggle_market_odds_standardized.csv")
OLD_PREDICTIONS_PATH = Path("outputs/kaggle_predictions_with_market.csv")
METRICS_OUTPUT_PATH = Path("outputs/enhanced_market_model_metrics.csv")
PREDICTIONS_OUTPUT_PATH = Path("outputs/enhanced_market_model_predictions.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/enhanced_market_model_summary.txt")

FOLDS = [
    {"fold": 1, "train_start": 2012, "train_end": 2016, "validation": 2017, "test": 2018},
    {"fold": 2, "train_start": 2012, "train_end": 2017, "validation": 2018, "test": 2019},
    {"fold": 3, "train_start": 2012, "train_end": 2018, "validation": 2019, "test": 2021},
]
ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team", "home_win"]
EXCLUDED_FEATURE_COLUMNS = set(ID_COLUMNS) | {
    "pitcher_feature_source",
    "bullpen_feature_source",
    "home_starter_name",
    "away_starter_name",
    "market_home_prob",
    "market_away_prob",
    "is_synthetic_odds",
}


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Calculate Brier Skill Score against sportsbook."""
    if reference_brier == 0:
        return np.nan
    return 1 - (model_brier / reference_brier)


def load_data() -> tuple[pd.DataFrame, list[str], bool]:
    """Load enhanced features, merge market odds, and return numeric feature columns."""
    features = pd.read_csv(FEATURES_PATH, parse_dates=["game_date"])
    odds = pd.read_csv(ODDS_PATH, parse_dates=["game_date"])
    old_predictions = (
        pd.read_csv(OLD_PREDICTIONS_PATH, parse_dates=["game_date"])
        if OLD_PREDICTIONS_PATH.exists()
        else pd.DataFrame()
    )
    merge_keys = ["game_date", "season", "home_team", "away_team"]
    data = features.merge(
        odds[
            [
                "game_date",
                "season",
                "home_team",
                "away_team",
                "market_home_prob",
                "market_away_prob",
                "is_synthetic_odds",
            ]
        ],
        on=merge_keys,
        how="inner",
        validate="many_to_one",
    )
    if not old_predictions.empty and "calibrated_model_prob" in old_predictions.columns:
        data = data.merge(
            old_predictions[["game_pk", "calibrated_model_prob"]],
            on="game_pk",
            how="left",
            validate="one_to_one",
        )
    else:
        data["calibrated_model_prob"] = np.nan

    data = data[~data["is_synthetic_odds"].fillna(False).astype(bool)].copy()
    data["market_logit"] = safe_logit(data["market_home_prob"])
    real_features_available = (
        "pitcher_feature_source" in data.columns
        and "bullpen_feature_source" in data.columns
        and set(data["pitcher_feature_source"]) == {"real_logs"}
        and set(data["bullpen_feature_source"]) == {"real_logs"}
    )
    feature_columns = [
        column
        for column in get_feature_columns(data)
        if column not in EXCLUDED_FEATURE_COLUMNS
        and column != "calibrated_model_prob"
        and pd.api.types.is_numeric_dtype(data[column])
    ]
    return data.sort_values(["game_date", "game_pk"]).reset_index(drop=True), feature_columns, real_features_available


def add_metric_row(
    rows: list[dict],
    fold: dict,
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    market_prob: np.ndarray,
    selected_alpha: float,
) -> None:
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
            "selected_alpha": selected_alpha,
            "beat_sportsbook_on_fold": np.nan,
            "n_games": len(y_true),
        }
    )


def select_alpha(validation: pd.DataFrame) -> float:
    """Select enhanced blend alpha on validation log loss."""
    y_true = validation["home_win"].to_numpy(dtype=int)
    best_alpha = 1.0
    best_loss = float("inf")
    for alpha in np.round(np.arange(0, 1.0001, 0.05), 2):
        probability = (
            alpha * validation["market_home_prob"].to_numpy(dtype=float)
            + (1 - alpha) * validation["enhanced_calibrated_prob"].to_numpy(dtype=float)
        )
        loss = calculate_metrics(y_true, probability)["log_loss"]
        if loss < best_loss:
            best_loss = loss
            best_alpha = float(alpha)
    return best_alpha


def fit_residual(train: pd.DataFrame, validation: pd.DataFrame, feature_columns: list[str]) -> BoundedResidualLogitModel:
    """Fit validation-selected enhanced residual model."""
    x_train = train[feature_columns].to_numpy(dtype=float)
    y_train = train["home_win"].to_numpy(dtype=int)
    market_logit_train = train["market_logit"].to_numpy(dtype=float)
    x_validation = validation[feature_columns].to_numpy(dtype=float)
    y_validation = validation["home_win"].to_numpy(dtype=int)
    market_logit_validation = validation["market_logit"].to_numpy(dtype=float)
    best_model = None
    best_loss = float("inf")
    for max_adjustment in [0.05, 0.10, 0.20]:
        for l2_penalty in [1.0, 5.0, 10.0]:
            model = BoundedResidualLogitModel(max_adjustment=max_adjustment, l2_penalty=l2_penalty)
            model.fit(x_train, market_logit_train, y_train)
            probability = model.predict_proba(x_validation, market_logit_validation)
            loss = calculate_metrics(y_validation, probability)["log_loss"]
            if loss < best_loss:
                best_loss = loss
                best_model = model
    return best_model


def run_fold(data: pd.DataFrame, feature_columns: list[str], fold: dict) -> tuple[list[dict], pd.DataFrame]:
    """Run one enhanced walk-forward fold."""
    train = data[data["season"].between(fold["train_start"], fold["train_end"])].copy()
    validation = data[data["season"] == fold["validation"]].copy()
    test = data[data["season"] == fold["test"]].copy()

    x_train = train[feature_columns].to_numpy(dtype=float)
    y_train = train["home_win"].to_numpy(dtype=int)
    model = LogisticRegressionNumpy()
    model.fit(x_train, y_train)

    validation["enhanced_logistic_prob"] = model.predict_proba(validation[feature_columns].to_numpy(dtype=float))
    test["enhanced_logistic_prob"] = model.predict_proba(test[feature_columns].to_numpy(dtype=float))
    calibrator = PlattCalibrator()
    calibrator.fit(
        validation["enhanced_logistic_prob"].to_numpy(dtype=float),
        validation["home_win"].to_numpy(dtype=int),
    )
    validation["enhanced_calibrated_prob"] = calibrator.predict(validation["enhanced_logistic_prob"].to_numpy(dtype=float))
    test["enhanced_calibrated_prob"] = calibrator.predict(test["enhanced_logistic_prob"].to_numpy(dtype=float))

    selected_alpha = select_alpha(validation)
    test["enhanced_blend_prob"] = (
        selected_alpha * test["market_home_prob"]
        + (1 - selected_alpha) * test["enhanced_calibrated_prob"]
    )
    residual_model = fit_residual(train, validation, feature_columns)
    test["enhanced_residual_prob"] = residual_model.predict_proba(
        test[feature_columns].to_numpy(dtype=float),
        test["market_logit"].to_numpy(dtype=float),
    )

    y_true = test["home_win"].to_numpy(dtype=int)
    market_prob = test["market_home_prob"].to_numpy(dtype=float)
    metric_rows = []
    add_metric_row(metric_rows, fold, "Sportsbook Market", y_true, market_prob, market_prob, selected_alpha)
    if test["calibrated_model_prob"].notna().all():
        add_metric_row(
            metric_rows,
            fold,
            "Old Calibrated Model",
            y_true,
            test["calibrated_model_prob"].to_numpy(dtype=float),
            market_prob,
            selected_alpha,
        )
    add_metric_row(
        metric_rows,
        fold,
        "Enhanced Standalone Model",
        y_true,
        test["enhanced_calibrated_prob"].to_numpy(dtype=float),
        market_prob,
        selected_alpha,
    )
    add_metric_row(
        metric_rows,
        fold,
        "Enhanced Sportsbook Blend",
        y_true,
        test["enhanced_blend_prob"].to_numpy(dtype=float),
        market_prob,
        selected_alpha,
    )
    add_metric_row(
        metric_rows,
        fold,
        "Enhanced Market Residual",
        y_true,
        test["enhanced_residual_prob"].to_numpy(dtype=float),
        market_prob,
        selected_alpha,
    )
    market_loss = next(row["log_loss"] for row in metric_rows if row["model_name"] == "Sportsbook Market")
    for row in metric_rows:
        if row["model_name"] != "Sportsbook Market":
            row["beat_sportsbook_on_fold"] = row["log_loss"] < market_loss

    prediction_columns = ID_COLUMNS + [
        "market_home_prob",
        "calibrated_model_prob",
        "enhanced_calibrated_prob",
        "enhanced_blend_prob",
        "enhanced_residual_prob",
    ]
    test["fold"] = fold["fold"]
    return metric_rows, test[prediction_columns + ["fold"]]


def build_summary(metrics: pd.DataFrame, real_features_available: bool, feature_columns: list[str]) -> str:
    """Build enhanced model summary."""
    enhanced_models = metrics[metrics["model_name"].str.startswith("Enhanced")].copy()
    fold_wins = (
        enhanced_models.groupby("model_name")["beat_sportsbook_on_fold"]
        .sum()
        .sort_values(ascending=False)
    )
    consistent_winners = fold_wins[fold_wins == 3]
    if not real_features_available:
        conclusion = "Performance improvement cannot be tested because pitcher/bullpen features are placeholders."
    elif consistent_winners.empty:
        conclusion = "No enhanced model beat sportsbook consistently across all folds."
    else:
        conclusion = f"Enhanced models with consistent fold wins: {', '.join(consistent_winners.index)}"
    lines = [
        "Enhanced market model summary",
        "=============================",
        "",
        f"Real pitcher and bullpen features available: {real_features_available}",
        f"Numeric feature count: {len(feature_columns)}",
        "",
        "Walk-forward metrics:",
        metrics.sort_values(["fold", "log_loss"]).to_string(index=False),
        "",
        "Fold wins versus sportsbook by enhanced model:",
        fold_wins.to_string(),
        "",
        f"Conclusion: {conclusion}",
    ]
    return "\n".join(lines)


def main() -> None:
    """Train and evaluate enhanced sportsbook benchmark models."""
    data, feature_columns, real_features_available = load_data()
    metric_rows = []
    prediction_frames = []
    for fold in FOLDS:
        fold_metrics, fold_predictions = run_fold(data, feature_columns, fold)
        metric_rows.extend(fold_metrics)
        prediction_frames.append(fold_predictions)
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = build_summary(metrics, real_features_available, feature_columns)
    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    predictions.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved predictions to {PREDICTIONS_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
