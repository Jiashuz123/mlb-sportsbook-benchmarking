"""Walk-forward market evaluation for the Kaggle sportsbook benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate import PlattCalibrator
from train_market_residual import BoundedResidualLogitModel, safe_logit
from train_model import LogisticRegressionNumpy, calculate_metrics, get_feature_columns


FEATURES_PATH = Path("data/processed/features_2012_2021_kaggle_benchmark.csv")
ODDS_PATH = Path("data/processed/kaggle_market_odds_standardized.csv")
METRICS_OUTPUT_PATH = Path("outputs/walk_forward_market_metrics.csv")
BLEND_OUTPUT_PATH = Path("outputs/walk_forward_blend_results.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/walk_forward_summary.txt")

FOLDS = [
    {"fold": 1, "train_start": 2012, "train_end": 2016, "validation": 2017, "test": 2018},
    {"fold": 2, "train_start": 2012, "train_end": 2017, "validation": 2018, "test": 2019},
    {"fold": 3, "train_start": 2012, "train_end": 2018, "validation": 2019, "test": 2021},
]

EXCLUDED_FEATURE_COLUMNS = {
    "home_win",
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
}


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Calculate Brier Skill Score against a reference forecast."""
    if reference_brier == 0:
        return np.nan
    return 1 - (model_brier / reference_brier)


def load_market_features() -> tuple[pd.DataFrame, list[str]]:
    """Load features, merge Kaggle market odds, and return feature names."""
    features = pd.read_csv(FEATURES_PATH, parse_dates=["game_date"])
    odds = pd.read_csv(ODDS_PATH, parse_dates=["game_date"])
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
    data = data[~data["is_synthetic_odds"].fillna(False).astype(bool)].copy()
    data["market_logit"] = safe_logit(data["market_home_prob"])
    feature_columns = [
        column
        for column in get_feature_columns(data)
        if column not in EXCLUDED_FEATURE_COLUMNS
        and column not in {"market_home_prob", "market_away_prob", "is_synthetic_odds"}
    ]
    return data.sort_values(["game_date", "game_pk"]).reset_index(drop=True), feature_columns


def add_metrics_row(
    rows: list[dict],
    fold_number: int,
    test_year: int,
    selected_alpha: float,
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    market_prob: np.ndarray,
) -> None:
    """Append one fold/model metric row."""
    metrics = calculate_metrics(y_true, y_prob)
    baseline_brier = calculate_metrics(y_true, np.full(len(y_true), 0.50))["brier_score"]
    market_brier = calculate_metrics(y_true, market_prob)["brier_score"]
    rows.append(
        {
            "fold": fold_number,
            "test_year": test_year,
            "model_name": model_name,
            **metrics,
            "brier_skill_vs_0_50": brier_skill_score(metrics["brier_score"], baseline_brier),
            "brier_skill_vs_sportsbook": brier_skill_score(metrics["brier_score"], market_brier),
            "n_games": len(y_true),
            "selected_alpha": selected_alpha,
            "blend_beat_sportsbook_on_test": np.nan,
        }
    )


def run_blend_search(validation: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Select blend alpha by validation log loss."""
    rows = []
    y_true = validation["home_win"].to_numpy(dtype=int)
    for alpha in np.round(np.arange(0, 1.0001, 0.05), 2):
        blended_prob = (
            alpha * validation["market_home_prob"].to_numpy(dtype=float)
            + (1 - alpha) * validation["calibrated_model_prob"].to_numpy(dtype=float)
        )
        rows.append({"alpha": alpha, **calculate_metrics(y_true, blended_prob), "n_games": len(validation)})
    results = pd.DataFrame(rows)
    best_alpha = float(results.sort_values("log_loss").iloc[0]["alpha"])
    results["selected_by_validation_log_loss"] = results["alpha"] == best_alpha
    return results, best_alpha


def fit_residual_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[BoundedResidualLogitModel, dict[str, float]]:
    """Fit a small bounded residual model selected on validation log loss."""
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
            model = BoundedResidualLogitModel(max_adjustment=max_adjustment, l2_penalty=l2_penalty)
            model.fit(x_train, market_logit_train, y_train)
            probability = model.predict_proba(x_validation, market_logit_validation)
            log_loss = calculate_metrics(y_validation, probability)["log_loss"]
            if log_loss < best_log_loss:
                best_model = model
                best_log_loss = log_loss
                best_params = {
                    "residual_max_adjustment": max_adjustment,
                    "residual_l2_penalty": l2_penalty,
                    "residual_validation_log_loss": log_loss,
                }
    return best_model, best_params


def run_fold(data: pd.DataFrame, feature_columns: list[str], fold: dict) -> tuple[list[dict], pd.DataFrame]:
    """Run one walk-forward fold."""
    fold_number = fold["fold"]
    train = data[data["season"].between(fold["train_start"], fold["train_end"])].copy()
    validation = data[data["season"] == fold["validation"]].copy()
    test = data[data["season"] == fold["test"]].copy()

    x_train = train[feature_columns].to_numpy(dtype=float)
    y_train = train["home_win"].to_numpy(dtype=int)
    model = LogisticRegressionNumpy()
    model.fit(x_train, y_train)

    validation["logistic_prob"] = model.predict_proba(validation[feature_columns].to_numpy(dtype=float))
    test["logistic_prob"] = model.predict_proba(test[feature_columns].to_numpy(dtype=float))

    calibrator = PlattCalibrator()
    calibrator.fit(
        validation["logistic_prob"].to_numpy(dtype=float),
        validation["home_win"].to_numpy(dtype=int),
    )
    validation["calibrated_model_prob"] = calibrator.predict(validation["logistic_prob"].to_numpy(dtype=float))
    test["calibrated_model_prob"] = calibrator.predict(test["logistic_prob"].to_numpy(dtype=float))

    blend_results, selected_alpha = run_blend_search(validation)
    blend_results["fold"] = fold_number
    blend_results["validation_year"] = fold["validation"]
    blend_results["test_year"] = fold["test"]

    residual_model, residual_params = fit_residual_model(train, validation, feature_columns)
    test["residual_model_prob"] = residual_model.predict_proba(
        test[feature_columns].to_numpy(dtype=float),
        test["market_logit"].to_numpy(dtype=float),
    )

    y_test = test["home_win"].to_numpy(dtype=int)
    market_prob = test["market_home_prob"].to_numpy(dtype=float)
    standalone_prob = test["calibrated_model_prob"].to_numpy(dtype=float)
    blend_prob = selected_alpha * market_prob + (1 - selected_alpha) * standalone_prob
    residual_prob = test["residual_model_prob"].to_numpy(dtype=float)

    metric_rows = []
    add_metrics_row(metric_rows, fold_number, fold["test"], selected_alpha, "Sportsbook Market", y_test, market_prob, market_prob)
    add_metrics_row(metric_rows, fold_number, fold["test"], selected_alpha, "Standalone Calibrated Model", y_test, standalone_prob, market_prob)
    add_metrics_row(metric_rows, fold_number, fold["test"], selected_alpha, "Validation-Selected Blend", y_test, blend_prob, market_prob)
    add_metrics_row(metric_rows, fold_number, fold["test"], selected_alpha, "Bounded Residual Model", y_test, residual_prob, market_prob)

    market_log_loss = next(row["log_loss"] for row in metric_rows if row["model_name"] == "Sportsbook Market")
    for row in metric_rows:
        row["blend_beat_sportsbook_on_test"] = (
            row["log_loss"] < market_log_loss
            if row["model_name"] == "Validation-Selected Blend"
            else np.nan
        )
        row.update(residual_params)

    return metric_rows, blend_results


def build_summary(metrics: pd.DataFrame, blend_results: pd.DataFrame) -> str:
    """Build walk-forward stability summary."""
    blend_metrics = metrics[metrics["model_name"] == "Validation-Selected Blend"].copy()
    folds_beating_market = int(blend_metrics["blend_beat_sportsbook_on_test"].fillna(False).sum())
    selected_alpha = blend_metrics[["fold", "test_year", "selected_alpha"]]
    avg_bss = float(blend_metrics["brier_skill_vs_sportsbook"].mean())
    stability = (
        "No robust sportsbook-beating claim: blend did not beat sportsbook across all folds."
        if folds_beating_market < len(blend_metrics)
        else "Blend beat sportsbook across all walk-forward folds, but effect size still needs scrutiny."
    )
    lines = [
        "Walk-forward market evaluation summary",
        "======================================",
        "",
        "Folds:",
        "1. Train 2012-2016, validation 2017, test 2018",
        "2. Train 2012-2017, validation 2018, test 2019",
        "3. Train 2012-2018, validation 2019, test 2021",
        "",
        f"Blend beat sportsbook on test folds: {folds_beating_market} / {len(blend_metrics)}",
        f"Average blend Brier Skill Score vs sportsbook: {avg_bss:.6f}",
        "",
        "Selected alpha by fold:",
        selected_alpha.to_string(index=False),
        "",
        "Test metrics:",
        metrics.sort_values(["fold", "log_loss"]).to_string(index=False),
        "",
        "Blend validation search rows:",
        blend_results.to_string(index=False),
        "",
        f"Conclusion: {stability}",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run walk-forward sportsbook benchmark stability evaluation."""
    data, feature_columns = load_market_features()
    metric_rows = []
    blend_frames = []
    for fold in FOLDS:
        fold_metrics, fold_blend = run_fold(data, feature_columns, fold)
        metric_rows.extend(fold_metrics)
        blend_frames.append(fold_blend)

    metrics = pd.DataFrame(metric_rows)
    blend_results = pd.concat(blend_frames, ignore_index=True)
    summary = build_summary(metrics, blend_results)

    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    blend_results.to_csv(BLEND_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved blend search results to {BLEND_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
