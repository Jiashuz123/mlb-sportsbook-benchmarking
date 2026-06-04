"""Evaluate calibrated model probabilities against Kaggle MLB market odds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PREDICTIONS_PATH = Path("outputs/kaggle_market_split_calibrated_predictions.csv")
ODDS_PATH = Path("data/processed/kaggle_market_odds_standardized.csv")
MERGED_OUTPUT_PATH = Path("outputs/kaggle_predictions_with_market.csv")
MERGE_AUDIT_PATH = Path("outputs/kaggle_odds_merge_audit.txt")
METRICS_OUTPUT_PATH = Path("outputs/kaggle_market_evaluation_metrics.csv")
BLEND_OUTPUT_PATH = Path("outputs/kaggle_blend_search_results.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/kaggle_market_evaluation_summary.txt")

MODEL_COLUMN = "calibrated_model_prob"
MARKET_COLUMN = "market_home_prob"
ELO_COLUMN = "elo_home_prob"
TARGET_COLUMN = "home_win"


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


def merge_predictions_with_market() -> tuple[pd.DataFrame, str]:
    """Merge calibrated predictions with standardized Kaggle odds."""
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["game_date"])
    odds = pd.read_csv(ODDS_PATH, parse_dates=["game_date"])
    predictions["game_date"] = predictions["game_date"].dt.date
    odds["game_date"] = odds["game_date"].dt.date

    merge_keys = ["game_date", "home_team", "away_team"]
    odds_columns = merge_keys + [
        "home_moneyline",
        "away_moneyline",
        "market_home_prob",
        "market_away_prob",
        "raw_home_implied_prob",
        "raw_away_implied_prob",
        "sportsbook",
        "source",
        "is_synthetic_odds",
    ]
    merged = predictions.merge(
        odds[odds_columns],
        on=merge_keys,
        how="left",
        validate="many_to_one",
    )
    merged["has_real_market_prob"] = merged[MARKET_COLUMN].notna()
    merged.to_csv(MERGED_OUTPUT_PATH, index=False)

    matched = int(merged["has_real_market_prob"].sum())
    match_rate = matched / len(merged) if len(merged) else 0.0
    match_rate_by_season = merged.groupby("season")["has_real_market_prob"].mean()
    unmatched_sample = merged[
        ~merged["has_real_market_prob"]
    ][["game_date", "season", "game_pk", "home_team", "away_team"]].head(20)

    odds_keys = odds[merge_keys].drop_duplicates()
    prediction_keys = predictions[merge_keys].drop_duplicates()
    unmatched_odds = odds_keys.merge(prediction_keys, on=merge_keys, how="left", indicator=True)
    unmatched_odds = unmatched_odds[unmatched_odds["_merge"] == "left_only"][merge_keys]
    odds_match_rate = 1 - (len(unmatched_odds) / len(odds_keys)) if len(odds_keys) else 0.0

    lines = [
        "Kaggle odds merge audit",
        "=======================",
        "",
        f"Prediction rows: {len(predictions)}",
        f"Odds rows: {len(odds)}",
        f"Matched prediction rows: {matched}",
        f"Prediction match rate: {match_rate:.4f}",
        f"Odds key match rate: {odds_match_rate:.4f}",
        "",
        "Match rate by season:",
        match_rate_by_season.to_string(),
        "",
        f"Unmatched odds rows: {len(unmatched_odds)}",
        "",
        "Sample unmatched prediction rows:",
        unmatched_sample.to_string(index=False),
        "",
        "Sample unmatched odds rows:",
        unmatched_odds.head(20).to_string(index=False),
    ]
    if match_rate < 0.80:
        lines.extend(["", "WARNING: Match rate is below 80%; do not use benchmark results yet."])
    audit = "\n".join(lines)
    MERGE_AUDIT_PATH.write_text(audit, encoding="utf-8")
    return merged, audit


def evaluate_probability_column(
    rows: list[dict],
    data: pd.DataFrame,
    model_name: str,
    probability_column: str,
    split_name: str,
) -> None:
    """Append one model metric row."""
    model_data = data[data[probability_column].notna()]
    y_true = model_data[TARGET_COLUMN].to_numpy(dtype=int)
    metrics = calculate_metrics(y_true, model_data[probability_column].to_numpy(dtype=float))
    baseline_brier = calculate_metrics(y_true, np.full(len(y_true), 0.50))["brier_score"]
    market_brier = calculate_metrics(y_true, model_data[MARKET_COLUMN].to_numpy(dtype=float))[
        "brier_score"
    ]
    rows.append(
        {
            "model_name": model_name,
            "split": split_name,
            **metrics,
            "brier_skill_vs_0_50": brier_skill_score(metrics["brier_score"], baseline_brier),
            "brier_skill_vs_sportsbook": brier_skill_score(metrics["brier_score"], market_brier),
            "n_games": len(model_data),
        }
    )


def run_blend_search(market_data: pd.DataFrame) -> tuple[pd.DataFrame, float | None]:
    """Fit alpha on 2019 validation log loss and evaluate on 2021 test."""
    rows = []
    for alpha in np.round(np.arange(0, 1.0001, 0.05), 2):
        for split_name in ["validation", "test"]:
            split_data = market_data[market_data["split"] == split_name]
            if split_data.empty:
                continue
            blended_prob = (
                alpha * split_data[MARKET_COLUMN].to_numpy(dtype=float)
                + (1 - alpha) * split_data[MODEL_COLUMN].to_numpy(dtype=float)
            )
            metrics = calculate_metrics(
                split_data[TARGET_COLUMN].to_numpy(dtype=int),
                blended_prob,
            )
            rows.append({"alpha": alpha, "split": split_name, **metrics, "n_games": len(split_data)})

    results = pd.DataFrame(rows)
    if results.empty or "validation" not in set(results["split"]):
        return results, None

    best_alpha = float(
        results[results["split"] == "validation"].sort_values("log_loss").iloc[0]["alpha"]
    )
    results["selected_by_validation_log_loss"] = results["alpha"] == best_alpha
    return results, best_alpha


def evaluate_market(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Evaluate sportsbook, model, Elo, and selected blend."""
    market_data = merged[
        merged["has_real_market_prob"]
        & ~merged["is_synthetic_odds"].fillna(False).astype(bool)
        & merged["split"].isin(["validation", "test"])
    ].copy()
    blend_results, best_alpha = run_blend_search(market_data)
    if best_alpha is not None:
        market_data["blended_model_prob"] = (
            best_alpha * market_data[MARKET_COLUMN]
            + (1 - best_alpha) * market_data[MODEL_COLUMN]
        )

    metric_rows = []
    model_columns = {
        "Sportsbook Market": MARKET_COLUMN,
        "Calibrated Model": MODEL_COLUMN,
        "Elo": ELO_COLUMN,
    }
    if best_alpha is not None:
        model_columns[f"Blended Model alpha={best_alpha:.2f}"] = "blended_model_prob"

    for split_name in ["validation", "test"]:
        split_data = market_data[market_data["split"] == split_name]
        for model_name, probability_column in model_columns.items():
            evaluate_probability_column(
                metric_rows,
                split_data,
                model_name,
                probability_column,
                split_name,
            )
    metrics = pd.DataFrame(metric_rows)

    test_metrics = metrics[metrics["split"] == "test"]
    market_log_loss = float(
        test_metrics[test_metrics["model_name"] == "Sportsbook Market"]["log_loss"].iloc[0]
    )
    model_log_loss = float(
        test_metrics[test_metrics["model_name"] == "Calibrated Model"]["log_loss"].iloc[0]
    )
    blend_name = f"Blended Model alpha={best_alpha:.2f}" if best_alpha is not None else ""
    blended_log_loss = (
        float(test_metrics[test_metrics["model_name"] == blend_name]["log_loss"].iloc[0])
        if blend_name
        else np.nan
    )
    model_bss_vs_market = float(
        test_metrics[test_metrics["model_name"] == "Calibrated Model"][
            "brier_skill_vs_sportsbook"
        ].iloc[0]
    )
    blend_bss_vs_market = (
        float(test_metrics[test_metrics["model_name"] == blend_name]["brier_skill_vs_sportsbook"].iloc[0])
        if blend_name
        else np.nan
    )
    best_claim = "No"
    if model_log_loss < market_log_loss or (not pd.isna(blended_log_loss) and blended_log_loss < market_log_loss):
        best_claim = "Yes on log loss for at least one evaluated model; review Brier/ROI before claiming robust edge."

    summary = "\n".join(
        [
            "Kaggle market evaluation summary",
            "================================",
            "",
            "Dataset: Kaggle MLB Vegas odds, single moneyline column treated as market_moneyline.",
            "Benchmark split: train 2012-2018, validation 2019, test 2021; 2020 excluded from final benchmark.",
            f"Best blend alpha selected on 2019 validation: {best_alpha}",
            "",
            "2021 test log loss:",
            f"- Sportsbook market: {market_log_loss:.6f}",
            f"- Calibrated model: {model_log_loss:.6f}",
            f"- Blended model: {blended_log_loss:.6f}",
            "",
            f"2021 calibrated model Brier Skill Score vs sportsbook: {model_bss_vs_market:.6f}",
            f"2021 blended model Brier Skill Score vs sportsbook: {blend_bss_vs_market:.6f}",
            f"Did the model beat the sportsbook benchmark on 2021 log loss? {best_claim}",
            "",
            "Metrics:",
            metrics.to_string(index=False),
        ]
    )
    return metrics, blend_results, summary


def main() -> None:
    """Merge Kaggle odds and evaluate the market benchmark."""
    merged, audit = merge_predictions_with_market()
    metrics, blend_results, summary = evaluate_market(merged)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    blend_results.to_csv(BLEND_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(audit)
    print()
    print(summary)
    print(f"\nSaved merged predictions to {MERGED_OUTPUT_PATH}")
    print(f"Saved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved blend search to {BLEND_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
