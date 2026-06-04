"""Diagnose where model probabilities help or hurt versus Kaggle market odds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("outputs/kaggle_predictions_with_market.csv")
OUTPUT_PATH = Path("outputs/market_edge_diagnostics.csv")
SUMMARY_PATH = Path("outputs/market_edge_diagnostics_summary.txt")

MARKET_COLUMN = "market_home_prob"
MODEL_COLUMN = "calibrated_model_prob"
BLEND_COLUMN = "blend_95_5_prob"


def calculate_log_loss(y_true: pd.Series, y_prob: pd.Series) -> float:
    """Calculate log loss for a probability column."""
    probabilities = np.clip(y_prob.astype(float), 1e-15, 1 - 1e-15)
    y = y_true.astype(int)
    return float(-(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities)).mean())


def brier_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    """Calculate Brier score."""
    return float(((y_prob.astype(float) - y_true.astype(int)) ** 2).mean())


def summarize_group(data: pd.DataFrame, group_type: str, group_value: str) -> dict:
    """Summarize model and market performance for one group."""
    market_brier = brier_score(data["home_win"], data[MARKET_COLUMN])
    model_brier = brier_score(data["home_win"], data[MODEL_COLUMN])
    return {
        "group_type": group_type,
        "group_value": group_value,
        "n_games": len(data),
        "market_log_loss": calculate_log_loss(data["home_win"], data[MARKET_COLUMN]),
        "model_log_loss": calculate_log_loss(data["home_win"], data[MODEL_COLUMN]),
        "blend_log_loss": calculate_log_loss(data["home_win"], data[BLEND_COLUMN]),
        "brier_skill_vs_market": 1 - (model_brier / market_brier) if market_brier else np.nan,
        "actual_home_win_rate": float(data["home_win"].mean()),
        "average_model_probability": float(data[MODEL_COLUMN].mean()),
        "average_market_probability": float(data[MARKET_COLUMN].mean()),
    }


def build_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    """Build diagnostic rows for 2021 test data."""
    test = data[
        (data["season"] == 2021)
        & data["has_real_market_prob"].fillna(False).astype(bool)
        & ~data["is_synthetic_odds"].fillna(False).astype(bool)
    ].copy()
    test["edge"] = test[MODEL_COLUMN] - test[MARKET_COLUMN]
    test["abs_edge"] = test["edge"].abs()
    test[BLEND_COLUMN] = 0.95 * test[MARKET_COLUMN] + 0.05 * test[MODEL_COLUMN]

    rows = []

    market_bins = [0.30, 0.40, 0.50, 0.60, 0.70, 1.00]
    market_labels = ["0.30-0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70+"]
    test["market_probability_bucket"] = pd.cut(
        test[MARKET_COLUMN],
        bins=market_bins,
        labels=market_labels,
        include_lowest=True,
    )
    for group_value, group_data in test.groupby("market_probability_bucket", observed=False):
        if not group_data.empty:
            rows.append(summarize_group(group_data, "market_probability_bucket", str(group_value)))

    edge_bins = [-np.inf, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, np.inf]
    edge_labels = [
        "less_than_-0.10",
        "-0.10_to_-0.05",
        "-0.05_to_-0.02",
        "-0.02_to_0.02",
        "0.02_to_0.05",
        "0.05_to_0.10",
        "greater_than_0.10",
    ]
    test["edge_bucket"] = pd.cut(test["edge"], bins=edge_bins, labels=edge_labels)
    for group_value, group_data in test.groupby("edge_bucket", observed=False):
        if not group_data.empty:
            rows.append(summarize_group(group_data, "edge_bucket", str(group_value)))

    test["favorite_status"] = np.where(test[MARKET_COLUMN] >= 0.50, "home_favorite", "home_underdog")
    for group_value, group_data in test.groupby("favorite_status"):
        rows.append(summarize_group(group_data, "favorites_vs_underdogs", group_value))

    test["month"] = pd.to_datetime(test["game_date"]).dt.month
    for group_value, group_data in test.groupby("month"):
        rows.append(summarize_group(group_data, "month", str(group_value)))

    for group_value, group_data in test.groupby("home_team"):
        if len(group_data) >= 50:
            rows.append(summarize_group(group_data, "home_team", group_value))

    diagnostics = pd.DataFrame(rows)
    diagnostics["model_log_loss_minus_market"] = (
        diagnostics["model_log_loss"] - diagnostics["market_log_loss"]
    )
    diagnostics["blend_log_loss_minus_market"] = (
        diagnostics["blend_log_loss"] - diagnostics["market_log_loss"]
    )
    return diagnostics.sort_values(["group_type", "group_value"]).reset_index(drop=True)


def build_summary(diagnostics: pd.DataFrame) -> str:
    """Build readable diagnostics summary."""
    eligible = diagnostics[diagnostics["n_games"] >= 50].copy()
    helped = eligible.sort_values("model_log_loss_minus_market").head(5)
    hurt = eligible.sort_values("model_log_loss_minus_market", ascending=False).head(5)
    lines = [
        "Market edge diagnostics summary",
        "===============================",
        "",
        "Diagnostics use 2021 test games with real Kaggle market probabilities.",
        "Positive model_log_loss_minus_market means the standalone model hurt versus sportsbook.",
        "Negative model_log_loss_minus_market means the standalone model helped versus sportsbook.",
        "",
        "Top 5 groups where model helped:",
        helped.to_string(index=False),
        "",
        "Top 5 groups where model hurt:",
        hurt.to_string(index=False),
        "",
        "Conclusion: diagnostics are descriptive only and do not support a robust sportsbook-beating claim by themselves.",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run market edge diagnostics."""
    data = pd.read_csv(INPUT_PATH, parse_dates=["game_date"])
    diagnostics = build_diagnostics(data)
    summary = build_summary(diagnostics)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(OUTPUT_PATH, index=False)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved diagnostics to {OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
