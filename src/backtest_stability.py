"""Check Kaggle market backtest stability across years and thresholds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("outputs/kaggle_predictions_with_market.csv")
RESULTS_OUTPUT_PATH = Path("outputs/backtest_stability_results.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/backtest_stability_summary.txt")

MODEL_COLUMN = "calibrated_model_prob"
MARKET_COLUMN = "market_home_prob"
YEARS = [2017, 2018, 2019, 2021]
THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
STAKE = 1.0
STARTING_BANKROLL = 100.0


def trade_profit(row: pd.Series, side_taken: str) -> float:
    """Calculate flat $1 profit from no-vig market probability."""
    if side_taken == "home":
        market_probability = np.clip(row[MARKET_COLUMN], 0.01, 0.99)
        won = row["home_win"] == 1
    else:
        market_probability = np.clip(1 - row[MARKET_COLUMN], 0.01, 0.99)
        won = row["home_win"] == 0
    if not won:
        return -STAKE
    return float(((1 / market_probability) - 1) * STAKE)


def max_drawdown(profits: pd.Series) -> float:
    """Calculate max drawdown from ordered trade profits."""
    if profits.empty:
        return 0.0
    bankroll = STARTING_BANKROLL + profits.cumsum()
    return float((bankroll.cummax() - bankroll).max())


def summarize_year_threshold(data: pd.DataFrame, year: int, threshold: float) -> dict:
    """Summarize one year/threshold combination."""
    year_data = data[data["season"] == year].copy()
    trades = year_data[year_data["edge"].abs() > threshold].copy()
    if trades.empty:
        return {
            "year": year,
            "threshold": threshold,
            "n_games": len(year_data),
            "n_trades": 0,
            "ROI": np.nan,
            "total_profit": 0.0,
            "max_drawdown": 0.0,
            "win_rate": np.nan,
            "average_edge": np.nan,
        }
    trades["side_taken"] = np.where(trades["edge"] > threshold, "home", "away")
    trades["profit"] = trades.apply(lambda row: trade_profit(row, row["side_taken"]), axis=1)
    trade_wins = np.where(
        trades["side_taken"] == "home",
        trades["home_win"] == 1,
        trades["home_win"] == 0,
    )
    total_profit = float(trades["profit"].sum())
    return {
        "year": year,
        "threshold": threshold,
        "n_games": len(year_data),
        "n_trades": len(trades),
        "ROI": total_profit / len(trades),
        "total_profit": total_profit,
        "max_drawdown": max_drawdown(trades.sort_values(["game_date", "game_pk"])["profit"]),
        "win_rate": float(trade_wins.mean()),
        "average_edge": float(trades["edge"].mean()),
    }


def run_stability(data: pd.DataFrame) -> pd.DataFrame:
    """Build all year/threshold stability rows."""
    clean = data[
        data["has_real_market_prob"].fillna(False).astype(bool)
        & ~data["is_synthetic_odds"].fillna(False).astype(bool)
        & data["season"].isin(YEARS)
    ].copy()
    clean["edge"] = clean[MODEL_COLUMN] - clean[MARKET_COLUMN]
    rows = [
        summarize_year_threshold(clean, year, threshold)
        for year in YEARS
        for threshold in THRESHOLDS
    ]
    return pd.DataFrame(rows)


def build_summary(results: pd.DataFrame) -> str:
    """Build strategy stability summary."""
    pivot = results.pivot(index="threshold", columns="year", values="ROI")
    positive_counts = (pivot > 0).sum(axis=1)
    consistently_positive = positive_counts[positive_counts == len(YEARS)]
    best_threshold = positive_counts.sort_values(ascending=False).head(1)
    conclusion = (
        "At least one threshold was positive in every checked year."
        if not consistently_positive.empty
        else "No threshold was positive across every checked year; ROI is not stable enough for a robust edge claim."
    )
    lines = [
        "Backtest stability summary",
        "==========================",
        "",
        "Years checked: 2017, 2018, 2019, 2021",
        "2020 is excluded from this stability check because it was the shortened COVID season.",
        "No threshold is selected using the 2021 test year; all thresholds are shown year by year.",
        "",
        "ROI by threshold/year:",
        pivot.to_string(),
        "",
        "Positive ROI year count by threshold:",
        positive_counts.to_string(),
        "",
        f"Most positive years for any threshold: threshold {best_threshold.index[0]:.2f} with {int(best_threshold.iloc[0])} / {len(YEARS)} positive years.",
        f"Conclusion: {conclusion}",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run yearly backtest stability diagnostics."""
    data = pd.read_csv(INPUT_PATH, parse_dates=["game_date"])
    results = run_stability(data)
    summary = build_summary(results)
    RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved results to {RESULTS_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
