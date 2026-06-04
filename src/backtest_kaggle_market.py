"""Backtest calibrated probabilities against Kaggle market probabilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("outputs/kaggle_predictions_with_market.csv")
RESULTS_OUTPUT_PATH = Path("outputs/kaggle_backtest_results.csv")
TRADES_OUTPUT_PATH = Path("outputs/kaggle_backtest_trades.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/kaggle_backtest_summary.txt")

MODEL_COLUMN = "calibrated_model_prob"
MARKET_COLUMN = "market_home_prob"
THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
FEE_SETTINGS = {"no_fee": 0.00, "fee_2pct": 0.02}
STAKE = 1.0
STARTING_BANKROLL = 100.0


def load_data() -> pd.DataFrame:
    """Load merged Kaggle predictions and keep real market rows only."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError("Run python src/evaluate_kaggle_market.py first.")
    data = pd.read_csv(INPUT_PATH, parse_dates=["game_date"])
    data = data[
        data["has_real_market_prob"].fillna(False).astype(bool)
        & ~data["is_synthetic_odds"].fillna(False).astype(bool)
        & data["split"].isin(["validation", "test"])
    ].copy()
    if data.empty:
        raise ValueError("No real Kaggle market rows are available for backtesting.")
    data["edge_home"] = data[MODEL_COLUMN] - data[MARKET_COLUMN]
    return data.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def profit_from_probability(row: pd.Series, side_taken: str, fee_rate: float) -> float:
    """Calculate flat $1 profit using fair decimal odds from market probability."""
    if side_taken == "home":
        market_probability = np.clip(row[MARKET_COLUMN], 0.01, 0.99)
        won = row["home_win"] == 1
    else:
        market_probability = np.clip(1 - row[MARKET_COLUMN], 0.01, 0.99)
        won = row["home_win"] == 0

    if not won:
        return -STAKE
    profit_if_win = (1 / market_probability) - 1
    return float(profit_if_win * (1 - fee_rate) * STAKE)


def build_trades(data: pd.DataFrame, threshold: float, fee_setting: str, fee_rate: float) -> pd.DataFrame:
    """Create trade-level rows for one threshold and fee setting."""
    trades = data[data["edge_home"].abs() > threshold].copy()
    if trades.empty:
        return pd.DataFrame()
    trades["threshold"] = threshold
    trades["fee_setting"] = fee_setting
    trades["side_taken"] = np.where(trades["edge_home"] > threshold, "home", "away")
    trades["stake"] = STAKE
    trades["profit"] = trades.apply(
        lambda row: profit_from_probability(row, row["side_taken"], fee_rate),
        axis=1,
    )

    frames = []
    for split_name, split_trades in trades.groupby("split", sort=False):
        split_trades = split_trades.sort_values(["game_date", "game_pk"]).copy()
        split_trades["cumulative_profit"] = split_trades["profit"].cumsum()
        split_trades["bankroll_after_trade"] = STARTING_BANKROLL + split_trades["cumulative_profit"]
        frames.append(split_trades)
    trades = pd.concat(frames, ignore_index=True)
    return trades[
        [
            "game_date",
            "season",
            "game_pk",
            "home_team",
            "away_team",
            "home_win",
            MODEL_COLUMN,
            MARKET_COLUMN,
            "edge_home",
            "threshold",
            "fee_setting",
            "side_taken",
            "stake",
            "profit",
            "cumulative_profit",
            "bankroll_after_trade",
            "split",
        ]
    ]


def max_drawdown(profits: pd.Series) -> float:
    """Calculate max drawdown from ordered trade profits."""
    if profits.empty:
        return 0.0
    bankroll = STARTING_BANKROLL + profits.cumsum()
    return float((bankroll.cummax() - bankroll).max())


def summarize(data: pd.DataFrame, trades: pd.DataFrame, threshold: float, split_name: str, fee_setting: str) -> dict:
    """Summarize backtest results for one split."""
    games = data[data["split"] == split_name]
    split_trades = trades[trades["split"] == split_name] if not trades.empty else pd.DataFrame()
    n_trades = len(split_trades)
    if n_trades == 0:
        return {
            "threshold": threshold,
            "split": split_name,
            "fee_setting": fee_setting,
            "n_games": len(games),
            "n_trades": 0,
            "trade_rate": 0.0,
            "home_trades": 0,
            "away_trades": 0,
            "win_rate_on_trades": np.nan,
            "total_profit": 0.0,
            "average_profit_per_trade": np.nan,
            "ROI": np.nan,
            "average_abs_edge": np.nan,
            "max_drawdown": 0.0,
            "final_bankroll": STARTING_BANKROLL,
        }

    trade_wins = np.where(
        split_trades["side_taken"] == "home",
        split_trades["home_win"] == 1,
        split_trades["home_win"] == 0,
    )
    total_profit = float(split_trades["profit"].sum())
    ordered_profit = split_trades.sort_values(["game_date", "game_pk"])["profit"]
    return {
        "threshold": threshold,
        "split": split_name,
        "fee_setting": fee_setting,
        "n_games": len(games),
        "n_trades": n_trades,
        "trade_rate": n_trades / len(games) if len(games) else 0.0,
        "home_trades": int((split_trades["side_taken"] == "home").sum()),
        "away_trades": int((split_trades["side_taken"] == "away").sum()),
        "win_rate_on_trades": float(trade_wins.mean()),
        "total_profit": total_profit,
        "average_profit_per_trade": total_profit / n_trades,
        "ROI": total_profit / n_trades,
        "average_abs_edge": float(split_trades["edge_home"].abs().mean()),
        "max_drawdown": max_drawdown(ordered_profit),
        "final_bankroll": STARTING_BANKROLL + total_profit,
    }


def run_backtest(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all threshold and fee combinations."""
    result_rows = []
    trade_frames = []
    for threshold in THRESHOLDS:
        for fee_setting, fee_rate in FEE_SETTINGS.items():
            trades = build_trades(data, threshold, fee_setting, fee_rate)
            if not trades.empty:
                trade_frames.append(trades)
            for split_name in ["validation", "test"]:
                result_rows.append(summarize(data, trades, threshold, split_name, fee_setting))
    all_trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    return pd.DataFrame(result_rows), all_trades


def build_summary(results: pd.DataFrame, trades: pd.DataFrame) -> str:
    """Build a compact backtest summary."""
    test_candidates = results[
        (results["split"] == "test")
        & (results["fee_setting"] == "no_fee")
        & results["ROI"].notna()
    ].copy()
    best_test = test_candidates.sort_values(["ROI", "n_trades"], ascending=[False, False]).head(1)
    best_text = "No test trades were generated."
    if not best_test.empty:
        row = best_test.iloc[0]
        best_text = (
            f"threshold={row['threshold']:.2f}, n_trades={int(row['n_trades'])}, "
            f"ROI={row['ROI']:.4f}, total_profit={row['total_profit']:.2f}"
        )

    lines = [
        "Kaggle market backtest summary",
        "==============================",
        "",
        "Input: outputs/kaggle_predictions_with_market.csv",
        "Market probability: Kaggle no-vig market_home_prob from the single line column.",
        "Model probability: calibrated_model_prob.",
        "No Elo proxy and no synthetic odds are used.",
        "Note: This dataset does not identify opening versus closing lines, so this is not a CLV test.",
        "",
        "Best 2021 no-fee threshold by ROI:",
        best_text,
        "",
        f"Total trade rows saved: {len(trades)}",
        "",
        "Results preview:",
        results.head(12).to_string(index=False),
    ]
    return "\n".join(lines)


def main() -> None:
    """Run Kaggle market backtest."""
    data = load_data()
    results, trades = run_backtest(data)
    summary = build_summary(results, trades)
    RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)
    trades.to_csv(TRADES_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved results to {RESULTS_OUTPUT_PATH}")
    print(f"Saved trades to {TRADES_OUTPUT_PATH}")
    print(f"Saved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
