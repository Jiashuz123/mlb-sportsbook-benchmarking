"""Backtest calibrated MLB probabilities against a market/proxy probability."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("outputs/calibrated_predictions.csv")
REAL_MARKET_INPUT_PATH = Path("outputs/predictions_with_market.csv")
RESULTS_OUTPUT_PATH = Path("outputs/backtest_results.csv")
TRADES_OUTPUT_PATH = Path("outputs/backtest_trades.csv")
PROFIT_CURVE_OUTPUT_PATH = Path("outputs/backtest_profit_curve.csv")
PROFIT_CURVE_PNG_PATH = Path("outputs/backtest_profit_curve.png")
THRESHOLD_PNG_PATH = Path("outputs/backtest_threshold_comparison.png")
SUMMARY_OUTPUT_PATH = Path("outputs/backtest_summary.txt")
SYNTHETIC_TEST_SUMMARY_OUTPUT_PATH = Path("outputs/synthetic_odds_test_summary.txt")

MODEL_PROBABILITY_CANDIDATES = [
    "calibrated_logistic_prob",
    "platt_calibrated_prob",
]
MARKET_PROBABILITY_COLUMN = "market_home_prob"
PROXY_MARKET_PROBABILITY_COLUMN = "elo_home_prob"

THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
FEE_SETTINGS = {
    "no_fee": 0.00,
    "fee_2pct": 0.02,
}
PRIMARY_SPLITS = ["validation", "test"]
STARTING_BANKROLL = 100.0
STAKE = 1.0
MIN_TRADES_FOR_BEST = 50
SYNTHETIC_SOURCE_MARKERS = ["synthetic", "template", "fake"]


def parse_args() -> argparse.Namespace:
    """Parse command line options."""
    parser = argparse.ArgumentParser(description="Backtest MLB model probabilities.")
    parser.add_argument(
        "--use-real-market",
        action="store_true",
        help="Use outputs/predictions_with_market.csv instead of calibrated_predictions.csv.",
    )
    proxy_group = parser.add_mutually_exclusive_group()
    proxy_group.add_argument(
        "--allow-proxy",
        action="store_true",
        help="When using real market data, fall back to Elo proxy for missing odds.",
    )
    proxy_group.add_argument(
        "--no-proxy",
        action="store_true",
        help="When using real market data, keep only games with real market odds.",
    )
    return parser.parse_args()


def load_predictions(use_real_market: bool) -> pd.DataFrame:
    """Load calibrated predictions or predictions merged with market odds."""
    input_path = REAL_MARKET_INPUT_PATH if use_real_market else INPUT_PATH
    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} does not exist. Run python src/odds.py first."
        )
    return pd.read_csv(input_path, parse_dates=["game_date"])


def identify_model_probability_column(data: pd.DataFrame) -> str:
    """Identify the Platt-calibrated model probability column."""
    model_column = next(
        (column for column in MODEL_PROBABILITY_CANDIDATES if column in data.columns),
        None,
    )
    if model_column is None:
        raise ValueError(
            "Could not find a Platt-calibrated logistic probability column."
        )

    return model_column


def validate_inputs(data: pd.DataFrame, model_column: str) -> list[str]:
    """Run safety checks and return warning lines."""
    warnings = []
    required_columns = {
        "game_date",
        "season",
        "game_pk",
        "home_team",
        "away_team",
        "home_win",
        "split",
        model_column,
        "market_home_prob_used",
    }
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data[model_column].isna().any():
        raise ValueError(f"{model_column} contains missing values.")
    if data["market_home_prob_used"].isna().any():
        raise ValueError("market_home_prob_used contains missing values.")
    if not data[model_column].between(0, 1).all():
        raise ValueError(f"{model_column} contains values outside [0, 1].")
    if not data["market_home_prob_used"].between(0, 1).all():
        raise ValueError("market_home_prob_used contains values outside [0, 1].")
    if not set(data["home_win"].unique()).issubset({0, 1}):
        raise ValueError("home_win contains values other than 0 and 1.")

    primary_years = sorted(
        int(season)
        for season in data.loc[data["split"].isin(PRIMARY_SPLITS), "season"].unique()
    )
    if set(primary_years) != {2023, 2024}:
        warnings.append(
            f"Primary backtest splits should cover only 2023 and 2024; found {primary_years}."
        )

    training_rows = len(data[data["split"] == "train"])
    if training_rows:
        warnings.append(
            f"Training rows are present ({training_rows}) but excluded from primary backtest results."
        )

    return warnings


def detect_synthetic_market_source(data: pd.DataFrame) -> tuple[bool, list[str]]:
    """Detect synthetic/template/fake market sources in the backtest rows."""
    flagged_by_column = False
    if "is_synthetic_odds" in data.columns:
        flagged_by_column = data["is_synthetic_odds"].fillna(False).astype(bool).any()

    if "source" not in data.columns:
        return flagged_by_column, ["is_synthetic_odds"] if flagged_by_column else []

    sources = (
        data["source"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    flagged_sources = sorted(
        {
            source
            for source in sources
            if any(marker in source.lower() for marker in SYNTHETIC_SOURCE_MARKERS)
        }
    )
    if flagged_by_column:
        flagged_sources.append("is_synthetic_odds")
        flagged_sources = sorted(set(flagged_sources))
    return bool(flagged_sources), flagged_sources


def prepare_backtest_data(
    data: pd.DataFrame,
    model_column: str,
    use_real_market: bool,
    allow_proxy: bool,
) -> tuple[pd.DataFrame, str, bool, list[str]]:
    """Create standardized probability and edge columns for backtesting."""
    warnings = []
    backtest_data = data.copy()
    backtest_data["model_home_prob"] = backtest_data[model_column]

    if use_real_market:
        if MARKET_PROBABILITY_COLUMN not in backtest_data.columns:
            raise ValueError(
                "market_home_prob is missing. Run python src/odds.py before using real market mode."
            )
        real_market_available = backtest_data[MARKET_PROBABILITY_COLUMN].notna()
        if allow_proxy:
            if PROXY_MARKET_PROBABILITY_COLUMN not in backtest_data.columns:
                raise ValueError("elo_home_prob is required for proxy fallback.")
            backtest_data["market_home_prob_used"] = backtest_data[
                MARKET_PROBABILITY_COLUMN
            ].fillna(backtest_data[PROXY_MARKET_PROBABILITY_COLUMN])
            backtest_data["market_probability_source"] = np.where(
                real_market_available,
                "real_market",
                "elo_proxy",
            )
            market_description = "market_home_prob where available, elo_home_prob proxy where missing"
            using_proxy_market = bool((~real_market_available).any())
            if using_proxy_market:
                warnings.append(
                    "Real market mode is using Elo proxy fallback for games without market_home_prob."
                )
        else:
            before_count = len(backtest_data)
            backtest_data = backtest_data[real_market_available].copy()
            backtest_data["market_home_prob_used"] = backtest_data[MARKET_PROBABILITY_COLUMN]
            backtest_data["market_probability_source"] = "real_market"
            market_description = "market_home_prob"
            using_proxy_market = False
            warnings.append(
                f"Real market no-proxy mode kept {len(backtest_data)} of {before_count} rows with market_home_prob."
            )
    else:
        if PROXY_MARKET_PROBABILITY_COLUMN not in backtest_data.columns:
            raise ValueError("elo_home_prob is required for default proxy backtest.")
        backtest_data["market_home_prob_used"] = backtest_data[
            PROXY_MARKET_PROBABILITY_COLUMN
        ]
        backtest_data["market_probability_source"] = "elo_proxy"
        market_description = PROXY_MARKET_PROBABILITY_COLUMN
        using_proxy_market = True

    backtest_data["market_home_prob_used"] = backtest_data["market_home_prob_used"].clip(0.01, 0.99)
    synthetic_flag = (
        backtest_data["is_synthetic_odds"].fillna(False).astype(bool)
        if "is_synthetic_odds" in backtest_data.columns
        else pd.Series(False, index=backtest_data.index)
    )
    backtest_data["market_data_type"] = np.where(
        synthetic_flag,
        "synthetic_test",
        np.where(backtest_data["market_probability_source"] == "elo_proxy", "elo_proxy", "real_market"),
    )
    backtest_data["edge_home"] = (
        backtest_data["model_home_prob"] - backtest_data["market_home_prob_used"]
    )
    backtest_data = backtest_data.sort_values(["game_date", "game_pk"]).reset_index(drop=True)
    return backtest_data, market_description, using_proxy_market, warnings


def max_drawdown(cumulative_profit: pd.Series) -> float:
    """Calculate max drawdown from a cumulative profit series."""
    if cumulative_profit.empty:
        return 0.0
    bankroll = STARTING_BANKROLL + cumulative_profit
    running_max = bankroll.cummax()
    drawdown = running_max - bankroll
    return float(drawdown.max())


def trade_profit(row: pd.Series, side_taken: str, fee_rate: float) -> float:
    """Calculate flat-stake profit for one trade."""
    if side_taken == "home":
        market_probability = row["market_home_prob_used"]
        won = row["home_win"] == 1
    else:
        market_probability = np.clip(1 - row["market_home_prob_used"], 0.01, 0.99)
        won = row["home_win"] == 0

    if not won:
        return -STAKE

    profit_if_win = (1 / market_probability) - 1
    profit_if_win *= 1 - fee_rate
    return float(profit_if_win * STAKE)


def build_trades_for_setting(
    data: pd.DataFrame,
    threshold: float,
    fee_setting: str,
    fee_rate: float,
) -> pd.DataFrame:
    """Build trade rows for one threshold and fee setting."""
    trade_data = data[
        data["split"].isin(PRIMARY_SPLITS)
        & (data["edge_home"].abs() > threshold)
    ].copy()
    if trade_data.empty:
        return pd.DataFrame()

    trade_data["threshold"] = threshold
    trade_data["fee_setting"] = fee_setting
    trade_data["side_taken"] = np.where(trade_data["edge_home"] > threshold, "home", "away")
    trade_data["stake"] = STAKE
    trade_data["profit"] = trade_data.apply(
        lambda row: trade_profit(row, row["side_taken"], fee_rate),
        axis=1,
    )

    output_rows = []
    for split_name, split_trades in trade_data.groupby("split", sort=False):
        split_trades = split_trades.sort_values(["game_date", "game_pk"]).copy()
        split_trades["cumulative_profit"] = split_trades["profit"].cumsum()
        split_trades["bankroll_after_trade"] = (
            STARTING_BANKROLL + split_trades["cumulative_profit"]
        )
        output_rows.append(split_trades)

    trades = pd.concat(output_rows, ignore_index=True)
    return trades[
        [
            "game_date",
            "season",
            "game_pk",
            "home_team",
            "away_team",
            "home_win",
            "model_home_prob",
            "market_home_prob_used",
            "edge_home",
            "threshold",
            "fee_setting",
            "side_taken",
            "market_data_type",
            "stake",
            "profit",
            "cumulative_profit",
            "bankroll_after_trade",
            "split",
        ]
    ].rename(columns={"market_home_prob_used": "market_home_prob"})


def summarize_trade_subset(
    games: pd.DataFrame,
    trades: pd.DataFrame,
    threshold: float,
    split_name: str,
    fee_setting: str,
) -> dict:
    """Summarize one threshold/split/fee combination."""
    n_games = len(games)
    n_trades = len(trades)

    if n_trades == 0:
        return {
            "threshold": threshold,
            "split": split_name,
            "fee_setting": fee_setting,
            "market_data_type": "none",
            "n_games": n_games,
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
        trades["side_taken"] == "home",
        trades["home_win"] == 1,
        trades["home_win"] == 0,
    )
    total_profit = float(trades["profit"].sum())
    cumulative_profit = trades.sort_values(["game_date", "game_pk"])["profit"].cumsum()

    return {
        "threshold": threshold,
        "split": split_name,
        "fee_setting": fee_setting,
        "market_data_type": (
            "synthetic_test"
            if "synthetic_test" in set(trades.get("market_data_type", pd.Series(dtype=str)))
            else "real_market"
        ),
        "n_games": n_games,
        "n_trades": n_trades,
        "trade_rate": n_trades / n_games if n_games else 0.0,
        "home_trades": int((trades["side_taken"] == "home").sum()),
        "away_trades": int((trades["side_taken"] == "away").sum()),
        "win_rate_on_trades": float(trade_wins.mean()),
        "total_profit": total_profit,
        "average_profit_per_trade": total_profit / n_trades,
        "ROI": total_profit / n_trades,
        "average_abs_edge": float(trades["edge_home"].abs().mean()),
        "max_drawdown": max_drawdown(cumulative_profit),
        "final_bankroll": STARTING_BANKROLL + total_profit,
    }


def run_backtest(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all threshold and fee combinations."""
    trade_frames = []
    result_rows = []

    for threshold in THRESHOLDS:
        for fee_setting, fee_rate in FEE_SETTINGS.items():
            trades = build_trades_for_setting(data, threshold, fee_setting, fee_rate)
            if not trades.empty:
                trade_frames.append(trades)

            for split_name in ["validation", "test"]:
                split_games = data[data["split"] == split_name]
                split_trades = trades[trades["split"] == split_name] if not trades.empty else pd.DataFrame()
                result_rows.append(
                    summarize_trade_subset(
                        split_games,
                        split_trades,
                        threshold,
                        split_name,
                        fee_setting,
                    )
                )

            combined_games = data[data["split"].isin(PRIMARY_SPLITS)]
            combined_trades = trades if not trades.empty else pd.DataFrame()
            result_rows.append(
                summarize_trade_subset(
                    combined_games,
                    combined_trades,
                    threshold,
                    "combined_2023_2024",
                    fee_setting,
                )
            )

    all_trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    results = pd.DataFrame(result_rows)
    return results, all_trades


def choose_best_row(results: pd.DataFrame, split_name: str, fee_setting: str | None = None) -> pd.Series | None:
    """Choose best threshold by ROI among rows with enough trades."""
    candidates = results[
        (results["split"] == split_name)
        & (results["n_trades"] >= MIN_TRADES_FOR_BEST)
        & results["ROI"].notna()
    ].copy()
    if fee_setting is not None:
        candidates = candidates[candidates["fee_setting"] == fee_setting]
    if candidates.empty:
        return None
    return candidates.sort_values(["ROI", "n_trades"], ascending=[False, False]).iloc[0]


def build_profit_curve(trades: pd.DataFrame, best_test_row: pd.Series | None) -> pd.DataFrame:
    """Build cumulative profit curve for the best 2024 test setting."""
    if best_test_row is None or trades.empty:
        return pd.DataFrame()

    curve = trades[
        (trades["split"] == "test")
        & (trades["threshold"] == best_test_row["threshold"])
        & (trades["fee_setting"] == best_test_row["fee_setting"])
    ].sort_values(["game_date", "game_pk"]).copy()
    if curve.empty:
        return pd.DataFrame()

    curve["trade_number"] = np.arange(1, len(curve) + 1)
    curve["cumulative_profit"] = curve["profit"].cumsum()
    curve["bankroll"] = STARTING_BANKROLL + curve["cumulative_profit"]
    return curve[
        [
            "trade_number",
            "game_date",
            "game_pk",
            "threshold",
            "fee_setting",
            "profit",
            "cumulative_profit",
            "bankroll",
        ]
    ]


def plot_outputs(results: pd.DataFrame, profit_curve: pd.DataFrame, best_test_row: pd.Series | None) -> None:
    """Create backtest plots, preferring matplotlib when available."""
    try:
        import matplotlib.pyplot as plt

        if not profit_curve.empty:
            plt.figure(figsize=(9, 5))
            plt.plot(profit_curve["trade_number"], profit_curve["cumulative_profit"])
            title = "Backtest Profit Curve"
            if best_test_row is not None:
                title += f" - threshold {best_test_row['threshold']:.2f}, {best_test_row['fee_setting']}"
            plt.title(title)
            plt.xlabel("Trade number")
            plt.ylabel("Cumulative profit")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(PROFIT_CURVE_PNG_PATH, dpi=150)
            plt.close()

        compare = results[
            (results["split"].isin(["validation", "test"]))
            & (results["fee_setting"] == "no_fee")
        ].copy()
        plt.figure(figsize=(9, 5))
        for split_name, split_results in compare.groupby("split"):
            plt.plot(
                split_results["threshold"],
                split_results["ROI"],
                marker="o",
                label=split_name,
            )
        plt.title("Threshold ROI Comparison, No Fee")
        plt.xlabel("Edge threshold")
        plt.ylabel("ROI per trade")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(THRESHOLD_PNG_PATH, dpi=150)
        plt.close()
    except Exception:
        draw_fallback_plots(results, profit_curve, best_test_row)


def draw_fallback_plots(results: pd.DataFrame, profit_curve: pd.DataFrame, best_test_row: pd.Series | None) -> None:
    """Draw simple PNG plots when matplotlib is unavailable."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 900, 550
    left, right, top, bottom = 80, 850, 60, 480
    font = ImageFont.load_default()

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 80, 25), "Backtest Profit Curve", fill="black", font=font)
    draw.line([(left, bottom), (right, bottom)], fill="black", width=2)
    draw.line([(left, bottom), (left, top)], fill="black", width=2)
    if not profit_curve.empty:
        profits = profit_curve["cumulative_profit"].to_numpy()
        min_y = min(float(profits.min()), 0.0)
        max_y = max(float(profits.max()), 1.0)
        y_span = max(max_y - min_y, 1.0)
        points = []
        for index, value in enumerate(profits):
            x = left + int(index / max(len(profits) - 1, 1) * (right - left))
            y = bottom - int((value - min_y) / y_span * (bottom - top))
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill="#2f6f9f", width=3)
    image.save(PROFIT_CURVE_PNG_PATH)

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 110, 25), "Threshold ROI Comparison, No Fee", fill="black", font=font)
    draw.line([(left, bottom), (right, bottom)], fill="black", width=2)
    draw.line([(left, bottom), (left, top)], fill="black", width=2)
    compare = results[
        (results["split"].isin(["validation", "test"]))
        & (results["fee_setting"] == "no_fee")
        & results["ROI"].notna()
    ]
    if not compare.empty:
        min_roi = min(float(compare["ROI"].min()), 0.0)
        max_roi = max(float(compare["ROI"].max()), 0.01)
        roi_span = max(max_roi - min_roi, 0.01)
        colors = {"validation": "#2f6f9f", "test": "#9f4f2f"}
        for split_name, split_results in compare.groupby("split"):
            split_results = split_results.sort_values("threshold")
            points = []
            for row in split_results.itertuples(index=False):
                x = left + int((row.threshold - min(THRESHOLDS)) / (max(THRESHOLDS) - min(THRESHOLDS)) * (right - left))
                y = bottom - int((row.ROI - min_roi) / roi_span * (bottom - top))
                points.append((x, y))
            if len(points) > 1:
                draw.line(points, fill=colors.get(split_name, "black"), width=3)
            for x, y in points:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colors.get(split_name, "black"))
    image.save(THRESHOLD_PNG_PATH)


def format_row(row: pd.Series | None) -> str:
    """Format one best-result row for summaries."""
    if row is None:
        return "No threshold had at least 50 trades."
    return (
        f"threshold={row['threshold']:.2f}, fee_setting={row['fee_setting']}, "
        f"n_trades={int(row['n_trades'])}, ROI={row['ROI']:.4f}, "
        f"total_profit={row['total_profit']:.2f}, max_drawdown={row['max_drawdown']:.2f}, "
        f"final_bankroll={row['final_bankroll']:.2f}"
    )


def build_summary(
    model_column: str,
    market_column: str,
    using_proxy_market: bool,
    synthetic_source_detected: bool,
    synthetic_sources: list[str],
    warnings: list[str],
    results: pd.DataFrame,
) -> str:
    """Build the text backtest summary."""
    best_validation = choose_best_row(results, "validation")
    best_test = choose_best_row(results, "test")
    corresponding_test = None
    if best_validation is not None:
        match = results[
            (results["split"] == "test")
            & (results["threshold"] == best_validation["threshold"])
            & (results["fee_setting"] == best_validation["fee_setting"])
        ]
        if not match.empty:
            corresponding_test = match.iloc[0]

    stability_note = "Results are not stable enough to treat as real edge yet."
    if best_validation is not None and corresponding_test is not None:
        if np.sign(best_validation["ROI"]) == np.sign(corresponding_test["ROI"]):
            stability_note = (
                "Validation and corresponding test ROI have the same sign, but this is still a simulated market."
            )
        else:
            stability_note = (
                "Validation ROI does not carry cleanly to the corresponding test setting, suggesting overfit/noisy edge."
            )

    lines = [
        "Backtest summary",
        "================",
        "",
        f"Model probability: {model_column}",
        f"Market/proxy probability: {market_column}",
    ]
    if synthetic_source_detected:
        lines.extend(
            [
                "WARNING: Synthetic/template/fake odds source detected.",
                f"Synthetic-test sources: {', '.join(synthetic_sources)}",
                "These results are synthetic-test only and must not be interpreted as real market performance.",
            ]
        )
    if using_proxy_market:
        lines.extend(
            [
                "WARNING: Elo probability is being used as a proxy market probability.",
                "This is a simulated market baseline, not a real prediction-market price.",
            ]
        )
    if warnings:
        lines.append("")
        lines.append("Safety warnings:")
        lines.extend(f"- {warning}" for warning in warnings)

    lines.extend(
        [
            "",
            f"Best validation threshold by ROI with at least {MIN_TRADES_FOR_BEST} trades:",
            format_row(best_validation),
            "",
            "Corresponding 2024 test performance for the best validation setting:",
            format_row(corresponding_test),
            "",
            f"Best 2024 test threshold by ROI with at least {MIN_TRADES_FOR_BEST} trades:",
            format_row(best_test),
            "",
            f"Stability/overfit read: {stability_note}",
            "Next recommended step: add real market/odds data and rerun the same backtest using market_home_prob.",
        ]
    )
    return "\n".join(lines)


def build_synthetic_test_summary(
    backtest_data: pd.DataFrame,
    results: pd.DataFrame,
    synthetic_source_detected: bool,
    synthetic_sources: list[str],
) -> str:
    """Build a focused summary for synthetic odds merge/backtest tests."""
    synthetic_rows = 0
    if "source" in backtest_data.columns:
        source_text = backtest_data["source"].fillna("").astype(str).str.lower()
        synthetic_rows = int(
            source_text.apply(
                lambda value: any(marker in value for marker in SYNTHETIC_SOURCE_MARKERS)
            ).sum()
        )

    matched_rows = int(backtest_data["market_home_prob_used"].notna().sum())
    no_proxy_ran = len(backtest_data) > 0 and not results.empty
    match_rate = matched_rows / synthetic_rows if synthetic_rows else 0.0
    n_trades = int(results.loc[results["split"] == "test", "n_trades"].max()) if not results.empty else 0

    lines = [
        "Synthetic odds test summary",
        "===========================",
        "",
        f"Synthetic odds rows in backtest input: {synthetic_rows}",
        f"Rows with market probabilities matched: {matched_rows}",
        f"Match rate: {match_rate:.0%}",
        f"Real-market no-proxy backtest ran: {no_proxy_ran}",
        f"Number of trades: {n_trades}",
        f"Synthetic source detected: {synthetic_source_detected}",
    ]
    if synthetic_sources:
        lines.append(f"Synthetic sources: {', '.join(synthetic_sources)}")
    lines.extend(
        [
            "",
            "WARNING: This was only a merge/backtest plumbing test.",
            "The odds are synthetic and must not be interpreted as real model or trading performance.",
            "Next step: replace synthetic odds with real historical odds.",
        ]
    )
    return "\n".join(lines)


def save_outputs(
    results: pd.DataFrame,
    trades: pd.DataFrame,
    profit_curve: pd.DataFrame,
    summary: str,
    synthetic_summary: str | None = None,
) -> None:
    """Save backtest artifacts."""
    RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)
    trades.to_csv(TRADES_OUTPUT_PATH, index=False)
    profit_curve.to_csv(PROFIT_CURVE_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    if synthetic_summary is not None:
        SYNTHETIC_TEST_SUMMARY_OUTPUT_PATH.write_text(synthetic_summary, encoding="utf-8")


def update_best_plot_inputs(results: pd.DataFrame, trades: pd.DataFrame) -> tuple[pd.Series | None, pd.DataFrame]:
    """Select best test row and derive the profit curve."""
    best_test = choose_best_row(results, "test")
    profit_curve = build_profit_curve(trades, best_test)
    return best_test, profit_curve


def main() -> None:
    """Run the simulated market backtest."""
    args = parse_args()
    allow_proxy = args.allow_proxy
    if not args.use_real_market:
        allow_proxy = True

    predictions = load_predictions(args.use_real_market)
    model_column = identify_model_probability_column(predictions)
    backtest_data, market_description, using_proxy_market, market_warnings = prepare_backtest_data(
        predictions,
        model_column,
        args.use_real_market,
        allow_proxy,
    )
    warnings = validate_inputs(backtest_data, model_column)
    warnings.extend(market_warnings)
    synthetic_source_detected, synthetic_sources = detect_synthetic_market_source(backtest_data)
    if synthetic_source_detected:
        warnings.append(
            "Synthetic/template/fake odds source detected; results are synthetic-test only."
        )
    if using_proxy_market:
        warnings.append(
            "Using elo_home_prob as proxy_market_home_prob for at least some games."
        )

    results, trades = run_backtest(backtest_data)
    best_test, profit_curve = update_best_plot_inputs(results, trades)
    summary = build_summary(
        model_column,
        market_description,
        using_proxy_market,
        synthetic_source_detected,
        synthetic_sources,
        warnings,
        results,
    )
    synthetic_summary = None
    if synthetic_source_detected:
        synthetic_summary = build_synthetic_test_summary(
            backtest_data,
            results,
            synthetic_source_detected,
            synthetic_sources,
        )

    save_outputs(results, trades, profit_curve, summary, synthetic_summary)
    plot_outputs(results, profit_curve, best_test)

    for warning in warnings:
        print(f"WARNING: {warning}")
    print("\nBacktest results preview")
    print(results.head(12).to_string(index=False))
    print("\nBest validation threshold result")
    print(format_row(choose_best_row(results, "validation")))
    print("\nBest 2024 test threshold result")
    print(format_row(choose_best_row(results, "test")))
    print(f"\nSaved summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
