"""Simulate selective betting in a 1% total overround market.

This is a counterfactual best-book / low-fee market simulation. It starts from
Kaggle no-vig market probabilities, reprices them to a 1.01 total overround,
and selects betting rules on validation years only.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover
    plt = None


ENHANCED_PREDICTIONS_PATH = Path("outputs/enhanced_market_model_predictions.csv")
RESIDUAL_PREDICTIONS_PATH = Path("outputs/market_residual_predictions.csv")
ODDS_PATH = Path("data/processed/kaggle_market_odds_standardized.csv")

PRICE_OUTPUT_PATH = Path("data/processed/low_vig_1pct_market_prices.csv")
CANDIDATES_OUTPUT_PATH = Path("outputs/low_vig_1pct_candidates.csv")
RESULTS_OUTPUT_PATH = Path("outputs/low_vig_backtest_results.csv")
RULES_OUTPUT_PATH = Path("outputs/low_vig_selected_rules.csv")
BETS_OUTPUT_PATH = Path("outputs/low_vig_bets.csv")
SENSITIVITY_OUTPUT_PATH = Path("outputs/low_vig_1pct_threshold_sensitivity.csv")
DIAGNOSTICS_OUTPUT_PATH = Path("outputs/low_vig_1pct_edge_diagnostics.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/low_vig_1pct_summary.txt")
ROI_PLOT_PATH = Path("outputs/low_vig_1pct_roi_by_mode.png")
BETS_PLOT_PATH = Path("outputs/low_vig_1pct_bets_by_fold.png")
PROFIT_PLOT_PATH = Path("outputs/low_vig_1pct_profit_curve.png")

TARGET_OVERROUND = 1.01
FOLDS = [
    {"fold": 1, "validation": 2017, "test": 2018},
    {"fold": 2, "validation": 2018, "test": 2019},
    {"fold": 3, "validation": 2019, "test": 2021},
]
STRICT_CONFIG = {
    "mode": "strict",
    "ev_thresholds": [0.00, 0.01, 0.02, 0.03, 0.05],
    "edge_thresholds": [0.00, 0.01, 0.02, 0.03, 0.05],
    "min_validation_bets": [100, 150],
}
DIAGNOSTIC_CONFIG = {
    "mode": "diagnostic",
    "ev_thresholds": [0.00, 0.005, 0.01, 0.02, 0.03, 0.05],
    "edge_thresholds": [0.00, 0.005, 0.01, 0.02, 0.03, 0.05],
    "min_validation_bets": [25, 50, 75, 100],
}
MAX_EDGE_CAPS = [None, 0.10, 0.15]
MARKET_RANGES = {
    "all": (0.0, 1.0),
    "0.30_to_0.70": (0.30, 0.70),
    "0.35_to_0.65": (0.35, 0.65),
    "0.40_to_0.60": (0.40, 0.60),
}
SIDE_FILTERS = ["all", "home_only", "away_only", "favorites_only", "underdogs_only"]
STARTING_BANKROLL = 100.0


def decimal_to_american(decimal_odds: pd.Series | float) -> pd.Series | float:
    """Convert decimal odds to American odds for readability."""
    values = pd.Series(decimal_odds) if not isinstance(decimal_odds, pd.Series) else decimal_odds
    american = np.where(
        values >= 2,
        (values - 1) * 100,
        -100 / (values - 1),
    )
    if isinstance(decimal_odds, pd.Series):
        return pd.Series(american, index=decimal_odds.index)
    return float(american[0])


def load_predictions() -> pd.DataFrame:
    """Load no-vig market probabilities and best available model probabilities."""
    odds = pd.read_csv(ODDS_PATH, parse_dates=["game_date"])
    odds = odds[~odds.get("is_synthetic_odds", False).fillna(False).astype(bool)].copy()
    residual = pd.read_csv(RESIDUAL_PREDICTIONS_PATH, parse_dates=["game_date"])
    data = residual[
        [
            "game_date",
            "season",
            "game_pk",
            "home_team",
            "away_team",
            "home_win",
            "market_home_prob",
            "calibrated_model_prob",
            "blend_95_5_prob",
            "residual_model_prob",
        ]
    ].copy()

    if ENHANCED_PREDICTIONS_PATH.exists():
        enhanced = pd.read_csv(ENHANCED_PREDICTIONS_PATH, parse_dates=["game_date"])
        data = data.merge(
            enhanced[
                [
                    "game_pk",
                    "enhanced_residual_prob",
                    "enhanced_blend_prob",
                    "enhanced_calibrated_prob",
                ]
            ],
            on="game_pk",
            how="left",
            validate="one_to_one",
        )
    else:
        data["enhanced_residual_prob"] = np.nan
        data["enhanced_blend_prob"] = np.nan
        data["enhanced_calibrated_prob"] = np.nan

    data = data.merge(
        odds[["game_date", "season", "home_team", "away_team", "market_away_prob"]],
        on=["game_date", "season", "home_team", "away_team"],
        how="inner",
        validate="many_to_one",
    )

    priority = [
        ("enhanced_residual_prob", "enhanced_residual_prob"),
        ("enhanced_blend_prob", "enhanced_blend_prob"),
        ("enhanced_calibrated_prob", "enhanced_calibrated_prob"),
        ("residual_model_prob", "market_residual_prob"),
        ("blend_95_5_prob", "blend_95_5_prob"),
        ("calibrated_model_prob", "calibrated_model_prob"),
    ]
    data["model_home_prob"] = np.nan
    data["model_prob_source"] = ""
    for column, label in priority:
        missing = data["model_home_prob"].isna() & data[column].notna()
        data.loc[missing, "model_home_prob"] = data.loc[missing, column]
        data.loc[missing, "model_prob_source"] = label

    for column in ["market_home_prob", "market_away_prob", "model_home_prob"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").clip(0.001, 0.999)
    return data.dropna(subset=["model_home_prob", "market_home_prob", "market_away_prob"]).copy()


def create_low_vig_prices(data: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Create a clean 1% overround price table."""
    prices = data[
        ["game_date", "season", "game_pk", "home_team", "away_team", "market_home_prob", "market_away_prob"]
    ].copy()
    raw_home = prices["market_home_prob"] * TARGET_OVERROUND
    raw_away = prices["market_away_prob"] * TARGET_OVERROUND
    prices["low_vig_home_implied"] = raw_home.clip(0.001, 0.999)
    prices["low_vig_away_implied"] = raw_away.clip(0.001, 0.999)
    clipping_count = int((raw_home != prices["low_vig_home_implied"]).sum() + (raw_away != prices["low_vig_away_implied"]).sum())
    overround_error = (
        prices["low_vig_home_implied"] + prices["low_vig_away_implied"] - TARGET_OVERROUND
    ).abs()
    tolerance_failures = int((overround_error > 1e-6).sum())
    prices["home_low_vig_decimal_odds"] = 1 / prices["low_vig_home_implied"]
    prices["away_low_vig_decimal_odds"] = 1 / prices["low_vig_away_implied"]
    prices["home_low_vig_american_odds"] = decimal_to_american(prices["home_low_vig_decimal_odds"]).round(0)
    prices["away_low_vig_american_odds"] = decimal_to_american(prices["away_low_vig_decimal_odds"]).round(0)
    prices["target_overround"] = TARGET_OVERROUND
    return prices, clipping_count, tolerance_failures


def create_candidates(data: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Create home and away candidate bets at 1% overround."""
    merged = data.merge(
        prices[
            [
                "game_pk",
                "low_vig_home_implied",
                "low_vig_away_implied",
                "home_low_vig_decimal_odds",
                "away_low_vig_decimal_odds",
            ]
        ],
        on="game_pk",
        how="inner",
        validate="one_to_one",
    )
    rows = []
    for row in merged.itertuples(index=False):
        for side, breakeven_prob, decimal_odds, model_prob, outcome in [
            (
                "home",
                float(row.low_vig_home_implied),
                float(row.home_low_vig_decimal_odds),
                float(row.model_home_prob),
                int(row.home_win),
            ),
            (
                "away",
                float(row.low_vig_away_implied),
                float(row.away_low_vig_decimal_odds),
                1 - float(row.model_home_prob),
                1 - int(row.home_win),
            ),
        ]:
            edge = model_prob - breakeven_prob
            ev = model_prob * (decimal_odds - 1) - (1 - model_prob)
            profit = decimal_odds - 1 if outcome else -1.0
            rows.append(
                {
                    "game_date": row.game_date,
                    "season": int(row.season),
                    "game_pk": int(row.game_pk),
                    "home_team": row.home_team,
                    "away_team": row.away_team,
                    "home_win": int(row.home_win),
                    "target_overround": TARGET_OVERROUND,
                    "side": side,
                    "outcome": int(outcome),
                    "market_home_prob": float(row.market_home_prob),
                    "market_away_prob": float(row.market_away_prob),
                    "model_home_prob": float(row.model_home_prob),
                    "model_prob_source": row.model_prob_source,
                    "model_prob": model_prob,
                    "breakeven_prob": breakeven_prob,
                    "decimal_odds": decimal_odds,
                    "edge": edge,
                    "abs_edge": abs(edge),
                    "EV": ev,
                    "profit": profit,
                    "favorite_or_underdog": "favorite" if breakeven_prob > 0.5 else "underdog",
                }
            )
    candidates = pd.DataFrame(rows)
    candidates["market_probability_bucket"] = pd.cut(
        candidates["breakeven_prob"],
        bins=[0, 0.30, 0.40, 0.50, 0.60, 0.70, 1.0],
        labels=["<0.30", "0.30-0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70+"],
        include_lowest=True,
    )
    candidates["EV_bucket"] = pd.cut(
        candidates["EV"],
        bins=[-np.inf, 0, 0.005, 0.01, 0.02, 0.05, np.inf],
        labels=["<=0", "0-0.005", "0.005-0.01", "0.01-0.02", "0.02-0.05", ">0.05"],
    )
    candidates["edge_bucket"] = pd.cut(
        candidates["edge"],
        bins=[-np.inf, 0, 0.005, 0.01, 0.02, 0.05, np.inf],
        labels=["<=0", "0-0.005", "0.005-0.01", "0.01-0.02", "0.02-0.05", ">0.05"],
    )
    return candidates


def max_drawdown(profits: pd.Series) -> float:
    """Calculate max drawdown from ordered profits."""
    if profits.empty:
        return 0.0
    bankroll = STARTING_BANKROLL + profits.cumsum()
    return float((bankroll.cummax() - bankroll).max())


def rule_grid(config: dict) -> list[dict]:
    """Generate candidate rules for strict or diagnostic mode."""
    rules = []
    for ev_threshold, edge_threshold, max_edge_cap, market_range, side_filter, min_bets in product(
        config["ev_thresholds"],
        config["edge_thresholds"],
        MAX_EDGE_CAPS,
        MARKET_RANGES,
        SIDE_FILTERS,
        config["min_validation_bets"],
    ):
        rules.append(
            {
                "mode": config["mode"],
                "ev_threshold": ev_threshold,
                "edge_threshold": edge_threshold,
                "max_edge_cap": max_edge_cap,
                "market_range": market_range,
                "side_filter": side_filter,
                "min_validation_bets": min_bets,
            }
        )
    return rules


def apply_rule(candidates: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Filter candidates by one rule."""
    if rule.get("rule_type") == "no_bet":
        return candidates.iloc[0:0].copy()
    low, high = MARKET_RANGES[rule["market_range"]]
    mask = (
        (candidates["EV"] >= rule["ev_threshold"])
        & (candidates["edge"] >= rule["edge_threshold"])
        & (candidates["breakeven_prob"].between(low, high, inclusive="both"))
    )
    if rule["max_edge_cap"] is not None:
        mask &= candidates["abs_edge"] <= rule["max_edge_cap"]
    if rule["side_filter"] == "home_only":
        mask &= candidates["side"] == "home"
    elif rule["side_filter"] == "away_only":
        mask &= candidates["side"] == "away"
    elif rule["side_filter"] == "favorites_only":
        mask &= candidates["favorite_or_underdog"] == "favorite"
    elif rule["side_filter"] == "underdogs_only":
        mask &= candidates["favorite_or_underdog"] == "underdog"
    return candidates[mask].copy()


def summarize_trades(trades: pd.DataFrame, n_games: int, fold: int, split: str, rule: dict) -> dict:
    """Summarize trades for one split."""
    if trades.empty:
        return {
            "fold": fold,
            "split": split,
            "target_overround": TARGET_OVERROUND,
            "n_games": n_games,
            "n_bets": 0,
            "bet_rate": 0.0,
            "ROI": np.nan,
            "total_profit": 0.0,
            "win_rate": np.nan,
            "average_EV": np.nan,
            "average_edge": np.nan,
            "average_decimal_odds": np.nan,
            "max_drawdown": 0.0,
            "positive_ROI": False,
            **rule,
        }
    ordered = trades.sort_values(["game_date", "game_pk", "side"]).copy()
    total_profit = float(ordered["profit"].sum())
    roi = total_profit / len(ordered)
    return {
        "fold": fold,
        "split": split,
        "target_overround": TARGET_OVERROUND,
        "n_games": n_games,
        "n_bets": len(ordered),
        "bet_rate": len(ordered) / max(n_games, 1),
        "ROI": roi,
        "total_profit": total_profit,
        "win_rate": float(ordered["outcome"].mean()),
        "average_EV": float(ordered["EV"].mean()),
        "average_edge": float(ordered["edge"].mean()),
        "average_decimal_odds": float(ordered["decimal_odds"].mean()),
        "max_drawdown": max_drawdown(ordered["profit"]),
        "positive_ROI": bool(roi > 0),
        **rule,
    }


def select_rule(validation: pd.DataFrame, fold: int, config: dict) -> tuple[dict, pd.DataFrame]:
    """Select a rule on validation data only."""
    rows = []
    n_games = validation["game_pk"].nunique()
    for rule in rule_grid(config):
        trades = apply_rule(validation, rule)
        rows.append(summarize_trades(trades, n_games, fold, "validation_rule_search", rule))
    search = pd.DataFrame(rows)
    possible = search[
        (search["n_bets"] >= search["min_validation_bets"])
        & (search["ROI"] > 0)
        & (search["average_EV"] > 0)
    ].copy()
    if possible.empty:
        return (
            {
                "mode": config["mode"],
                "rule_type": "no_bet",
                "ev_threshold": np.nan,
                "edge_threshold": np.nan,
                "max_edge_cap": np.nan,
                "market_range": "none",
                "side_filter": "none",
                "min_validation_bets": np.nan,
                "selection_reason": "No validation rule had positive ROI, positive EV, and the required bet count.",
            },
            search,
        )
    possible["selection_score"] = (
        possible["ROI"]
        + 0.0002 * np.log1p(possible["n_bets"])
        - 0.0005 * possible["max_drawdown"].fillna(0)
    )
    selected = possible.sort_values(["selection_score", "n_bets"], ascending=[False, False]).iloc[0]
    return (
        {
            "mode": config["mode"],
            "rule_type": "selected",
            "ev_threshold": float(selected["ev_threshold"]),
            "edge_threshold": float(selected["edge_threshold"]),
            "max_edge_cap": None if pd.isna(selected["max_edge_cap"]) else float(selected["max_edge_cap"]),
            "market_range": selected["market_range"],
            "side_filter": selected["side_filter"],
            "min_validation_bets": int(selected["min_validation_bets"]),
            "selection_reason": "Selected on validation ROI/EV with bet-count and drawdown preference.",
        },
        search,
    )


def run_mode(candidates: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run one selection mode across folds."""
    results = []
    rules = []
    sensitivity = []
    bet_frames = []
    for fold in FOLDS:
        validation = candidates[candidates["season"] == fold["validation"]].copy()
        test = candidates[candidates["season"] == fold["test"]].copy()
        selected_rule, search = select_rule(validation, fold["fold"], config)
        for _, row in search.iterrows():
            rule = {
                key: row[key]
                for key in ["mode", "ev_threshold", "edge_threshold", "max_edge_cap", "market_range", "side_filter", "min_validation_bets"]
            }
            for split_name, split_candidates in [("validation_rule_search", validation), ("test_rule_search", test)]:
                trades = apply_rule(split_candidates, rule)
                sensitivity.append(summarize_trades(trades, split_candidates["game_pk"].nunique(), fold["fold"], split_name, rule))

        validation_trades = apply_rule(validation, selected_rule)
        test_trades = apply_rule(test, selected_rule)
        validation_summary = summarize_trades(
            validation_trades, validation["game_pk"].nunique(), fold["fold"], "validation_selected_rule", selected_rule
        )
        test_summary = summarize_trades(test_trades, test["game_pk"].nunique(), fold["fold"], "test", selected_rule)
        results.extend([validation_summary, test_summary])
        rules.append(
            {
                "mode": config["mode"],
                "fold": fold["fold"],
                "validation_year": fold["validation"],
                "test_year": fold["test"],
                **selected_rule,
                "validation_ROI": validation_summary["ROI"],
                "validation_n_bets": validation_summary["n_bets"],
                "test_ROI": test_summary["ROI"],
                "test_n_bets": test_summary["n_bets"],
            }
        )
        for split_name, trades in [("validation", validation_trades), ("test", test_trades)]:
            if not trades.empty:
                trades = trades.copy()
                trades["mode"] = config["mode"]
                trades["fold"] = fold["fold"]
                trades["split"] = split_name
                bet_frames.append(trades)
    bets = pd.concat(bet_frames, ignore_index=True) if bet_frames else candidates.iloc[0:0].copy()
    if not bets.empty:
        bets = bets.sort_values(["mode", "fold", "split", "game_date", "game_pk", "side"])
        bets["cumulative_profit"] = bets.groupby(["mode", "fold", "split"])["profit"].cumsum()
    return pd.DataFrame(results), pd.DataFrame(rules), bets, pd.DataFrame(sensitivity)


def edge_diagnostics(candidates: pd.DataFrame) -> pd.DataFrame:
    """Build edge diagnostics for final test years only."""
    test_candidates = candidates[candidates["season"].isin([2018, 2019, 2021])].copy()
    rows = []
    for group_name, column in [
        ("EV_bucket", "EV_bucket"),
        ("edge_bucket", "edge_bucket"),
        ("market_probability_bucket", "market_probability_bucket"),
        ("side", "side"),
        ("favorite_or_underdog", "favorite_or_underdog"),
    ]:
        for bucket, group in test_candidates.groupby(column, observed=True):
            if group.empty:
                continue
            total_profit = float(group["profit"].sum())
            rows.append(
                {
                    "diagnostic_group": group_name,
                    "bucket": bucket,
                    "n_bets": len(group),
                    "average_model_probability": float(group["model_prob"].mean()),
                    "average_breakeven_probability": float(group["breakeven_prob"].mean()),
                    "actual_win_rate": float(group["outcome"].mean()),
                    "ROI": total_profit / len(group),
                    "average_EV": float(group["EV"].mean()),
                    "model_calibration_gap": float(group["outcome"].mean() - group["model_prob"].mean()),
                }
            )
    return pd.DataFrame(rows)


def make_plots(results: pd.DataFrame, bets: pd.DataFrame) -> str:
    """Create plots if matplotlib is installed."""
    if plt is None:
        return "matplotlib unavailable; 1% low-vig plots skipped."
    test = results[results["split"] == "test"].copy()
    plt.figure(figsize=(8, 4))
    for mode, group in test.groupby("mode"):
        plt.bar(group["fold"].astype(str) + f" {mode}", group["ROI"].fillna(0), label=mode)
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(rotation=30)
    plt.ylabel("Test ROI")
    plt.title("1% low-vig ROI by mode/fold")
    plt.tight_layout()
    plt.savefig(ROI_PLOT_PATH)
    plt.close()

    plt.figure(figsize=(8, 4))
    for mode, group in test.groupby("mode"):
        plt.bar(group["fold"].astype(str) + f" {mode}", group["n_bets"], label=mode)
    plt.xticks(rotation=30)
    plt.ylabel("Test bets")
    plt.title("1% low-vig bets by mode/fold")
    plt.tight_layout()
    plt.savefig(BETS_PLOT_PATH)
    plt.close()

    test_bets = bets[bets["split"] == "test"].copy()
    if not test_bets.empty:
        plt.figure(figsize=(10, 5))
        for (mode, fold), group in test_bets.groupby(["mode", "fold"]):
            plt.plot(range(1, len(group) + 1), group["cumulative_profit"], label=f"{mode} fold {fold}")
        plt.axhline(0, color="black", linewidth=1)
        plt.xlabel("Bet number")
        plt.ylabel("Cumulative profit")
        plt.title("1% low-vig test profit curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PROFIT_PLOT_PATH)
        plt.close()
    return "1% low-vig plots created."


def build_summary(results: pd.DataFrame, rules: pd.DataFrame, candidates: pd.DataFrame, plot_status: str, clipping_count: int, tolerance_failures: int) -> str:
    """Build the 1% low-vig summary text."""
    test = results[results["split"] == "test"].copy()
    mode_summary = test.groupby("mode").agg(
        positive_test_folds=("positive_ROI", "sum"),
        average_test_ROI=("ROI", "mean"),
        average_test_bets=("n_bets", "mean"),
    ).reset_index()
    strict = test[test["mode"] == "strict"]
    diagnostic = test[test["mode"] == "diagnostic"]
    strict_positive = int(strict["positive_ROI"].sum())
    diagnostic_positive = int(diagnostic["positive_ROI"].sum())
    if strict_positive >= 2 and strict["n_bets"].mean() >= 50:
        interpretation = "Exploratory evidence of profitability under simulated 1% overround, not real exchange data."
    elif diagnostic_positive >= 2:
        interpretation = "Possible signal in diagnostic mode, but not robust enough for a final profitability claim."
    else:
        interpretation = "Even at 1% simulated house edge, model still lacks stable selective edge."
    issue_note = (
        "The primary issue is validation-to-test transfer and sparse qualifying test bets, not lack of validation candidates."
        if int(rules["validation_n_bets"].fillna(0).sum()) > 0
        else "The primary issue is that validation rules rarely satisfy positive ROI, positive EV, and bet-count requirements."
    )
    return "\n".join(
        [
            "1% low-vig market simulation summary",
            "====================================",
            "",
            "This simulates a best-book / low-fee market with total overround 1.01.",
            "It does not modify the original Kaggle moneylines and is not real exchange/Kalshi data.",
            "Rules are selected on validation years only and applied unchanged to test years.",
            f"Candidate bets at 1% overround: {len(candidates)}",
            f"Clipped implied probabilities: {clipping_count}",
            f"Overround tolerance failures: {tolerance_failures}",
            f"Plot status: {plot_status}",
            "",
            "Mode summary:",
            mode_summary.to_string(index=False),
            "",
            "Selected rules:",
            rules.to_string(index=False),
            "",
            "Test results:",
            test[["mode", "fold", "n_bets", "ROI", "total_profit", "win_rate", "average_EV", "average_edge", "max_drawdown"]].to_string(index=False),
            "",
            f"Strict positive test folds: {strict_positive} / 3",
            f"Diagnostic positive test folds: {diagnostic_positive} / 3",
            f"Interpretation: {interpretation}",
            f"Diagnostic note: {issue_note}",
        ]
    )


def main() -> None:
    """Run the 1% low-vig simulation."""
    data = load_predictions()
    prices, clipping_count, tolerance_failures = create_low_vig_prices(data)
    candidates = create_candidates(data, prices)
    strict_results, strict_rules, strict_bets, strict_sensitivity = run_mode(candidates, STRICT_CONFIG)
    diagnostic_results, diagnostic_rules, diagnostic_bets, diagnostic_sensitivity = run_mode(candidates, DIAGNOSTIC_CONFIG)
    results = pd.concat([strict_results, diagnostic_results], ignore_index=True)
    rules = pd.concat([strict_rules, diagnostic_rules], ignore_index=True)
    bets = pd.concat([strict_bets, diagnostic_bets], ignore_index=True)
    sensitivity = pd.concat([strict_sensitivity, diagnostic_sensitivity], ignore_index=True)
    diagnostics = edge_diagnostics(candidates)
    plot_status = make_plots(results, bets)
    summary = build_summary(results, rules, candidates, plot_status, clipping_count, tolerance_failures)

    PRICE_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(PRICE_OUTPUT_PATH, index=False)
    candidates.to_csv(CANDIDATES_OUTPUT_PATH, index=False)
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)
    rules.to_csv(RULES_OUTPUT_PATH, index=False)
    bets.to_csv(BETS_OUTPUT_PATH, index=False)
    sensitivity.to_csv(SENSITIVITY_OUTPUT_PATH, index=False)
    diagnostics.to_csv(DIAGNOSTICS_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved 1% low-vig prices to {PRICE_OUTPUT_PATH}")
    print(f"Saved candidates to {CANDIDATES_OUTPUT_PATH}")
    print(f"Saved threshold sensitivity to {SENSITIVITY_OUTPUT_PATH}")
    print(f"Saved edge diagnostics to {DIAGNOSTICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
