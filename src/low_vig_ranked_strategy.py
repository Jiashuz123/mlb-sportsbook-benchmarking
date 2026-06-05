"""Ranked top-K betting strategies for the simulated 1% low-vig market.

This script is a counterfactual diagnostic, not a real sportsbook or exchange
backtest. It uses the 1% overround candidate prices created by
``low_vig_market_backtest.py`` and selects ranked betting rules using
validation years only.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CANDIDATES_PATH = Path("outputs/low_vig_1pct_candidates.csv")
THRESHOLD_RESULTS_PATH = Path("outputs/low_vig_backtest_results.csv")

RESULTS_PATH = Path("outputs/low_vig_ranked_strategy_results.csv")
BETS_PATH = Path("outputs/low_vig_ranked_strategy_bets.csv")
RULES_PATH = Path("outputs/low_vig_ranked_strategy_rules.csv")
SUMMARY_PATH = Path("outputs/low_vig_ranked_strategy_summary.txt")

PROFIT_CURVE_PATH = Path("outputs/low_vig_ranked_profit_curve.png")
ROI_BY_FOLD_PATH = Path("outputs/low_vig_ranked_roi_by_fold.png")
BETS_BY_FOLD_PATH = Path("outputs/low_vig_ranked_bets_by_fold.png")

FOLDS = [
    {"fold": 1, "validation_year": 2017, "test_year": 2018},
    {"fold": 2, "validation_year": 2018, "test_year": 2019},
    {"fold": 3, "validation_year": 2019, "test_year": 2021},
]

SCORE_COLUMNS = [
    "rank_score_ev",
    "rank_score_edge",
    "rank_score_conservative",
    "rank_score_calibration_adjusted",
]

SIDE_FILTERS = ["all", "home_only", "away_only", "favorites_only", "underdogs_only"]
MARKET_RANGES = {
    "all": (None, None),
    "0.30_to_0.70": (0.30, 0.70),
    "0.35_to_0.65": (0.35, 0.65),
    "0.40_to_0.60": (0.40, 0.60),
}
TOP_SEASON_K = [25, 50, 100, 150, 200]
TOP_MONTH_K = [5, 10, 15, 20]


@dataclass(frozen=True)
class Strategy:
    score_column: str
    policy_type: str
    k: int
    side_filter: str
    market_range: str

    @property
    def name(self) -> str:
        return (
            f"{self.score_column}|{self.policy_type}|k={self.k}|"
            f"{self.side_filter}|{self.market_range}"
        )


def safe_roi(total_profit: float, n_bets: int) -> float:
    """Return profit per $1 bet."""
    if n_bets == 0:
        return np.nan
    return total_profit / n_bets


def max_drawdown(profits: Iterable[float]) -> float:
    """Compute max drawdown from a flat-stake cumulative profit path."""
    values = np.asarray(list(profits), dtype=float)
    if values.size == 0:
        return 0.0
    curve = np.cumsum(values)
    peaks = np.maximum.accumulate(np.insert(curve, 0, 0.0))[1:]
    return float(np.max(peaks - curve))


def summarize_bets(
    bets: pd.DataFrame,
    *,
    fold: int,
    year: int,
    split: str,
    strategy: Strategy | None,
    selection_status: str,
) -> dict:
    """Summarize a bet set for one fold and split."""
    n_bets = len(bets)
    total_profit = float(bets["profit"].sum()) if n_bets else 0.0
    roi = safe_roi(total_profit, n_bets)

    if n_bets:
        profit_by_side = bets.groupby("side")["profit"].sum().round(6).to_dict()
        profit_by_month = bets.groupby("month")["profit"].sum().round(6).to_dict()
        profit_by_bucket = (
            bets.groupby("market_probability_bucket")["profit"].sum().round(6).to_dict()
        )
    else:
        profit_by_side = {}
        profit_by_month = {}
        profit_by_bucket = {}

    return {
        "fold": fold,
        "year": year,
        "split": split,
        "selection_status": selection_status,
        "strategy_name": strategy.name if strategy else "no_bet",
        "score_column": strategy.score_column if strategy else "none",
        "policy_type": strategy.policy_type if strategy else "none",
        "k": strategy.k if strategy else np.nan,
        "side_filter": strategy.side_filter if strategy else "none",
        "market_range": strategy.market_range if strategy else "none",
        "n_bets": n_bets,
        "ROI": roi,
        "total_profit": total_profit,
        "win_rate": float(bets["outcome"].mean()) if n_bets else np.nan,
        "average_EV": float(bets["EV"].mean()) if n_bets else np.nan,
        "average_edge": float(bets["edge"].mean()) if n_bets else np.nan,
        "average_decimal_odds": float(bets["decimal_odds"].mean()) if n_bets else np.nan,
        "average_model_prob": float(bets["model_prob"].mean()) if n_bets else np.nan,
        "average_breakeven_prob": float(bets["breakeven_prob"].mean()) if n_bets else np.nan,
        "max_drawdown": max_drawdown(bets["profit"]) if n_bets else 0.0,
        "profit_by_side": str(profit_by_side),
        "profit_by_month": str(profit_by_month),
        "profit_by_market_prob_bucket": str(profit_by_bucket),
    }


def add_rank_scores(candidates: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Create ranked strategy scores."""
    df = candidates.copy()
    df["rank_score_ev"] = df["EV"]
    df["rank_score_edge"] = df["edge"]

    huge_edge_penalty = np.where(df["abs_edge"] > 0.10, (df["abs_edge"] - 0.10) * 0.75, 0.0)
    extreme_market_penalty = np.maximum(0.0, np.abs(df["breakeven_prob"] - 0.50) - 0.20) * 0.10
    disagreement = np.abs(df["model_prob"] - df["breakeven_prob"])
    disagreement_penalty = np.where(disagreement > 0.10, (disagreement - 0.10) * 0.50, 0.0)

    df["rank_score_conservative"] = (
        df["EV"] - huge_edge_penalty - extreme_market_penalty - disagreement_penalty
    )

    calibration_note = "Calibration-adjusted score used conservative score; no compatible calibration bucket table was applied."
    df["rank_score_calibration_adjusted"] = df["rank_score_conservative"]
    return df, calibration_note


def build_strategy_grid() -> list[Strategy]:
    """Build all candidate ranked policies."""
    strategies: list[Strategy] = []
    for score_column, side_filter, market_range in product(
        SCORE_COLUMNS, SIDE_FILTERS, MARKET_RANGES.keys()
    ):
        for k in TOP_SEASON_K:
            strategies.append(
                Strategy(score_column, "top_per_season", k, side_filter, market_range)
            )
        for k in TOP_MONTH_K:
            strategies.append(
                Strategy(score_column, "top_per_month", k, side_filter, market_range)
            )
    return strategies


def apply_filters(df: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    """Apply side and market probability filters."""
    filtered = df.copy()

    if strategy.side_filter == "home_only":
        filtered = filtered[filtered["side"] == "home"]
    elif strategy.side_filter == "away_only":
        filtered = filtered[filtered["side"] == "away"]
    elif strategy.side_filter == "favorites_only":
        filtered = filtered[filtered["favorite_or_underdog"] == "favorite"]
    elif strategy.side_filter == "underdogs_only":
        filtered = filtered[filtered["favorite_or_underdog"] == "underdog"]

    low, high = MARKET_RANGES[strategy.market_range]
    if low is not None:
        filtered = filtered[filtered["breakeven_prob"].between(low, high, inclusive="both")]

    return filtered


def select_ranked_bets(df: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    """Select top-ranked bets for a season or for each month."""
    filtered = apply_filters(df, strategy)
    if filtered.empty:
        return filtered.copy()

    sort_cols = [strategy.score_column, "EV", "edge"]
    ranked = filtered.sort_values(sort_cols, ascending=[False, False, False]).copy()

    # Avoid betting both sides of the same game under a ranked policy.
    ranked = ranked.drop_duplicates(subset=["game_pk"], keep="first")

    if strategy.policy_type == "top_per_season":
        selected = ranked.head(strategy.k)
    else:
        selected = (
            ranked.groupby("month", group_keys=False)
            .head(strategy.k)
            .sort_values(["game_date", "game_pk"])
        )

    return selected.copy()


def strategy_passes_validation(summary: dict) -> bool:
    """Validation-only rule acceptance criteria."""
    if summary["n_bets"] < 25:
        return False
    if not np.isfinite(summary["ROI"]) or summary["ROI"] <= 0:
        return False
    if not np.isfinite(summary["average_EV"]) or summary["average_EV"] <= 0:
        return False

    # Keep the drawdown rule simple and transparent: reject strategies whose
    # worst drawdown exceeds the larger of $25 or half the validation stake.
    drawdown_limit = max(25.0, summary["n_bets"] * 0.50)
    return summary["max_drawdown"] <= drawdown_limit


def selection_score(summary: dict) -> float:
    """Rank validation strategies while giving a small preference to sample size."""
    return float(summary["ROI"]) + min(float(summary["n_bets"]), 200.0) * 0.0001


def load_candidates() -> pd.DataFrame:
    """Load candidate bets and basic validation."""
    if not CANDIDATES_PATH.exists():
        raise FileNotFoundError(
            f"{CANDIDATES_PATH} not found. Run src/low_vig_market_backtest.py first."
        )

    df = pd.read_csv(CANDIDATES_PATH)
    required = {
        "game_date",
        "season",
        "game_pk",
        "side",
        "outcome",
        "model_prob",
        "breakeven_prob",
        "decimal_odds",
        "edge",
        "abs_edge",
        "EV",
        "profit",
        "favorite_or_underdog",
        "market_probability_bucket",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Candidate file is missing required columns: {missing}")

    df["game_date"] = pd.to_datetime(df["game_date"])
    df["month"] = df["game_date"].dt.month
    df = df[df["season"] != 2020].copy()
    return df


def compare_threshold_results(ranked_results: pd.DataFrame) -> pd.DataFrame:
    """Compare ranked strategy against prior threshold strategies."""
    rows = []

    if THRESHOLD_RESULTS_PATH.exists():
        threshold = pd.read_csv(THRESHOLD_RESULTS_PATH)
        test = threshold[threshold["split"] == "test"].copy()
        for mode, group in test.groupby("mode"):
            nonzero = group[group["n_bets"] > 0]
            rows.append(
                {
                    "strategy_family": f"threshold_{mode}",
                    "positive_test_folds": int((nonzero["ROI"] > 0).sum()),
                    "average_test_ROI": float(nonzero["ROI"].mean())
                    if len(nonzero)
                    else np.nan,
                    "average_test_bets": float(group["n_bets"].mean()),
                    "total_test_bets": int(group["n_bets"].sum()),
                }
            )

    ranked_test = ranked_results[ranked_results["split"] == "test"].copy()
    ranked_nonzero = ranked_test[ranked_test["n_bets"] > 0]
    rows.append(
        {
            "strategy_family": "ranked_top_k",
            "positive_test_folds": int((ranked_nonzero["ROI"] > 0).sum()),
            "average_test_ROI": float(ranked_nonzero["ROI"].mean())
            if len(ranked_nonzero)
            else np.nan,
            "average_test_bets": float(ranked_test["n_bets"].mean()),
            "total_test_bets": int(ranked_test["n_bets"].sum()),
        }
    )

    return pd.DataFrame(rows)


def make_plots(results: pd.DataFrame, bets: pd.DataFrame) -> str:
    """Create plots if matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return "matplotlib unavailable; ranked strategy plots skipped."

    test = results[results["split"] == "test"].copy()
    if test.empty:
        return "No test results available for plots."

    plt.figure(figsize=(7, 4))
    plt.bar(test["fold"].astype(str), test["ROI"].fillna(0.0))
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("Fold")
    plt.ylabel("ROI")
    plt.title("Ranked Top-K Test ROI by Fold")
    plt.tight_layout()
    plt.savefig(ROI_BY_FOLD_PATH, dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.bar(test["fold"].astype(str), test["n_bets"])
    plt.xlabel("Fold")
    plt.ylabel("Test Bets")
    plt.title("Ranked Top-K Test Bets by Fold")
    plt.tight_layout()
    plt.savefig(BETS_BY_FOLD_PATH, dpi=150)
    plt.close()

    if not bets.empty:
        plot_bets = bets.sort_values(["test_year", "game_date", "game_pk"]).copy()
        plot_bets["cumulative_profit"] = plot_bets["profit"].cumsum()
        plt.figure(figsize=(8, 4))
        plt.plot(plot_bets["game_date"], plot_bets["cumulative_profit"])
        plt.axhline(0, color="black", linewidth=1)
        plt.xlabel("Date")
        plt.ylabel("Cumulative Profit")
        plt.title("Ranked Top-K Test Profit Curve")
        plt.tight_layout()
        plt.savefig(PROFIT_CURVE_PATH, dpi=150)
        plt.close()

    return "Ranked strategy plots created."


def write_summary(
    results: pd.DataFrame,
    rules: pd.DataFrame,
    comparison: pd.DataFrame,
    calibration_note: str,
    plot_status: str,
) -> str:
    """Write a concise text summary."""
    test = results[results["split"] == "test"].copy()
    nonzero = test[test["n_bets"] > 0]
    positive_folds = int((nonzero["ROI"] > 0).sum())
    average_test_roi = float(nonzero["ROI"].mean()) if len(nonzero) else np.nan
    average_test_bets = float(test["n_bets"].mean()) if len(test) else 0.0

    if positive_folds >= 3 and test["n_bets"].min() >= 25:
        interpretation = (
            "Promising counterfactual signal, but still not real-market profitability."
        )
    elif positive_folds >= 2:
        interpretation = (
            "Exploratory low-vig signal, but not robust enough for a final profitability claim."
        )
    else:
        interpretation = "No stable low-vig edge was found."

    lines = [
        "Ranked top-K 1% low-vig strategy summary",
        "========================================",
        "",
        "This is a simulated 1% total overround market, not real exchange/Kalshi data.",
        "Strategies are selected on validation years only and applied unchanged to test years.",
        calibration_note,
        f"Plot status: {plot_status}",
        "",
        "Selected ranked strategies:",
        rules.to_string(index=False),
        "",
        "Validation/test results:",
        results[
            [
                "fold",
                "year",
                "split",
                "selection_status",
                "strategy_name",
                "n_bets",
                "ROI",
                "total_profit",
                "win_rate",
                "average_EV",
                "average_edge",
                "max_drawdown",
            ]
        ].to_string(index=False),
        "",
        "Threshold comparison:",
        comparison.to_string(index=False),
        "",
        f"Positive ranked test ROI folds: {positive_folds} / 3",
        f"Average ranked test ROI on nonzero-bet folds: {average_test_roi:.6f}"
        if np.isfinite(average_test_roi)
        else "Average ranked test ROI on nonzero-bet folds: n/a",
        f"Average ranked test bets per fold: {average_test_bets:.2f}",
        f"Interpretation: {interpretation}",
    ]

    text = "\n".join(lines)
    SUMMARY_PATH.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    """Run ranked top-K low-vig strategy evaluation."""
    candidates = load_candidates()
    candidates, calibration_note = add_rank_scores(candidates)
    strategies = build_strategy_grid()

    all_results: list[dict] = []
    all_rules: list[dict] = []
    all_test_bets: list[pd.DataFrame] = []

    for fold_spec in FOLDS:
        fold = fold_spec["fold"]
        validation_year = fold_spec["validation_year"]
        test_year = fold_spec["test_year"]

        validation_pool = candidates[candidates["season"] == validation_year].copy()
        test_pool = candidates[candidates["season"] == test_year].copy()

        validation_summaries = []
        for strategy in strategies:
            bets = select_ranked_bets(validation_pool, strategy)
            summary = summarize_bets(
                bets,
                fold=fold,
                year=validation_year,
                split="validation",
                strategy=strategy,
                selection_status="candidate",
            )
            if strategy_passes_validation(summary):
                validation_summaries.append((strategy, summary))

        if validation_summaries:
            selected_strategy, selected_validation_summary = max(
                validation_summaries, key=lambda item: selection_score(item[1])
            )
            selection_status = "selected"
            validation_bets = select_ranked_bets(validation_pool, selected_strategy)
            test_bets = select_ranked_bets(test_pool, selected_strategy)
        else:
            selected_strategy = None
            selection_status = "no_bet"
            validation_bets = validation_pool.iloc[0:0].copy()
            test_bets = test_pool.iloc[0:0].copy()

        validation_summary = summarize_bets(
            validation_bets,
            fold=fold,
            year=validation_year,
            split="validation",
            strategy=selected_strategy,
            selection_status=selection_status,
        )
        test_summary = summarize_bets(
            test_bets,
            fold=fold,
            year=test_year,
            split="test",
            strategy=selected_strategy,
            selection_status=selection_status,
        )

        all_results.extend([validation_summary, test_summary])
        all_rules.append(
            {
                "fold": fold,
                "validation_year": validation_year,
                "test_year": test_year,
                "selection_status": selection_status,
                "strategy_name": selected_strategy.name if selected_strategy else "no_bet",
                "score_column": selected_strategy.score_column if selected_strategy else "none",
                "policy_type": selected_strategy.policy_type if selected_strategy else "none",
                "k": selected_strategy.k if selected_strategy else np.nan,
                "side_filter": selected_strategy.side_filter if selected_strategy else "none",
                "market_range": selected_strategy.market_range if selected_strategy else "none",
                "validation_ROI": validation_summary["ROI"],
                "validation_n_bets": validation_summary["n_bets"],
                "test_ROI": test_summary["ROI"],
                "test_n_bets": test_summary["n_bets"],
            }
        )

        if not test_bets.empty:
            labeled = test_bets.copy()
            labeled["fold"] = fold
            labeled["validation_year"] = validation_year
            labeled["test_year"] = test_year
            labeled["strategy_name"] = selected_strategy.name if selected_strategy else "no_bet"
            labeled["cumulative_profit"] = labeled["profit"].cumsum()
            all_test_bets.append(labeled)

    results = pd.DataFrame(all_results)
    rules = pd.DataFrame(all_rules)
    ranked_bets = pd.concat(all_test_bets, ignore_index=True) if all_test_bets else pd.DataFrame()
    comparison = compare_threshold_results(results)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    rules.to_csv(RULES_PATH, index=False)
    ranked_bets.to_csv(BETS_PATH, index=False)

    plot_status = make_plots(results, ranked_bets)
    summary_text = write_summary(results, rules, comparison, calibration_note, plot_status)

    print(summary_text)


if __name__ == "__main__":
    main()
