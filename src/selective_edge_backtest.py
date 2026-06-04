"""Run validation-selected selective betting diagnostics against Kaggle odds.

This script uses actual Kaggle moneylines for payouts. It does not evaluate
closing line value because the Kaggle file has one verified moneyline column.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - environment-dependent fallback
    plt = None


FEATURES_PATH = Path("data/processed/features_market_selective.csv")
ENHANCED_PREDICTIONS_PATH = Path("outputs/enhanced_market_model_predictions.csv")
RESIDUAL_PREDICTIONS_PATH = Path("outputs/market_residual_predictions.csv")
KAGGLE_PREDICTIONS_PATH = Path("outputs/kaggle_predictions_with_market.csv")
ODDS_PATH = Path("data/processed/kaggle_market_odds_standardized.csv")

CANDIDATES_OUTPUT_PATH = Path("outputs/selective_edge_candidates.csv")
RESULTS_OUTPUT_PATH = Path("outputs/selective_edge_backtest_results.csv")
BETS_OUTPUT_PATH = Path("outputs/selective_edge_bets.csv")
RULES_OUTPUT_PATH = Path("outputs/selective_edge_rules_by_fold.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/selective_edge_summary.txt")
PROFIT_CURVE_PATH = Path("outputs/selective_edge_profit_curve.png")
ROI_BY_FOLD_PATH = Path("outputs/selective_edge_roi_by_fold.png")
ROI_BY_RULE_PATH = Path("outputs/selective_edge_roi_by_rule.png")

FOLDS = [
    {"fold": 1, "train": "2012-2016", "validation": 2017, "test": 2018},
    {"fold": 2, "train": "2012-2017", "validation": 2018, "test": 2019},
    {"fold": 3, "train": "2012-2018", "validation": 2019, "test": 2021},
]
EV_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07]
EDGE_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07]
MAX_EDGE_CAPS = [None, 0.10, 0.15]
MARKET_RANGES = {
    "all": (0.0, 1.0),
    "0.30_to_0.70": (0.30, 0.70),
    "0.35_to_0.65": (0.35, 0.65),
    "0.40_to_0.60": (0.40, 0.60),
}
SIDE_FILTERS = ["all", "favorites_only", "underdogs_only", "home_only", "away_only"]
MIN_VALIDATION_BETS = [50, 100, 150]
STAKE = 1.0
STARTING_BANKROLL = 100.0


def american_to_decimal(odds: float) -> float:
    """Convert American odds to decimal odds."""
    if pd.isna(odds) or odds == 0:
        return np.nan
    if odds > 0:
        return float(1 + odds / 100)
    return float(1 + 100 / abs(odds))


def max_drawdown(profits: pd.Series) -> float:
    """Calculate max drawdown from ordered flat-stake profits."""
    if profits.empty:
        return 0.0
    bankroll = STARTING_BANKROLL + profits.cumsum()
    return float((bankroll.cummax() - bankroll).max())


def bootstrap_roi_ci(profits: pd.Series, n_bootstrap: int = 300) -> tuple[float, float]:
    """Estimate a simple bootstrap confidence interval for ROI."""
    if profits.empty:
        return np.nan, np.nan
    rng = np.random.default_rng(153)
    values = profits.to_numpy(dtype=float)
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def binomial_win_rate_z(win_rate: float, breakeven_probability: float, n_bets: int) -> float:
    """Calculate a rough binomial-style z score versus average breakeven probability."""
    if n_bets <= 0 or breakeven_probability <= 0 or breakeven_probability >= 1:
        return np.nan
    standard_error = np.sqrt(breakeven_probability * (1 - breakeven_probability) / n_bets)
    if standard_error == 0:
        return np.nan
    return float((win_rate - breakeven_probability) / standard_error)


def load_base_predictions() -> pd.DataFrame:
    """Load predictions and market odds, prioritizing enhanced probabilities when available."""
    odds = pd.read_csv(ODDS_PATH, parse_dates=["game_date"])
    if "is_synthetic_odds" in odds.columns:
        odds = odds[~odds["is_synthetic_odds"].fillna(False).astype(bool)].copy()

    base = pd.read_csv(KAGGLE_PREDICTIONS_PATH, parse_dates=["game_date"])
    residual = pd.read_csv(RESIDUAL_PREDICTIONS_PATH, parse_dates=["game_date"])
    enhanced = pd.read_csv(ENHANCED_PREDICTIONS_PATH, parse_dates=["game_date"])

    keys = ["game_date", "season", "game_pk", "home_team", "away_team", "home_win"]
    data = base[keys + ["calibrated_model_prob"]].merge(
        odds[
            [
                "game_date",
                "season",
                "home_team",
                "away_team",
                "home_moneyline",
                "away_moneyline",
                "market_home_prob",
                "market_away_prob",
            ]
        ],
        on=["game_date", "season", "home_team", "away_team"],
        how="inner",
        validate="many_to_one",
    )
    data = data.merge(
        residual[["game_pk", "residual_model_prob", "blend_95_5_prob"]],
        on="game_pk",
        how="left",
        validate="one_to_one",
    )
    data = data.merge(
        enhanced[
            [
                "game_pk",
                "enhanced_calibrated_prob",
                "enhanced_blend_prob",
                "enhanced_residual_prob",
            ]
        ],
        on="game_pk",
        how="left",
        validate="one_to_one",
    )

    data["model_home_prob"] = data["enhanced_residual_prob"]
    data["model_prob_source"] = np.where(data["model_home_prob"].notna(), "enhanced_residual_prob", "")
    fallbacks = [
        ("residual_model_prob", "market_residual_prob"),
        ("enhanced_blend_prob", "enhanced_blend_prob"),
        ("blend_95_5_prob", "blend_95_5_prob"),
        ("calibrated_model_prob", "calibrated_model_prob"),
    ]
    for column, label in fallbacks:
        missing = data["model_home_prob"].isna() & data[column].notna()
        data.loc[missing, "model_home_prob"] = data.loc[missing, column]
        data.loc[missing, "model_prob_source"] = label

    probability_columns = [
        "market_home_prob",
        "model_home_prob",
        "calibrated_model_prob",
        "residual_model_prob",
        "blend_95_5_prob",
        "enhanced_calibrated_prob",
        "enhanced_blend_prob",
        "enhanced_residual_prob",
    ]
    for column in probability_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce").clip(0.001, 0.999)
    return data.dropna(subset=["model_home_prob", "home_moneyline", "away_moneyline"]).copy()


def create_candidates(data: pd.DataFrame) -> pd.DataFrame:
    """Create one home and one away candidate for every game."""
    rows = []
    variant_columns = [
        column
        for column in [
            "calibrated_model_prob",
            "residual_model_prob",
            "blend_95_5_prob",
            "enhanced_calibrated_prob",
            "enhanced_blend_prob",
            "enhanced_residual_prob",
        ]
        if column in data.columns
    ]
    for row in data.itertuples(index=False):
        variants = [getattr(row, col) for col in variant_columns if not pd.isna(getattr(row, col))]
        disagreement = float(np.nanstd(variants)) if len(variants) >= 2 else 0.0
        for side in ["home", "away"]:
            if side == "home":
                offered_odds = float(row.home_moneyline)
                model_prob = float(row.model_home_prob)
                no_vig_market_prob = float(row.market_home_prob)
                outcome = int(row.home_win)
            else:
                offered_odds = float(row.away_moneyline)
                model_prob = 1 - float(row.model_home_prob)
                no_vig_market_prob = float(row.market_away_prob)
                outcome = 1 - int(row.home_win)
            decimal_odds = american_to_decimal(offered_odds)
            breakeven_prob = 1 / decimal_odds
            edge = model_prob - breakeven_prob
            ev = model_prob * (decimal_odds - 1) - (1 - model_prob)
            profit = (decimal_odds - 1) if outcome == 1 else -STAKE
            rows.append(
                {
                    "game_date": row.game_date,
                    "season": int(row.season),
                    "game_pk": int(row.game_pk),
                    "home_team": row.home_team,
                    "away_team": row.away_team,
                    "home_win": int(row.home_win),
                    "side": side,
                    "outcome": int(outcome),
                    "offered_odds": offered_odds,
                    "decimal_odds": decimal_odds,
                    "breakeven_prob": breakeven_prob,
                    "market_side_prob_no_vig": no_vig_market_prob,
                    "model_prob": model_prob,
                    "market_home_prob": float(row.market_home_prob),
                    "model_home_prob": float(row.model_home_prob),
                    "model_prob_source": row.model_prob_source,
                    "edge": edge,
                    "abs_edge": abs(edge),
                    "EV": ev,
                    "profit": profit,
                    "disagreement_model_vs_market": abs(float(row.model_home_prob) - float(row.market_home_prob)),
                    "disagreement_between_model_variants": disagreement,
                    "favorite_or_underdog": "favorite" if offered_odds < 0 else "underdog",
                    "home_or_away_side": side,
                }
            )
    candidates = pd.DataFrame(rows)
    candidates["market_probability_bucket"] = pd.cut(
        candidates["market_side_prob_no_vig"],
        bins=[0, 0.30, 0.40, 0.50, 0.60, 0.70, 1.0],
        labels=["<0.30", "0.30-0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70+"],
        include_lowest=True,
    )
    candidates["edge_bucket"] = pd.cut(
        candidates["edge"],
        bins=[-np.inf, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, np.inf],
        labels=["<-0.10", "-0.10--0.05", "-0.05--0.02", "-0.02-0.02", "0.02-0.05", "0.05-0.10", ">0.10"],
    )
    return candidates


def rule_grid() -> list[dict]:
    """Generate candidate betting rules."""
    rules = []
    for ev_threshold, edge_threshold, max_edge_cap, market_range, side_filter, min_bets in product(
        EV_THRESHOLDS,
        EDGE_THRESHOLDS,
        MAX_EDGE_CAPS,
        MARKET_RANGES,
        SIDE_FILTERS,
        MIN_VALIDATION_BETS,
    ):
        rules.append(
            {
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
    """Filter candidates according to a rule."""
    if rule.get("rule_type") == "no_bet":
        return candidates.iloc[0:0].copy()
    low, high = MARKET_RANGES[rule["market_range"]]
    mask = (
        (candidates["EV"] >= rule["ev_threshold"])
        & (candidates["edge"] >= rule["edge_threshold"])
        & (candidates["market_side_prob_no_vig"].between(low, high, inclusive="both"))
    )
    if rule["max_edge_cap"] is not None:
        mask &= candidates["abs_edge"] <= rule["max_edge_cap"]
    if rule["side_filter"] == "favorites_only":
        mask &= candidates["favorite_or_underdog"] == "favorite"
    elif rule["side_filter"] == "underdogs_only":
        mask &= candidates["favorite_or_underdog"] == "underdog"
    elif rule["side_filter"] == "home_only":
        mask &= candidates["side"] == "home"
    elif rule["side_filter"] == "away_only":
        mask &= candidates["side"] == "away"
    return candidates[mask].copy()


def grouped_profit(trades: pd.DataFrame, column: str) -> str:
    """Return compact profit by group text."""
    if trades.empty:
        return ""
    grouped = trades.groupby(column, observed=True)["profit"].sum().sort_index()
    return "; ".join(f"{idx}:{value:.2f}" for idx, value in grouped.items())


def summarize_trades(trades: pd.DataFrame, n_games: int, fold: int, split: str, rule: dict) -> dict:
    """Summarize filtered trades."""
    if trades.empty:
        return {
            "fold": fold,
            "split": split,
            "n_games": n_games,
            "n_bets": 0,
            "bet_rate": 0.0,
            "win_rate": np.nan,
            "ROI": np.nan,
            "total_profit": 0.0,
            "average_profit_per_bet": np.nan,
            "average_EV": np.nan,
            "average_edge": np.nan,
            "average_decimal_odds": np.nan,
            "max_drawdown": 0.0,
            "profit_by_side": "",
            "profit_by_month": "",
            "profit_by_market_probability_bucket": "",
            "profit_by_edge_bucket": "",
            "sportsbook_breakeven_probability_average": np.nan,
            "model_probability_average": np.nan,
            "actual_win_rate": np.nan,
            "roi_ci_low": np.nan,
            "roi_ci_high": np.nan,
            "win_rate_z_vs_breakeven": np.nan,
            **rule,
        }
    ordered = trades.sort_values(["game_date", "game_pk", "side"]).copy()
    total_profit = float(ordered["profit"].sum())
    roi = total_profit / len(ordered)
    ci_low, ci_high = bootstrap_roi_ci(ordered["profit"])
    average_breakeven = float(ordered["breakeven_prob"].mean())
    win_rate = float(ordered["outcome"].mean())
    ordered["month"] = pd.to_datetime(ordered["game_date"]).dt.month
    return {
        "fold": fold,
        "split": split,
        "n_games": n_games,
        "n_bets": len(ordered),
        "bet_rate": len(ordered) / max(n_games, 1),
        "win_rate": win_rate,
        "ROI": roi,
        "total_profit": total_profit,
        "average_profit_per_bet": roi,
        "average_EV": float(ordered["EV"].mean()),
        "average_edge": float(ordered["edge"].mean()),
        "average_decimal_odds": float(ordered["decimal_odds"].mean()),
        "max_drawdown": max_drawdown(ordered["profit"]),
        "profit_by_side": grouped_profit(ordered, "side"),
        "profit_by_month": grouped_profit(ordered, "month"),
        "profit_by_market_probability_bucket": grouped_profit(ordered, "market_probability_bucket"),
        "profit_by_edge_bucket": grouped_profit(ordered, "edge_bucket"),
        "sportsbook_breakeven_probability_average": average_breakeven,
        "model_probability_average": float(ordered["model_prob"].mean()),
        "actual_win_rate": win_rate,
        "roi_ci_low": ci_low,
        "roi_ci_high": ci_high,
        "win_rate_z_vs_breakeven": binomial_win_rate_z(win_rate, average_breakeven, len(ordered)),
        **rule,
    }


def select_rule(validation_candidates: pd.DataFrame, fold: int) -> tuple[dict, pd.DataFrame]:
    """Select a rule using validation data only."""
    rows = []
    n_games = validation_candidates["game_pk"].nunique()
    for rule in rule_grid():
        trades = apply_rule(validation_candidates, rule)
        summary = summarize_trades(trades, n_games, fold, "validation_rule_search", rule)
        rows.append(summary)
    search = pd.DataFrame(rows)

    possible = search[
        (search["n_bets"] >= search["min_validation_bets"])
        & (search["ROI"] > 0)
        & (search["average_EV"] > 0)
    ].copy()
    if possible.empty:
        rule = {
            "rule_type": "no_bet",
            "ev_threshold": np.nan,
            "edge_threshold": np.nan,
            "max_edge_cap": np.nan,
            "market_range": "none",
            "side_filter": "none",
            "min_validation_bets": np.nan,
            "selection_reason": "No validation rule had positive ROI, positive EV, and the required bet count.",
        }
        return rule, search

    possible["preferred_size"] = np.where(possible["n_bets"] >= 100, 1, 0)
    possible["selection_score"] = (
        possible["ROI"]
        + 0.0002 * np.log1p(possible["n_bets"])
        - 0.0005 * possible["max_drawdown"].fillna(0)
    )
    selected = possible.sort_values(
        ["preferred_size", "selection_score", "n_bets"],
        ascending=[False, False, False],
    ).iloc[0]
    rule = {
        "rule_type": "selected",
        "ev_threshold": float(selected["ev_threshold"]),
        "edge_threshold": float(selected["edge_threshold"]),
        "max_edge_cap": None if pd.isna(selected["max_edge_cap"]) else float(selected["max_edge_cap"]),
        "market_range": selected["market_range"],
        "side_filter": selected["side_filter"],
        "min_validation_bets": int(selected["min_validation_bets"]),
        "selection_reason": "Selected on validation ROI/EV with bet-count and drawdown preference.",
    }
    return rule, search


def run_walk_forward(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run validation-selected selective betting across folds."""
    result_rows = []
    selected_bets = []
    selected_rules = []
    for fold in FOLDS:
        validation = candidates[candidates["season"] == fold["validation"]].copy()
        test = candidates[candidates["season"] == fold["test"]].copy()
        rule, search = select_rule(validation, fold["fold"])
        validation_trades = apply_rule(validation, rule)
        test_trades = apply_rule(test, rule)

        validation_summary = summarize_trades(
            validation_trades,
            validation["game_pk"].nunique(),
            fold["fold"],
            "validation_selected_rule",
            rule,
        )
        test_summary = summarize_trades(
            test_trades,
            test["game_pk"].nunique(),
            fold["fold"],
            "test",
            rule,
        )
        result_rows.extend([validation_summary, test_summary])
        selected_rules.append(
            {
                "fold": fold["fold"],
                "train": fold["train"],
                "validation_year": fold["validation"],
                "test_year": fold["test"],
                **rule,
                "validation_ROI": validation_summary["ROI"],
                "validation_n_bets": validation_summary["n_bets"],
                "test_ROI": test_summary["ROI"],
                "test_n_bets": test_summary["n_bets"],
            }
        )
        if not validation_trades.empty:
            validation_trades = validation_trades.copy()
            validation_trades["fold"] = fold["fold"]
            validation_trades["split"] = "validation"
            selected_bets.append(validation_trades)
        if not test_trades.empty:
            test_trades = test_trades.copy()
            test_trades["fold"] = fold["fold"]
            test_trades["split"] = "test"
            selected_bets.append(test_trades)

        search_path = Path(f"outputs/selective_edge_rule_search_fold_{fold['fold']}.csv")
        search.to_csv(search_path, index=False)

    if selected_bets:
        bets = pd.concat(selected_bets, ignore_index=True)
    else:
        bets = candidates.iloc[0:0].copy()
        bets["fold"] = pd.Series(dtype="int64")
        bets["split"] = pd.Series(dtype="object")
        bets["cumulative_profit"] = pd.Series(dtype="float64")
        bets["bankroll_after_bet"] = pd.Series(dtype="float64")
    if not bets.empty:
        bets = bets.sort_values(["fold", "split", "game_date", "game_pk", "side"]).reset_index(drop=True)
        bets["cumulative_profit"] = bets.groupby(["fold", "split"])["profit"].cumsum()
        bets["bankroll_after_bet"] = STARTING_BANKROLL + bets["cumulative_profit"]
    return pd.DataFrame(result_rows), bets, pd.DataFrame(selected_rules)


def make_plots(results: pd.DataFrame, bets: pd.DataFrame) -> None:
    """Create selective edge diagnostic plots."""
    if plt is None:
        print("matplotlib is not available. Skipping selective edge plots.")
        return
    if not bets.empty:
        plt.figure(figsize=(10, 5))
        for (fold, split), group in bets.groupby(["fold", "split"]):
            if split != "test":
                continue
            ordered = group.sort_values(["game_date", "game_pk", "side"])
            plt.plot(range(1, len(ordered) + 1), ordered["cumulative_profit"], label=f"Fold {fold} test")
        plt.axhline(0, color="black", linewidth=1)
        plt.xlabel("Bet number")
        plt.ylabel("Cumulative profit")
        plt.title("Selective edge test profit curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PROFIT_CURVE_PATH)
        plt.close()

    test_results = results[results["split"] == "test"].copy()
    if not test_results.empty:
        plt.figure(figsize=(8, 4))
        plt.bar(test_results["fold"].astype(str), test_results["ROI"].fillna(0))
        plt.axhline(0, color="black", linewidth=1)
        plt.xlabel("Fold")
        plt.ylabel("ROI per $1 bet")
        plt.title("Selective edge ROI by fold")
        plt.tight_layout()
        plt.savefig(ROI_BY_FOLD_PATH)
        plt.close()

    validation_results = results[results["split"] == "validation_selected_rule"].copy()
    if not validation_results.empty:
        labels = validation_results["fold"].astype(str)
        x = np.arange(len(labels))
        plt.figure(figsize=(8, 4))
        plt.bar(x - 0.15, validation_results["ROI"].fillna(0), width=0.3, label="Validation")
        plt.bar(x + 0.15, test_results["ROI"].fillna(0), width=0.3, label="Test")
        plt.axhline(0, color="black", linewidth=1)
        plt.xticks(x, labels)
        plt.xlabel("Fold")
        plt.ylabel("ROI per $1 bet")
        plt.title("Validation-selected rule ROI")
        plt.legend()
        plt.tight_layout()
        plt.savefig(ROI_BY_RULE_PATH)
        plt.close()


def build_summary(results: pd.DataFrame, rules: pd.DataFrame, candidates: pd.DataFrame) -> str:
    """Build text summary for selective betting results."""
    test = results[results["split"] == "test"].copy()
    positive_folds = int((test["ROI"].fillna(-np.inf) > 0).sum())
    average_test_roi = float(test["ROI"].dropna().mean()) if test["ROI"].notna().any() else np.nan
    if positive_folds < 2:
        interpretation = "No stable selective edge was found."
    elif positive_folds == 2:
        interpretation = "Exploratory selective edge, not robust enough for a strong profitability claim."
    else:
        interpretation = "Promising selective edge, but still requires more odds data and CLV validation."

    lines = [
        "Selective edge backtest summary",
        "===============================",
        "",
        "Odds source: Kaggle MLB Vegas odds, using actual one-column moneylines for payouts.",
        "No synthetic odds, Elo proxy odds, or 2020 final claims are used.",
        "CLV is not evaluated because Kaggle has no verified opening/closing split.",
        "Plot status: skipped if matplotlib is unavailable in the active environment.",
        "",
        f"Candidate rows: {len(candidates)}",
        f"Games represented: {candidates['game_pk'].nunique()}",
        "Model probability source priority: enhanced_residual_prob, market_residual_prob, enhanced_blend_prob, blend_95_5_prob, calibrated_model_prob.",
        "",
        "Selected rules by fold:",
        rules.to_string(index=False),
        "",
        "Validation/test results:",
        results[
            [
                "fold",
                "split",
                "n_bets",
                "win_rate",
                "ROI",
                "total_profit",
                "average_EV",
                "average_edge",
                "max_drawdown",
                "roi_ci_low",
                "roi_ci_high",
            ]
        ].to_string(index=False),
        "",
        f"Average test ROI: {average_test_roi:.6f}" if not pd.isna(average_test_roi) else "Average test ROI: unavailable",
        f"Positive test ROI folds: {positive_folds} / 3",
        f"Interpretation: {interpretation}",
    ]
    return "\n".join(lines)


def main() -> None:
    """Create candidate bets, run walk-forward selection, and save outputs."""
    if not FEATURES_PATH.exists():
        print(f"{FEATURES_PATH} not found. Run src/build_high_signal_retrosheet_features.py first.")
        return
    features = pd.read_csv(FEATURES_PATH, usecols=["game_pk"])
    data = load_base_predictions()
    data = data[data["game_pk"].isin(set(features["game_pk"]))].copy()
    candidates = create_candidates(data)
    results, bets, rules = run_walk_forward(candidates)
    summary = build_summary(results, rules, candidates)

    CANDIDATES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(CANDIDATES_OUTPUT_PATH, index=False)
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)
    bets.to_csv(BETS_OUTPUT_PATH, index=False)
    rules.to_csv(RULES_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    make_plots(results, bets)

    print(summary)
    print(f"\nSaved candidates to {CANDIDATES_OUTPUT_PATH}")
    print(f"Saved results to {RESULTS_OUTPUT_PATH}")
    print(f"Saved selected bets to {BETS_OUTPUT_PATH}")
    print(f"Saved selected rules to {RULES_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
