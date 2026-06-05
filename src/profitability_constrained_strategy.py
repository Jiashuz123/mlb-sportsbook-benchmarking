"""Profitability-constrained strategy for the simulated 1% low-vig market.

This experiment only selects bets when validation-year evidence satisfies
strict profitability constraints. Test years are never used for rule selection.
The market prices are simulated from a 1% total overround, not real exchange
prices.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 153
VALIDATION_BOOTSTRAPS = 200
FINAL_BOOTSTRAPS = 1000
RANDOM_SIMS = 1000

CANDIDATES_PATH = Path("outputs/low_vig_1pct_candidates.csv")

BETS_PATH = Path("outputs/profitability_constrained_bets.csv")
RESULTS_PATH = Path("outputs/profitability_constrained_results.csv")
RULES_PATH = Path("outputs/profitability_constrained_rules.csv")
COMBINED_PATH = Path("outputs/profitability_constrained_combined.csv")
RANDOM_BASELINE_PATH = Path("outputs/profitability_constrained_random_baseline.csv")
ORACLE_PATH = Path("outputs/profitability_constrained_oracle_diagnostic.csv")
SUMMARY_PATH = Path("outputs/profitability_constrained_summary.txt")
DOC_PATH = Path("docs/profitability_constrained_strategy.md")

FOLDS = [
    {"fold": 1, "train_years": "2012-2016", "validation_year": 2017, "test_year": 2018},
    {"fold": 2, "train_years": "2012-2017", "validation_year": 2018, "test_year": 2019},
    {"fold": 3, "train_years": "2012-2018", "validation_year": 2019, "test_year": 2021},
]

MIN_EV_VALUES = [0.00, 0.005, 0.01, 0.02, 0.03, 0.05]
MIN_EDGE_VALUES = [0.00, 0.005, 0.01, 0.02, 0.03, 0.05]
MAX_EDGE_VALUES = [None, 0.10, 0.15]
MARKET_RANGES = {
    "all": (None, None),
    "0.30_to_0.70": (0.30, 0.70),
    "0.35_to_0.65": (0.35, 0.65),
    "0.40_to_0.60": (0.40, 0.60),
}
SIDE_FILTERS = ["all", "home", "away", "favorite", "underdog"]
RANK_POLICIES = [("none", None), ("top_k_per_year", 25), ("top_k_per_year", 50), ("top_k_per_year", 100), ("top_k_per_month", 5), ("top_k_per_month", 10), ("top_k_per_month", 15)]


def max_drawdown(profits: pd.Series | np.ndarray) -> float:
    """Return positive max drawdown from cumulative profit."""
    values = np.asarray(profits, dtype=float)
    if values.size == 0:
        return 0.0
    curve = np.cumsum(values)
    peaks = np.maximum.accumulate(np.insert(curve, 0, 0.0))[1:]
    return float(np.max(peaks - curve))


def bootstrap_roi_stats(profits: np.ndarray, n_bootstraps: int, rng: np.random.Generator) -> dict:
    """Bootstrap ROI distribution for a selected bet set."""
    n = len(profits)
    if n == 0:
        return {
            "bootstrap_prob_roi_gt_0": np.nan,
            "bootstrap_roi_p10": np.nan,
            "bootstrap_roi_ci_low": np.nan,
            "bootstrap_roi_ci_high": np.nan,
        }

    rois = np.empty(n_bootstraps)
    indices = np.arange(n)
    for i in range(n_bootstraps):
        sample = rng.choice(indices, size=n, replace=True)
        rois[i] = profits[sample].sum() / n

    return {
        "bootstrap_prob_roi_gt_0": float((rois > 0).mean()),
        "bootstrap_roi_p10": float(np.quantile(rois, 0.10)),
        "bootstrap_roi_ci_low": float(np.quantile(rois, 0.025)),
        "bootstrap_roi_ci_high": float(np.quantile(rois, 0.975)),
    }


def load_candidates() -> pd.DataFrame:
    """Load 1% low-vig candidate bets."""
    if not CANDIDATES_PATH.exists():
        raise FileNotFoundError(f"{CANDIDATES_PATH} not found. Run low_vig_market_backtest.py first.")

    df = pd.read_csv(CANDIDATES_PATH, parse_dates=["game_date"])
    required = [
        "game_date",
        "season",
        "side",
        "model_prob",
        "breakeven_prob",
        "decimal_odds",
        "edge",
        "EV",
        "outcome",
        "profit",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required candidate columns: {missing}")

    if "favorite_or_underdog" not in df.columns:
        df["favorite_or_underdog"] = np.where(df["breakeven_prob"] >= 0.50, "favorite", "underdog")
    if "market_probability_bucket" not in df.columns:
        df["market_probability_bucket"] = pd.cut(
            df["breakeven_prob"],
            bins=[0, 0.30, 0.40, 0.50, 0.60, 0.70, 1],
            labels=["<0.30", "0.30-0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70+"],
            include_lowest=True,
        ).astype(str)

    df["month"] = df["game_date"].dt.month
    df = df[df["season"] != 2020].copy()
    return df


def build_rule_grid() -> list[dict]:
    """Create the validation-only search grid."""
    rules = []
    for min_ev, min_edge, max_edge, market_range, side_filter, rank_policy in product(
        MIN_EV_VALUES,
        MIN_EDGE_VALUES,
        MAX_EDGE_VALUES,
        MARKET_RANGES.keys(),
        SIDE_FILTERS,
        RANK_POLICIES,
    ):
        policy_type, k = rank_policy
        rules.append(
            {
                "min_EV": min_ev,
                "min_edge": min_edge,
                "max_edge": max_edge,
                "market_prob_range": market_range,
                "side_filter": side_filter,
                "rank_policy": policy_type,
                "top_k": k,
            }
        )
    return rules


def apply_rule(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Apply one candidate betting rule."""
    selected = df[(df["EV"] >= rule["min_EV"]) & (df["edge"] >= rule["min_edge"])].copy()

    if rule["max_edge"] is not None:
        selected = selected[selected["edge"].abs() <= rule["max_edge"]]

    low, high = MARKET_RANGES[rule["market_prob_range"]]
    if low is not None:
        selected = selected[selected["breakeven_prob"].between(low, high, inclusive="both")]

    if rule["side_filter"] in {"home", "away"}:
        selected = selected[selected["side"] == rule["side_filter"]]
    elif rule["side_filter"] == "favorite":
        selected = selected[selected["favorite_or_underdog"] == "favorite"]
    elif rule["side_filter"] == "underdog":
        selected = selected[selected["favorite_or_underdog"] == "underdog"]

    if selected.empty:
        return selected

    selected = selected.sort_values(["EV", "edge"], ascending=[False, False])
    selected = selected.drop_duplicates(subset=["game_pk"], keep="first")

    if rule["rank_policy"] == "top_k_per_year":
        selected = selected.head(int(rule["top_k"]))
    elif rule["rank_policy"] == "top_k_per_month":
        selected = selected.groupby("month", group_keys=False).head(int(rule["top_k"]))

    return selected.sort_values(["game_date", "game_pk"]).copy()


def summarize_bets(bets: pd.DataFrame, *, fold: int, year: int, split: str, mode: str, rule: dict | None) -> dict:
    """Compute summary metrics for selected bets."""
    n_bets = len(bets)
    total_profit = float(bets["profit"].sum()) if n_bets else 0.0
    return {
        "mode": mode,
        "fold": fold,
        "year": year,
        "split": split,
        "selection": "selected" if rule else "no_bet",
        "n_bets": n_bets,
        "ROI": total_profit / n_bets if n_bets else np.nan,
        "total_profit": total_profit,
        "win_rate": float(bets["outcome"].mean()) if n_bets else np.nan,
        "average_EV": float(bets["EV"].mean()) if n_bets else np.nan,
        "average_edge": float(bets["edge"].mean()) if n_bets else np.nan,
        "average_decimal_odds": float(bets["decimal_odds"].mean()) if n_bets else np.nan,
        "max_drawdown": max_drawdown(bets["profit"]) if n_bets else 0.0,
        "profit_by_side": str(bets.groupby("side")["profit"].sum().round(6).to_dict()) if n_bets else "{}",
        "profit_by_month": str(bets.groupby("month")["profit"].sum().round(6).to_dict()) if n_bets else "{}",
        "profit_by_market_prob_bucket": str(bets.groupby("market_probability_bucket")["profit"].sum().round(6).to_dict()) if n_bets else "{}",
        "profit_by_favorite_underdog": str(bets.groupby("favorite_or_underdog")["profit"].sum().round(6).to_dict()) if n_bets else "{}",
    }


def preliminary_admissible(summary: dict, mode: str) -> bool:
    """Cheap checks before bootstrapping validation candidates."""
    if mode == "strict":
        return (
            summary["n_bets"] >= 25
            and np.isfinite(summary["ROI"])
            and summary["ROI"] > 0
            and summary["average_EV"] > 0
            and summary["average_edge"] > 0
            and summary["max_drawdown"] <= 15
        )
    return (
        summary["n_bets"] >= 50
        and np.isfinite(summary["ROI"])
        and summary["ROI"] > 0
        and summary["average_EV"] > 0
        and summary["max_drawdown"] <= 15
    )


def bootstrap_admissible(summary: dict, mode: str) -> bool:
    """Apply bootstrap admissibility checks."""
    if mode == "strict":
        return summary["bootstrap_prob_roi_gt_0"] >= 0.75 and summary["bootstrap_roi_p10"] > -0.05
    return summary["bootstrap_prob_roi_gt_0"] >= 0.85 and summary["bootstrap_roi_p10"] >= 0


def selection_score(summary: dict) -> float:
    """Validation-only selection score."""
    return (
        float(summary["ROI"])
        + 0.5 * float(summary["average_EV"])
        - 0.02 * abs(float(summary["max_drawdown"]))
        + 0.001 * min(int(summary["n_bets"]), 100)
    )


def choose_rule(validation_df: pd.DataFrame, rules: list[dict], fold: int, year: int, mode: str) -> tuple[dict | None, dict, pd.DataFrame]:
    """Choose one rule using validation data only."""
    rng = np.random.default_rng(RANDOM_SEED + fold + (0 if mode == "strict" else 100))
    admissible = []

    for rule_id, rule in enumerate(rules):
        bets = apply_rule(validation_df, rule)
        summary = summarize_bets(bets, fold=fold, year=year, split="validation", mode=mode, rule=rule)
        summary["rule_id"] = rule_id

        if not preliminary_admissible(summary, mode):
            continue

        boot = bootstrap_roi_stats(bets["profit"].to_numpy(), VALIDATION_BOOTSTRAPS, rng)
        summary.update(boot)
        if bootstrap_admissible(summary, mode):
            admissible.append((rule, summary))

    if not admissible:
        no_bet_summary = summarize_bets(validation_df.iloc[0:0], fold=fold, year=year, split="validation", mode=mode, rule=None)
        no_bet_summary.update(
            {
                "rule_id": np.nan,
                "bootstrap_prob_roi_gt_0": np.nan,
                "bootstrap_roi_p10": np.nan,
                "bootstrap_roi_ci_low": np.nan,
                "bootstrap_roi_ci_high": np.nan,
                "selection_reason": "No validation rule satisfied profitability constraints.",
            }
        )
        return None, no_bet_summary, validation_df.iloc[0:0].copy()

    selected_rule, selected_summary = max(
        admissible,
        key=lambda item: (selection_score(item[1]), item[1]["n_bets"]),
    )
    selected_summary["selection_reason"] = "Selected by validation profitability constraints and selection score."
    selected_bets = apply_rule(validation_df, selected_rule)
    return selected_rule, selected_summary, selected_bets


def rule_to_record(rule: dict | None) -> dict:
    """Flatten selected rule parameters."""
    if rule is None:
        return {
            "min_EV": np.nan,
            "min_edge": np.nan,
            "max_edge": np.nan,
            "market_prob_range": "none",
            "side_filter": "none",
            "rank_policy": "none",
            "top_k": np.nan,
        }
    return rule.copy()


def run_walk_forward(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run strict and ultra-strict walk-forward experiments."""
    rules = build_rule_grid()
    result_rows = []
    rule_rows = []
    bet_frames = []

    for mode in ["strict", "ultra_strict"]:
        for fold_spec in FOLDS:
            fold = fold_spec["fold"]
            validation_year = fold_spec["validation_year"]
            test_year = fold_spec["test_year"]
            validation_df = candidates[candidates["season"] == validation_year].copy()
            test_df = candidates[candidates["season"] == test_year].copy()

            selected_rule, validation_summary, validation_bets = choose_rule(
                validation_df, rules, fold, validation_year, mode
            )
            test_bets = apply_rule(test_df, selected_rule) if selected_rule else test_df.iloc[0:0].copy()
            test_summary = summarize_bets(test_bets, fold=fold, year=test_year, split="test", mode=mode, rule=selected_rule)

            result_rows.extend([validation_summary, test_summary])

            rule_record = {
                "mode": mode,
                "fold": fold,
                "train_years": fold_spec["train_years"],
                "validation_year": validation_year,
                "test_year": test_year,
                "selection": "selected" if selected_rule else "no_bet",
                **rule_to_record(selected_rule),
                "validation_ROI": validation_summary["ROI"],
                "validation_n_bets": validation_summary["n_bets"],
                "validation_bootstrap_prob_roi_gt_0": validation_summary.get("bootstrap_prob_roi_gt_0", np.nan),
                "validation_bootstrap_roi_p10": validation_summary.get("bootstrap_roi_p10", np.nan),
                "test_ROI": test_summary["ROI"],
                "test_n_bets": test_summary["n_bets"],
                "selection_reason": validation_summary.get("selection_reason", ""),
            }
            rule_rows.append(rule_record)

            if len(test_bets):
                labeled = test_bets.copy()
                labeled["mode"] = mode
                labeled["fold"] = fold
                labeled["validation_year"] = validation_year
                labeled["test_year"] = test_year
                for key, value in rule_to_record(selected_rule).items():
                    labeled[key] = value
                bet_frames.append(labeled)

    results = pd.DataFrame(result_rows)
    selected_rules = pd.DataFrame(rule_rows)
    selected_bets = pd.concat(bet_frames, ignore_index=True) if bet_frames else pd.DataFrame()
    return results, selected_rules, selected_bets


def random_baseline_for_mode(candidates: pd.DataFrame, bets: pd.DataFrame, rules: pd.DataFrame, mode: str) -> dict:
    """Random baseline with same number of bets per test fold."""
    rng = np.random.default_rng(RANDOM_SEED + 999 + (0 if mode == "strict" else 200))
    mode_rules = rules[rules["mode"] == mode]
    mode_bets = bets[bets["mode"] == mode]
    ranked_roi = mode_bets["profit"].sum() / len(mode_bets) if len(mode_bets) else np.nan

    random_rois = []
    for _ in range(RANDOM_SIMS):
        total_profit = 0.0
        total_bets = 0
        for _, row in mode_rules.iterrows():
            n_bets = int(row["test_n_bets"])
            if n_bets == 0:
                continue
            pool = candidates[candidates["season"] == int(row["test_year"])]
            idx = rng.choice(pool.index.to_numpy(), size=min(n_bets, len(pool)), replace=False)
            sample = pool.loc[idx]
            total_profit += float(sample["profit"].sum())
            total_bets += len(sample)
        random_rois.append(total_profit / total_bets if total_bets else np.nan)

    random_series = pd.Series(random_rois).dropna()
    return {
        "mode": mode,
        "strategy_ROI": ranked_roi,
        "mean_random_ROI": float(random_series.mean()) if len(random_series) else np.nan,
        "median_random_ROI": float(random_series.median()) if len(random_series) else np.nan,
        "random_roi_p05": float(random_series.quantile(0.05)) if len(random_series) else np.nan,
        "random_roi_p95": float(random_series.quantile(0.95)) if len(random_series) else np.nan,
        "probability_random_ROI_ge_strategy": float((random_series >= ranked_roi).mean()) if len(random_series) and np.isfinite(ranked_roi) else np.nan,
    }


def combined_evaluation(candidates: pd.DataFrame, bets: pd.DataFrame, results: pd.DataFrame, rules: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate combined test performance by mode."""
    rng = np.random.default_rng(RANDOM_SEED + 500)
    combined_rows = []
    random_rows = []

    for mode in ["strict", "ultra_strict"]:
        mode_bets = bets[bets["mode"] == mode].copy() if len(bets) else pd.DataFrame()
        mode_test_results = results[(results["mode"] == mode) & (results["split"] == "test")]
        n_bets = len(mode_bets)
        total_profit = float(mode_bets["profit"].sum()) if n_bets else 0.0
        boot = bootstrap_roi_stats(mode_bets["profit"].to_numpy(), FINAL_BOOTSTRAPS, rng) if n_bets else bootstrap_roi_stats(np.array([]), FINAL_BOOTSTRAPS, rng)
        random_rows.append(random_baseline_for_mode(candidates, bets, rules, mode))

        combined_rows.append(
            {
                "mode": mode,
                "total_bets": n_bets,
                "total_profit": total_profit,
                "combined_ROI": total_profit / n_bets if n_bets else np.nan,
                "positive_ROI_folds": int((mode_test_results["ROI"] > 0).sum()),
                "average_test_ROI": float(mode_test_results["ROI"].dropna().mean()) if mode_test_results["ROI"].notna().any() else np.nan,
                **boot,
            }
        )

    combined = pd.DataFrame(combined_rows)
    random_baseline = pd.DataFrame(random_rows)
    combined.to_csv(COMBINED_PATH, index=False)
    random_baseline.to_csv(RANDOM_BASELINE_PATH, index=False)
    return combined, random_baseline


def oracle_diagnostic(candidates: pd.DataFrame) -> pd.DataFrame:
    """Invalid hindsight-only best test rule diagnostic."""
    rules = build_rule_grid()
    rows = []
    for fold_spec in FOLDS:
        fold = fold_spec["fold"]
        test_year = fold_spec["test_year"]
        test_df = candidates[candidates["season"] == test_year].copy()
        best = None
        for rule_id, rule in enumerate(rules):
            bets = apply_rule(test_df, rule)
            summary = summarize_bets(bets, fold=fold, year=test_year, split="test_oracle", mode="oracle_invalid", rule=rule)
            summary["rule_id"] = rule_id
            if summary["n_bets"] < 25 or not np.isfinite(summary["ROI"]):
                continue
            if best is None or summary["ROI"] > best[1]["ROI"]:
                best = (rule, summary)
        if best is None:
            rows.append({"fold": fold, "test_year": test_year, "oracle_selection": "no_rule", "note": "Invalid hindsight-only diagnostic."})
        else:
            rule, summary = best
            rows.append(
                {
                    "fold": fold,
                    "test_year": test_year,
                    "oracle_selection": "best_test_rule_after_seeing_results",
                    **rule_to_record(rule),
                    "test_n_bets": summary["n_bets"],
                    "test_ROI": summary["ROI"],
                    "test_total_profit": summary["total_profit"],
                    "note": "Invalid hindsight-only diagnostic; not tradable.",
                }
            )
    oracle = pd.DataFrame(rows)
    oracle.to_csv(ORACLE_PATH, index=False)
    return oracle


def write_reports(results: pd.DataFrame, rules: pd.DataFrame, combined: pd.DataFrame, random_baseline: pd.DataFrame, oracle: pd.DataFrame) -> str:
    """Write text and markdown summaries."""
    strict_rules = rules[rules["mode"] == "strict"]
    ultra_rules = rules[rules["mode"] == "ultra_strict"]
    test_results = results[results["split"] == "test"]

    lines = [
        "Profitability-constrained 1% low-vig strategy",
        "================================================",
        "",
        "This is a simulated 1% overround market, not real exchange data.",
        "Rules are selected on validation years only. If constraints fail, no_bet is selected.",
        "",
        "Strict selected rules:",
        strict_rules.to_string(index=False),
        "",
        "Ultra-strict selected rules:",
        ultra_rules.to_string(index=False),
        "",
        "Test results:",
        test_results[["mode", "fold", "year", "selection", "n_bets", "ROI", "total_profit", "win_rate", "average_EV", "average_edge", "max_drawdown"]].to_string(index=False),
        "",
        "Combined evaluation:",
        combined.to_string(index=False),
        "",
        "Random baseline:",
        random_baseline.to_string(index=False),
        "",
        "Oracle diagnostic, invalid hindsight-only:",
        oracle.to_string(index=False),
    ]

    for _, row in combined.iterrows():
        mode = row["mode"]
        if row["positive_ROI_folds"] == 3 and row["bootstrap_roi_ci_low"] > 0:
            interpretation = "strong simulated low-vig evidence, still not real market proof"
        elif row["positive_ROI_folds"] >= 2 and row["bootstrap_roi_ci_low"] <= 0:
            interpretation = "exploratory only"
        elif row["positive_ROI_folds"] < 2:
            interpretation = "no stable profitable strategy found"
        else:
            interpretation = "mixed evidence"
        lines.append(f"{mode} interpretation: {interpretation}.")

    summary = "\n".join(lines)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    def fenced_table(df: pd.DataFrame) -> str:
        return "```text\n" + df.to_string(index=False) + "\n```"

    doc = f"""# Profitability-Constrained Strategy

This experiment tests a stricter no-bet-first strategy for the simulated 1% total overround market. It does not use real exchange prices and does not prove real profitability.

The strategy searches rules on validation years only. A rule must pass profitability constraints before it can be applied to the test year. If no rule passes, the selected action is `no_bet`.

## Strict Mode

{fenced_table(strict_rules)}

## Ultra-Strict Mode

{fenced_table(ultra_rules)}

## Test Results

{fenced_table(test_results[["mode", "fold", "year", "selection", "n_bets", "ROI", "total_profit", "win_rate", "average_EV", "average_edge", "max_drawdown"]])}

## Combined Evaluation

{fenced_table(combined)}

## Random Baseline

{fenced_table(random_baseline)}

## Oracle Diagnostic

The oracle diagnostic chooses the best test rule after seeing test results. It is invalid and not tradable. It exists only to show how much better hindsight can look than validation-selected rules.

{fenced_table(oracle)}

## Interpretation

No profitability claim should be made unless validation-selected rules are positive across folds and the bootstrap interval is convincingly above zero. This experiment keeps `no_bet` as an acceptable outcome to avoid forcing a strategy.
"""
    DOC_PATH.write_text(doc, encoding="utf-8")
    return summary


def main() -> None:
    """Run the full profitability-constrained experiment."""
    candidates = load_candidates()
    results, rules, bets = run_walk_forward(candidates)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    rules.to_csv(RULES_PATH, index=False)
    bets.to_csv(BETS_PATH, index=False)

    combined, random_baseline = combined_evaluation(candidates, bets, results, rules)
    oracle = oracle_diagnostic(candidates)
    summary = write_reports(results, rules, combined, random_baseline, oracle)
    print(summary)


if __name__ == "__main__":
    main()
