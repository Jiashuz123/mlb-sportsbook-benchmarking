"""Line-shopping and reliability-filter experiment for simulated 1% low-vig bets.

This is a sensitivity test, not a real exchange backtest. It applies symmetric
line-shopping improvements to every candidate and uses validation-only bucket
reliability filters before evaluating on test years.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 153
N_BOOTSTRAPS = 1000
N_RANDOM_SIMS = 1000

CANDIDATES_PATH = Path("outputs/low_vig_1pct_candidates.csv")

RESULTS_PATH = Path("outputs/low_vig_line_shopping_reliability_results.csv")
BETS_PATH = Path("outputs/low_vig_line_shopping_reliability_bets.csv")
RULES_PATH = Path("outputs/low_vig_line_shopping_reliability_rules.csv")
BUCKET_STATS_PATH = Path("outputs/low_vig_line_shopping_reliability_bucket_stats.csv")
SUMMARY_PATH = Path("outputs/low_vig_line_shopping_reliability_summary.txt")

FOLDS = [
    {"fold": 1, "validation_year": 2017, "test_year": 2018},
    {"fold": 2, "validation_year": 2018, "test_year": 2019},
    {"fold": 3, "validation_year": 2019, "test_year": 2021},
]

LINE_IMPROVEMENTS = [0.0000, 0.0025, 0.0050, 0.0075, 0.0100]
MIN_EV_VALUES = [0.00, 0.005, 0.01, 0.02, 0.03]
MIN_EDGE_VALUES = [0.00, 0.005, 0.01, 0.02, 0.03]
TOP_K_VALUES = [None, 25, 50, 100]
MARKET_RANGES = {
    "all": (None, None),
    "0.30_to_0.70": (0.30, 0.70),
    "0.35_to_0.65": (0.35, 0.65),
    "0.40_to_0.60": (0.40, 0.60),
}
SIDE_FILTERS = ["all", "home", "away", "favorite", "underdog"]
RELIABILITY_FILTERS = ["off", "strict", "loose"]

MARKET_BUCKET_BINS = [0.20, 0.35, 0.45, 0.55, 0.65, 0.80]
MARKET_BUCKET_LABELS = ["0.20-0.35", "0.35-0.45", "0.45-0.55", "0.55-0.65", "0.65-0.80"]
EDGE_EV_BINS = [0.00, 0.02, 0.05, 0.10, np.inf]
EDGE_EV_LABELS = ["0.00-0.02", "0.02-0.05", "0.05-0.10", "0.10+"]


def max_drawdown(profits: pd.Series | np.ndarray) -> float:
    values = np.asarray(profits, dtype=float)
    if values.size == 0:
        return 0.0
    curve = np.cumsum(values)
    peaks = np.maximum.accumulate(np.insert(curve, 0, 0.0))[1:]
    return float(np.max(peaks - curve))


def bootstrap_roi(profits: np.ndarray, rng: np.random.Generator) -> dict:
    if len(profits) == 0:
        return {
            "bootstrap_roi_ci_low": np.nan,
            "bootstrap_roi_ci_high": np.nan,
            "bootstrap_prob_roi_gt_0": np.nan,
        }
    indices = np.arange(len(profits))
    rois = np.empty(N_BOOTSTRAPS)
    for i in range(N_BOOTSTRAPS):
        sample = rng.choice(indices, size=len(indices), replace=True)
        rois[i] = profits[sample].sum() / len(indices)
    return {
        "bootstrap_roi_ci_low": float(np.quantile(rois, 0.025)),
        "bootstrap_roi_ci_high": float(np.quantile(rois, 0.975)),
        "bootstrap_prob_roi_gt_0": float((rois > 0).mean()),
    }


def load_candidates() -> pd.DataFrame:
    if not CANDIDATES_PATH.exists():
        raise FileNotFoundError(f"{CANDIDATES_PATH} not found. Run low_vig_market_backtest.py first.")
    df = pd.read_csv(CANDIDATES_PATH, parse_dates=["game_date"])
    if "favorite_or_underdog" not in df.columns:
        df["favorite_or_underdog"] = np.where(df["breakeven_prob"] >= 0.50, "favorite", "underdog")
    df["month"] = df["game_date"].dt.month
    df = df[df["season"] != 2020].copy()
    return df


def apply_line_improvement(df: pd.DataFrame, line_improvement: float) -> pd.DataFrame:
    out = df.copy()
    out["line_improvement"] = line_improvement
    out["adjusted_breakeven_prob"] = (out["breakeven_prob"] - line_improvement).clip(0.01, 0.99)
    out["adjusted_decimal_odds"] = 1 / out["adjusted_breakeven_prob"]
    out["adjusted_edge"] = out["model_prob"] - out["adjusted_breakeven_prob"]
    out["adjusted_EV"] = (
        out["model_prob"] * (out["adjusted_decimal_odds"] - 1) - (1 - out["model_prob"])
    )
    out["adjusted_profit"] = np.where(out["outcome"] == 1, out["adjusted_decimal_odds"] - 1, -1.0)
    out["reliability_market_bucket"] = pd.cut(
        out["adjusted_breakeven_prob"],
        bins=MARKET_BUCKET_BINS,
        labels=MARKET_BUCKET_LABELS,
        include_lowest=True,
    ).astype(str)
    out["reliability_edge_bucket"] = pd.cut(
        out["adjusted_edge"].clip(lower=0),
        bins=EDGE_EV_BINS,
        labels=EDGE_EV_LABELS,
        include_lowest=True,
        right=False,
    ).astype(str)
    out["reliability_EV_bucket"] = pd.cut(
        out["adjusted_EV"].clip(lower=0),
        bins=EDGE_EV_BINS,
        labels=EDGE_EV_LABELS,
        include_lowest=True,
        right=False,
    ).astype(str)
    out["reliability_key"] = (
        out["side"].astype(str)
        + "|"
        + out["favorite_or_underdog"].astype(str)
        + "|"
        + out["reliability_market_bucket"].astype(str)
        + "|"
        + out["reliability_edge_bucket"].astype(str)
        + "|"
        + out["reliability_EV_bucket"].astype(str)
    )
    return out


def reliability_key_columns() -> list[str]:
    return [
        "side",
        "favorite_or_underdog",
        "reliability_market_bucket",
        "reliability_edge_bucket",
        "reliability_EV_bucket",
    ]


def build_bucket_stats(validation_df: pd.DataFrame, fold: int, validation_year: int, line_improvement: float) -> pd.DataFrame:
    rows = []
    for key, group in validation_df.groupby(reliability_key_columns(), dropna=False):
        n_bets = len(group)
        total_profit = float(group["adjusted_profit"].sum())
        avg_breakeven = float(group["adjusted_breakeven_prob"].mean())
        actual_win_rate = float(group["outcome"].mean())
        row = {
            "fold": fold,
            "validation_year": validation_year,
            "line_improvement": line_improvement,
            "n_bets": n_bets,
            "ROI": total_profit / n_bets if n_bets else np.nan,
            "average_EV": float(group["adjusted_EV"].mean()) if n_bets else np.nan,
            "average_edge": float(group["adjusted_edge"].mean()) if n_bets else np.nan,
            "actual_win_rate": actual_win_rate,
            "average_breakeven_prob": avg_breakeven,
            "actual_minus_breakeven": actual_win_rate - avg_breakeven,
            "strict_reliable": (
                n_bets >= 10
                and total_profit / n_bets > 0
                and float(group["adjusted_EV"].mean()) > 0
                and actual_win_rate > avg_breakeven
            ),
            "loose_reliable": (
                n_bets >= 5
                and total_profit / n_bets > 0
                and float(group["adjusted_EV"].mean()) > 0
            ),
        }
        for col, value in zip(reliability_key_columns(), key):
            row[col] = value
        rows.append(row)
    return pd.DataFrame(rows)


def build_rule_grid() -> list[dict]:
    rules = []
    for values in product(
        LINE_IMPROVEMENTS,
        MIN_EV_VALUES,
        MIN_EDGE_VALUES,
        TOP_K_VALUES,
        MARKET_RANGES.keys(),
        SIDE_FILTERS,
        RELIABILITY_FILTERS,
    ):
        line_improvement, min_ev, min_edge, top_k, market_range, side_filter, reliability_filter = values
        rules.append(
            {
                "line_improvement": line_improvement,
                "min_EV": min_ev,
                "min_edge": min_edge,
                "top_k_per_year": top_k,
                "market_prob_range": market_range,
                "side_filter": side_filter,
                "reliability_filter": reliability_filter,
            }
        )
    return rules


def apply_rule(df: pd.DataFrame, rule: dict, reliable_keys: set[tuple]) -> pd.DataFrame:
    selected = df[
        (df["adjusted_EV"] >= rule["min_EV"])
        & (df["adjusted_edge"] >= rule["min_edge"])
    ].copy()

    low, high = MARKET_RANGES[rule["market_prob_range"]]
    if low is not None:
        selected = selected[selected["adjusted_breakeven_prob"].between(low, high, inclusive="both")]

    if rule["side_filter"] in {"home", "away"}:
        selected = selected[selected["side"] == rule["side_filter"]]
    elif rule["side_filter"] == "favorite":
        selected = selected[selected["favorite_or_underdog"] == "favorite"]
    elif rule["side_filter"] == "underdog":
        selected = selected[selected["favorite_or_underdog"] == "underdog"]

    if rule["reliability_filter"] != "off":
        if not reliable_keys:
            return selected.iloc[0:0].copy()
        selected = selected[selected["reliability_key"].isin(reliable_keys)]

    if selected.empty:
        return selected

    selected = selected.sort_values(["adjusted_EV", "adjusted_edge"], ascending=[False, False])
    selected = selected.drop_duplicates("game_pk", keep="first")
    if rule["top_k_per_year"] is not None:
        selected = selected.head(int(rule["top_k_per_year"]))
    return selected.sort_values(["game_date", "game_pk"]).copy()


def summarize_bets(bets: pd.DataFrame, fold: int, year: int, split: str, rule: dict | None) -> dict:
    n_bets = len(bets)
    total_profit = float(bets["adjusted_profit"].sum()) if n_bets else 0.0
    return {
        "fold": fold,
        "year": year,
        "split": split,
        "selection": "selected" if rule else "no_bet",
        "n_bets": n_bets,
        "ROI": total_profit / n_bets if n_bets else np.nan,
        "total_profit": total_profit,
        "win_rate": float(bets["outcome"].mean()) if n_bets else np.nan,
        "average_adjusted_EV": float(bets["adjusted_EV"].mean()) if n_bets else np.nan,
        "average_adjusted_edge": float(bets["adjusted_edge"].mean()) if n_bets else np.nan,
        "average_decimal_odds": float(bets["adjusted_decimal_odds"].mean()) if n_bets else np.nan,
        "max_drawdown": max_drawdown(bets["adjusted_profit"]) if n_bets else 0.0,
        "profit_by_side": str(bets.groupby("side")["adjusted_profit"].sum().round(6).to_dict()) if n_bets else "{}",
        "profit_by_favorite_underdog": str(bets.groupby("favorite_or_underdog")["adjusted_profit"].sum().round(6).to_dict()) if n_bets else "{}",
        "profit_by_market_prob_bucket": str(bets.groupby("reliability_market_bucket")["adjusted_profit"].sum().round(6).to_dict()) if n_bets else "{}",
    }


def rule_score(summary: dict) -> float:
    return (
        float(summary["ROI"])
        + 0.5 * float(summary["average_adjusted_EV"])
        + 0.001 * min(int(summary["n_bets"]), 100)
    )


def reliable_key_set(bucket_stats: pd.DataFrame, line_improvement: float, reliability_filter: str) -> set[tuple]:
    if reliability_filter == "off":
        return set()
    flag = "strict_reliable" if reliability_filter == "strict" else "loose_reliable"
    subset = bucket_stats[
        (bucket_stats["line_improvement"] == line_improvement) & (bucket_stats[flag])
    ]
    if subset.empty:
        return set()
    return set(
        (
            subset["side"].astype(str)
            + "|"
            + subset["favorite_or_underdog"].astype(str)
            + "|"
            + subset["reliability_market_bucket"].astype(str)
            + "|"
            + subset["reliability_edge_bucket"].astype(str)
            + "|"
            + subset["reliability_EV_bucket"].astype(str)
        ).tolist()
    )


def choose_rule(base_candidates: pd.DataFrame, fold: int, validation_year: int, rules: list[dict]) -> tuple[dict | None, dict, pd.DataFrame, pd.DataFrame]:
    validation_base = base_candidates[base_candidates["season"] == validation_year].copy()
    bucket_frames = []
    validation_by_line = {}
    for line_improvement in LINE_IMPROVEMENTS:
        adjusted = apply_line_improvement(validation_base, line_improvement)
        validation_by_line[line_improvement] = adjusted
        bucket_frames.append(build_bucket_stats(adjusted, fold, validation_year, line_improvement))
    bucket_stats = pd.concat(bucket_frames, ignore_index=True)

    best_rule = None
    best_summary = None
    best_bets = validation_base.iloc[0:0].copy()

    for line_improvement in LINE_IMPROVEMENTS:
        adjusted = validation_by_line[line_improvement]
        for market_range in MARKET_RANGES.keys():
            low, high = MARKET_RANGES[market_range]
            if low is None:
                market_df = adjusted
            else:
                market_df = adjusted[
                    adjusted["adjusted_breakeven_prob"].between(low, high, inclusive="both")
                ]
            if market_df.empty:
                continue

            for side_filter in SIDE_FILTERS:
                if side_filter in {"home", "away"}:
                    side_df = market_df[market_df["side"] == side_filter]
                elif side_filter == "favorite":
                    side_df = market_df[market_df["favorite_or_underdog"] == "favorite"]
                elif side_filter == "underdog":
                    side_df = market_df[market_df["favorite_or_underdog"] == "underdog"]
                else:
                    side_df = market_df
                if side_df.empty:
                    continue

                for reliability_filter in RELIABILITY_FILTERS:
                    reliable_keys = reliable_key_set(bucket_stats, line_improvement, reliability_filter)
                    if reliability_filter != "off":
                        if not reliable_keys:
                            continue
                        base_df = side_df[side_df["reliability_key"].isin(reliable_keys)]
                    else:
                        base_df = side_df
                    if base_df.empty:
                        continue

                    for min_ev, min_edge, top_k in product(MIN_EV_VALUES, MIN_EDGE_VALUES, TOP_K_VALUES):
                        rule = {
                            "line_improvement": line_improvement,
                            "min_EV": min_ev,
                            "min_edge": min_edge,
                            "top_k_per_year": top_k,
                            "market_prob_range": market_range,
                            "side_filter": side_filter,
                            "reliability_filter": reliability_filter,
                        }
                        bets = base_df[
                            (base_df["adjusted_EV"] >= min_ev)
                            & (base_df["adjusted_edge"] >= min_edge)
                        ]
                        if bets.empty:
                            continue
                        bets = bets.sort_values(["adjusted_EV", "adjusted_edge"], ascending=[False, False])
                        bets = bets.drop_duplicates("game_pk", keep="first")
                        if top_k is not None:
                            bets = bets.head(int(top_k))
                        bets = bets.sort_values(["game_date", "game_pk"]).copy()

                        summary = summarize_bets(bets, fold, validation_year, "validation", rule)
                        if (
                            summary["n_bets"] < 10
                            or not np.isfinite(summary["ROI"])
                            or summary["ROI"] <= 0
                            or summary["average_adjusted_EV"] <= 0
                        ):
                            continue
                        if best_summary is None or rule_score(summary) > rule_score(best_summary):
                            best_rule = rule
                            best_summary = summary
                            best_bets = bets

    if best_summary is None:
        best_summary = summarize_bets(validation_base.iloc[0:0].copy(), fold, validation_year, "validation", None)
    return best_rule, best_summary, best_bets, bucket_stats


def run_walk_forward(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rules = build_rule_grid()
    result_rows = []
    rule_rows = []
    bet_frames = []
    bucket_frames = []

    for fold_spec in FOLDS:
        fold = fold_spec["fold"]
        validation_year = fold_spec["validation_year"]
        test_year = fold_spec["test_year"]
        selected_rule, validation_summary, _validation_bets, bucket_stats = choose_rule(
            candidates, fold, validation_year, rules
        )
        bucket_frames.append(bucket_stats)

        if selected_rule is None:
            test_bets = candidates.iloc[0:0].copy()
            test_summary = summarize_bets(test_bets, fold, test_year, "test", None)
        else:
            test_adjusted = apply_line_improvement(
                candidates[candidates["season"] == test_year].copy(),
                selected_rule["line_improvement"],
            )
            reliable_keys = reliable_key_set(
                bucket_stats,
                selected_rule["line_improvement"],
                selected_rule["reliability_filter"],
            )
            test_bets = apply_rule(test_adjusted, selected_rule, reliable_keys)
            test_summary = summarize_bets(test_bets, fold, test_year, "test", selected_rule)

        result_rows.extend([validation_summary, test_summary])
        rule_record = {
            "fold": fold,
            "validation_year": validation_year,
            "test_year": test_year,
            "selection": "selected" if selected_rule else "no_bet",
            **(selected_rule if selected_rule else {
                "line_improvement": np.nan,
                "min_EV": np.nan,
                "min_edge": np.nan,
                "top_k_per_year": np.nan,
                "market_prob_range": "none",
                "side_filter": "none",
                "reliability_filter": "none",
            }),
            "validation_ROI": validation_summary["ROI"],
            "validation_n_bets": validation_summary["n_bets"],
            "test_ROI": test_summary["ROI"],
            "test_n_bets": test_summary["n_bets"],
        }
        rule_rows.append(rule_record)

        if len(test_bets):
            labeled = test_bets.copy()
            labeled["fold"] = fold
            labeled["validation_year"] = validation_year
            labeled["test_year"] = test_year
            for key, value in selected_rule.items():
                labeled[key] = value
            bet_frames.append(labeled)

    return (
        pd.DataFrame(result_rows),
        pd.DataFrame(rule_rows),
        pd.concat(bet_frames, ignore_index=True) if bet_frames else pd.DataFrame(),
        pd.concat(bucket_frames, ignore_index=True),
    )


def combined_metrics(candidates: pd.DataFrame, bets: pd.DataFrame, rules: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_SEED)
    n_bets = len(bets)
    total_profit = float(bets["adjusted_profit"].sum()) if n_bets else 0.0
    boot = bootstrap_roi(bets["adjusted_profit"].to_numpy(), rng) if n_bets else bootstrap_roi(np.array([]), rng)

    random_rois = []
    for _ in range(N_RANDOM_SIMS):
        sim_profit = 0.0
        sim_bets = 0
        for _, rule in rules.iterrows():
            fold_bets = int(rule["test_n_bets"])
            if fold_bets == 0:
                continue
            test_year = int(rule["test_year"])
            line_improvement = float(rule["line_improvement"])
            pool = apply_line_improvement(
                candidates[candidates["season"] == test_year].copy(), line_improvement
            )
            idx = rng.choice(pool.index.to_numpy(), size=min(fold_bets, len(pool)), replace=False)
            sample = pool.loc[idx]
            sim_profit += float(sample["adjusted_profit"].sum())
            sim_bets += len(sample)
        random_rois.append(sim_profit / sim_bets if sim_bets else np.nan)

    random_series = pd.Series(random_rois).dropna()
    strategy_roi = total_profit / n_bets if n_bets else np.nan
    random_df = pd.DataFrame({"simulation": range(1, len(random_rois) + 1), "random_ROI": random_rois})
    combined = {
        "total_test_bets": n_bets,
        "total_profit": total_profit,
        "combined_ROI": strategy_roi,
        "positive_ROI_folds": int((rules["test_ROI"] > 0).sum()),
        **boot,
        "mean_random_ROI": float(random_series.mean()) if len(random_series) else np.nan,
        "median_random_ROI": float(random_series.median()) if len(random_series) else np.nan,
        "probability_random_ROI_ge_strategy": float((random_series >= strategy_roi).mean()) if len(random_series) and np.isfinite(strategy_roi) else np.nan,
    }
    return combined, random_df


def write_summary(results: pd.DataFrame, rules: pd.DataFrame, combined: dict) -> str:
    best_line = (
        rules.loc[rules["test_n_bets"].idxmax(), "line_improvement"]
        if rules["test_n_bets"].max() > 0
        else np.nan
    )
    if combined["positive_ROI_folds"] >= 2 and combined["total_test_bets"] > 17:
        interpretation = "Stronger exploratory result than the prior 17-bet strategy, but still simulated."
    elif combined["positive_ROI_folds"] >= 2:
        interpretation = "Exploratory result, but still sample-limited."
    else:
        interpretation = "No stable improvement found."

    lines = [
        "Line-shopping and reliability filter experiment",
        "================================================",
        "",
        "This is a simulated 1% overround market, not real exchange data.",
        "Line improvements are applied symmetrically to every candidate and rules are selected on validation only.",
        "",
        f"Best/most-used line improvement among selected test-bet rules: {best_line}",
        "",
        "Selected rules:",
        rules.to_string(index=False),
        "",
        "Results:",
        results.to_string(index=False),
        "",
        "Combined metrics:",
        pd.DataFrame([combined]).to_string(index=False),
        "",
        f"Interpretation: {interpretation}",
    ]
    text = "\n".join(lines)
    SUMMARY_PATH.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    candidates = load_candidates()
    results, rules, bets, bucket_stats = run_walk_forward(candidates)
    combined, random_df = combined_metrics(candidates, bets, rules)

    results.to_csv(RESULTS_PATH, index=False)
    bets.to_csv(BETS_PATH, index=False)
    rules.to_csv(RULES_PATH, index=False)
    bucket_stats.to_csv(BUCKET_STATS_PATH, index=False)
    random_df.to_csv("outputs/low_vig_line_shopping_reliability_random_baseline.csv", index=False)
    # Include the requested random-baseline fields in the summary metrics file.
    pd.DataFrame([combined]).to_csv("outputs/low_vig_line_shopping_reliability_combined.csv", index=False)
    summary = write_summary(results, rules, combined)
    print(summary)


if __name__ == "__main__":
    main()
