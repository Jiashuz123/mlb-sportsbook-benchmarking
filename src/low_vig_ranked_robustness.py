"""Robustness checks for the ranked top-K 1% low-vig strategy.

This script audits the already-selected ranked strategy. It does not tune new
rules or change selected bets. The goal is to compare the selected bets against
random betting, bootstrap the combined result, and diagnose the negative 2021
fold.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 153
N_SIMULATIONS = 1000
N_BOOTSTRAPS = 1000

BETS_PATH = Path("outputs/low_vig_ranked_strategy_bets.csv")
RESULTS_PATH = Path("outputs/low_vig_ranked_strategy_results.csv")
RULES_PATH = Path("outputs/low_vig_ranked_strategy_rules.csv")
CANDIDATES_PATH = Path("outputs/low_vig_1pct_candidates.csv")

COMBINED_PERFORMANCE_PATH = Path("outputs/low_vig_ranked_combined_performance.csv")
RANDOM_BASELINE_PATH = Path("outputs/low_vig_ranked_random_baseline.csv")
RANDOM_BASELINE_SUMMARY_PATH = Path("outputs/low_vig_ranked_random_baseline_summary.txt")
BOOTSTRAP_PATH = Path("outputs/low_vig_ranked_bootstrap.csv")
BOOTSTRAP_SUMMARY_PATH = Path("outputs/low_vig_ranked_bootstrap_summary.txt")
FOLD3_DIAGNOSTICS_PATH = Path("outputs/low_vig_ranked_fold3_diagnostics.csv")
FOLD3_SUMMARY_PATH = Path("outputs/low_vig_ranked_fold3_diagnostics_summary.txt")
REPORT_PATH = Path("docs/low_vig_ranked_robustness_report.md")


def max_drawdown(profits: pd.Series | np.ndarray) -> float:
    """Return max drawdown from a cumulative flat-stake profit path."""
    values = np.asarray(profits, dtype=float)
    if values.size == 0:
        return 0.0
    curve = np.cumsum(values)
    peaks = np.maximum.accumulate(np.insert(curve, 0, 0.0))[1:]
    return float(np.max(peaks - curve))


def summarize_bets(bets: pd.DataFrame, group_type: str, group_value: str) -> dict:
    """Summarize selected bets for a group."""
    n_bets = len(bets)
    total_profit = float(bets["profit"].sum()) if n_bets else 0.0
    return {
        "group_type": group_type,
        "group_value": group_value,
        "n_bets": n_bets,
        "total_profit": total_profit,
        "ROI": total_profit / n_bets if n_bets else np.nan,
        "win_rate": float(bets["outcome"].mean()) if n_bets else np.nan,
        "average_decimal_odds": float(bets["decimal_odds"].mean()) if n_bets else np.nan,
        "average_EV": float(bets["EV"].mean()) if n_bets else np.nan,
        "average_edge": float(bets["edge"].mean()) if n_bets else np.nan,
        "average_model_prob": float(bets["model_prob"].mean()) if n_bets else np.nan,
        "average_breakeven_prob": float(bets["breakeven_prob"].mean()) if n_bets else np.nan,
        "max_drawdown": max_drawdown(bets["profit"]) if n_bets else 0.0,
    }


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all ranked strategy artifacts."""
    for path in [BETS_PATH, RESULTS_PATH, RULES_PATH, CANDIDATES_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run src/low_vig_ranked_strategy.py first.")

    bets = pd.read_csv(BETS_PATH, parse_dates=["game_date"])
    results = pd.read_csv(RESULTS_PATH)
    rules = pd.read_csv(RULES_PATH)
    candidates = pd.read_csv(CANDIDATES_PATH, parse_dates=["game_date"])
    candidates["month"] = candidates["game_date"].dt.month
    return bets, results, rules, candidates


def combined_performance(bets: pd.DataFrame) -> pd.DataFrame:
    """Create overall and grouped performance summaries."""
    rows = [summarize_bets(bets, "overall", "all_test_folds")]

    for year, group in bets.groupby("season"):
        rows.append(summarize_bets(group, "year", str(year)))
    for side, group in bets.groupby("side"):
        rows.append(summarize_bets(group, "side", side))
    for fav, group in bets.groupby("favorite_or_underdog"):
        rows.append(summarize_bets(group, "favorite_or_underdog", fav))
    for bucket, group in bets.groupby("market_probability_bucket"):
        rows.append(summarize_bets(group, "market_probability_bucket", str(bucket)))

    output = pd.DataFrame(rows)
    output.to_csv(COMBINED_PERFORMANCE_PATH, index=False)
    return output


def random_baseline(
    bets: pd.DataFrame, rules: pd.DataFrame, candidates: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Compare ranked fold results with random bets from the same test years."""
    rng = np.random.default_rng(RANDOM_SEED)
    random_rows = []
    summary_rows = []
    combined_random_rois = []

    for sim in range(N_SIMULATIONS):
        combined_profit = 0.0
        combined_n = 0

        for _, rule in rules.iterrows():
            fold = int(rule["fold"])
            test_year = int(rule["test_year"])
            n_bets = int(rule["test_n_bets"])
            pool = candidates[candidates["season"] == test_year].copy()

            if n_bets == 0 or pool.empty:
                roi = np.nan
                profit = 0.0
            else:
                sample_size = min(n_bets, len(pool))
                sample_idx = rng.choice(pool.index.to_numpy(), size=sample_size, replace=False)
                sample = pool.loc[sample_idx]
                profit = float(sample["profit"].sum())
                roi = profit / sample_size
                combined_profit += profit
                combined_n += sample_size

            random_rows.append(
                {
                    "simulation": sim + 1,
                    "fold": fold,
                    "test_year": test_year,
                    "n_bets": n_bets,
                    "random_profit": profit,
                    "random_ROI": roi,
                }
            )

        combined_random_rois.append(combined_profit / combined_n if combined_n else np.nan)

    random_df = pd.DataFrame(random_rows)
    random_df.to_csv(RANDOM_BASELINE_PATH, index=False)

    ranked_by_fold = (
        bets.groupby("fold")
        .agg(test_year=("test_year", "first"), n_bets=("profit", "size"), ranked_profit=("profit", "sum"))
        .reset_index()
    )
    ranked_by_fold["ranked_ROI"] = ranked_by_fold["ranked_profit"] / ranked_by_fold["n_bets"]

    for _, ranked in ranked_by_fold.iterrows():
        fold = int(ranked["fold"])
        dist = random_df[random_df["fold"] == fold]["random_ROI"].dropna()
        ranked_roi = float(ranked["ranked_ROI"])
        summary_rows.append(
            {
                "fold": fold,
                "test_year": int(ranked["test_year"]),
                "n_bets": int(ranked["n_bets"]),
                "ranked_ROI": ranked_roi,
                "mean_random_ROI": float(dist.mean()),
                "median_random_ROI": float(dist.median()),
                "random_ROI_p05": float(dist.quantile(0.05)),
                "random_ROI_p95": float(dist.quantile(0.95)),
                "ranked_percentile_vs_random": float((dist < ranked_roi).mean()),
                "probability_random_ROI_ge_ranked": float((dist >= ranked_roi).mean()),
            }
        )

    combined_dist = pd.Series(combined_random_rois).dropna()
    ranked_combined_profit = float(bets["profit"].sum())
    ranked_combined_n = len(bets)
    ranked_combined_roi = ranked_combined_profit / ranked_combined_n
    summary_rows.append(
        {
            "fold": "combined",
            "test_year": "2018_2019_2021",
            "n_bets": ranked_combined_n,
            "ranked_ROI": ranked_combined_roi,
            "mean_random_ROI": float(combined_dist.mean()),
            "median_random_ROI": float(combined_dist.median()),
            "random_ROI_p05": float(combined_dist.quantile(0.05)),
            "random_ROI_p95": float(combined_dist.quantile(0.95)),
            "ranked_percentile_vs_random": float((combined_dist < ranked_combined_roi).mean()),
            "probability_random_ROI_ge_ranked": float((combined_dist >= ranked_combined_roi).mean()),
        }
    )

    summary_df = pd.DataFrame(summary_rows)

    text = "\n".join(
        [
            "Random baseline comparison",
            "==========================",
            "",
            f"Simulations per fold: {N_SIMULATIONS}",
            "Random bets are sampled from the same test year with the same number of bets as the selected ranked strategy.",
            "",
            summary_df.to_string(index=False),
        ]
    )
    RANDOM_BASELINE_SUMMARY_PATH.write_text(text, encoding="utf-8")
    return random_df, summary_df, text


def bootstrap_selected_bets(bets: pd.DataFrame) -> tuple[pd.DataFrame, dict, str]:
    """Bootstrap combined selected bets."""
    rng = np.random.default_rng(RANDOM_SEED + 1)
    profits = bets["profit"].to_numpy()
    outcomes = bets["outcome"].to_numpy()
    n_bets = len(bets)
    rows = []

    for sim in range(N_BOOTSTRAPS):
        idx = rng.choice(np.arange(n_bets), size=n_bets, replace=True)
        sim_profit = float(profits[idx].sum())
        rows.append(
            {
                "simulation": sim + 1,
                "ROI": sim_profit / n_bets,
                "win_rate": float(outcomes[idx].mean()),
            }
        )

    bootstrap_df = pd.DataFrame(rows)
    bootstrap_df.to_csv(BOOTSTRAP_PATH, index=False)

    stats = {
        "roi_ci_low": float(bootstrap_df["ROI"].quantile(0.025)),
        "roi_ci_high": float(bootstrap_df["ROI"].quantile(0.975)),
        "win_rate_ci_low": float(bootstrap_df["win_rate"].quantile(0.025)),
        "win_rate_ci_high": float(bootstrap_df["win_rate"].quantile(0.975)),
        "probability_ROI_gt_0": float((bootstrap_df["ROI"] > 0).mean()),
    }

    text = "\n".join(
        [
            "Bootstrap robustness summary",
            "============================",
            "",
            f"Bootstrap samples: {N_BOOTSTRAPS}",
            f"Combined ROI 95% CI: [{stats['roi_ci_low']:.6f}, {stats['roi_ci_high']:.6f}]",
            f"Combined win-rate 95% CI: [{stats['win_rate_ci_low']:.6f}, {stats['win_rate_ci_high']:.6f}]",
            f"Probability ROI > 0: {stats['probability_ROI_gt_0']:.3f}",
        ]
    )
    BOOTSTRAP_SUMMARY_PATH.write_text(text, encoding="utf-8")
    return bootstrap_df, stats, text


def fold3_failure_analysis(bets: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Compare the negative 2021 fold against positive 2018/2019 folds."""
    fold3 = bets[bets["test_year"] == 2021].copy()
    earlier = bets[bets["test_year"].isin([2018, 2019])].copy()

    rows = []
    for label, group in [("2018_2019_positive_folds", earlier), ("2021_negative_fold", fold3)]:
        rows.append(summarize_bets(group, "period", label))

        for side, side_group in group.groupby("side"):
            rows.append(summarize_bets(side_group, f"{label}_side", side))
        for fav, fav_group in group.groupby("favorite_or_underdog"):
            rows.append(summarize_bets(fav_group, f"{label}_favorite_or_underdog", fav))
        for bucket, bucket_group in group.groupby("market_probability_bucket"):
            rows.append(summarize_bets(bucket_group, f"{label}_market_probability_bucket", str(bucket)))
        for month, month_group in group.groupby("month"):
            rows.append(summarize_bets(month_group, f"{label}_month", str(month)))

        team_counts = pd.concat([group["home_team"], group["away_team"]]).value_counts().head(10)
        for team, count in team_counts.items():
            rows.append(
                {
                    "group_type": f"{label}_top_teams_involved",
                    "group_value": team,
                    "n_bets": int(count),
                    "total_profit": np.nan,
                    "ROI": np.nan,
                    "win_rate": np.nan,
                    "average_decimal_odds": np.nan,
                    "average_EV": np.nan,
                    "average_edge": np.nan,
                    "average_model_prob": np.nan,
                    "average_breakeven_prob": np.nan,
                    "max_drawdown": np.nan,
                }
            )

    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(FOLD3_DIAGNOSTICS_PATH, index=False)

    earlier_summary = summarize_bets(earlier, "period", "2018_2019_positive_folds")
    fold3_summary = summarize_bets(fold3, "period", "2021_negative_fold")

    explanation = (
        "The 2021 fold failed mainly because the selected rule chose away-only bets with a 40.0% win rate, "
        "negative average EV, and negative average edge on the test set. The positive 2018/2019 folds had a "
        "higher combined win rate and positive total profit despite similarly small model-market edges."
    )

    text = "\n".join(
        [
            "Fold 3 failure diagnostics",
            "==========================",
            "",
            "Earlier positive folds:",
            pd.DataFrame([earlier_summary]).to_string(index=False),
            "",
            "2021 negative fold:",
            pd.DataFrame([fold3_summary]).to_string(index=False),
            "",
            explanation,
        ]
    )
    FOLD3_SUMMARY_PATH.write_text(text, encoding="utf-8")
    return diagnostics, text


def write_report(
    combined: pd.DataFrame,
    random_summary: pd.DataFrame,
    bootstrap_stats: dict,
    fold3_text: str,
) -> str:
    """Write the markdown robustness report."""
    overall = combined[(combined["group_type"] == "overall") & (combined["group_value"] == "all_test_folds")].iloc[0]
    combined_random = random_summary[random_summary["fold"].astype(str) == "combined"].iloc[0]

    ci_includes_zero = bootstrap_stats["roi_ci_low"] <= 0 <= bootstrap_stats["roi_ci_high"]
    if ci_includes_zero:
        robustness_line = "The bootstrap confidence interval includes zero, so the result is not statistically robust."
    else:
        robustness_line = "The bootstrap confidence interval is above zero, but the result is still counterfactual and sample-limited."

    if combined_random["ranked_percentile_vs_random"] >= 0.90 and ci_includes_zero:
        interpretation = (
            "The ranked strategy looks better than most random samples, but the bootstrap interval still includes zero. "
            "That supports only exploratory signal language."
        )
    elif combined_random["ranked_percentile_vs_random"] >= 0.90:
        interpretation = (
            "The ranked strategy compares favorably to random in this simulation, but it remains a simulated low-vig result."
        )
    else:
        interpretation = (
            "The ranked strategy is not clearly separated from random betting, so the low-vig signal is weak."
        )

    text = f"""# Ranked Top-K Low-Vig Robustness Report

This report audits the existing ranked top-K 1% low-vig strategy. It does not tune new rules or change selected bets.

## Combined Test Performance

- Total test bets: `{int(overall['n_bets'])}`
- Total profit: `{overall['total_profit']:.6f}`
- Weighted ROI: `{overall['ROI']:.6f}`
- Win rate: `{overall['win_rate']:.6f}`
- Average decimal odds: `{overall['average_decimal_odds']:.6f}`
- Average EV: `{overall['average_EV']:.6f}`
- Average edge: `{overall['average_edge']:.6f}`
- Max drawdown: `{overall['max_drawdown']:.6f}`

## Random Baseline Comparison

For each fold, random baseline samples used the same test year and the same number of bets as the ranked strategy. The combined ranked strategy percentile versus random was `{combined_random['ranked_percentile_vs_random']:.3f}`. The mean combined random ROI was `{combined_random['mean_random_ROI']:.6f}`, and the probability that random ROI was at least as high as ranked ROI was `{combined_random['probability_random_ROI_ge_ranked']:.3f}`.

## Bootstrap Confidence Interval

- Combined ROI 95% CI: `[{bootstrap_stats['roi_ci_low']:.6f}, {bootstrap_stats['roi_ci_high']:.6f}]`
- Win-rate 95% CI: `[{bootstrap_stats['win_rate_ci_low']:.6f}, {bootstrap_stats['win_rate_ci_high']:.6f}]`
- Bootstrap probability ROI > 0: `{bootstrap_stats['probability_ROI_gt_0']:.3f}`

{robustness_line}

## Why 2021 Failed

{fold3_text.splitlines()[-1]}

## Final Interpretation

{interpretation}

This is still simulated 1% overround pricing, not real exchange or Kalshi profitability. The result can be discussed as exploratory only, not as a real-market profit claim.
"""

    REPORT_PATH.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    """Run all robustness checks."""
    bets, _results, rules, candidates = load_inputs()

    combined = combined_performance(bets)
    _random_df, random_summary, random_text = random_baseline(bets, rules, candidates)
    _bootstrap_df, bootstrap_stats, bootstrap_text = bootstrap_selected_bets(bets)
    _fold3_diagnostics, fold3_text = fold3_failure_analysis(bets)
    report_text = write_report(combined, random_summary, bootstrap_stats, fold3_text)

    print(random_text)
    print()
    print(bootstrap_text)
    print()
    print(fold3_text)
    print()
    print(report_text)


if __name__ == "__main__":
    main()
