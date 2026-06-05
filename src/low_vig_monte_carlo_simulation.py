"""Monte Carlo simulation for the exploratory 1% low-vig line-shopping strategy.

The strategy has only 28 historical test bets. This script estimates possible
outcomes over longer horizons if the observed edge generalizes, and also tests
conservative shrinkage scenarios where the edge is partially or fully removed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 153
N_SIMULATIONS = 10_000
HORIZONS = [50, 100, 200, 500]
SHRINK_FACTORS = [1.0, 0.5, 0.25, 0.0]
STARTING_BANKROLLS = [50, 100, 200]

BETS_PATH = Path("outputs/low_vig_line_shopping_reliability_bets.csv")
BOOTSTRAP_PATH = Path("outputs/low_vig_monte_carlo_bootstrap.csv")
PARAMETRIC_PATH = Path("outputs/low_vig_monte_carlo_parametric.csv")
BANKROLL_PATH = Path("outputs/low_vig_monte_carlo_bankroll.csv")
SUMMARY_PATH = Path("outputs/low_vig_monte_carlo_summary.txt")
DOC_PATH = Path("docs/low_vig_monte_carlo_simulation.md")

ROI_100_PATH = Path("outputs/low_vig_monte_carlo_roi_distribution_100.png")
ROI_200_PATH = Path("outputs/low_vig_monte_carlo_roi_distribution_200.png")
BANKROLL_PLOT_PATH = Path("outputs/low_vig_monte_carlo_bankroll_paths.png")


def max_drawdown(path: np.ndarray) -> float:
    """Return positive max drawdown from a cumulative profit path."""
    if path.size == 0:
        return 0.0
    peaks = np.maximum.accumulate(np.insert(path, 0, 0.0))[1:]
    return float(np.max(peaks - path))


def longest_losing_streak(profits: np.ndarray) -> int:
    """Return longest consecutive losing streak."""
    longest = 0
    current = 0
    for value in profits:
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def load_bets() -> pd.DataFrame:
    """Load selected strategy bets and normalize column names."""
    if not BETS_PATH.exists():
        raise FileNotFoundError(
            f"{BETS_PATH} not found. Run low_vig_line_shopping_reliability.py first."
        )

    df = pd.read_csv(BETS_PATH, parse_dates=["game_date"])
    rename_map = {
        "adjusted_profit": "sim_profit",
        "adjusted_decimal_odds": "sim_decimal_odds",
        "adjusted_breakeven_prob": "sim_breakeven_prob",
        "adjusted_EV": "sim_EV",
    }
    for source, target in rename_map.items():
        if source in df.columns:
            df[target] = df[source]

    fallbacks = {
        "sim_profit": "profit",
        "sim_decimal_odds": "decimal_odds",
        "sim_breakeven_prob": "breakeven_prob",
        "sim_EV": "EV",
    }
    for target, fallback in fallbacks.items():
        if target not in df.columns and fallback in df.columns:
            df[target] = df[fallback]

    required = ["sim_profit", "sim_decimal_odds", "outcome", "model_prob", "sim_breakeven_prob", "sim_EV"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required selected-bet columns: {missing}")

    return df


def summarize_simulation(rows: list[dict], group_cols: list[str]) -> pd.DataFrame:
    """Summarize Monte Carlo paths."""
    df = pd.DataFrame(rows)
    summary_rows = []
    for key, group in df.groupby(group_cols):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row.update(
            {
                "mean_profit": float(group["profit"].mean()),
                "median_profit": float(group["profit"].median()),
                "mean_ROI": float(group["ROI"].mean()),
                "median_ROI": float(group["ROI"].median()),
                "probability_profit_gt_0": float((group["profit"] > 0).mean()),
                "ROI_p05": float(group["ROI"].quantile(0.05)),
                "ROI_p25": float(group["ROI"].quantile(0.25)),
                "ROI_p75": float(group["ROI"].quantile(0.75)),
                "ROI_p95": float(group["ROI"].quantile(0.95)),
                "expected_max_drawdown": float(group["max_drawdown"].mean()),
                "probability_drawdown_worse_than_10": float((group["max_drawdown"] >= 10).mean()),
                "probability_drawdown_worse_than_20": float((group["max_drawdown"] >= 20).mean()),
                "median_longest_losing_streak": float(group["longest_losing_streak"].median())
                if "longest_losing_streak" in group
                else np.nan,
            }
        )
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def empirical_bootstrap(bets: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap historical selected-bet profits."""
    profits = bets["sim_profit"].to_numpy()
    rows = []
    for horizon in HORIZONS:
        for simulation in range(1, N_SIMULATIONS + 1):
            sample = rng.choice(profits, size=horizon, replace=True)
            curve = np.cumsum(sample)
            rows.append(
                {
                    "simulation": simulation,
                    "horizon": horizon,
                    "profit": float(sample.sum()),
                    "ROI": float(sample.mean()),
                    "max_drawdown": max_drawdown(curve),
                    "longest_losing_streak": longest_losing_streak(sample),
                }
            )
    detailed = pd.DataFrame(rows)
    summary = summarize_simulation(rows, ["horizon"])
    detailed.to_csv(BOOTSTRAP_PATH, index=False)
    return detailed, summary


def parametric_simulation(bets: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate outcomes from model probabilities with edge shrinkage."""
    odds = bets["sim_decimal_odds"].to_numpy()
    model_prob = bets["model_prob"].to_numpy()
    breakeven = bets["sim_breakeven_prob"].to_numpy()
    rows = []

    for shrink_factor in SHRINK_FACTORS:
        scenario_prob = np.clip(breakeven + shrink_factor * (model_prob - breakeven), 0.001, 0.999)
        for horizon in HORIZONS:
            for simulation in range(1, N_SIMULATIONS + 1):
                idx = rng.choice(np.arange(len(bets)), size=horizon, replace=True)
                chosen_odds = odds[idx]
                chosen_prob = scenario_prob[idx]
                outcomes = rng.binomial(1, chosen_prob)
                profits = np.where(outcomes == 1, chosen_odds - 1, -1.0)
                curve = np.cumsum(profits)
                rows.append(
                    {
                        "simulation": simulation,
                        "horizon": horizon,
                        "shrink_factor": shrink_factor,
                        "profit": float(profits.sum()),
                        "ROI": float(profits.mean()),
                        "max_drawdown": max_drawdown(curve),
                        "longest_losing_streak": longest_losing_streak(profits),
                    }
                )

    detailed = pd.DataFrame(rows)
    summary = summarize_simulation(rows, ["horizon", "shrink_factor"])
    detailed.to_csv(PARAMETRIC_PATH, index=False)
    return detailed, summary


def bankroll_simulation(bets: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate bankroll risk using empirical selected-bet profits."""
    profits = bets["sim_profit"].to_numpy()
    rows = []
    for starting_bankroll in STARTING_BANKROLLS:
        for horizon in HORIZONS:
            for simulation in range(1, N_SIMULATIONS + 1):
                sample = rng.choice(profits, size=horizon, replace=True)
                path = starting_bankroll + np.cumsum(sample)
                rows.append(
                    {
                        "simulation": simulation,
                        "starting_bankroll": starting_bankroll,
                        "horizon": horizon,
                        "ending_bankroll": float(path[-1]),
                        "min_bankroll": float(path.min()),
                        "drawdown_25pct": bool(path.min() <= starting_bankroll * 0.75),
                        "drawdown_50pct": bool(path.min() <= starting_bankroll * 0.50),
                        "ending_above_start": bool(path[-1] > starting_bankroll),
                    }
                )
    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby(["starting_bankroll", "horizon"])
        .agg(
            probability_bankroll_drops_25pct=("drawdown_25pct", "mean"),
            probability_bankroll_drops_50pct=("drawdown_50pct", "mean"),
            probability_ending_above_start=("ending_above_start", "mean"),
            median_ending_bankroll=("ending_bankroll", "median"),
            mean_ending_bankroll=("ending_bankroll", "mean"),
        )
        .reset_index()
    )
    detailed.to_csv(BANKROLL_PATH, index=False)
    return detailed, summary


def make_plots(bootstrap: pd.DataFrame, bankroll: pd.DataFrame) -> str:
    """Create plots if matplotlib exists."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return "matplotlib unavailable; Monte Carlo plots skipped."

    for horizon, path in [(100, ROI_100_PATH), (200, ROI_200_PATH)]:
        subset = bootstrap[bootstrap["horizon"] == horizon]
        plt.figure(figsize=(7, 4))
        plt.hist(subset["ROI"], bins=40, edgecolor="black")
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("ROI")
        plt.ylabel("Simulations")
        plt.title(f"Empirical Bootstrap ROI Distribution, {horizon} Bets")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    subset = bankroll[(bankroll["starting_bankroll"] == 100) & (bankroll["horizon"] == 200)].head(100)
    # Reconstructing full paths would be heavy because the saved bankroll table is summary-by-run only.
    # Plot ending bankroll distribution instead.
    plt.figure(figsize=(7, 4))
    plt.hist(subset["ending_bankroll"], bins=30, edgecolor="black")
    plt.axvline(100, color="black", linewidth=1)
    plt.xlabel("Ending Bankroll")
    plt.ylabel("Sampled Simulations")
    plt.title("Sample Ending Bankrolls, 100 Unit Start, 200 Bets")
    plt.tight_layout()
    plt.savefig(BANKROLL_PLOT_PATH, dpi=150)
    plt.close()
    return "Monte Carlo plots created."


def write_reports(
    bets: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    parametric_summary: pd.DataFrame,
    bankroll_summary: pd.DataFrame,
    plot_status: str,
) -> str:
    """Write text and markdown reports."""
    boot_100 = bootstrap_summary[bootstrap_summary["horizon"] == 100].iloc[0]
    boot_200 = bootstrap_summary[bootstrap_summary["horizon"] == 200].iloc[0]
    half_100 = parametric_summary[
        (parametric_summary["horizon"] == 100) & (parametric_summary["shrink_factor"] == 0.5)
    ].iloc[0]
    half_200 = parametric_summary[
        (parametric_summary["horizon"] == 200) & (parametric_summary["shrink_factor"] == 0.5)
    ].iloc[0]

    def table(df: pd.DataFrame) -> str:
        return df.to_string(index=False)

    interpretation = (
        "The simulation strengthens the low-vig strategy only as a conditional exploratory result. "
        "It depends on the 28-bet observed edge generalizing and does not prove real profitability."
    )

    summary = "\n".join(
        [
            "Low-vig Monte Carlo simulation summary",
            "======================================",
            "",
            f"Historical selected bets: {len(bets)}",
            "This is a simulation, not real-market proof.",
            f"Plot status: {plot_status}",
            "",
            "Empirical bootstrap summary:",
            table(bootstrap_summary),
            "",
            "Conservative parametric summary:",
            table(parametric_summary),
            "",
            "Bankroll risk summary:",
            table(bankroll_summary),
            "",
            f"Empirical probability profit > 0 after 100 bets: {boot_100['probability_profit_gt_0']:.3f}",
            f"Empirical probability profit > 0 after 200 bets: {boot_200['probability_profit_gt_0']:.3f}",
            f"Half-edge probability profit > 0 after 100 bets: {half_100['probability_profit_gt_0']:.3f}",
            f"Half-edge probability profit > 0 after 200 bets: {half_200['probability_profit_gt_0']:.3f}",
            interpretation,
        ]
    )
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    doc = f"""# Low-Vig Monte Carlo Simulation

This simulation estimates what might happen if the current exploratory 1% low-vig line-shopping strategy were run for 50, 100, 200, or 500 bets. It uses only the 28 selected historical test bets, so all results are conditional on that observed edge generalizing.

The simulation does not prove real profitability. The prices are simulated 1% overround prices, not real exchange prices.

## Empirical Bootstrap

Historical selected-bet profits were sampled with replacement.

```text
{table(bootstrap_summary)}
```

## Conservative Shrinkage Scenarios

Parametric simulations used each bet's model probability and decimal odds. The edge was shrunk toward breakeven with shrink factors `1.0`, `0.5`, `0.25`, and `0.0`.

```text
{table(parametric_summary)}
```

## Bankroll Risk

Flat 1-unit staking was tested with starting bankrolls of 50, 100, and 200 units.

```text
{table(bankroll_summary)}
```

## Interpretation

{interpretation}
"""
    DOC_PATH.write_text(doc, encoding="utf-8")
    return summary


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    bets = load_bets()
    bootstrap, bootstrap_summary = empirical_bootstrap(bets, rng)
    _parametric, parametric_summary = parametric_simulation(bets, rng)
    bankroll, bankroll_summary = bankroll_simulation(bets, rng)
    plot_status = make_plots(bootstrap, bankroll)
    summary = write_reports(bets, bootstrap_summary, parametric_summary, bankroll_summary, plot_status)
    print(summary)


if __name__ == "__main__":
    main()
