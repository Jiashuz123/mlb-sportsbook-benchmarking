"""Evaluate closing line value for model-selected bets.

Closing odds are used only for evaluation. They are never used as model inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("outputs/predictions_with_market.csv")
RESULTS_OUTPUT_PATH = Path("outputs/clv_results.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/clv_summary.txt")

MODEL_PROB_COLUMN = "calibrated_logistic_prob"
OPEN_PROB_COLUMN = "open_market_home_prob"
CLOSE_PROB_COLUMN = "close_market_home_prob"
THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]


def load_predictions() -> pd.DataFrame:
    """Load predictions merged with market probabilities."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError("Run python src/odds.py before evaluating CLV.")
    return pd.read_csv(INPUT_PATH, parse_dates=["game_date"])


def has_required_clv_data(data: pd.DataFrame) -> bool:
    """Return True when opening and closing market probabilities are available."""
    required = {MODEL_PROB_COLUMN, OPEN_PROB_COLUMN, CLOSE_PROB_COLUMN}
    if not required.issubset(data.columns):
        return False
    usable = data[[MODEL_PROB_COLUMN, OPEN_PROB_COLUMN, CLOSE_PROB_COLUMN]].notna().all(axis=1)
    if "is_synthetic_odds" in data.columns:
        usable &= ~data["is_synthetic_odds"].fillna(False).astype(bool)
    return usable.any()


def evaluate_threshold(data: pd.DataFrame, threshold: float) -> dict:
    """Evaluate CLV for one edge threshold."""
    edge_open = data[MODEL_PROB_COLUMN] - data[OPEN_PROB_COLUMN]
    bets = data[edge_open.abs() > threshold].copy()
    if bets.empty:
        return {
            "threshold": threshold,
            "n_bets": 0,
            "home_bets": 0,
            "away_bets": 0,
            "pct_positive_clv": np.nan,
            "avg_clv": np.nan,
            "avg_clv_home": np.nan,
            "avg_clv_away": np.nan,
        }

    bets["side_taken"] = np.where(edge_open.loc[bets.index] > threshold, "home", "away")
    bets["clv"] = np.where(
        bets["side_taken"] == "home",
        bets[CLOSE_PROB_COLUMN] - bets[OPEN_PROB_COLUMN],
        (1 - bets[CLOSE_PROB_COLUMN]) - (1 - bets[OPEN_PROB_COLUMN]),
    )
    home_clv = bets.loc[bets["side_taken"] == "home", "clv"]
    away_clv = bets.loc[bets["side_taken"] == "away", "clv"]
    return {
        "threshold": threshold,
        "n_bets": len(bets),
        "home_bets": int((bets["side_taken"] == "home").sum()),
        "away_bets": int((bets["side_taken"] == "away").sum()),
        "pct_positive_clv": float((bets["clv"] > 0).mean()),
        "avg_clv": float(bets["clv"].mean()),
        "avg_clv_home": float(home_clv.mean()) if not home_clv.empty else np.nan,
        "avg_clv_away": float(away_clv.mean()) if not away_clv.empty else np.nan,
    }


def write_unavailable_outputs(data: pd.DataFrame) -> str:
    """Write safe outputs when real CLV evaluation is unavailable."""
    synthetic_rows = (
        int(data["is_synthetic_odds"].fillna(False).astype(bool).sum())
        if "is_synthetic_odds" in data.columns
        else 0
    )
    summary = "\n".join(
        [
            "CLV evaluation summary",
            "======================",
            "",
            "WARNING: Opening and closing probabilities from real non-synthetic odds are unavailable.",
            f"Synthetic/test odds rows: {synthetic_rows}",
            "Closing line value cannot be evaluated yet.",
            "Closing odds must only be used for evaluation, never as model inputs.",
        ]
    )
    RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        columns=[
            "threshold",
            "n_bets",
            "home_bets",
            "away_bets",
            "pct_positive_clv",
            "avg_clv",
            "avg_clv_home",
            "avg_clv_away",
        ]
    ).to_csv(RESULTS_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    return summary


def main() -> None:
    """Run CLV evaluation if real opening and closing odds exist."""
    data = load_predictions()
    if not has_required_clv_data(data):
        summary = write_unavailable_outputs(data)
        print(summary)
        return

    usable = data[[MODEL_PROB_COLUMN, OPEN_PROB_COLUMN, CLOSE_PROB_COLUMN]].notna().all(axis=1)
    if "is_synthetic_odds" in data.columns:
        usable &= ~data["is_synthetic_odds"].fillna(False).astype(bool)
    clv_data = data[usable].copy()
    results = pd.DataFrame([evaluate_threshold(clv_data, threshold) for threshold in THRESHOLDS])
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)
    summary = "\n".join(
        [
            "CLV evaluation summary",
            "======================",
            "",
            f"Rows evaluated: {len(clv_data)}",
            "Closing odds were used only for evaluation.",
            "",
            results.to_string(index=False),
        ]
    )
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
