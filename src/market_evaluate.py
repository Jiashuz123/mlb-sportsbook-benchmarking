"""Evaluate model probabilities against real sportsbook market probabilities.

This script only reports real market performance when real non-synthetic odds
are available. Synthetic odds are allowed for merge testing but blocked from
market-performance claims.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("outputs/predictions_with_market.csv")
METRICS_OUTPUT_PATH = Path("outputs/market_evaluation_metrics.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/market_evaluation_summary.txt")
BLEND_OUTPUT_PATH = Path("outputs/blend_search_results.csv")

MODEL_COLUMN = "calibrated_logistic_prob"
OPEN_MARKET_COLUMN = "open_market_home_prob"
CLOSE_MARKET_COLUMN = "close_market_home_prob"
ELO_COLUMN = "elo_home_prob"
TARGET_COLUMN = "home_win"


def calculate_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Calculate accuracy, log loss, and Brier score."""
    y_prob = np.clip(y_prob.astype(float), 1e-15, 1 - 1e-15)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "log_loss": float(
            -(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)).mean()
        ),
        "brier_score": float(((y_prob - y_true) ** 2).mean()),
    }


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Calculate Brier Skill Score relative to a reference forecast."""
    if pd.isna(reference_brier) or reference_brier == 0:
        return np.nan
    return 1 - (model_brier / reference_brier)


def load_predictions() -> pd.DataFrame:
    """Load predictions with market columns."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError("Run python src/odds.py before market evaluation.")
    return pd.read_csv(INPUT_PATH, parse_dates=["game_date"])


def get_real_market_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Return rows with real, non-synthetic opening market probabilities."""
    if OPEN_MARKET_COLUMN not in data.columns:
        return pd.DataFrame()

    has_market = data[OPEN_MARKET_COLUMN].notna()
    if "has_real_market_prob" in data.columns:
        has_market &= data["has_real_market_prob"].fillna(False).astype(bool)

    if "is_synthetic_odds" in data.columns:
        has_market &= ~data["is_synthetic_odds"].fillna(False).astype(bool)

    return data[has_market].copy()


def build_no_real_market_outputs(data: pd.DataFrame) -> str:
    """Write clear placeholder outputs when real odds are unavailable."""
    synthetic_count = 0
    if "is_synthetic_odds" in data.columns:
        synthetic_count = int(data["is_synthetic_odds"].fillna(False).astype(bool).sum())

    message = "\n".join(
        [
            "Market evaluation summary",
            "=========================",
            "",
            "WARNING: Real non-synthetic sportsbook odds are unavailable.",
            f"Rows with synthetic/test odds: {synthetic_count}",
            "Real market evaluation cannot be completed yet.",
            "Blend search requires real opening sportsbook odds and was not run.",
            "Next step: add real historical opening/closing moneylines and rerun python src/odds.py.",
        ]
    )
    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        columns=[
            "model_name",
            "split",
            "accuracy",
            "log_loss",
            "brier_score",
            "brier_skill_vs_0_50",
            "brier_skill_vs_sportsbook_open",
            "brier_skill_vs_sportsbook_close",
            "n_games",
        ]
    ).to_csv(METRICS_OUTPUT_PATH, index=False)
    pd.DataFrame(
        columns=[
            "alpha",
            "split",
            "log_loss",
            "brier_score",
            "accuracy",
            "n_games",
            "selected_by_validation_log_loss",
        ]
    ).to_csv(BLEND_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(message, encoding="utf-8")
    return message


def split_reference_briers(split_data: pd.DataFrame) -> tuple[float, float, float]:
    """Calculate 0.50, opening market, and closing market Brier references."""
    y_true = split_data[TARGET_COLUMN].to_numpy(dtype=int)
    baseline_brier = calculate_metrics(y_true, np.full(len(y_true), 0.50))["brier_score"]
    open_brier = calculate_metrics(
        y_true,
        split_data[OPEN_MARKET_COLUMN].to_numpy(dtype=float),
    )["brier_score"]
    close_brier = np.nan
    if CLOSE_MARKET_COLUMN in split_data.columns and split_data[CLOSE_MARKET_COLUMN].notna().all():
        close_brier = calculate_metrics(
            y_true,
            split_data[CLOSE_MARKET_COLUMN].to_numpy(dtype=float),
        )["brier_score"]
    return baseline_brier, open_brier, close_brier


def run_blend_search(real_market: pd.DataFrame) -> tuple[pd.DataFrame, float | None]:
    """Fit blend alpha on 2023 validation log loss and evaluate on 2024 test."""
    rows = []
    usable = real_market[[OPEN_MARKET_COLUMN, MODEL_COLUMN]].notna().all(axis=1)
    blend_data = real_market[usable].copy()

    for alpha in np.round(np.arange(0, 1.0001, 0.05), 2):
        for split_name in ["validation", "test"]:
            split_data = blend_data[blend_data["split"] == split_name]
            if split_data.empty:
                continue
            blended_prob = (
                alpha * split_data[OPEN_MARKET_COLUMN].to_numpy(dtype=float)
                + (1 - alpha) * split_data[MODEL_COLUMN].to_numpy(dtype=float)
            )
            metrics = calculate_metrics(
                split_data[TARGET_COLUMN].to_numpy(dtype=int),
                blended_prob,
            )
            rows.append({"alpha": alpha, "split": split_name, **metrics, "n_games": len(split_data)})

    results = pd.DataFrame(rows)
    if results.empty or "validation" not in set(results["split"]):
        return results, None

    best_alpha = float(
        results[results["split"] == "validation"]
        .sort_values("log_loss")
        .iloc[0]["alpha"]
    )
    results["selected_by_validation_log_loss"] = results["alpha"] == best_alpha
    return results, best_alpha


def evaluate_models(real_market: pd.DataFrame, blend_alpha: float | None) -> pd.DataFrame:
    """Evaluate sportsbook, model, Elo, and optional blended probabilities."""
    rows = []
    model_columns = {
        "Sportsbook Opening": OPEN_MARKET_COLUMN,
        "Calibrated Logistic": MODEL_COLUMN,
        "Elo": ELO_COLUMN,
    }

    if CLOSE_MARKET_COLUMN in real_market.columns and real_market[CLOSE_MARKET_COLUMN].notna().any():
        model_columns["Sportsbook Closing"] = CLOSE_MARKET_COLUMN

    if blend_alpha is not None:
        real_market = real_market.copy()
        real_market["blended_prob"] = (
            blend_alpha * real_market[OPEN_MARKET_COLUMN]
            + (1 - blend_alpha) * real_market[MODEL_COLUMN]
        )
        model_columns[f"Blended Model alpha={blend_alpha:.2f}"] = "blended_prob"

    for split_name, split_data in real_market.groupby("split", sort=True):
        for model_name, probability_column in model_columns.items():
            model_data = split_data[split_data[probability_column].notna()]
            if model_data.empty:
                continue
            y_true = model_data[TARGET_COLUMN].to_numpy(dtype=int)
            baseline_brier, open_brier, close_brier = split_reference_briers(model_data)
            metrics = calculate_metrics(
                y_true,
                model_data[probability_column].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "model_name": model_name,
                    "split": split_name,
                    **metrics,
                    "brier_skill_vs_0_50": brier_skill_score(
                        metrics["brier_score"],
                        baseline_brier,
                    ),
                    "brier_skill_vs_sportsbook_open": brier_skill_score(
                        metrics["brier_score"],
                        open_brier,
                    ),
                    "brier_skill_vs_sportsbook_close": brier_skill_score(
                        metrics["brier_score"],
                        close_brier,
                    ),
                    "n_games": len(model_data),
                }
            )

    return pd.DataFrame(rows)


def build_summary(metrics: pd.DataFrame, blend_results: pd.DataFrame, blend_alpha: float | None) -> str:
    """Build market evaluation summary text."""
    lines = [
        "Market evaluation summary",
        "=========================",
        "",
        "Real non-synthetic sportsbook odds were found.",
        "Opening odds are used as the sportsbook benchmark for bet-decision evaluation.",
        "Closing odds, when available, are evaluated only as a reference and for CLV-style analysis.",
    ]
    if not metrics.empty:
        lines.extend(["", "Metrics:", metrics.to_string(index=False)])
    if not blend_results.empty:
        lines.extend(["", "Blend search:", blend_results.to_string(index=False)])
        if blend_alpha is not None:
            lines.append(f"Best alpha selected on validation log loss: {blend_alpha:.2f}")
    return "\n".join(lines)


def main() -> None:
    """Run sportsbook market evaluation if real odds are available."""
    data = load_predictions()
    real_market = get_real_market_rows(data)

    if real_market.empty:
        message = build_no_real_market_outputs(data)
        print(message)
        return

    blend_results, blend_alpha = run_blend_search(real_market)
    metrics = evaluate_models(real_market, blend_alpha)
    summary = build_summary(metrics, blend_results, blend_alpha)

    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    blend_results.to_csv(BLEND_OUTPUT_PATH, index=False)
    SUMMARY_OUTPUT_PATH.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
