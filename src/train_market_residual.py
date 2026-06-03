"""Skeleton for a market-residual MLB model.

The residual approach should start with real sportsbook implied probability as
the main benchmark, then learn whether baseball context features can explain
where the market may be slightly mispriced.

This module should only run when real non-synthetic market odds are available.
It is intentionally a skeleton for now because the project does not yet include
real historical odds, starting pitchers, bullpen data, lineups, weather, or park
factors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_logit(probabilities: pd.Series | np.ndarray) -> np.ndarray:
    """Convert probabilities to logits while avoiding infinities."""
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities))


def create_market_residual_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create starter residual features around sportsbook probability."""
    required_columns = ["market_home_prob", "calibrated_logistic_prob", "home_win"]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "is_synthetic_odds" in data.columns and data["is_synthetic_odds"].fillna(False).any():
        raise ValueError("Market residual modeling should only use real non-synthetic odds.")

    features = data.copy()
    features["market_logit"] = safe_logit(features["market_home_prob"])
    features["model_logit"] = safe_logit(features["calibrated_logistic_prob"])
    features["model_minus_market_prob"] = (
        features["calibrated_logistic_prob"] - features["market_home_prob"]
    )
    features["model_minus_market_logit"] = (
        features["model_logit"] - features["market_logit"]
    )
    return features


def main() -> None:
    """Placeholder entry point for future market-residual training."""
    print(
        "Market residual training is not enabled yet. "
        "Add real non-synthetic odds before training this model."
    )
    print("TODO: add starting pitcher, bullpen, lineup, weather, park, and line-movement data.")


if __name__ == "__main__":
    main()
