"""Calibrate Kaggle market-split logistic probabilities on 2019 only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from calibrate import PlattCalibrator, calculate_metrics


INPUT_PATH = Path("outputs/kaggle_market_split_model_predictions.csv")
CALIBRATED_OUTPUT_PATH = Path("outputs/kaggle_market_split_calibrated_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/kaggle_market_split_calibration_metrics.csv")


def calibrate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Fit Platt calibration on validation rows and apply to all splits."""
    calibrated = predictions.copy()
    validation = calibrated[calibrated["split"] == "validation"]
    if validation.empty:
        raise ValueError("Validation split is empty; cannot fit calibration.")

    platt = PlattCalibrator()
    platt.fit(
        validation["logistic_prob"].to_numpy(dtype=float),
        validation["home_win"].to_numpy(dtype=int),
    )
    calibrated["platt_calibrated_prob"] = platt.predict(
        calibrated["logistic_prob"].to_numpy(dtype=float)
    )
    calibrated["calibrated_model_prob"] = calibrated["platt_calibrated_prob"]
    calibrated["calibrated_logistic_prob"] = calibrated["platt_calibrated_prob"]
    return calibrated


def build_metrics(calibrated: pd.DataFrame) -> pd.DataFrame:
    """Evaluate uncalibrated and calibrated logistic probabilities."""
    rows = []
    model_columns = {
        "Logistic Uncalibrated": "logistic_prob",
        "Logistic Platt Calibrated": "platt_calibrated_prob",
        "Elo": "elo_home_prob",
    }
    for split_name in ["validation", "test"]:
        split_data = calibrated[calibrated["split"] == split_name]
        y_true = split_data["home_win"].to_numpy(dtype=int)
        for model_name, probability_column in model_columns.items():
            rows.append(
                {
                    "model_name": model_name,
                    "split": split_name,
                    **calculate_metrics(
                        y_true,
                        split_data[probability_column].to_numpy(dtype=float),
                    ),
                    "n_games": len(split_data),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Run 2019-fitted Platt calibration for the market split."""
    predictions = pd.read_csv(INPUT_PATH, parse_dates=["game_date"])
    calibrated = calibrate_predictions(predictions)
    metrics = build_metrics(calibrated)
    CALIBRATED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    calibrated.to_csv(CALIBRATED_OUTPUT_PATH, index=False)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)

    print("Calibration metrics")
    print(metrics.sort_values(["split", "log_loss"]).to_string(index=False))
    print(f"\nSaved calibrated predictions to {CALIBRATED_OUTPUT_PATH}")
    print(f"Saved calibration metrics to {METRICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
