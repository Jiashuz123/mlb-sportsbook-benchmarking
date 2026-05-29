"""Calibrate supervised MLB win probabilities without scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


INPUT_PATH = Path("outputs/model_predictions.csv")
CALIBRATED_OUTPUT_PATH = Path("outputs/calibrated_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/calibration_metrics.csv")
TABLE_OUTPUT_PATH = Path("outputs/logistic_calibration_table.csv")
CURVE_OUTPUT_PATH = Path("outputs/logistic_calibration_curve.png")
HISTOGRAM_OUTPUT_PATH = Path("outputs/calibrated_probability_histogram.png")

IMAGE_WIDTH = 900
IMAGE_HEIGHT = 650
LEFT = 90
RIGHT = IMAGE_WIDTH - 40
TOP = 70
BOTTOM = IMAGE_HEIGHT - 85


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Stable logistic sigmoid."""
    return 1 / (1 + np.exp(-np.clip(values, -35, 35)))


def logit(probabilities: np.ndarray) -> np.ndarray:
    """Convert probabilities to logits."""
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities))


def calculate_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Calculate log loss, Brier score, and accuracy."""
    y_prob = np.clip(y_prob.astype(float), 1e-15, 1 - 1e-15)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "log_loss": float(
            -(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)).mean()
        ),
        "brier_score": float(((y_prob - y_true) ** 2).mean()),
        "accuracy": float((y_pred == y_true).mean()),
    }


@dataclass
class PlattCalibrator:
    """Fit sigmoid calibration on validation probabilities."""

    learning_rate: float = 0.05
    n_iterations: int = 5000
    l2_penalty: float = 0.001

    def fit(self, probabilities: np.ndarray, y_true: np.ndarray) -> None:
        self.x_mean_ = logit(probabilities).mean()
        self.x_std_ = logit(probabilities).std()
        if self.x_std_ == 0:
            self.x_std_ = 1

        x_scaled = self._transform_x(probabilities)
        positive_rate = np.clip(y_true.mean(), 1e-6, 1 - 1e-6)
        self.intercept_ = float(np.log(positive_rate / (1 - positive_rate)))
        self.slope_ = 1.0

        for _ in range(self.n_iterations):
            calibrated = sigmoid(self.intercept_ + self.slope_ * x_scaled)
            error = calibrated - y_true
            intercept_gradient = error.mean()
            slope_gradient = (error * x_scaled).mean() + self.l2_penalty * self.slope_
            self.intercept_ -= self.learning_rate * intercept_gradient
            self.slope_ -= self.learning_rate * slope_gradient

    def _transform_x(self, probabilities: np.ndarray) -> np.ndarray:
        return (logit(probabilities) - self.x_mean_) / self.x_std_

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        x_scaled = self._transform_x(probabilities)
        return sigmoid(self.intercept_ + self.slope_ * x_scaled)


@dataclass
class BinCalibrator:
    """Map probabilities to validation observed rates within fixed bins."""

    n_bins: int = 10

    def fit(self, probabilities: np.ndarray, y_true: np.ndarray) -> None:
        self.bin_edges_ = np.linspace(0, 1, self.n_bins + 1)
        self.global_rate_ = float(y_true.mean())
        self.bin_rates_ = []

        for index in range(self.n_bins):
            left_edge = self.bin_edges_[index]
            right_edge = self.bin_edges_[index + 1]
            if index == 0:
                mask = (probabilities >= left_edge) & (probabilities <= right_edge)
            else:
                mask = (probabilities > left_edge) & (probabilities <= right_edge)
            rate = float(y_true[mask].mean()) if mask.any() else self.global_rate_
            self.bin_rates_.append(rate)

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        bin_numbers = np.digitize(probabilities, self.bin_edges_[1:-1], right=True)
        return np.array([self.bin_rates_[index] for index in bin_numbers])


def load_predictions() -> pd.DataFrame:
    """Load model prediction output."""
    return pd.read_csv(INPUT_PATH, parse_dates=["game_date"])


def build_calibration_table(data: pd.DataFrame, probability_column: str) -> pd.DataFrame:
    """Build a 10-bucket calibration table."""
    table_data = data.copy()
    table_data["probability_bucket"] = pd.cut(
        table_data[probability_column],
        bins=[i / 10 for i in range(11)],
        include_lowest=True,
    )
    return (
        table_data.groupby("probability_bucket", observed=False)
        .agg(
            n_games=("home_win", "size"),
            avg_predicted_probability=(probability_column, "mean"),
            actual_home_win_rate=("home_win", "mean"),
        )
        .reset_index()
    )


def fit_and_apply_calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    """Fit calibration on 2023 validation rows and apply to all rows."""
    calibrated = predictions.copy()
    validation = calibrated[calibrated["split"] == "validation"]
    y_validation = validation["home_win"].to_numpy(dtype=int)
    validation_prob = validation["logistic_prob"].to_numpy(dtype=float)

    platt = PlattCalibrator()
    platt.fit(validation_prob, y_validation)

    bin_calibrator = BinCalibrator()
    bin_calibrator.fit(validation_prob, y_validation)

    logistic_prob = calibrated["logistic_prob"].to_numpy(dtype=float)
    calibrated["platt_calibrated_prob"] = platt.predict(logistic_prob)
    calibrated["bin_calibrated_prob"] = bin_calibrator.predict(logistic_prob)
    calibrated["calibrated_logistic_prob"] = calibrated["platt_calibrated_prob"]
    return calibrated


def build_metrics(calibrated: pd.DataFrame) -> pd.DataFrame:
    """Evaluate uncalibrated, calibrated, and baseline probabilities."""
    model_columns = {
        "Elo": "elo_home_prob",
        "Logistic Uncalibrated": "logistic_prob",
        "Logistic Platt Calibrated": "platt_calibrated_prob",
        "Logistic Bin Calibrated": "bin_calibrated_prob",
    }
    rows = []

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


def draw_axes(draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, title: str) -> None:
    """Draw common axes for simple PNG plots."""
    draw.text((IMAGE_WIDTH // 2 - 90, 25), title, fill="black", font=font)
    draw.line([(LEFT, BOTTOM), (RIGHT, BOTTOM)], fill="black", width=2)
    draw.line([(LEFT, BOTTOM), (LEFT, TOP)], fill="black", width=2)


def plot_calibration_curve(calibration_table: pd.DataFrame) -> None:
    """Save calibration curve PNG for calibrated logistic probabilities."""
    plot_data = calibration_table.dropna(
        subset=["avg_predicted_probability", "actual_home_win_rate"]
    )
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw_axes(draw, font, "Logistic Calibration Curve")

    def xy(probability: float, rate: float) -> tuple[int, int]:
        x = LEFT + int(probability * (RIGHT - LEFT))
        y = BOTTOM - int(rate * (BOTTOM - TOP))
        return x, y

    for tick in range(11):
        value = tick / 10
        x, y = xy(value, value)
        draw.line([(x, BOTTOM), (x, BOTTOM + 5)], fill="black")
        draw.line([(LEFT - 5, y), (LEFT, y)], fill="black")
        if tick % 2 == 0:
            draw.text((x - 8, BOTTOM + 12), f"{value:.1f}", fill="black", font=font)
            draw.text((LEFT - 36, y - 5), f"{value:.1f}", fill="black", font=font)

    draw.line([xy(0, 0), xy(1, 1)], fill="gray", width=2)
    points = [
        xy(row.avg_predicted_probability, row.actual_home_win_rate)
        for row in plot_data.itertuples(index=False)
    ]
    if len(points) > 1:
        draw.line(points, fill="#2f6f9f", width=3)
    for x, y in points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#2f6f9f")

    draw.text((IMAGE_WIDTH // 2 - 135, IMAGE_HEIGHT - 35), "Average predicted probability", fill="black", font=font)
    draw.text((10, 20), "Actual home win rate", fill="black", font=font)
    image.save(CURVE_OUTPUT_PATH)


def plot_probability_histogram(calibrated: pd.DataFrame) -> None:
    """Save histogram PNG for calibrated probabilities."""
    test_data = calibrated[calibrated["split"] == "test"]
    counts, _ = np.histogram(
        test_data["calibrated_logistic_prob"],
        bins=20,
        range=(0, 1),
    )
    max_count = max(int(counts.max()), 1)
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw_axes(draw, font, "Calibrated Probability Histogram")

    plot_width = RIGHT - LEFT
    plot_height = BOTTOM - TOP
    bar_width = plot_width / len(counts)
    for index, count in enumerate(counts):
        x0 = LEFT + int(index * bar_width)
        x1 = LEFT + int((index + 1) * bar_width) - 2
        y0 = BOTTOM - int((count / max_count) * plot_height)
        draw.rectangle((x0, y0, x1, BOTTOM), fill="#2f6f9f")

    for tick in range(0, 11, 2):
        value = tick / 10
        x = LEFT + int(value * plot_width)
        draw.line([(x, BOTTOM), (x, BOTTOM + 5)], fill="black")
        draw.text((x - 8, BOTTOM + 12), f"{value:.1f}", fill="black", font=font)

    for tick in range(5):
        value = int(max_count * tick / 4)
        y = BOTTOM - int((value / max_count) * plot_height)
        draw.line([(LEFT - 5, y), (LEFT, y)], fill="black")
        draw.text((LEFT - 58, y - 5), str(value), fill="black", font=font)

    draw.text((IMAGE_WIDTH // 2 - 90, IMAGE_HEIGHT - 35), "Calibrated logistic probability", fill="black", font=font)
    draw.text((10, 20), "Number of 2024 games", fill="black", font=font)
    image.save(HISTOGRAM_OUTPUT_PATH)


def print_report(metrics: pd.DataFrame, calibration_table: pd.DataFrame) -> None:
    """Print before/after calibration metrics and table preview."""
    for split_name in ["validation", "test"]:
        print(f"\n{split_name.title()} metrics")
        split_metrics = metrics[metrics["split"] == split_name].sort_values("log_loss")
        print(split_metrics.to_string(index=False))

    print("\nFirst rows of calibration table")
    print(calibration_table.head().to_string(index=False))


def save_outputs(
    calibrated: pd.DataFrame,
    metrics: pd.DataFrame,
    calibration_table: pd.DataFrame,
) -> None:
    """Save calibration artifacts."""
    CALIBRATED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    calibrated.to_csv(CALIBRATED_OUTPUT_PATH, index=False)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    calibration_table.to_csv(TABLE_OUTPUT_PATH, index=False)
    plot_calibration_curve(calibration_table)
    plot_probability_histogram(calibrated)


def main() -> None:
    """Run probability calibration."""
    predictions = load_predictions()
    calibrated = fit_and_apply_calibration(predictions)
    metrics = build_metrics(calibrated)
    calibration_table = build_calibration_table(
        calibrated[calibrated["split"] == "test"],
        "calibrated_logistic_prob",
    )
    save_outputs(calibrated, metrics, calibration_table)
    print_report(metrics, calibration_table)
    print(f"\nSaved calibrated predictions to {CALIBRATED_OUTPUT_PATH}")
    print(f"Saved calibration metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved calibration table to {TABLE_OUTPUT_PATH}")
    print(f"Saved calibration curve to {CURVE_OUTPUT_PATH}")
    print(f"Saved calibrated probability histogram to {HISTOGRAM_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
