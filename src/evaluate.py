"""Evaluate the MLB Elo baseline against simple probability baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


INPUT_PATH = Path("outputs/elo_predictions.csv")
METRICS_OUTPUT_PATH = Path("outputs/elo_metrics.csv")
CALIBRATION_OUTPUT_PATH = Path("outputs/elo_calibration_table.csv")
CALIBRATION_CURVE_PATH = Path("outputs/elo_calibration_curve.png")
PROBABILITY_HISTOGRAM_PATH = Path("outputs/elo_probability_histogram.png")

IMAGE_WIDTH = 900
IMAGE_HEIGHT = 650
PLOT_MARGIN_LEFT = 90
PLOT_MARGIN_RIGHT = 40
PLOT_MARGIN_TOP = 70
PLOT_MARGIN_BOTTOM = 85


def calculate_metrics(y_true: pd.Series, y_prob: pd.Series) -> dict[str, float]:
    """Calculate accuracy, log loss, and Brier score for binary probabilities."""
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(float).clip(1e-15, 1 - 1e-15)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": (y_pred == y_true).mean(),
        "log_loss": -(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)).mean(),
        "brier_score": ((y_prob - y_true) ** 2).mean(),
    }


def add_metric_row(
    rows: list[dict],
    data: pd.DataFrame,
    model_name: str,
    probability_column: str,
    split: str,
    season: int | str = "all",
) -> None:
    """Evaluate one probability column and append a tidy metric row."""
    metrics = calculate_metrics(data["home_win"], data[probability_column])
    rows.append(
        {
            "split": split,
            "season": season,
            "model": model_name,
            **metrics,
            "n_games": len(data),
        }
    )


def build_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Build overall, season-level, and time-based test metrics."""
    rows: list[dict] = []
    predictions = predictions.copy()

    overall_home_rate = predictions["home_win"].mean()
    predictions["naive_home_rate_prob"] = overall_home_rate
    predictions["baseline_50_prob"] = 0.50

    models = [
        ("Elo", "elo_home_prob"),
        ("Naive home-rate", "naive_home_rate_prob"),
        ("Baseline 0.50", "baseline_50_prob"),
    ]

    for model_name, probability_column in models:
        add_metric_row(rows, predictions, model_name, probability_column, "overall")

    for season, season_data in predictions.groupby("season", sort=True):
        for model_name, probability_column in models:
            add_metric_row(
                rows,
                season_data,
                model_name,
                probability_column,
                "by_season",
                season,
            )

    train = predictions[predictions["season"].between(2019, 2022)]
    test = predictions[predictions["season"].between(2023, 2024)].copy()
    train_home_rate = train["home_win"].mean()
    test["train_home_rate_prob"] = train_home_rate
    test["baseline_50_prob"] = 0.50

    test_models = [
        ("Elo", "elo_home_prob"),
        ("Naive train home-rate", "train_home_rate_prob"),
        ("Baseline 0.50", "baseline_50_prob"),
    ]
    for model_name, probability_column in test_models:
        add_metric_row(rows, test, model_name, probability_column, "test_2023_2024")

    return pd.DataFrame(rows)


def build_calibration_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Create a 10-bucket calibration table for Elo probabilities."""
    predictions = predictions.copy()
    predictions["probability_bucket"] = pd.cut(
        predictions["elo_home_prob"],
        bins=[i / 10 for i in range(11)],
        include_lowest=True,
    )

    return (
        predictions.groupby("probability_bucket", observed=False)
        .agg(
            n_games=("home_win", "size"),
            avg_predicted_probability=("elo_home_prob", "mean"),
            actual_home_win_rate=("home_win", "mean"),
        )
        .reset_index()
    )


def plot_calibration_curve(calibration: pd.DataFrame) -> None:
    """Save a calibration curve comparing predicted and actual win rates."""
    plot_data = calibration.dropna(
        subset=["avg_predicted_probability", "actual_home_win_rate"]
    )

    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    left = PLOT_MARGIN_LEFT
    right = IMAGE_WIDTH - PLOT_MARGIN_RIGHT
    top = PLOT_MARGIN_TOP
    bottom = IMAGE_HEIGHT - PLOT_MARGIN_BOTTOM

    def xy(prob_x: float, rate_y: float) -> tuple[int, int]:
        x = left + int(prob_x * (right - left))
        y = bottom - int(rate_y * (bottom - top))
        return x, y

    draw.text((IMAGE_WIDTH // 2 - 80, 25), "Elo Calibration Curve", fill="black", font=font)
    draw.line([(left, bottom), (right, bottom)], fill="black", width=2)
    draw.line([(left, bottom), (left, top)], fill="black", width=2)

    for tick in range(11):
        value = tick / 10
        x, y = xy(value, value)
        draw.line([(x, bottom), (x, bottom + 5)], fill="black")
        draw.line([(left - 5, y), (left, y)], fill="black")
        if tick % 2 == 0:
            draw.text((x - 8, bottom + 12), f"{value:.1f}", fill="black", font=font)
            draw.text((left - 36, y - 5), f"{value:.1f}", fill="black", font=font)

    # Diagonal reference line for perfect calibration.
    draw.line([xy(0, 0), xy(1, 1)], fill="gray", width=2)

    points = [
        xy(row.avg_predicted_probability, row.actual_home_win_rate)
        for row in plot_data.itertuples(index=False)
    ]
    if len(points) > 1:
        draw.line(points, fill="#2f6f9f", width=3)
    for x, y in points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#2f6f9f")

    draw.text(
        (IMAGE_WIDTH // 2 - 135, IMAGE_HEIGHT - 35),
        "Average predicted home win probability",
        fill="black",
        font=font,
    )
    draw.text((10, 20), "Actual home win rate", fill="black", font=font)
    draw.text((right - 180, top + 10), "Gray: perfect calibration", fill="gray", font=font)
    draw.text((right - 180, top + 28), "Blue: Elo buckets", fill="#2f6f9f", font=font)
    image.save(CALIBRATION_CURVE_PATH)


def plot_probability_histogram(predictions: pd.DataFrame) -> None:
    """Save a histogram of Elo home win probabilities."""
    counts, bin_edges = np.histogram(predictions["elo_home_prob"], bins=20, range=(0, 1))
    max_count = max(counts.max(), 1)

    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    left = PLOT_MARGIN_LEFT
    right = IMAGE_WIDTH - PLOT_MARGIN_RIGHT
    top = PLOT_MARGIN_TOP
    bottom = IMAGE_HEIGHT - PLOT_MARGIN_BOTTOM
    plot_width = right - left
    plot_height = bottom - top
    bar_width = plot_width / len(counts)

    draw.text(
        (IMAGE_WIDTH // 2 - 135, 25),
        "Distribution of Elo Home Win Probabilities",
        fill="black",
        font=font,
    )
    draw.line([(left, bottom), (right, bottom)], fill="black", width=2)
    draw.line([(left, bottom), (left, top)], fill="black", width=2)

    for idx, count in enumerate(counts):
        x0 = left + int(idx * bar_width)
        x1 = left + int((idx + 1) * bar_width) - 2
        y0 = bottom - int((count / max_count) * plot_height)
        draw.rectangle((x0, y0, x1, bottom), fill="#2f6f9f")

    for tick in range(0, 11, 2):
        value = tick / 10
        x = left + int(value * plot_width)
        draw.line([(x, bottom), (x, bottom + 5)], fill="black")
        draw.text((x - 8, bottom + 12), f"{value:.1f}", fill="black", font=font)

    for tick in range(0, 5):
        value = int(max_count * tick / 4)
        y = bottom - int((value / max_count) * plot_height)
        draw.line([(left - 5, y), (left, y)], fill="black")
        draw.text((left - 58, y - 5), str(value), fill="black", font=font)

    draw.text(
        (IMAGE_WIDTH // 2 - 80, IMAGE_HEIGHT - 35),
        "Elo home win probability",
        fill="black",
        font=font,
    )
    draw.text((10, 20), "Number of games", fill="black", font=font)
    image.save(PROBABILITY_HISTOGRAM_PATH)


def print_report(metrics: pd.DataFrame, calibration: pd.DataFrame) -> None:
    """Print a readable evaluation report."""
    overall = metrics[metrics["split"] == "overall"]
    test = metrics[metrics["split"] == "test_2023_2024"]
    by_season = metrics[metrics["split"] == "by_season"]

    print("\nOverall metrics")
    print(overall.to_string(index=False))

    print("\nMetrics by season")
    print(by_season.to_string(index=False))

    print("\nTime-based test metrics: train 2019-2022, test 2023-2024")
    print(test.to_string(index=False))

    print("\nElo calibration table")
    print(calibration.to_string(index=False))


def main() -> None:
    """Run the Elo baseline evaluation workflow."""
    predictions = pd.read_csv(INPUT_PATH, parse_dates=["game_date"])
    metrics = build_metrics(predictions)
    calibration = build_calibration_table(predictions)

    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_OUTPUT_PATH, index=False)
    calibration.to_csv(CALIBRATION_OUTPUT_PATH, index=False)
    plot_calibration_curve(calibration)
    plot_probability_histogram(predictions)

    print_report(metrics, calibration)
    print(f"\nSaved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved calibration table to {CALIBRATION_OUTPUT_PATH}")
    print(f"Saved calibration curve to {CALIBRATION_CURVE_PATH}")
    print(f"Saved probability histogram to {PROBABILITY_HISTOGRAM_PATH}")


if __name__ == "__main__":
    main()
