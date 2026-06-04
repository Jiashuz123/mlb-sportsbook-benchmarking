"""Optional weather and park feature scaffold.

This script intentionally does not download data. Place local weather/park data
at data/raw/weather/mlb_weather.csv before extending the feature builder.
"""

from __future__ import annotations

from pathlib import Path


WEATHER_PATH = Path("data/raw/weather/mlb_weather.csv")


def main() -> None:
    """Check for local weather files and exit safely if unavailable."""
    if not WEATHER_PATH.exists():
        print("Weather files not found. Skipping weather/park features.")
        print("Expected optional input: data/raw/weather/mlb_weather.csv")
        return
    print("Weather file found, but feature construction is still a scaffold.")
    print("Potential features:")
    print("- temperature")
    print("- wind_speed")
    print("- wind_direction")
    print("- humidity")
    print("- precipitation")
    print("- roof_flag")
    print("- park_factor")
    print("- altitude")
    print("- run_environment_proxy")


if __name__ == "__main__":
    main()
