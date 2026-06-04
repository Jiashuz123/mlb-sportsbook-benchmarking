"""Optional Statcast feature scaffold.

This script intentionally does not download data. Place local Statcast CSVs at
data/raw/statcast/statcast_YYYY.csv before extending the feature builder.
"""

from __future__ import annotations

from pathlib import Path


RAW_DIR = Path("data/raw/statcast")


def main() -> None:
    """Check for local Statcast files and exit safely if unavailable."""
    files = sorted(RAW_DIR.glob("statcast_*.csv"))
    if not files:
        print("Statcast files not found. Skipping Statcast features.")
        print("Expected optional input: data/raw/statcast/statcast_YYYY.csv")
        return
    print("Statcast files found, but feature construction is still a scaffold.")
    print("Potential features:")
    print("- starter_avg_fastball_velocity")
    print("- starter_velocity_change_last_3")
    print("- starter_xwoba_allowed_rolling")
    print("- starter_hard_hit_rate_allowed")
    print("- starter_barrel_rate_allowed")
    print("- team_xwoba_last_14")
    print("- team_hard_hit_rate_last_14")
    print("- team_xwoba_vs_lhp / team_xwoba_vs_rhp")


if __name__ == "__main__":
    main()
