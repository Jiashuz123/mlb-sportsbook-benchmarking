"""Inspect available Retrosheet-style pitcher and bullpen data files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


FILES_TO_CHECK = [
    Path("data/raw/retrosheet/pitching.csv"),
    Path("data/raw/retrosheet/teamstats.csv"),
    Path("data/raw/retrosheet/gameinfo.csv"),
    Path("data/processed/pitcher_game_logs.csv"),
    Path("data/processed/bullpen_game_logs.csv"),
]
OUTPUT_PATH = Path("outputs/retrosheet_data_inspection.txt")


def date_range_text(frame: pd.DataFrame) -> str:
    """Return a date range for the first date-like column found."""
    for column in ["game_date", "date", "Date", "GAME_DT"]:
        if column in frame.columns:
            values = frame[column]
            if pd.api.types.is_numeric_dtype(values):
                dates = pd.to_datetime(values.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
            else:
                dates = pd.to_datetime(values, errors="coerce")
            if dates.notna().any():
                return f"{dates.min().date()} to {dates.max().date()}"
    return "No date-like column found."


def inspect_file(path: Path) -> str:
    """Inspect one CSV file or return missing-file instructions."""
    lines = [
        f"File: {path}",
        "-" * (len(str(path)) + 6),
    ]
    if not path.exists():
        lines.extend(
            [
                "Status: MISSING",
                "Instruction: place this file at the path above if available.",
                "",
            ]
        )
        return "\n".join(lines)

    frame = pd.read_csv(path)
    lines.extend(
        [
            "Status: FOUND",
            f"Shape: {frame.shape}",
            "",
            "Columns:",
            "\n".join(map(str, frame.columns)),
            "",
            "Dtypes:",
            frame.dtypes.to_string(),
            "",
            "First 10 rows:",
            frame.head(10).to_string(index=False),
            "",
            "Missing values:",
            frame.isna().sum().to_string(),
            "",
            f"Date range: {date_range_text(frame)}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Inspect all supported Retrosheet-style files."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        "Retrosheet data inspection",
        "===========================",
        "",
    ]
    sections.extend(inspect_file(path) for path in FILES_TO_CHECK)
    missing_count = sum(not path.exists() for path in FILES_TO_CHECK)
    if missing_count:
        sections.extend(
            [
                "Summary",
                "-------",
                f"Missing files: {missing_count} / {len(FILES_TO_CHECK)}",
                "Real pitcher/bullpen performance testing cannot be claimed until real logs are added.",
            ]
        )

    output = "\n\n".join(sections)
    OUTPUT_PATH.write_text(output, encoding="utf-8")
    print(output)
    print(f"\nSaved inspection report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
