"""Excel loader for the India GST dashboard."""
from __future__ import annotations
import os
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _workbook_path() -> Path:
    configured = os.getenv("GST_EXCEL_FILE")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend([
        PROJECT_ROOT / "data" / "gst_input.xlsx",
        PROJECT_ROOT / "gst_input.xlsx",
        PROJECT_ROOT / "gst_input(1).xlsx",
    ])
    for path in candidates:
        if path.is_file():
            return path.resolve()
    searched = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "GST workbook not found. Put it at data/gst_input.xlsx or set "
        f"GST_EXCEL_FILE. Checked:\n{searched}"
    )


def get_sheet_names() -> list[str]:
    return pd.ExcelFile(_workbook_path()).sheet_names


def load_data(sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(_workbook_path(), sheet_name=sheet_name)
