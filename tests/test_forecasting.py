import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.data_loader import load_data
from modules.forecasting import prepare_forecasting_data, chronological_validation


def test_india_workbook_alignment_and_forecast_candidate():
    raw = load_data("India_10Cr")
    work, aligned, candidates, gaps = prepare_forecasting_data(raw)

    assert len(raw) == 55
    assert len(aligned) == 53
    assert not gaps
    assert (work["Actual_Month"] == work["Month"] + pd.DateOffset(months=1)).all()
    assert not aligned["Target_GST"].eq(0).any()
    assert len(candidates) == 1
    assert candidates.iloc[0]["Source_Month"] == pd.Timestamp("2026-10-01")
    assert candidates.iloc[0]["Target_Month"] == pd.Timestamp("2026-11-01")


def test_chronological_validation_keeps_latest_12_months_separate():
    raw = load_data("India_10Cr")
    _, aligned, _, _ = prepare_forecasting_data(raw)
    validation, holdout, all_predictions, holdout_predictions = chronological_validation(
        aligned, holdout_months=12
    )

    assert not validation.empty
    assert not holdout.empty
    assert set(validation["Model"]) == set(holdout["Model"])
    for predictions in holdout_predictions.values():
        assert len(predictions) == 12
        assert predictions["Forecast Month"].min() == pd.Timestamp("2025-11-01")
        assert predictions["Forecast Month"].max() == pd.Timestamp("2026-10-01")
    assert all(len(frame) == 41 for frame in all_predictions.values())
