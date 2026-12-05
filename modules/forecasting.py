"""India GST one-month-ahead forecasting with indicator-only and hybrid tracks.

Workbook convention:
- Month: month of e-invoice indicators (source month).
- Actual_Month: Month + 1; month represented by Actual_tax on the same row.
- Actual_tax: official Gross Domestic Revenue Amount, ₹ lakh crore.
- Outward_tax, Inward_tax, Difference_tax: indicators, ₹ lakh crore.

No target shifting is performed. A hybrid row uses only revenue known at its
forecast origin (the actual for Source_Month), never the target month's actual.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["Outward_tax", "Inward_tax", "Difference_tax"]
TARGET = "Actual_tax"
TARGET_UNIT = "₹ lakh crore"
FEATURE_UNIT = "₹ lakh crore"
MIN_TRAIN_SIZE = 12
RIDGE_ALPHA = 1.0

# Legacy workbook copies encoded the missing May 2022 revenue as numeric zero.
# The current workbook stores it as blank; retain this narrow compatibility
# safeguard without converting any other zero-valued observations.
KNOWN_ZERO_PLACEHOLDER_ACTUAL_MONTHS = {pd.Timestamp("2022-05-01")}

INDICATOR_FEATURES = FEATURES
HYBRID_FEATURES = FEATURES + ["Lag_Actual", "Target_Month_Sin", "Target_Month_Cos"]

MODEL_SPECS = {
    "Previous actual (baseline)": {"kind": "last_value", "features": [], "family": "Baseline"},
    "Expanding historical mean (baseline)": {"kind": "expanding_mean", "features": [], "family": "Baseline"},
    "Seasonal naïve (12-month baseline)": {"kind": "seasonal_naive", "features": [], "family": "Baseline"},
    "Indicator-only | Linear Regression": {"kind": "linear", "features": INDICATOR_FEATURES, "family": "Indicator-only"},
    "Indicator-only | Ridge Regression": {"kind": "ridge", "features": INDICATOR_FEATURES, "family": "Indicator-only"},
    "Hybrid | Linear Regression": {"kind": "linear", "features": HYBRID_FEATURES, "family": "Hybrid"},
    "Hybrid | Ridge Regression": {"kind": "ridge", "features": HYBRID_FEATURES, "family": "Hybrid"},
}


def _month_start(value) -> pd.Timestamp:
    return pd.Timestamp(value).to_period("M").to_timestamp()


def _add_known_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    month_number = pd.to_datetime(out["Target_Month"]).dt.month.astype(float)
    out["Target_Month_Sin"] = np.sin(2 * np.pi * month_number / 12.0)
    out["Target_Month_Cos"] = np.cos(2 * np.pi * month_number / 12.0)
    return out


def prepare_forecasting_data(df: pd.DataFrame):
    """Return normalized data, aligned pairs, forecast candidates and month gaps."""
    required = ["Month", *FEATURES, TARGET]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    work = df.copy()
    work["Month"] = pd.to_datetime(work["Month"], errors="coerce")
    if work["Month"].isna().any():
        raise ValueError("Month contains invalid or blank dates.")
    work["Month"] = work["Month"].map(_month_start)

    if "Actual_Month" not in work.columns:
        work["Actual_Month"] = work["Month"] + pd.DateOffset(months=1)
    else:
        work["Actual_Month"] = pd.to_datetime(work["Actual_Month"], errors="coerce")
        if work["Actual_Month"].isna().any():
            raise ValueError("Actual_Month contains invalid or blank dates.")
        work["Actual_Month"] = work["Actual_Month"].map(_month_start)

    for column in [*FEATURES, TARGET]:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    # Convert only the explicitly identified placeholder zero to missing.
    # Other zero values, if any, remain untouched.
    known_placeholder = (
        work["Actual_Month"].isin(KNOWN_ZERO_PLACEHOLDER_ACTUAL_MONTHS)
        & work[TARGET].eq(0)
    )
    work.loc[known_placeholder, TARGET] = np.nan

    work = work.sort_values("Month").reset_index(drop=True)
    if work["Month"].duplicated().any():
        raise ValueError("Duplicate indicator months found in Month column.")

    expected = work["Month"] + pd.DateOffset(months=1)
    mismatch = work["Actual_Month"] != expected
    if mismatch.any():
        bad = work.loc[mismatch, ["Month", "Actual_Month"]]
        details = "; ".join(f"{r.Month:%b %Y} → {r.Actual_Month:%b %Y}" for r in bad.itertuples())
        raise ValueError("Actual_Month must be exactly one month after Month: " + details)

    periods = pd.PeriodIndex(work["Month"], freq="M")
    expected_periods = pd.period_range(periods.min(), periods.max(), freq="M")
    missing_months = [p.to_timestamp() for p in expected_periods.difference(periods)]

    # Revenue available at the source-month forecast origin. E.g. the October
    # 2026 actual is stored on the September indicator row and is known when
    # forecasting November 2026 from October indicators.
    known_actual_by_month = {
        row.Actual_Month: float(row.Actual_tax)
        for row in work.loc[work[TARGET].notna(), ["Actual_Month", TARGET]].itertuples(index=False)
    }

    aligned_rows, candidate_rows = [], []
    latest_known_actual_month = (
        work.loc[work[TARGET].notna(), "Actual_Month"].max()
        if work[TARGET].notna().any() else pd.NaT
    )
    for row in work.itertuples(index=False):
        values = {feature: getattr(row, feature) for feature in FEATURES}
        if not all(pd.notna(v) for v in values.values()):
            continue
        source_month = row.Month
        target_month = row.Actual_Month
        lag_actual = known_actual_by_month.get(source_month, np.nan)
        record = {
            "Source_Month": source_month,
            "Target_Month": target_month,
            **{k: float(v) for k, v in values.items()},
            "Lag_Actual": float(lag_actual) if pd.notna(lag_actual) else np.nan,
        }
        if pd.notna(row.Actual_tax):
            record["Target_GST"] = float(row.Actual_tax)
            aligned_rows.append(record)
        elif pd.isna(latest_known_actual_month) or target_month > latest_known_actual_month:
            # Only future targets beyond the latest known actual are forecast
            # candidates. Historical missing targets remain missing data, not
            # extra "upcoming forecast" rows.
            candidate_rows.append(record)

    aligned = _add_known_features(pd.DataFrame(aligned_rows)) if aligned_rows else pd.DataFrame()
    candidates = _add_known_features(pd.DataFrame(candidate_rows)) if candidate_rows else pd.DataFrame()
    return work, aligned, candidates, missing_months


def _make_estimator(model_name: str):
    spec = MODEL_SPECS[model_name]
    if spec["kind"] == "linear":
        return LinearRegression()
    if spec["kind"] == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    raise ValueError(f"'{model_name}' is not a feature-based estimator.")


def _predict_one(model_name: str, training: pd.DataFrame, test_row: pd.Series):
    spec = MODEL_SPECS[model_name]
    kind = spec["kind"]
    if kind == "last_value":
        return float(training.sort_values("Target_Month")["Target_GST"].iloc[-1])
    if kind == "expanding_mean":
        return float(training["Target_GST"].mean())
    if kind == "seasonal_naive":
        prior_month = test_row["Target_Month"] - pd.DateOffset(months=12)
        prior = training.loc[training["Target_Month"] == prior_month, "Target_GST"]
        return None if prior.empty else float(prior.iloc[-1])
    features = spec["features"]
    train_model = training.dropna(subset=features)
    if train_model.empty or test_row[features].isna().any():
        return None
    estimator = _make_estimator(model_name)
    estimator.fit(train_model[features], train_model["Target_GST"])
    return float(estimator.predict(test_row[features].to_frame().T)[0])


def _metrics(actual, predicted):
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    errors = y_pred - y_true
    nonzero = np.abs(y_true) > 1e-12
    mape = float(np.mean(np.abs(errors[nonzero] / y_true[nonzero])) * 100) if nonzero.any() else np.nan
    denominator = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(errors)) / denominator * 100) if denominator > 0 else np.nan
    return {
        "MAE (₹ lakh crore)": float(mean_absolute_error(y_true, y_pred)),
        "RMSE (₹ lakh crore)": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "WAPE (%)": wape,
        "MAPE (%)": mape,
        "R²": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def walk_forward_comparison(aligned: pd.DataFrame, min_train_size: int = MIN_TRAIN_SIZE):
    """Compare baselines, indicator-only and hybrid models on identical months."""
    if aligned.empty or len(aligned) <= min_train_size:
        return pd.DataFrame(), {}
    data = aligned.sort_values("Target_Month").reset_index(drop=True)
    raw_predictions = {name: [] for name in MODEL_SPECS}

    for test_index in range(min_train_size, len(data)):
        train = data.iloc[:test_index].copy()
        test = data.iloc[test_index]
        row_predictions = {name: _predict_one(name, train, test) for name in MODEL_SPECS}
        # Ensure every candidate is scored on exactly the same target months.
        if any(value is None or not np.isfinite(value) for value in row_predictions.values()):
            continue
        for name, prediction in row_predictions.items():
            actual = float(test["Target_GST"])
            raw_predictions[name].append({
                "Source Month": test["Source_Month"],
                "Forecast Month": test["Target_Month"],
                "Predicted GST (₹ lakh crore)": float(prediction),
                "Actual GST (₹ lakh crore)": actual,
                "Error (₹ lakh crore)": float(prediction - actual),
                "Absolute Error (₹ lakh crore)": float(abs(prediction - actual)),
            })

    results = {name: pd.DataFrame(rows) for name, rows in raw_predictions.items()}
    rows = []
    for name, result in results.items():
        if not result.empty:
            rows.append({
                "Model": name,
                "Family": MODEL_SPECS[name]["family"],
                **_metrics(result["Actual GST (₹ lakh crore)"], result["Predicted GST (₹ lakh crore)"]),
                "Forecasts Evaluated": len(result),
            })
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(["MAE (₹ lakh crore)", "RMSE (₹ lakh crore)"]).reset_index(drop=True)
    return summary, results




def chronological_validation(
    aligned: pd.DataFrame,
    holdout_months: int = 12,
    min_train_size: int = MIN_TRAIN_SIZE,
):
    """Select a model on an earlier validation period and report a later holdout.

    The final ``holdout_months`` are excluded from model selection. The returned
    holdout predictions come from the same expanding-window walk-forward engine,
    so each holdout month is predicted using only observations available before it.
    """
    data = aligned.sort_values("Target_Month").reset_index(drop=True)
    if holdout_months < 1 or len(data) <= min_train_size + holdout_months:
        return pd.DataFrame(), pd.DataFrame(), {}, {}

    selection_data = data.iloc[:-holdout_months].copy()
    validation_summary, _ = walk_forward_comparison(
        selection_data, min_train_size=min_train_size
    )
    _, all_predictions = walk_forward_comparison(
        data, min_train_size=min_train_size
    )

    holdout_predictions = {
        name: frame.tail(holdout_months).reset_index(drop=True)
        for name, frame in all_predictions.items()
        if not frame.empty
    }
    holdout_rows = []
    for name, frame in holdout_predictions.items():
        if len(frame) != holdout_months:
            continue
        holdout_rows.append({
            "Model": name,
            "Family": MODEL_SPECS[name]["family"],
            **_metrics(
                frame["Actual GST (₹ lakh crore)"],
                frame["Predicted GST (₹ lakh crore)"],
            ),
            "Forecasts Evaluated": len(frame),
        })
    holdout_summary = pd.DataFrame(holdout_rows)
    if not holdout_summary.empty:
        holdout_summary = holdout_summary.sort_values(
            ["MAE (₹ lakh crore)", "RMSE (₹ lakh crore)"]
        ).reset_index(drop=True)
    return validation_summary, holdout_summary, all_predictions, holdout_predictions

def training_window_stability(aligned: pd.DataFrame, windows=(12, 18, 24)):
    """Evaluate every model with multiple initial training windows.

    Each window has its own expanding walk-forward test period. Model comparisons
    are fair within a window; metrics across windows are not directly identical
    because the evaluated months differ.
    """
    rows = []
    for window in windows:
        summary, _ = walk_forward_comparison(aligned, min_train_size=int(window))
        if summary.empty:
            continue
        for record in summary.to_dict("records"):
            rows.append({
                "Initial Training Months": int(window),
                **record,
            })
    return pd.DataFrame(rows)

def fit_selected_model_and_forecast(aligned, candidates, work, selected_model, backtest):
    """Fit the selected approach on all eligible history and forecast next month."""
    if candidates.empty or aligned.empty:
        return None
    latest = candidates.sort_values("Source_Month").iloc[-1]
    source_month = pd.Timestamp(latest["Source_Month"])
    forecast_month = pd.Timestamp(latest["Target_Month"])
    spec = MODEL_SPECS[selected_model]

    if spec["kind"] == "last_value":
        prediction, estimator = float(aligned.sort_values("Target_Month")["Target_GST"].iloc[-1]), None
    elif spec["kind"] == "expanding_mean":
        prediction, estimator = float(aligned["Target_GST"].mean()), None
    elif spec["kind"] == "seasonal_naive":
        prior_month = forecast_month - pd.DateOffset(months=12)
        prior = aligned.loc[aligned["Target_Month"] == prior_month, "Target_GST"]
        if prior.empty:
            return None
        prediction, estimator = float(prior.iloc[-1]), None
    else:
        features = spec["features"]
        train_model = aligned.dropna(subset=features)
        if train_model.empty or latest[features].isna().any():
            return None
        estimator = _make_estimator(selected_model)
        estimator.fit(train_model[features], train_model["Target_GST"])
        prediction = float(estimator.predict(latest[features].to_frame().T)[0])

    abs_errors = backtest.get("Absolute Error (₹ lakh crore)", pd.Series(dtype=float))
    error_80 = float(abs_errors.quantile(0.80)) if not abs_errors.empty else np.nan
    return {
        "model_name": selected_model,
        "family": spec["family"],
        "estimator": estimator,
        "source_month": source_month,
        "forecast_month": forecast_month,
        "prediction": prediction,
        "historical_error_80": error_80,
        "lower_band": max(0.0, prediction - error_80) if np.isfinite(error_80) else np.nan,
        "upper_band": prediction + error_80 if np.isfinite(error_80) else np.nan,
        "inputs": {feature: float(latest[feature]) for feature in FEATURES},
        "lag_actual": float(latest["Lag_Actual"]) if pd.notna(latest["Lag_Actual"]) else np.nan,
    }
