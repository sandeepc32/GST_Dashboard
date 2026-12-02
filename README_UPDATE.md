# Historical modelling update — superseded by README.md

> Historical snapshot retained for development history. Its model metrics and forecast describe an earlier workbook/model run; use the root `README.md` and live dashboard for current results.

## What this update changed

- Keeps the dashboard India-only (`India_10Cr`).
- Preserves the workbook's reporting convention: `Month` is the e-invoice indicator month and the same row's `Actual_tax` belongs to `Actual_Month = Month + 1`.
- Preserves raw values and units: `Actual_tax` is ₹ lakh crore; the three e-invoice indicators are ₹ lakh crore.
- Compares two model tracks:
  - **Indicator-only:** Linear Regression and Ridge Regression using Outward, Inward and Difference tax.
  - **Hybrid:** Linear Regression and Ridge Regression using those indicators plus the latest actual revenue known at the forecast origin and target-month seasonality.
- Keeps previous-actual and seasonal-naïve baselines.
- Uses expanding-window one-step-ahead walk-forward validation. All candidate models are evaluated on the same eligible forecast months.
- Selects the winner by lowest MAE; RMSE breaks ties. MAPE and WAPE are secondary diagnostics.
- Keeps the existing dark dashboard styling by retaining your existing root-level `style.py`.

## Important leakage rule

For a forecast from October 2026 indicators to November 2026 revenue, the hybrid model may use October 2026 actual revenue (₹1.59044 lakh crore), because it is already known at the October forecast origin. It must not use November actual revenue. The code derives this lag from `Actual_Month` and the already-known actual values.

## Files in this package

- `app.py` — updated dashboard with an approach-level comparison table.
- `modules/forecasting.py` — forecasting, lag construction, walk-forward evaluation and forecast generation.
- `modules/data_loader.py` — workbook path resolver and Excel loader.
- `modules/__init__.py` — package marker.
- `data/gst_input.xlsx` — current corrected workbook, unchanged by this modelling update.
- `requirements.txt` — dependencies.

## Install

1. Back up your existing project.
2. Copy/merge the package contents into the existing `GST_Dashboard` project folder.
3. Keep your existing `style.py` in the project root; this package intentionally does not replace it.
4. Ensure the workbook is at `data/gst_input.xlsx`.
5. Install/update dependencies:

```bash
pip install -r requirements.txt
```

6. Run:

```bash
streamlit run app.py
```

The loader also supports `GST_EXCEL_FILE` as an environment-variable override.

## Current backtest on the supplied India workbook

- 54 historical aligned indicator-to-next-month target pairs.
- 12 initial observations in each expanding training window.
- 42 common one-step-ahead forecast months for every compared model.

| Model | Family | MAE (₹ lakh crore) | RMSE (₹ lakh crore) | MAPE |
|---|---|---:|---:|---:|
| Hybrid — Ridge Regression | Hybrid | 0.1172 | 0.1648 | 8.12% |
| Hybrid — Linear Regression | Hybrid | 0.1302 | 0.1752 | 9.16% |
| Previous actual | Baseline | 0.1356 | 0.1922 | 9.49% |
| Seasonal naïve | Baseline | 0.1550 | 0.2675 | 11.14% |
| Indicator-only — Ridge Regression | Indicator-only | 0.1686 | 0.2297 | 11.84% |
| Indicator-only — Linear Regression | Indicator-only | 0.2201 | 0.2589 | 15.86% |

On this backtest, Hybrid Ridge has about 13.6% lower MAE than the previous-actual baseline. This is encouraging but not proof of future performance: the dataset is relatively small, and results can change as new months are added. The dashboard therefore continues to show the full comparison rather than treating this winner as permanently best.

## Current forecast from the supplied workbook

- Source indicator month: October 2026
- Forecast target month: November 2026
- Latest known actual revenue at forecast origin: ₹1.59044 lakh crore
- Selected approach on current walk-forward MAE: Hybrid — Ridge Regression
- Forecast: approximately ₹1.4860 lakh crore
- Empirical 80th-percentile absolute-error band: approximately ₹1.3145–₹1.6575 lakh crore (not a formal confidence interval)

Do not present this point forecast or empirical error band as an official GST projection.
