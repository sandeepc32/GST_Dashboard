# India GST Revenue Forecasting Dashboard

India-only Streamlit dashboard for one-month-ahead Gross Domestic Revenue forecasting.

## Data convention and units

The dashboard uses the `India_10Cr` sheet.

- `Month`: month of the e-invoice indicators.
- `Actual_Month`: revenue month represented by `Actual_tax`; it must equal `Month + 1`.
- `Actual_tax`: Gross Domestic Revenue Amount, ₹ lakh crore.
- `Outward_tax`, `Inward_tax`, `Difference_tax`: e-invoice indicators, ₹ lakh crore.

The workbook preserves source indicator values. `Difference_tax` is not recalculated from Outward minus Inward because the supplied India source contains rows where the values do not match exactly; its source definition should be confirmed before changing it.

## Missing-value handling

The current workbook has a blank `Actual_tax` for May 2022. A narrowly scoped compatibility safeguard also treats a legacy zero for that same reporting month as missing; other zero values are not automatically changed.

## Forecasting approach

The engine compares seven approaches:

- **Indicator-only:** Linear Regression and Ridge Regression using the three e-invoice indicators.
- **Hybrid:** Linear Regression and Ridge Regression using those indicators, the latest actual revenue known at forecast time, and target-month seasonality.
- **Baselines:** previous actual, seasonal naïve (12-month), and expanding historical mean.

Each candidate is evaluated with expanding-window, one-step-ahead walk-forward predictions. The initial training window is 12 monthly pairs. Model selection is performed on an earlier chronological validation period; the latest 12 actual months are excluded from selection and reported as a separate holdout check. This reduces the risk of selecting and reporting a model on the exact same test period.

The hybrid model only uses revenue already known at the forecast origin. For example, the October 2026 actual (₹1.59044 lakh crore) is available when forecasting November 2026 from October indicators. November actual revenue is never used as an input.

## Validation results on the supplied workbook

Dataset audit:

- 55 workbook rows.
- 53 aligned historical target pairs after excluding the documented May 2022 placeholder.
- 1 current forecast candidate: October 2026 indicators for November 2026 revenue.
- No missing calendar months or duplicate indicator months.
- 29 one-step-ahead validation predictions per model.
- 12 most-recent holdout predictions per model (November 2025–October 2026).

### Earlier validation period (29 forecasts)

| Model | MAE (₹ lakh crore) | WAPE |
|---|---:|---:|
| Indicator-only — Ridge Regression | 0.0998 | 7.34% |
| Indicator-only — Linear Regression | 0.1152 | 8.47% |
| Hybrid — Ridge Regression | 0.1172 | 8.63% |
| Previous actual | 0.1176 | 8.65% |
| Hybrid — Linear Regression | 0.1314 | 9.67% |
| Seasonal naïve (12-month) | 0.1385 | 10.19% |
| Expanding historical mean | 0.1557 | 11.45% |

Indicator-only Ridge is selected using this earlier validation period.

### Separate latest-12-month holdout (12 forecasts)

| Model | MAE (₹ lakh crore) | WAPE |
|---|---:|---:|
| Seasonal naïve (12-month) | 0.0821 | 5.75% |
| Hybrid — Ridge Regression | 0.1214 | 8.51% |
| Hybrid — Linear Regression | 0.1241 | 8.69% |
| Expanding historical mean | 0.1458 | 10.21% |
| Indicator-only — Ridge Regression | 0.1601 | 11.22% |
| Previous actual | 0.1618 | 11.33% |
| Indicator-only — Linear Regression | 0.1806 | 12.65% |

### Interpretation and limitation

The earlier validation period selects Indicator-only Ridge, but the separate latest-12-month holdout shows that the seasonal-naïve baseline performed better. This is evidence of model instability and means the selected regression model should **not** be presented as consistently accurate or used as an operational GST estimate without further validation. The dashboard displays this warning when the selected model materially underperforms the best holdout alternative.

This is a small monthly dataset. Backtest metrics are historical estimates, not guarantees of future accuracy. New actual values should be added as they become available, and forecasts should be monitored against simple baselines.

### Current forecast candidate

- Source indicator month: October 2026
- Forecast month: November 2026
- Selected model from earlier validation: Indicator-only Ridge Regression
- Forecast: approximately **₹1.5381 lakh crore**
- Empirical historical error band: approximately **₹1.3874–₹1.6888 lakh crore**
- October 2026 actual source: [GST Gross and Net Collections report (published November 2026)](https://tutorial.gst.gov.in/downloads/news/gst_revenue_report_final_for_publishing_oct_2026.pdf). The report's ₹1,59,044 crore is represented as 1.59044 lakh crore in the workbook.

The error band is based on historical absolute errors. It is not a formal statistical prediction interval or an official GST projection. Because the selected regression model underperformed the seasonal-naïve baseline in the recent holdout, this forecast must be treated as experimental.

## Install and run

1. Ensure `data/gst_input.xlsx` is present.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the dashboard:

   ```bash
   streamlit run app.py
   ```

The workbook loader also supports the `GST_EXCEL_FILE` environment variable as an override.

## Project structure

## 📊 Application Modules

| Module | Description |
|---|---|
| Overview | GST revenue dashboard overview |
| Dataset | Excel dataset exploration |
| Analysis | Historical revenue analysis |
| Prediction | Machine Learning-based forecasting |

## 🎯 Project Objective

The objective of this project is to explore how historical GST collection data and machine learning techniques can support revenue analysis and forecasting.

It demonstrates the practical application of Python, data analytics, machine learning, and interactive dashboard development.

## ⚠️ Disclaimer

This project is developed for academic and analytical purposes. Forecasts are model-generated estimates based on the available input data and should not be interpreted as official GST revenue projections.

## 👨‍💻 Author

**Sandeep**

GitHub: [@sandeepc32](https://github.com/sandeepc32)

---

⭐ If you find this project interesting, consider giving the repository a star!
