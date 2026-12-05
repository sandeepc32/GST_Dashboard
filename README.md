# 🇮🇳 India GST Revenue Forecasting Dashboard

An interactive Streamlit dashboard for exploring Indian GST revenue trends, analysing e-invoice indicators, comparing forecasting models, and generating experimental one-month-ahead revenue forecasts.

**Built with:** Python · Pandas · NumPy · Scikit-learn · Streamlit · Plotly · Excel

<!-- Add your deployed Streamlit URL here -->
**Live Demo:** [Open Dashboard]((https://india-gst-dashboard.streamlit.app/))

**Repository:** [GitHub – GST_Dashboard](https://github.com/sandeepc32/GST_Dashboard)

---

## 📊 Dashboard Preview

<!-- Add screenshots to assets/dashboard/ and update these paths -->
| Overview | Prediction |
|---|---|
| ![Dashboard Overview](assets/dashboard/overview.png) | ![Forecasting Dashboard](assets/dashboard/prediction.png) |

---

## 🎯 Project Overview

This project explores how historical GST revenue data and e-invoice indicators can support revenue analysis and experimental forecasting.

The dashboard is designed to make historical trends, model comparisons, validation performance, and forecast limitations accessible through an interactive interface.

### Dashboard modules

- **Overview:** Revenue KPIs and high-level trends.
- **Dataset:** Historical dataset exploration and inspection.
- **Analysis:** Revenue patterns, indicator relationships, and historical analysis.
- **Prediction:** One-month-ahead forecasting, model comparisons, and validation results.

---

## 🧮 Data Convention

The project uses the `India_10Cr` worksheet.

| Column | Meaning | Unit |
|---|---|---|
| `Month` | E-invoice indicator month | Month |
| `Actual_Month` | Revenue month represented by `Actual_tax` | Month |
| `Actual_tax` | Gross Domestic Revenue | ₹ lakh crore |
| `Outward_tax` | Outward e-invoice indicator | ₹ lakh crore |
| `Inward_tax` | Inward e-invoice indicator | ₹ lakh crore |
| `Difference_tax` | Source-provided difference indicator | ₹ lakh crore |

**Temporal alignment:** `Actual_Month` must equal `Month + 1`. The indicators for a given month are aligned with the following month's actual revenue.

Source indicator values are preserved. `Difference_tax` is not recalculated because the supplied source contains rows where it does not exactly equal Outward minus Inward.

---

## 🤖 Forecasting Methodology

The forecasting engine compares seven approaches:

| Approach | Models |
|---|---|
| Indicator-only | Linear Regression, Ridge Regression |
| Hybrid | Linear Regression, Ridge Regression |
| Baselines | Previous actual, Seasonal Naïve (12-month), Expanding Historical Mean |

All models are evaluated using expanding-window, one-step-ahead chronological walk-forward validation.

- Initial training window: 12 monthly pairs.
- Earlier validation: 29 forecasts per model.
- Separate recent holdout: 12 forecasts per model.
- Model selection: Lowest MAE on the earlier validation period; RMSE breaks ties.

The hybrid approach uses only revenue already available at the forecast origin, together with the e-invoice indicators and target-month seasonality.

---

## 📈 Model Validation Results

### Earlier validation period

| Model | MAE (₹ lakh crore) | WAPE |
|---|---:|---:|
| Indicator-only Ridge | 0.0998 | 7.34% |
| Indicator-only Linear | 0.1152 | 8.47% |
| Hybrid Ridge | 0.1172 | 8.63% |
| Previous Actual | 0.1176 | 8.65% |
| Hybrid Linear | 0.1314 | 9.67% |
| Seasonal Naïve | 0.1385 | 10.19% |
| Expanding Historical Mean | 0.1557 | 11.45% |

### Separate latest-12-month holdout

| Model | MAE (₹ lakh crore) | WAPE |
|---|---:|---:|
| Seasonal Naïve | 0.0821 | 5.75% |
| Hybrid Ridge | 0.1214 | 8.51% |
| Hybrid Linear | 0.1241 | 8.69% |
| Expanding Historical Mean | 0.1458 | 10.21% |
| Indicator-only Ridge | 0.1601 | 11.22% |
| Previous Actual | 0.1618 | 11.33% |
| Indicator-only Linear | 0.1806 | 12.65% |

### Interpretation

Indicator-only Ridge was selected on the earlier validation period. However, Seasonal Naïve performed better on the separate recent holdout.

This highlights model instability and the importance of comparing machine-learning forecasts against simple baselines. The selected regression model should not be assumed to be consistently superior.

---

## ⚠️ Forecast Disclaimer

This dashboard is an independent analytical project. Its numerical forecasts are experimental, model-generated estimates based on the available historical data.

They are **not official GST projections**, and should not be used as authoritative revenue estimates. Historical validation metrics do not guarantee future accuracy.

The dataset is relatively small, so forecasts and model rankings may change as new monthly observations become available.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Dashboard:** Streamlit
- **Visualisation:** Plotly
- **Data source format:** Excel

---

## 🚀 Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/sandeepc32/GST_Dashboard.git
   cd GST_Dashboard
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Ensure the input workbook is available at `data/gst_input.xlsx`.

5. Launch the dashboard:

   ```bash
   streamlit run app.py
   ```

The workbook loader also supports the `GST_EXCEL_FILE` environment variable as a custom file-path override.

---

## 📁 Project Structure

```text
GST_Dashboard/
├── assets/
├── components/
├── data/
├── tests/
├── app.py
├── sidebar.py
├── style.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## 👨‍💻 Author

**Sandeep**

[GitHub Profile](https://github.com/sandeepc32)

---

If you find this project interesting, feel free to explore the repository and share your feedback.
