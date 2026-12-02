from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from style import load_css
from modules.data_loader import get_sheet_names, load_data
from modules.forecasting import (
    FEATURES,
    TARGET,
    FEATURE_UNIT,
    TARGET_UNIT,
    MIN_TRAIN_SIZE,
    prepare_forecasting_data,
    walk_forward_comparison,
    chronological_validation,
    training_window_stability,
    fit_selected_model_and_forecast,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="India GST Revenue Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
)
load_css()

st.markdown(
    """
    <div class="hero-header">
        <div class="hero-eyebrow">India • Revenue Intelligence</div>
        <div class="hero-title">GST Revenue Forecasting Dashboard</div>
        <div class="hero-subtitle">
            Monthly gross domestic revenue analytics, e-invoice indicators,
            chronological model validation and one-month-ahead forecasting.
        </div>
        <div class="hero-meta">
            INDIA DATASET &nbsp;•&nbsp; WALK-FORWARD VALIDATION &nbsp;•&nbsp; ₹ LAKH CRORE
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Units: Actual_tax = ₹ lakh crore | Outward_tax, Inward_tax and "
    "Difference_tax = ₹ lakh crore"
)
st.divider()


# ============================================================
# LOAD INDIA DATA ONLY
# ============================================================
INDIA_SHEET = "India_10Cr"

@st.cache_data(ttl=300)
def get_cached_sheet_names():
    return get_sheet_names()


@st.cache_data(ttl=300)
def get_cached_data(sheet_name: str):
    return load_data(sheet_name)

try:
    available_sheets = get_cached_sheet_names()
    if INDIA_SHEET not in available_sheets:
        st.error(
            f"The workbook does not contain the required '{INDIA_SHEET}' sheet. "
            f"Available sheets: {', '.join(available_sheets)}"
        )
        st.stop()
    df = get_cached_data(INDIA_SHEET)
except Exception as exc:
    st.error(f"Unable to load the India GST workbook: {exc}")
    st.stop()

st.sidebar.markdown("# 🇮🇳 India GST Analytics")
st.sidebar.caption("Revenue Forecasting & Tax Analytics")
st.sidebar.markdown("---")
st.sidebar.success("India_10Cr dataset loaded")
st.sidebar.caption("Forecast target: next month's Actual_tax")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Dashboard Modules**\n\n"
    "🏠 Overview  \n"
    "📋 Dataset  \n"
    "📈 Analysis  \n"
    "🤖 Prediction"
)
st.sidebar.markdown("---")
st.sidebar.caption("Model selection uses an earlier validation period; the latest 12 months are held out for a separate check.")


# ============================================================
# PREPARE SHARED DATA + QUALITY CHECKS
# ============================================================
work_df, aligned_df, forecast_candidates, missing_months = prepare_forecasting_data(df)
# Use the normalized frame everywhere so a documented legacy placeholder is not
# counted, charted, exported, or used in the model as genuine revenue.
df = work_df.copy()
valid_actual = (
    work_df[["Actual_Month", TARGET]].dropna().sort_values("Actual_Month")
    .rename(columns={"Actual_Month": "Month"}).copy()
)
valid_inputs = work_df[["Month", *FEATURES]].dropna(subset=FEATURES).copy()

expected_columns = ["Month", "Actual_Month", *FEATURES, TARGET]
missing_cell_count = int(work_df[expected_columns].isna().sum().sum())
duplicate_month_count = int(work_df["Month"].duplicated().sum())
formula_check = work_df.dropna(subset=["Outward_tax", "Inward_tax", "Difference_tax"]).copy()
formula_mismatch_count = int(
    (~np.isclose(
        formula_check["Difference_tax"],
        formula_check["Outward_tax"] - formula_check["Inward_tax"],
        rtol=0,
        atol=1e-5,
    )).sum()
)

# ============================================================
# TABS
# ============================================================
tab_overview, tab_dataset, tab_analysis, tab_prediction = st.tabs(
    ["🏠 Overview", "📋 Dataset", "📈 Analysis", "🤖 Prediction"]
)


# ============================================================
# OVERVIEW
# ============================================================
with tab_overview:
    st.subheader("India GST Collection Snapshot")

    if valid_actual.empty:
        st.warning("No valid Actual_tax observations are available.")
    else:
        latest_row = valid_actual.iloc[-1]
        latest_actual = float(latest_row[TARGET])
        previous_actual = (
            float(valid_actual.iloc[-2][TARGET]) if len(valid_actual) > 1 else np.nan
        )
        change_pct = (
            (latest_actual - previous_actual) / abs(previous_actual) * 100
            if pd.notna(previous_actual) and previous_actual != 0
            else np.nan
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Latest Actual Revenue", f"₹{latest_actual:.3f} lakh Cr")
        k2.metric("Latest Actual Month", latest_row["Month"].strftime("%b %Y"))
        k3.metric("Historical Actual Months", f"{len(valid_actual):,}")
        k4.metric(
            "Change vs Previous Actual",
            f"{change_pct:+.2f}%" if np.isfinite(change_pct) else "N/A",
        )

        st.divider()
        total_col, average_col, high_col, low_col = st.columns(4)
        total_col.metric("Total Recorded Revenue", f"₹{valid_actual[TARGET].sum():.2f} lakh Cr")
        average_col.metric("Average Monthly Revenue", f"₹{valid_actual[TARGET].mean():.3f} lakh Cr")
        high_idx = valid_actual[TARGET].idxmax()
        low_idx = valid_actual[TARGET].idxmin()
        high_row = valid_actual.loc[high_idx]
        low_row = valid_actual.loc[low_idx]
        high_col.metric("Highest Month", f"₹{high_row[TARGET]:.3f} lakh Cr")
        low_col.metric("Lowest Month", f"₹{low_row[TARGET]:.3f} lakh Cr")

        trend_fig = px.line(
            valid_actual,
            x="Month",
            y=TARGET,
            markers=True,
            title="Monthly India Gross Domestic Revenue",
        )
        trend_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"),
            hovermode="x unified",
            xaxis_title="Actual Month",
            yaxis_title="Actual Revenue (₹ lakh crore)",
            height=430,
        )
        trend_fig.update_traces(line_width=3, marker_size=7)
        st.plotly_chart(trend_fig, use_container_width=True)

        st.divider()
        left, right = st.columns(2)
        with left:
            st.markdown("### Dataset status")
            st.write(f"**Indicator period:** {df['Month'].min():%B %Y} – {df['Month'].max():%B %Y}")
            st.write("**Actual revenue month:** one month after the indicator month")
            st.write(f"**Rows:** {len(df):,}")
            st.write(f"**Months with complete indicators:** {len(valid_inputs):,}")
            st.write(f"**Aligned training pairs:** {len(aligned_df):,}")
            st.write(f"**Rows awaiting next-month actual:** {len(forecast_candidates):,}")
        with right:
            st.markdown("### Unit guide")
            st.write(f"- `Actual_tax`: **{TARGET_UNIT}**")
            st.write(f"- `Outward_tax`: **{FEATURE_UNIT}**")
            st.write(f"- `Inward_tax`: **{FEATURE_UNIT}**")
            st.write(f"- `Difference_tax`: **{FEATURE_UNIT}**")

        if missing_months:
            missing_text = ", ".join(month.strftime("%b %Y") for month in missing_months)
            st.warning(
                "Missing calendar month(s) detected: " + missing_text + ". "
                "The forecasting engine does not bridge across missing months."
            )
        if formula_mismatch_count:
            st.info(
                f"Data note: {formula_mismatch_count} row(s) have Difference_tax values "
                "that do not equal Outward_tax minus Inward_tax. The source values are "
                "preserved; confirm the business definition before changing them."
            )


# ============================================================
# DATASET
# ============================================================
with tab_dataset:
    st.subheader("India_10Cr — Source Data")
    st.info(
        "The workbook values are displayed without rescaling. Month is the indicator month; "
        "Actual_Month is the following revenue month. Actual_tax is in ₹ lakh crore; "
        "the three e-invoice indicators are in ₹ lakh crore."
    )
    display_df = df.copy()
    display_df["Month"] = pd.to_datetime(display_df["Month"]).dt.strftime("%B %Y")
    display_df["Actual_Month"] = pd.to_datetime(display_df["Actual_Month"]).dt.strftime("%B %Y")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download India Dataset CSV",
        data=csv_data,
        file_name="India_GST_Dataset.csv",
        mime="text/csv",
        key="download_india_dataset",
    )

    st.divider()
    st.subheader("Data Quality Checks")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Missing Cells", f"{missing_cell_count:,}")
    q2.metric("Duplicate Months", f"{duplicate_month_count:,}")
    q3.metric("Missing Calendar Months", f"{len(missing_months):,}")
    q4.metric("Difference Formula Mismatches", f"{formula_mismatch_count:,}")
    st.caption(
        "May 2022 Actual_tax is blank in the current workbook. A narrowly scoped "
        "safeguard also treats a legacy zero for that same reporting month as missing; "
        "other zero values are preserved. November 2026 actual is pending."
    )

    if formula_mismatch_count:
        st.caption(
            "A mismatch is not automatically an error: Difference_tax may have a "
            "different source definition. No values have been recalculated."
        )


# ============================================================
# ANALYSIS
# ============================================================
with tab_analysis:
    st.subheader("India GST Data Analysis")

    actual_col, inputs_col = st.columns(2)
    with actual_col:
        actual_fig = px.histogram(
            valid_actual,
            x=TARGET,
            nbins=12,
            title="Distribution of Actual Gross Domestic Revenue",
        )
        actual_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"),
            xaxis_title="Actual Revenue (₹ lakh crore)",
            yaxis_title="Number of Months",
            height=380,
        )
        st.plotly_chart(actual_fig, use_container_width=True)

    with inputs_col:
        component_df = df[["Month", *FEATURES]].melt(
            id_vars="Month",
            var_name="Tax Indicator",
            value_name="Value",
        )
        component_df["Tax Indicator"] = component_df["Tax Indicator"].replace(
            {
                "Outward_tax": "Outward Tax",
                "Inward_tax": "Inward Tax",
                "Difference_tax": "Difference Tax",
            }
        )
        component_fig = px.line(
            component_df,
            x="Month",
            y="Value",
            color="Tax Indicator",
            markers=True,
            title="Monthly E-Invoice Indicators",
        )
        component_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"),
            hovermode="x unified",
            xaxis_title="Month",
            yaxis_title="Tax Indicator (₹ lakh crore)",
            height=380,
        )
        st.plotly_chart(component_fig, use_container_width=True)

    st.divider()
    st.subheader("Correlation Analysis")
    correlation_df = df[[*FEATURES, TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#111b2e")
    ax.set_facecolor("#111b2e")
    sns.heatmap(
        correlation_df,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=0.7,
        linecolor="#24344b",
        annot_kws={"color": "#f8fafc", "fontsize": 10},
        ax=ax,
        cbar_kws={"shrink": 0.82},
    )
    ax.set_title("Correlation Between India GST Variables", color="#f8fafc", pad=14)
    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Correlation is unitless. It measures linear association, not causation "
        "or out-of-sample forecasting accuracy."
    )

    st.divider()
    st.subheader("Historical Actual Revenue")
    box_fig = px.box(
        valid_actual,
        y=TARGET,
        points="all",
        title="Actual Revenue Distribution",
    )
    box_fig.update_layout(
        template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"),
        yaxis_title="Actual Revenue (₹ lakh crore)",
        height=380,
    )
    st.plotly_chart(box_fig, use_container_width=True)


# ============================================================
# PREDICTION
# ============================================================
with tab_prediction:
    st.subheader("One-Month-Ahead GST Forecasting Engine")
    st.markdown(
        "The model uses Month N e-invoice indicators to predict the Actual_tax "
        "value recorded on that same Excel row, which represents Month N+1 revenue. "
        "Historical performance is measured with an expanding-window "
        "walk-forward backtest: each test month is predicted using only earlier "
        "aligned observations."
    )
    st.caption(
        "Target unit: ₹ lakh crore. Input indicator units: ₹ lakh crore. "
        f"Minimum initial training window: {MIN_TRAIN_SIZE} monthly pairs."
    )

    if len(aligned_df) <= MIN_TRAIN_SIZE:
        st.error(
            f"Only {len(aligned_df)} aligned historical pairs are available. "
            f"At least {MIN_TRAIN_SIZE + 1} are required for the current backtest."
        )
    else:
        (
            summary_df,
            holdout_summary_df,
            results_by_model,
            holdout_results_by_model,
        ) = chronological_validation(aligned_df, holdout_months=12)

        if summary_df.empty or holdout_summary_df.empty:
            st.error(
                "Not enough aligned history to create a separate validation period "
                "and a 12-month chronological holdout."
            )
        else:
            # Select only on the earlier validation period. The latest 12 months
            # remain excluded from model selection and are reported separately.
            selected_model = str(summary_df.iloc[0]["Model"])
            selected_backtest = results_by_model[selected_model]
            selected_holdout = holdout_results_by_model[selected_model]
            forecast_result = fit_selected_model_and_forecast(
                aligned_df,
                forecast_candidates,
                work_df,
                selected_model,
                selected_backtest,
            )

            st.markdown("### 🧪 Model selection — earlier validation period")
            st.caption(
                "Models are ranked only on the earlier chronological validation period. "
                "The latest 12 actual months are excluded from selection and shown below "
                "as a separate holdout check. Indicator-only models use the three e-invoice "
                "indicators; hybrid models also use the latest known actual and target-month seasonality."
            )

            # Backward-compatible family labels: older cached/imported versions
            # of forecasting.py may return Model + metrics but omit the Family column.
            if "Family" not in summary_df.columns:
                def _infer_family(model_name: str) -> str:
                    name = str(model_name).lower()
                    if name.startswith("hybrid"):
                        return "Hybrid"
                    if name.startswith("indicator-only"):
                        return "Indicator-only"
                    if "baseline" in name or "previous actual" in name or "seasonal naïve" in name or "seasonal naive" in name:
                        return "Baseline"
                    return "Other"
                summary_df = summary_df.copy()
                summary_df["Family"] = summary_df["Model"].map(_infer_family)

            family_rows = []
            for family_name in ["Indicator-only", "Hybrid", "Baseline"]:
                family_models = summary_df.loc[summary_df["Family"] == family_name]
                if not family_models.empty:
                    family_winner = family_models.sort_values(
                        ["MAE (₹ lakh crore)", "RMSE (₹ lakh crore)"]
                    ).iloc[0]
                    family_rows.append({
                        "Approach": family_name,
                        "Best model": family_winner["Model"],
                        "MAE (₹ lakh crore)": family_winner["MAE (₹ lakh crore)"],
                        "RMSE (₹ lakh crore)": family_winner["RMSE (₹ lakh crore)"],
                        "Forecasts": family_winner["Forecasts Evaluated"],
                    })
            if family_rows:
                st.markdown("#### Best model within each approach")
                family_display = pd.DataFrame(family_rows)
                family_display["MAE (₹ lakh crore)"] = family_display["MAE (₹ lakh crore)"].map(lambda x: f"{x:.4f}")
                family_display["RMSE (₹ lakh crore)"] = family_display["RMSE (₹ lakh crore)"].map(lambda x: f"{x:.4f}")
                st.dataframe(family_display, use_container_width=True, hide_index=True)

            st.markdown("#### Individual model results")
            summary_display = summary_df.copy()
            for column in ["MAE (₹ lakh crore)", "RMSE (₹ lakh crore)"]:
                summary_display[column] = summary_display[column].map(lambda x: f"{x:.4f}")
            for column in ["WAPE (%)", "MAPE (%)", "R²"]:
                summary_display[column] = summary_display[column].map(
                    lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
                )
            st.dataframe(summary_display, use_container_width=True, hide_index=True)

            st.markdown("### 🔒 Separate latest-12-month holdout check")
            st.caption(
                "These months were not used to choose the selected model. Each month is "
                "predicted using only earlier observations. This is a historical test, "
                "not a guarantee of future accuracy."
            )
            holdout_display = holdout_summary_df.copy()
            for column in ["MAE (₹ lakh crore)", "RMSE (₹ lakh crore)"]:
                holdout_display[column] = holdout_display[column].map(lambda x: f"{x:.4f}")
            for column in ["WAPE (%)", "MAPE (%)", "R²"]:
                holdout_display[column] = holdout_display[column].map(
                    lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
                )
            st.dataframe(holdout_display, use_container_width=True, hide_index=True)
            selected_holdout_row = holdout_summary_df.loc[
                holdout_summary_df["Model"] == selected_model
            ]
            if not selected_holdout_row.empty:
                holdout_mae = float(selected_holdout_row.iloc[0]["MAE (₹ lakh crore)"])
                holdout_wape = float(selected_holdout_row.iloc[0]["WAPE (%)"])
                best_holdout = holdout_summary_df.iloc[0]
                st.info(
                    f"Selected model holdout result: MAE ₹{holdout_mae:.4f} lakh crore "
                    f"and WAPE {holdout_wape:.2f}%. The best holdout result was "
                    f"{best_holdout['Model']} (WAPE {best_holdout['WAPE (%)']:.2f}%)."
                )
                if holdout_wape > float(best_holdout["WAPE (%)"]) * 1.25:
                    st.warning(
                        "MODEL STABILITY WARNING: the model selected on the earlier "
                        "validation period performed materially worse on the latest "
                        "12-month holdout than the strongest alternative. Treat the "
                        "current forecast as experimental, not an operational estimate. "
                        "Do not describe the model as consistently accurate."
                    )

            best = summary_df.iloc[0]
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Selected Model", selected_model)
            b2.metric("Validation MAE", f"₹{best['MAE (₹ lakh crore)']:.4f} lakh Cr")
            b3.metric("Validation RMSE", f"₹{best['RMSE (₹ lakh crore)']:.4f} lakh Cr")
            b4.metric("Forecasts Evaluated", f"{int(best['Forecasts Evaluated']):,}")
            if len(summary_df) > 1:
                runner_up = summary_df.iloc[1]
                mae_lead = float(runner_up["MAE (₹ lakh crore)"] - best["MAE (₹ lakh crore)"])
                st.caption(
                    f"Selected by lowest validation MAE. Lead over the next model: ₹{mae_lead:.4f} lakh crore. "
                    "A small lead should not be interpreted as a decisive performance difference."
                )

            st.divider()
            st.markdown("### 📈 Selected Model — Historical Actual vs Predicted")
            plot_df = selected_backtest[[
                "Forecast Month",
                "Actual GST (₹ lakh crore)",
                "Predicted GST (₹ lakh crore)",
            ]].melt(
                id_vars="Forecast Month",
                var_name="Series",
                value_name="Revenue (₹ lakh crore)",
            )
            backtest_fig = px.line(
                plot_df,
                x="Forecast Month",
                y="Revenue (₹ lakh crore)",
                color="Series",
                markers=True,
                title=f"{selected_model} — Walk-Forward Backtest",
            )
            backtest_fig.update_layout(
                template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"),
                hovermode="x unified",
                xaxis_title="Forecast Month",
                yaxis_title="Revenue (₹ lakh crore)",
                height=430,
            )
            st.plotly_chart(backtest_fig, use_container_width=True)

            # Compare the selected model with the strongest indicator-only model
            # and the simple previous-actual baseline on the same test months.
            indicator_rows = summary_df.loc[summary_df["Family"] == "Indicator-only"]
            comparison_names = [selected_model, "Previous actual (baseline)"]
            if not indicator_rows.empty:
                comparison_names.append(str(indicator_rows.iloc[0]["Model"]))
            comparison_names = list(dict.fromkeys(
                name for name in comparison_names if name in results_by_model
            ))
            comparison_frames = []
            for model_name in comparison_names:
                model_frame = results_by_model[model_name][[
                    "Forecast Month", "Actual GST (₹ lakh crore)", "Predicted GST (₹ lakh crore)"
                ]].copy()
                model_frame = model_frame.rename(
                    columns={"Predicted GST (₹ lakh crore)": model_name}
                )
                comparison_frames.append(model_frame.drop(columns=["Actual GST (₹ lakh crore)"]))
            if comparison_frames:
                comparison_wide = comparison_frames[0]
                for frame in comparison_frames[1:]:
                    comparison_wide = comparison_wide.merge(
                        frame, on="Forecast Month", how="inner"
                    )
                actual_series = selected_backtest[[
                    "Forecast Month", "Actual GST (₹ lakh crore)"
                ]].rename(columns={"Actual GST (₹ lakh crore)": "Actual revenue"})
                comparison_wide = comparison_wide.merge(
                    actual_series, on="Forecast Month", how="inner"
                )
                comparison_long = comparison_wide.melt(
                    id_vars="Forecast Month",
                    var_name="Series",
                    value_name="Revenue (₹ lakh crore)",
                )
                comparison_fig = px.line(
                    comparison_long,
                    x="Forecast Month",
                    y="Revenue (₹ lakh crore)",
                    color="Series",
                    markers=True,
                    title="Forecast comparison — common walk-forward months",
                )
                comparison_fig.update_layout(
                    template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"), hovermode="x unified",
                    xaxis_title="Actual revenue month",
                    yaxis_title="Revenue (₹ lakh crore)", height=430,
                )
                st.plotly_chart(comparison_fig, use_container_width=True)

            st.markdown("### Residual analysis — selected model")
            residual_df = selected_backtest[[
                "Forecast Month", "Error (₹ lakh crore)", "Absolute Error (₹ lakh crore)"
            ]].copy()
            residual_df["Forecast Month"] = pd.to_datetime(residual_df["Forecast Month"])
            residual_fig = px.bar(
                residual_df, x="Forecast Month", y="Error (₹ lakh crore)",
                title="Monthly forecast error (prediction − actual)",
            )
            residual_fig.add_hline(y=0, line_dash="dash", line_color="white")
            residual_fig.update_layout(
                template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"), xaxis_title="Actual revenue month",
                yaxis_title="Error (₹ lakh crore)", height=350,
            )
            st.plotly_chart(residual_fig, use_container_width=True)
            residual_hist = px.histogram(
                residual_df, x="Error (₹ lakh crore)", nbins=12,
                title="Distribution of forecast errors",
            )
            residual_hist.update_layout(
                template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#DCE6F2"), xaxis_title="Error (₹ lakh crore)",
                yaxis_title="Number of months", height=320,
            )
            st.plotly_chart(residual_hist, use_container_width=True)

            st.markdown("### Training-window stability")
            st.caption(
                "Each row is evaluated on its own later test period. Compare models "
                "within the same initial training window; metrics across windows use "
                "different forecast months and should not be treated as a like-for-like "
                "ranking across windows."
            )
            stability_df = training_window_stability(aligned_df, windows=(12, 18, 24))
            if stability_df.empty:
                st.info("Not enough aligned observations to calculate all training-window checks.")
            else:
                stability_display = stability_df[[
                    "Initial Training Months", "Model", "MAE (₹ lakh crore)",
                    "RMSE (₹ lakh crore)", "Forecasts Evaluated"
                ]].copy()
                stability_display["MAE (₹ lakh crore)"] = stability_display["MAE (₹ lakh crore)"].map(lambda x: f"{x:.4f}")
                stability_display["RMSE (₹ lakh crore)"] = stability_display["RMSE (₹ lakh crore)"].map(lambda x: f"{x:.4f}")
                st.dataframe(stability_display, use_container_width=True, hide_index=True)
                stability_winners = (
                    stability_df.sort_values(["Initial Training Months", "MAE (₹ lakh crore)", "RMSE (₹ lakh crore)"])
                    .groupby("Initial Training Months", as_index=False)
                    .first()
                )
                winner_names = stability_winners["Model"].tolist()
                if len(set(winner_names)) > 1:
                    winner_text = "; ".join(
                        f"{int(row['Initial Training Months'])} months: {row['Model']}"
                        for _, row in stability_winners.iterrows()
                    )
                    st.info(
                        "Model choice is sensitive to the initial training window. "
                        + winner_text
                        + ". Keep the selected model provisional and monitor new actuals."
                    )
                stability_csv = stability_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download training-window stability CSV",
                    data=stability_csv,
                    file_name="India_GST_Training_Window_Stability.csv",
                    mime="text/csv",
                    key="download_india_stability",
                )

            # Export predictions for every model, not only the selected winner.
            all_predictions = []
            for model_name, model_frame in results_by_model.items():
                if not model_frame.empty:
                    exported = model_frame.copy()
                    exported.insert(0, "Model", model_name)
                    all_predictions.append(exported)
            if all_predictions:
                all_predictions_df = pd.concat(all_predictions, ignore_index=True)
                st.download_button(
                    "📥 Download all-model walk-forward predictions CSV",
                    data=all_predictions_df.to_csv(index=False).encode("utf-8"),
                    file_name="India_GST_All_Model_Backtest_Predictions.csv",
                    mime="text/csv",
                    key="download_india_all_model_backtest",
                )

            error_display = selected_backtest.copy()
            for column in ["Source Month", "Forecast Month"]:
                error_display[column] = pd.to_datetime(error_display[column]).dt.strftime("%b %Y")
            error_display = error_display.rename(
                columns={
                    "Predicted GST (₹ lakh crore)": "Predicted (₹ lakh crore)",
                    "Actual GST (₹ lakh crore)": "Actual (₹ lakh crore)",
                    "Error (₹ lakh crore)": "Error (₹ lakh crore)",
                    "Absolute Error (₹ lakh crore)": "Absolute Error (₹ lakh crore)",
                }
            )
            st.markdown("### Month-by-Month Backtest Results")
            st.dataframe(error_display, use_container_width=True, hide_index=True)

            st.download_button(
                "📥 Download Walk-Forward Backtest CSV",
                data=selected_backtest.to_csv(index=False).encode("utf-8"),
                file_name="India_GST_Walk_Forward_Backtest.csv",
                mime="text/csv",
                key="download_india_backtest",
            )

            st.divider()
            st.markdown("### 🔮 Latest Available Forecast")
            if forecast_result is None:
                st.warning(
                    "No forecast can be generated. Add a complete latest-month "
                    "set of e-invoice indicators and leave the following month's "
                    "Actual_tax blank. For a seasonal-naïve winner, the same month "
                    "from the previous year must also have an actual value."
                )
            else:
                forecast_month = forecast_result["forecast_month"]
                source_month = forecast_result["source_month"]
                prediction = forecast_result["prediction"]

                st.markdown(f"## {forecast_month:%B %Y}")
                st.caption(
                    f"Forecast generated from {source_month:%B %Y} e-invoice indicators."
                )

                f1, f2, f3 = st.columns(3)
                f1.metric("Predicted Gross Domestic Revenue", f"₹{prediction:.4f} lakh Cr")
                f2.metric("Source Indicator Month", source_month.strftime("%B %Y"))
                f3.metric("Selected Approach", selected_model)

                if np.isfinite(forecast_result["historical_error_80"]):
                    st.info(
                        "Indicative historical error band (not a formal confidence interval): "
                        f"₹{forecast_result['lower_band']:.4f} lakh Cr to "
                        f"₹{forecast_result['upper_band']:.4f} lakh Cr. This uses the "
                        "80th percentile of absolute walk-forward errors."
                    )

                st.markdown(f"#### Forecast indicators at the {source_month:%B %Y} origin")
                input_cols = st.columns(4)
                for index, feature in enumerate(FEATURES):
                    input_cols[index].metric(
                        feature.replace("_", " "),
                        f"₹{forecast_result['inputs'][feature]:.5f} lakh crore",
                    )
                lag_label = (
                    "Latest known actual (used by hybrid)"
                    if forecast_result["family"] == "Hybrid"
                    else "Latest known actual (context only)"
                )
                input_cols[3].metric(
                    lag_label,
                    f"₹{forecast_result['lag_actual']:.4f} lakh Cr"
                    if np.isfinite(forecast_result["lag_actual"]) else "Not available",
                )

                forecast_export = pd.DataFrame(
                    [
                        {
                            "Source E-Invoice Month": source_month.strftime("%B %Y"),
                            "Forecast Month": forecast_month.strftime("%B %Y"),
                            "Outward Tax (₹ lakh crore)": forecast_result["inputs"]["Outward_tax"],
                            "Inward Tax (₹ lakh crore)": forecast_result["inputs"]["Inward_tax"],
                            "Difference Tax (₹ lakh crore)": forecast_result["inputs"]["Difference_tax"],
                            "Latest Known Actual at Origin (₹ lakh crore)": forecast_result["lag_actual"],
                            "Lagged Actual Used by Model": forecast_result["family"] == "Hybrid",
                            "Predicted Actual Tax (₹ lakh crore)": prediction,
                            "Model Family": forecast_result["family"],
                            "Model": selected_model,
                        }
                    ]
                )
                st.download_button(
                    "📥 Download Current India Forecast CSV",
                    data=forecast_export.to_csv(index=False).encode("utf-8"),
                    file_name="India_GST_Current_Forecast.csv",
                    mime="text/csv",
                    key="download_india_current_forecast",
                )

                if prediction < 0:
                    st.warning(
                        "The selected model produced a negative revenue forecast. "
                        "Do not use it as an operational estimate; review the data "
                        "and model assumptions first."
                    )

            st.divider()
            with st.expander("How the forecasting engine works"):
                st.markdown(
                    "1. **Calendar alignment:** Month N indicators are paired with Actual_tax "
                    "on the same Excel row; Actual_Month explicitly identifies Month N+1.\n"
                    "2. **Chronological backtesting:** the model is repeatedly trained "
                    "on earlier months and tested on the next month.\n"
                    "3. **Indicator-only track:** Linear Regression and Ridge use only "
                    "Outward, Inward and Difference tax indicators.\n"
                    "4. **Hybrid track:** the same indicators are combined with the latest "
                    "actual revenue known at the forecast origin and target-month seasonality.\n"
                    "5. **Benchmarks:** previous actual and same month last year are included. "
                    "All approaches use identical eligible test months.\n"
                    "6. **Model selection:** lowest MAE on the earlier validation period wins; "
                    "RMSE breaks ties. The latest 12 months are held out and reported separately. "
                    "MAPE and WAPE are secondary diagnostics.\n"
                    "7. **Holdout interpretation:** if the selected model degrades materially "
                    "against alternatives on the latest 12 months, the dashboard flags the "
                    "forecast as experimental.\n"
                    "8. **Final forecast:** the selected approach is refit using all "
                    "available aligned historical pairs."
                )


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "India GST Revenue Forecasting Dashboard • Chronological Model Validation • 2026"
)
