"""Streamlit application for household electricity usage analysis and slab bill simulation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from energy_engine import (
    ESTIMATED_KWH_PER_AC_HOUR,
    MONTHLY_FIXED_CHARGE,
    REQUIRED_COLUMNS,
    SLAB_TARIFF_TABLE,
    apply_what_if_parameters,
    call_groq_pattern_and_tips,
    call_groq_what_if_parameters,
    compute_usage_analytics,
    validate_and_load_dataframe,
)

load_dotenv()

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "energy_usage.csv"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def resolve_groq_credentials() -> tuple[str | None, str]:
    """Load GROQ_API_KEY and optional GROQ_MODEL from Streamlit secrets or environment variables."""
    api_key: str | None = None
    model_name: str = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    try:
        if "GROQ_API_KEY" in st.secrets:
            secret_val = str(st.secrets["GROQ_API_KEY"]).strip()
            if secret_val and secret_val != "your_groq_api_key_here":
                api_key = secret_val
        if "GROQ_MODEL" in st.secrets:
            secret_model = str(st.secrets["GROQ_MODEL"]).strip()
            if secret_model:
                model_name = secret_model
    except Exception:
        pass

    if not api_key:
        env_val = os.getenv("GROQ_API_KEY", "").strip()
        if env_val and env_val != "your_groq_api_key_here":
            api_key = env_val

    return api_key, model_name


def render_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .bill-card {
            background: #0f172a;
            color: #f8fafc;
            padding: 1.25rem 1.4rem;
            border-radius: 10px;
            border: 1px solid #334155;
            margin-bottom: 1rem;
        }
        .bill-card h3 {
            margin: 0 0 0.3rem 0;
            font-size: 0.92rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: #94a3b8;
            font-weight: 600;
        }
        .bill-card .big-amount {
            font-size: 1.95rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0.15rem 0;
        }
        .bill-card .sub-note {
            font-size: 0.84rem;
            color: #cbd5e1;
            margin-top: 0.35rem;
            line-height: 1.45;
        }
        .savings-card {
            background: #064e3b;
            color: #ecfdf5;
            padding: 1.25rem 1.4rem;
            border-radius: 10px;
            border: 1px solid #059669;
            margin-bottom: 1rem;
        }
        .savings-card h3 {
            margin: 0 0 0.3rem 0;
            font-size: 0.92rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: #a7f3d0;
            font-weight: 600;
        }
        .savings-card .big-amount {
            font-size: 1.95rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0.15rem 0;
        }
        .tip-box {
            background-color: rgba(15, 23, 42, 0.04);
            border-left: 3px solid #2563eb;
            padding: 0.8rem 1rem;
            border-radius: 4px;
            margin-bottom: 0.7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_usage_trend_chart(daily_df: pd.DataFrame, peak_threshold: float) -> alt.Chart:
    """Create interactive daily kWh trend chart highlighting peak and zero-usage days."""
    plot_df = daily_df.copy()
    plot_df["Status"] = plot_df["is_peak"].map({True: "Peak Day (Top 10%)", False: "Normal Day"})
    plot_df.loc[plot_df["kwh_used"] == 0, "Status"] = "Zero-Usage Day (0 kWh)"

    base_line = (
        alt.Chart(plot_df)
        .mark_line(color="#2563eb", strokeWidth=2)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("kwh_used:Q", title="Daily Usage (kWh)"),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("day_name:N", title="Day"),
                alt.Tooltip("kwh_used:Q", title="Usage (kWh)", format=".2f"),
                alt.Tooltip("ac_hours:Q", title="AC Runtime (hrs)", format=".1f"),
                alt.Tooltip("avg_temp_c:Q", title="Outdoor Temp (C)", format=".1f"),
                alt.Tooltip("occupants:Q", title="Occupants"),
                alt.Tooltip("Status:N", title="Category"),
            ],
        )
    )

    points = (
        alt.Chart(plot_df)
        .mark_circle()
        .encode(
            x="date:T",
            y="kwh_used:Q",
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Normal Day", "Peak Day (Top 10%)", "Zero-Usage Day (0 kWh)"],
                    range=["#3b82f6", "#dc2626", "#f59e0b"],
                ),
                legend=alt.Legend(orient="top", title="Day Classification"),
            ),
            size=alt.condition(
                alt.datum.is_peak,
                alt.value(130),
                alt.value(42),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("day_name:N", title="Day"),
                alt.Tooltip("kwh_used:Q", title="Usage (kWh)", format=".2f"),
                alt.Tooltip("ac_hours:Q", title="AC Runtime (hrs)", format=".1f"),
                alt.Tooltip("avg_temp_c:Q", title="Outdoor Temp (C)", format=".1f"),
                alt.Tooltip("occupants:Q", title="Occupants"),
                alt.Tooltip("Status:N", title="Category"),
            ],
        )
    )

    threshold_rule = (
        alt.Chart(pd.DataFrame({"threshold": [peak_threshold]}))
        .mark_rule(color="#dc2626", strokeDash=[6, 4], strokeWidth=1.4)
        .encode(y="threshold:Q")
    )

    return (base_line + points + threshold_rule).properties(height=365).interactive()


def main() -> None:
    st.set_page_config(
        page_title="Household Energy Usage Advisor",
        layout="wide",
    )
    render_custom_styles()

    api_key, model_name = resolve_groq_credentials()

    st.title("Household Energy Usage Advisor")
    st.caption(
        "Analyze daily meter readings, review monthly slab tariff estimates, and simulate bill savings from habit changes."
    )

    st.info(
        "**Tariff & Privacy Notice:** Bill estimates use a sample progressive domestic tariff for simulation purposes "
        "(not an official utility rate). All bill amounts are calculated in Python. Do not upload personal or confidential customer records."
    )

    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader(
            "Upload daily usage CSV (`energy_usage.csv`)",
            type=["csv"],
            help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
        )
        use_sample = st.checkbox(
            "Use built-in sample dataset (122 days)",
            value=(uploaded_file is None),
            disabled=(uploaded_file is not None),
        )

        if SAMPLE_CSV_PATH.exists():
            st.download_button(
                label="Download sample CSV",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="energy_usage.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.subheader("Groq API Configuration")
        if api_key:
            st.success(f"Connected (`{model_name}`)")
        else:
            st.warning(
                "`GROQ_API_KEY` not configured in `st.secrets` or `.env`. "
                "Pandas usage tables, charts, and manual bill simulations remain available."
            )

        st.divider()
        st.subheader("Sample Slab Tariff")
        tariff_display_df = pd.DataFrame(
            [
                {
                    "Monthly Tier": t["slab"],
                    "Rate": f"Rs. {float(t['rate']):.2f}/kWh",  # type: ignore[arg-type]
                }
                for t in SLAB_TARIFF_TABLE
            ]
        )
        st.table(tariff_display_df)
        st.caption(
            f"Fixed charge: Rs. {MONTHLY_FIXED_CHARGE:.2f}/month. "
            f"AC load factor: {ESTIMATED_KWH_PER_AC_HOUR} kWh/hr. Illustrative sample rate."
        )

    raw_df: pd.DataFrame | None = None
    source_label = ""

    if uploaded_file is not None:
        source_label = f"Uploaded file ({uploaded_file.name})"
        try:
            if uploaded_file.size == 0:
                st.error("The uploaded file is empty (0 bytes). Please select a valid CSV file.")
                st.stop()
            raw_df = pd.read_csv(uploaded_file)
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV contains no readable columns or rows.")
            st.stop()
        except Exception as exc:
            st.error(f"Failed to parse CSV file: {exc}")
            st.stop()
    elif use_sample:
        if not SAMPLE_CSV_PATH.exists():
            st.error("Sample dataset `data/energy_usage.csv` was not found.")
            st.stop()
        source_label = "Sample dataset (data/energy_usage.csv)"
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
    else:
        st.warning("Upload a CSV file in the sidebar or enable the built-in sample dataset.")
        st.stop()

    validation = validate_and_load_dataframe(raw_df)
    if not validation.is_valid or validation.df is None:
        st.error("CSV validation failed:")
        for err in validation.errors:
            st.markdown(f"- {err}")
        st.info(f"Expected columns: `{', '.join(REQUIRED_COLUMNS)}`")
        st.stop()

    df = validation.df
    for warn in validation.warnings:
        st.warning(warn)

    house_ids = sorted(df["house_id"].unique().tolist())
    if len(house_ids) > 1:
        selected_house = st.selectbox("Filter by Household ID:", options=["All Households"] + house_ids)
        if selected_house != "All Households":
            df = df[df["house_id"] == selected_house].reset_index(drop=True)

    analytics = compute_usage_analytics(df)
    metrics = analytics["metrics"]
    bill_summary = analytics["bill_summary"]

    with st.expander(f"Dataset Preview: {source_label} ({len(df)} rows)", expanded=True):
        preview_df = df[REQUIRED_COLUMNS].copy()
        preview_df["date"] = preview_df["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(preview_df, use_container_width=True, height=220)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Consumption", f"{metrics['total_kwh']:,.2f} kWh", f"{metrics['total_days']} days")
    k2.metric("Daily Average", f"{metrics['avg_daily_kwh']:.2f} kWh/day")
    k3.metric("Total AC Runtime", f"{metrics['total_ac_hours']:,.1f} hrs", f"{metrics['avg_daily_ac_hours']:.1f} hrs/day")
    k4.metric("Peak Usage Days", f"{metrics['peak_days_count']} days", f">= {analytics['peak_threshold_kwh']:.2f} kWh")
    k5.metric("Avg Outdoor Temp", f"{metrics['avg_temp_c']:.1f} °C", f"{metrics['hot_days_count']} days >= 33°C")

    st.divider()

    left_col, right_col = st.columns([1.05, 1.55])

    with left_col:
        st.subheader("Estimated Electricity Bill")
        st.markdown(
            f"""
            <div class="bill-card">
                <h3>Total Bill ({bill_summary['num_months']} Billing Months)</h3>
                <div class="big-amount">Rs. {bill_summary['total_bill']:,.2f}</div>
                <div class="sub-note">
                    Monthly Average: <b>Rs. {bill_summary['avg_monthly_bill']:,.2f}</b><br/>
                    Energy Charges: Rs. {bill_summary['total_energy_charge']:,.2f} |
                    Fixed Charges: Rs. {bill_summary['total_fixed_charge']:,.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Tier Breakdown Across All Loaded Months")
        st.dataframe(bill_summary["combined_slab_df"], use_container_width=True, hide_index=True)

    with right_col:
        st.subheader("Daily Consumption Trend")
        trend_chart = build_usage_trend_chart(analytics["daily_df"], analytics["peak_threshold_kwh"])
        st.altair_chart(trend_chart, use_container_width=True)

    st.subheader("Usage Breakdown")
    tab_monthly, tab_weekly, tab_peak, tab_daily = st.tabs(
        ["Monthly Summary", "Weekly Summary", "Peak & Zero-Usage Days", "Daily Log"]
    )

    with tab_monthly:
        monthly_display = analytics["monthly_df"].rename(
            columns={
                "month": "Month",
                "days_recorded": "Days",
                "total_kwh": "Total kWh",
                "avg_daily_kwh": "Daily Avg kWh",
                "total_ac_hours": "AC Hours",
                "avg_temp_c": "Avg Temp (°C)",
                "highest_slab": "Highest Slab",
                "energy_charge": "Energy Charge (Rs.)",
                "fixed_charge": "Fixed Charge (Rs.)",
                "total_bill": "Total Bill (Rs.)",
            }
        )
        st.dataframe(monthly_display, use_container_width=True, hide_index=True)

    with tab_weekly:
        weekly_display = analytics["weekly_df"].rename(
            columns={
                "week_start": "Week Starting",
                "days": "Days",
                "total_kwh": "Weekly kWh",
                "avg_daily_kwh": "Daily Avg kWh",
                "total_ac_hours": "AC Hours",
                "avg_temp_c": "Avg Temp (°C)",
            }
        )
        st.dataframe(weekly_display, use_container_width=True, hide_index=True)

    with tab_peak:
        p_col1, p_col2 = st.columns([1.4, 1])
        with p_col1:
            st.markdown(f"**Peak Consumption Days (>= {analytics['peak_threshold_kwh']:.2f} kWh)**")
            peak_disp = analytics["peak_days_df"][
                ["date", "day_name", "kwh_used", "ac_hours", "avg_temp_c", "occupants"]
            ].copy()
            if not peak_disp.empty:
                peak_disp["date"] = peak_disp["date"].dt.strftime("%Y-%m-%d")
            st.dataframe(peak_disp, use_container_width=True, hide_index=True)
        with p_col2:
            st.markdown("**Zero-Usage Days (0.0 kWh)**")
            if analytics["zero_days_df"].empty:
                st.info("No zero-usage days in this dataset.")
            else:
                z_disp = analytics["zero_days_df"][["date", "day_name", "kwh_used", "ac_hours", "occupants"]].copy()
                z_disp["date"] = z_disp["date"].dt.strftime("%Y-%m-%d")
                st.dataframe(z_disp, use_container_width=True, hide_index=True)

    with tab_daily:
        daily_disp = analytics["daily_df"][
            ["date", "day_name", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c", "is_peak"]
        ].copy()
        daily_disp["date"] = daily_disp["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(daily_disp, use_container_width=True, hide_index=True, height=280)

    st.divider()

    st.subheader("Usage Pattern Analysis & Saving Recommendations")
    st.caption(
        "Generates plain-language pattern insights and 5 recommendations from pre-computed Pandas metrics via Groq."
    )

    dataset_signature = f"{source_label}_{len(df)}_{metrics['total_kwh']}"
    if st.session_state.get("dataset_signature") != dataset_signature:
        st.session_state["dataset_signature"] = dataset_signature
        st.session_state.pop("ai_insights", None)
        st.session_state.pop("what_if_result", None)
        st.session_state.pop("what_if_json", None)

    generate_insights_clicked = st.button(
        "Analyze Patterns & Generate 5 Saving Tips",
        type="primary",
        disabled=(api_key is None),
    )

    if generate_insights_clicked:
        if not api_key:
            st.error("Missing `GROQ_API_KEY`. Configure it in `.env` or Streamlit Secrets.")
        else:
            with st.spinner(f"Requesting analysis from Groq ({model_name})..."):
                try:
                    st.session_state["ai_insights"] = call_groq_pattern_and_tips(
                        api_key=api_key,
                        model_name=model_name,
                        analytics=analytics,
                    )
                except ValueError as val_err:
                    st.error(f"Unexpected model output format: {val_err}")
                except Exception as api_err:
                    st.error(f"Groq API request failed: {api_err}")

    if "ai_insights" in st.session_state:
        insights: dict[str, Any] = st.session_state["ai_insights"]
        st.markdown("#### Pattern Summary")
        st.write(insights["pattern_explanation"])

        st.markdown("#### Recommended Actions")
        for idx, tip in enumerate(insights["saving_tips"], start=1):
            st.markdown(
                f"""
                <div class="tip-box">
                    <b>{idx}. {tip['title']}</b><br/>
                    <small><b>Pattern:</b> {tip['linked_pattern']}</small><br/>
                    <span><b>Action:</b> {tip['action']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    st.subheader("What-If Bill Savings Simulator")
    st.caption(
        "Describe a usage change in plain English. The model extracts JSON simulation parameters, and Python recalculates the monthly slab bills."
    )

    preset_questions = [
        "Custom scenario (enter below)",
        "What if we cut AC usage by 2 hours per day on hot days above 33°C?",
        "What if we reduce AC hours by 25% across all days and save 1 kWh daily from LED lighting?",
        "What if we cut weekend AC usage by 3 hours per day?",
        "What if we reduce overall electricity usage by 15% during 2026-06?",
    ]
    chosen_preset = st.selectbox("Preset scenarios:", options=preset_questions)
    default_q = "" if chosen_preset == preset_questions[0] else chosen_preset

    user_what_if = st.text_input(
        "What-if question:",
        value=default_q,
        placeholder="e.g., What if we reduce AC runtime by 2 hours on days hotter than 33C?",
    )

    sim_col1, sim_col2 = st.columns([1, 1])
    with sim_col1:
        run_ai_what_if = st.button(
            "Simulate Scenario",
            type="primary",
            disabled=(api_key is None),
            use_container_width=True,
        )

    with sim_col2:
        with st.expander("Manual parameter controls (offline mode)"):
            manual_ac_cut = st.slider("Reduce daily AC hours", 0.0, 6.0, 2.0, 0.5)
            manual_hot_only = st.checkbox("Apply only on hot days (>= 33°C)", value=True)
            if st.button("Run manual simulation", use_container_width=True):
                manual_params = {
                    "is_valid": True,
                    "scenario_name": f"Cut AC by {manual_ac_cut} hrs/day"
                    + (" on >=33C days" if manual_hot_only else ""),
                    "ac_hours_reduction_per_day": manual_ac_cut,
                    "ac_hours_percent_reduction": 0.0,
                    "overall_kwh_percent_reduction": 0.0,
                    "flat_daily_kwh_reduction": 0.0,
                    "apply_only_hot_days_above_c": 33.0 if manual_hot_only else None,
                    "apply_only_weekends": False,
                    "apply_only_peak_ac_days_above_hours": None,
                    "target_month": None,
                    "assumption_note": "Manual parameter simulation calculated via Python slab tariff.",
                }
                st.session_state["what_if_json"] = manual_params
                st.session_state["what_if_result"] = apply_what_if_parameters(df, manual_params)

    if run_ai_what_if:
        if not user_what_if.strip():
            st.warning("Enter a what-if question first.")
        elif not api_key:
            st.error("Missing `GROQ_API_KEY` in `.env` or Streamlit Secrets.")
        else:
            with st.spinner("Extracting simulation parameters and recalculating monthly slab bills..."):
                try:
                    extracted_json = call_groq_what_if_parameters(
                        api_key=api_key,
                        model_name=model_name,
                        analytics=analytics,
                        user_question=user_what_if,
                    )
                    st.session_state["what_if_json"] = extracted_json
                    if not extracted_json.get("is_valid", True):
                        st.session_state.pop("what_if_result", None)
                        st.warning(
                            f"Unable to simulate request: {extracted_json.get('assumption_note', 'Unsupported scenario.')}"
                        )
                    else:
                        st.session_state["what_if_result"] = apply_what_if_parameters(df, extracted_json)
                except ValueError as val_err:
                    st.error(f"Simulation error: {val_err}")
                except Exception as api_err:
                    st.error(f"Groq API error: {api_err}")

    if "what_if_result" in st.session_state:
        res = st.session_state["what_if_result"]
        c_base, c_new, c_save = st.columns(3)

        with c_base:
            st.markdown(
                f"""
                <div class="bill-card">
                    <h3>Baseline Bill</h3>
                    <div class="big-amount">Rs. {res['baseline_total_bill']:,.2f}</div>
                    <div class="sub-note">Consumption: <b>{res['baseline_total_kwh']:,.2f} kWh</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_new:
            st.markdown(
                f"""
                <div class="bill-card">
                    <h3>Projected Bill</h3>
                    <div class="big-amount">Rs. {res['simulated_total_bill']:,.2f}</div>
                    <div class="sub-note">Consumption: <b>{res['simulated_total_kwh']:,.2f} kWh</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_save:
            st.markdown(
                f"""
                <div class="savings-card">
                    <h3>Estimated Savings ({res['pct_bill_saved']:.1f}%)</h3>
                    <div class="big-amount">Rs. {res['bill_saved']:,.2f}</div>
                    <div class="sub-note">
                        Energy Saved: <b>{res['kwh_saved']:,.2f} kWh</b> ({res['days_affected']} days affected)<br/>
                        Monthly Avg Savings: <b>Rs. {res['avg_monthly_savings']:,.2f}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if res["assumption_note"]:
            st.caption(f"**Scenario:** {res['scenario_name']} ({res['assumption_note']})")

        comp_col1, comp_col2 = st.columns([1.45, 1])
        with comp_col1:
            st.markdown("**Monthly Bill Comparison**")
            comp_disp = res["monthly_comparison_df"].rename(
                columns={
                    "month": "Month",
                    "total_kwh_baseline": "Baseline kWh",
                    "highest_slab_baseline": "Baseline Slab",
                    "total_bill_baseline": "Baseline Bill (Rs.)",
                    "total_kwh_what_if": "Projected kWh",
                    "highest_slab_what_if": "Projected Slab",
                    "total_bill_what_if": "Projected Bill (Rs.)",
                    "kwh_saved": "kWh Saved",
                    "bill_saved_rs": "Savings (Rs.)",
                }
            )
            st.dataframe(comp_disp, use_container_width=True, hide_index=True)

        with comp_col2:
            st.markdown("**Extracted Simulation Parameters (JSON)**")
            st.code(json.dumps(st.session_state.get("what_if_json", {}), indent=2), language="json")


if __name__ == "__main__":
    main()
