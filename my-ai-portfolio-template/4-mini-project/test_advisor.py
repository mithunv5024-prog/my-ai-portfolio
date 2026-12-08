"""Unit tests for CSV validation, slab billing, what-if simulations, and JSON output parsing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from energy_engine import (
    MONTHLY_FIXED_CHARGE,
    apply_what_if_parameters,
    build_compact_prompt_payloads,
    calculate_monthly_slab_bill,
    compute_usage_analytics,
    parse_ai_json_response,
    sanitize_currency_from_text,
    validate_and_load_dataframe,
    validate_pattern_and_tips_output,
)

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "energy_usage.csv"


def test_01_valid_sample_csv_end_to_end() -> None:
    """TC-01: Sample CSV (>=90 rows) loads, validates, and computes daily/weekly/monthly/peak stats."""
    raw = pd.read_csv(SAMPLE_CSV)
    assert len(raw) >= 90
    res = validate_and_load_dataframe(raw)
    assert res.is_valid and res.df is not None
    analytics = compute_usage_analytics(res.df)
    assert analytics["metrics"]["total_days"] == 122
    assert analytics["bill_summary"]["num_months"] == 4
    assert analytics["bill_summary"]["total_bill"] > 0


def test_02_empty_dataframe_rejected() -> None:
    """TC-02: Empty CSV (0 rows) returns clear validation error."""
    empty_df = pd.DataFrame()
    res = validate_and_load_dataframe(empty_df)
    assert not res.is_valid
    assert any("empty" in err.lower() for err in res.errors)


def test_03_missing_required_columns_rejected() -> None:
    """TC-03: Wrong schema missing 'ac_hours' and 'avg_temp_c' returns explicit column names."""
    bad_df = pd.DataFrame(
        {
            "date": ["2026-04-01"],
            "house_id": ["H-101"],
            "kwh_used": [12.5],
            "occupants": [3],
        }
    )
    res = validate_and_load_dataframe(bad_df)
    assert not res.is_valid
    assert "ac_hours" in res.errors[0]
    assert "avg_temp_c" in res.errors[0]


def test_04_negative_or_impossible_values_rejected() -> None:
    """TC-04: Negative kWh or AC hours > 24 are caught cleanly."""
    bad_df = pd.DataFrame(
        {
            "date": ["2026-04-01", "2026-04-02"],
            "house_id": ["H-101", "H-101"],
            "kwh_used": [-4.0, 10.0],
            "ac_hours": [5.0, 27.0],
            "occupants": [3, 3],
            "avg_temp_c": [32.0, 33.0],
        }
    )
    res = validate_and_load_dataframe(bad_df)
    assert not res.is_valid
    assert len(res.errors) == 2


def test_05_edge_case_zero_usage_day() -> None:
    """TC-05: Day with zero usage (0.0 kWh) validates, warns, and bills 0 energy units."""
    df_raw = pd.DataFrame(
        {
            "date": ["2026-05-01", "2026-05-02", "2026-05-03"],
            "house_id": ["H-101", "H-101", "H-101"],
            "kwh_used": [10.0, 0.0, 15.0],
            "ac_hours": [2.0, 0.0, 4.0],
            "occupants": [3, 0, 4],
            "avg_temp_c": [31.0, 34.0, 35.0],
        }
    )
    res = validate_and_load_dataframe(df_raw)
    assert res.is_valid and res.df is not None
    assert any("0.0 kwh" in w.lower() for w in res.warnings)
    analytics = compute_usage_analytics(res.df)
    assert analytics["metrics"]["zero_usage_days"] == 1
    # Total kWh = 25.0 -> falls entirely in 0-100 slab @ Rs. 3.50 = 87.50 + 50 fixed = 137.50
    assert analytics["bill_summary"]["total_bill"] == pytest.approx(87.50 + MONTHLY_FIXED_CHARGE)


def test_06_edge_case_month_crossing_tariff_slabs() -> None:
    """TC-06: Month crossing multiple tariff slabs (450 kWh across all 4 tiers)."""
    # 0-100: 100 * 3.50 = 350.00
    # 101-200: 100 * 5.00 = 500.00
    # 201-400: 200 * 6.50 = 1300.00
    # >400: 50 * 8.00 = 400.00
    # Energy charge = 2550.00 + 50.00 fixed = 2600.00
    bill = calculate_monthly_slab_bill(450.0)
    assert bill["highest_slab"] == "Above 400 kWh"
    assert bill["energy_charge"] == pytest.approx(2550.00)
    assert bill["total_bill"] == pytest.approx(2600.00)


def test_07_exact_slab_boundary_200_vs_201_kwh() -> None:
    """TC-07: Boundary check when crossing from 200 kWh (Slab 2) to 201 kWh (Slab 3)."""
    b200 = calculate_monthly_slab_bill(200.0)
    b201 = calculate_monthly_slab_bill(201.0)
    assert b200["highest_slab"] == "101 - 200 kWh"
    assert b201["highest_slab"] == "201 - 400 kWh"
    assert (b201["total_bill"] - b200["total_bill"]) == pytest.approx(6.50)


def test_08_what_if_hot_day_ac_reduction_crosses_down_slab() -> None:
    """TC-08: JSON what-if cuts AC by 2 hrs on hot days >= 33°C and recomputes bill via slab calculator."""
    raw = pd.read_csv(SAMPLE_CSV)
    df = validate_and_load_dataframe(raw).df
    assert df is not None

    params = {
        "is_valid": True,
        "scenario_name": "Cut AC by 2h on hot days >= 33C",
        "ac_hours_reduction_per_day": 2.0,
        "ac_hours_percent_reduction": 0.0,
        "overall_kwh_percent_reduction": 0.0,
        "flat_daily_kwh_reduction": 0.0,
        "apply_only_hot_days_above_c": 33.0,
        "apply_only_weekends": False,
        "apply_only_peak_ac_days_above_hours": None,
        "target_month": None,
        "assumption_note": "Reduced AC runtime by 2 hours on days >= 33C.",
    }
    sim = apply_what_if_parameters(df, params)
    assert sim["days_affected"] > 0
    assert sim["kwh_saved"] > 0
    assert sim["bill_saved"] > 0
    assert sim["simulated_total_bill"] == pytest.approx(sim["baseline_total_bill"] - sim["bill_saved"])


def test_09_what_if_weekend_and_target_month_filter() -> None:
    """TC-09: JSON what-if restricted to weekends in a single month affects only matching rows."""
    raw = pd.read_csv(SAMPLE_CSV)
    df = validate_and_load_dataframe(raw).df
    assert df is not None

    params = {
        "is_valid": True,
        "scenario_name": "June Weekend AC Cut",
        "ac_hours_reduction_per_day": 3.0,
        "ac_hours_percent_reduction": 0.0,
        "overall_kwh_percent_reduction": 0.0,
        "flat_daily_kwh_reduction": 0.0,
        "apply_only_hot_days_above_c": None,
        "apply_only_weekends": True,
        "apply_only_peak_ac_days_above_hours": None,
        "target_month": "2026-06",
        "assumption_note": "Cut 3h AC on June weekends.",
    }
    sim = apply_what_if_parameters(df, params)
    comp = sim["monthly_comparison_df"]
    # Non-June months must have 0 savings
    other_months = comp[comp["month"] != "2026-06"]
    assert (other_months["bill_saved_rs"] == 0).all()
    june_row = comp[comp["month"] == "2026-06"].iloc[0]
    assert june_row["bill_saved_rs"] > 0


def test_10_prompt_payload_never_sends_full_csv_or_money() -> None:
    """TC-10: Technical constraint check — prompt payload sends compact stats & <=7 peak rows, zero money."""
    raw = pd.read_csv(SAMPLE_CSV)
    df = validate_and_load_dataframe(raw).df
    assert df is not None
    analytics = compute_usage_analytics(df)
    payloads = build_compact_prompt_payloads(analytics)

    # Full CSV is > 4000 chars; compact payload is concise and has no bill columns
    combined = payloads["summary_stats"] + "\n" + payloads["peak_days_table"] + "\n" + payloads["monthly_table"]
    assert len(combined) < 2500
    assert "total_bill" not in combined
    assert "energy_charge" not in combined
    assert "Rs." not in combined


def test_11_malformed_or_fenced_ai_json_handling() -> None:
    """TC-11: Markdown-fenced JSON parses cleanly; invalid non-JSON text raises clear ValueError."""
    fenced = '```json\n{"is_valid": true, "ac_hours_reduction_per_day": 1.5}\n```'
    parsed = parse_ai_json_response(fenced)
    assert parsed["ac_hours_reduction_per_day"] == 1.5

    with pytest.raises(ValueError, match="not valid JSON"):
        parse_ai_json_response("Sorry, I cannot process this right now.")


def test_12_ai_currency_guardrail_and_five_tips_validation() -> None:
    """TC-12: Critical AI Rule guardrail scrubs leaked currency and enforces exactly 5 specific tips."""
    sample_ai = {
        "pattern_explanation": "Usage jumps on >34C days; saving AC saves Rs. 450 per month.",
        "saving_tips": [
            {"title": f"Tip {i}", "linked_pattern": "High AC on >33C days", "action": "Set thermostat to 25C to save ₹200."}
            for i in range(1, 6)
        ],
    }
    cleaned = validate_pattern_and_tips_output(sample_ai)
    assert "Rs. 450" not in cleaned["pattern_explanation"]
    assert "₹200" not in cleaned["saving_tips"][0]["action"]
    assert len(cleaned["saving_tips"]) == 5

    # Fewer than 5 tips must raise ValueError
    with pytest.raises(ValueError, match="Expected exactly 5"):
        validate_pattern_and_tips_output({"pattern_explanation": "Test", "saving_tips": sample_ai["saving_tips"][:3]})
