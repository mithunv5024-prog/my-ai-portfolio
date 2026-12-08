"""Data validation, Pandas usage analytics, progressive slab billing, and Groq client helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "date",
    "house_id",
    "kwh_used",
    "ac_hours",
    "occupants",
    "avg_temp_c",
]

# Sample progressive domestic monthly electricity slab tariff (INR / Rs. per kWh).
# Explicitly noted in UI & README as an illustrative sample domestic tariff, NOT an official utility rate.
SLAB_TARIFF_TABLE: list[dict[str, float | str | None]] = [
    {"slab": "0 - 100 kWh", "lower": 0.0, "upper": 100.0, "rate": 3.50},
    {"slab": "101 - 200 kWh", "lower": 100.0, "upper": 200.0, "rate": 5.00},
    {"slab": "201 - 400 kWh", "lower": 200.0, "upper": 400.0, "rate": 6.50},
    {"slab": "Above 400 kWh", "lower": 400.0, "upper": None, "rate": 8.00},
]

MONTHLY_FIXED_CHARGE: float = 50.00  # Sample fixed meter charge per billing month (Rs.)
ESTIMATED_KWH_PER_AC_HOUR: float = 1.35  # Standard 1.5-ton inverter AC average draw (kWh/hr)

CURRENCY_FORBIDDEN_PATTERN = re.compile(
    r"(?:₹|\$|Rs\.?\s*\d|INR\s*\d|USD\s*\d|\b\d+(?:\.\d+)?\s*(?:rupees|dollars)\b)",
    re.IGNORECASE,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass
class ValidationResult:
    is_valid: bool
    df: pd.DataFrame | None
    errors: list[str]
    warnings: list[str]


def validate_and_load_dataframe(raw_df: pd.DataFrame) -> ValidationResult:
    """Validate uploaded DataFrame schema, emptiness, data types, and value ranges using pandas."""
    errors: list[str] = []
    warnings: list[str] = []

    if raw_df is None or raw_df.empty:
        return ValidationResult(
            is_valid=False,
            df=None,
            errors=["The uploaded CSV file is empty (0 rows). Please upload a valid daily usage CSV."],
            warnings=[],
        )

    cleaned = raw_df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        return ValidationResult(
            is_valid=False,
            df=None,
            errors=[
                f"Missing required column(s): {', '.join(missing_cols)}. "
                f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
            ],
            warnings=[],
        )

    # Parse dates
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    invalid_dates = int(cleaned["date"].isna().sum())
    if invalid_dates > 0:
        errors.append(f"Found {invalid_dates} row(s) with invalid or unparseable 'date' values.")

    # Parse numeric columns
    numeric_cols = ["kwh_used", "ac_hours", "occupants", "avg_temp_c"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        na_count = int(cleaned[col].isna().sum())
        if na_count > 0:
            errors.append(f"Column '{col}' contains {na_count} missing or non-numeric value(s).")

    cleaned["house_id"] = cleaned["house_id"].astype(str).str.strip()
    if (cleaned["house_id"] == "").any() or cleaned["house_id"].isna().any():
        errors.append("Column 'house_id' contains empty household identifiers.")

    if errors:
        return ValidationResult(is_valid=False, df=None, errors=errors, warnings=warnings)

    # Domain range validations
    if (cleaned["kwh_used"] < 0).any():
        errors.append("Column 'kwh_used' cannot contain negative electricity consumption values.")
    if ((cleaned["ac_hours"] < 0) | (cleaned["ac_hours"] > 24)).any():
        errors.append("Column 'ac_hours' must be between 0 and 24 hours per day.")
    if (cleaned["occupants"] < 0).any():
        errors.append("Column 'occupants' cannot contain negative counts.")

    if errors:
        return ValidationResult(is_valid=False, df=None, errors=errors, warnings=warnings)

    if len(cleaned) < 90:
        warnings.append(
            f"Dataset has {len(cleaned)} rows (assignment recommends at least 90 daily rows for full multi-month insights)."
        )

    zero_days = int((cleaned["kwh_used"] == 0).sum())
    if zero_days > 0:
        warnings.append(
            f"Note: Detected {zero_days} day(s) with 0.0 kWh usage (e.g., vacant home or outage). Included safely in calculations."
        )

    cleaned = cleaned.sort_values("date").reset_index(drop=True)
    cleaned["month"] = cleaned["date"].dt.to_period("M").astype(str)
    cleaned["week_start"] = cleaned["date"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
    cleaned["day_name"] = cleaned["date"].dt.day_name()
    cleaned["is_weekend"] = cleaned["date"].dt.day_of_week >= 5

    return ValidationResult(is_valid=True, df=cleaned, errors=[], warnings=warnings)


def calculate_monthly_slab_bill(monthly_kwh: float, include_fixed_charge: bool = True) -> dict[str, Any]:
    """Calculate electricity bill for a single month's kWh consumption using coded progressive slab table."""
    kwh = max(0.0, float(monthly_kwh))
    remaining = kwh
    energy_charge = 0.0
    slab_breakdown: list[dict[str, Any]] = []
    highest_slab_reached = SLAB_TARIFF_TABLE[0]["slab"]

    for tier in SLAB_TARIFF_TABLE:
        lower = float(tier["lower"])  # type: ignore[arg-type]
        upper = float(tier["upper"]) if tier["upper"] is not None else None
        rate = float(tier["rate"])  # type: ignore[arg-type]

        if kwh <= lower and lower > 0:
            slab_units = 0.0
        elif upper is None:
            slab_units = max(0.0, kwh - lower)
        else:
            slab_units = max(0.0, min(kwh, upper) - lower)

        slab_cost = round(slab_units * rate, 2)
        if slab_units > 0:
            highest_slab_reached = str(tier["slab"])

        slab_breakdown.append(
            {
                "slab": str(tier["slab"]),
                "units_kwh": round(slab_units, 2),
                "rate_per_kwh": rate,
                "amount": slab_cost,
            }
        )
        energy_charge += slab_cost
        remaining -= slab_units

    fixed_charge = MONTHLY_FIXED_CHARGE if (include_fixed_charge and kwh >= 0) else 0.0
    total_bill = round(energy_charge + fixed_charge, 2)

    return {
        "monthly_kwh": round(kwh, 2),
        "energy_charge": round(energy_charge, 2),
        "fixed_charge": round(fixed_charge, 2),
        "total_bill": total_bill,
        "highest_slab": highest_slab_reached,
        "slab_breakdown": slab_breakdown,
    }


def compute_dataset_bill_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate monthly kWh with pandas and apply the coded slab tariff calculator per month."""
    working = df.copy()
    if "month" not in working.columns:
        working["month"] = working["date"].dt.to_period("M").astype(str)

    monthly_agg = (
        working.groupby("month", as_index=False)
        .agg(
            days_recorded=("kwh_used", "count"),
            total_kwh=("kwh_used", "sum"),
            avg_daily_kwh=("kwh_used", "mean"),
            total_ac_hours=("ac_hours", "sum"),
            avg_temp_c=("avg_temp_c", "mean"),
        )
        .sort_values("month")
    )

    month_records: list[dict[str, Any]] = []
    slab_accum: dict[str, dict[str, float]] = {
        str(t["slab"]): {"units_kwh": 0.0, "rate_per_kwh": float(t["rate"]), "amount": 0.0}  # type: ignore[arg-type]
        for t in SLAB_TARIFF_TABLE
    }

    total_energy_charge = 0.0
    total_fixed_charge = 0.0
    total_bill = 0.0

    for _, row in monthly_agg.iterrows():
        bill_info = calculate_monthly_slab_bill(float(row["total_kwh"]))
        total_energy_charge += bill_info["energy_charge"]
        total_fixed_charge += bill_info["fixed_charge"]
        total_bill += bill_info["total_bill"]

        for sb in bill_info["slab_breakdown"]:
            slab_name = sb["slab"]
            slab_accum[slab_name]["units_kwh"] = round(
                slab_accum[slab_name]["units_kwh"] + sb["units_kwh"], 2
            )
            slab_accum[slab_name]["amount"] = round(
                slab_accum[slab_name]["amount"] + sb["amount"], 2
            )

        month_records.append(
            {
                "month": row["month"],
                "days_recorded": int(row["days_recorded"]),
                "total_kwh": round(float(row["total_kwh"]), 2),
                "avg_daily_kwh": round(float(row["avg_daily_kwh"]), 2),
                "total_ac_hours": round(float(row["total_ac_hours"]), 1),
                "avg_temp_c": round(float(row["avg_temp_c"]), 1),
                "highest_slab": bill_info["highest_slab"],
                "energy_charge": bill_info["energy_charge"],
                "fixed_charge": bill_info["fixed_charge"],
                "total_bill": bill_info["total_bill"],
            }
        )

    monthly_bill_df = pd.DataFrame(month_records)
    combined_slab_df = pd.DataFrame(
        [
            {
                "Slab": slab_name,
                "Rate (Rs./kWh)": vals["rate_per_kwh"],
                "Units Billed (kWh)": round(vals["units_kwh"], 2),
                "Energy Charge (Rs.)": round(vals["amount"], 2),
            }
            for slab_name, vals in slab_accum.items()
        ]
    )

    num_months = max(1, len(month_records))
    return {
        "total_kwh": round(float(working["kwh_used"].sum()), 2),
        "total_energy_charge": round(total_energy_charge, 2),
        "total_fixed_charge": round(total_fixed_charge, 2),
        "total_bill": round(total_bill, 2),
        "avg_monthly_bill": round(total_bill / num_months, 2),
        "num_months": len(month_records),
        "monthly_bills_df": monthly_bill_df,
        "combined_slab_df": combined_slab_df,
    }


def compute_usage_analytics(df: pd.DataFrame, peak_quantile: float = 0.90) -> dict[str, Any]:
    """Compute daily, weekly, monthly usage and peak days strictly in pandas."""
    working = df.copy()

    daily_df = working[
        ["date", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c", "day_name", "is_weekend", "month"]
    ].copy()

    # Highlight peak days: top 10% (90th percentile) among positive-usage days
    positive_kwh = daily_df.loc[daily_df["kwh_used"] > 0, "kwh_used"]
    if positive_kwh.empty:
        peak_threshold = float("inf")
    else:
        peak_threshold = float(positive_kwh.quantile(peak_quantile))
        if peak_threshold <= 0:
            peak_threshold = float(positive_kwh.max())

    daily_df["is_peak"] = (daily_df["kwh_used"] >= peak_threshold) & (daily_df["kwh_used"] > 0)
    peak_days_df = daily_df[daily_df["is_peak"]].sort_values("kwh_used", ascending=False).reset_index(drop=True)
    zero_days_df = daily_df[daily_df["kwh_used"] == 0].reset_index(drop=True)

    weekly_df = (
        working.groupby("week_start", as_index=False)
        .agg(
            days=("kwh_used", "count"),
            total_kwh=("kwh_used", "sum"),
            avg_daily_kwh=("kwh_used", "mean"),
            total_ac_hours=("ac_hours", "sum"),
            avg_temp_c=("avg_temp_c", "mean"),
        )
        .sort_values("week_start")
    )
    weekly_df["total_kwh"] = weekly_df["total_kwh"].round(2)
    weekly_df["avg_daily_kwh"] = weekly_df["avg_daily_kwh"].round(2)
    weekly_df["total_ac_hours"] = weekly_df["total_ac_hours"].round(1)
    weekly_df["avg_temp_c"] = weekly_df["avg_temp_c"].round(1)

    bill_summary = compute_dataset_bill_summary(working)
    monthly_df = bill_summary["monthly_bills_df"]

    # Pattern correlations & slices in pandas
    hot_mask = daily_df["avg_temp_c"] >= 33.0
    mild_mask = (daily_df["avg_temp_c"] < 33.0) & (daily_df["kwh_used"] > 0)

    hot_days_avg_kwh = round(float(daily_df.loc[hot_mask, "kwh_used"].mean()), 2) if hot_mask.any() else 0.0
    hot_days_avg_ac = round(float(daily_df.loc[hot_mask, "ac_hours"].mean()), 1) if hot_mask.any() else 0.0
    mild_days_avg_kwh = round(float(daily_df.loc[mild_mask, "kwh_used"].mean()), 2) if mild_mask.any() else 0.0
    mild_days_avg_ac = round(float(daily_df.loc[mild_mask, "ac_hours"].mean()), 1) if mild_mask.any() else 0.0

    weekend_avg_kwh = round(float(daily_df.loc[daily_df["is_weekend"], "kwh_used"].mean()), 2)
    weekday_avg_kwh = round(float(daily_df.loc[~daily_df["is_weekend"], "kwh_used"].mean()), 2)
    weekend_avg_occ = round(float(daily_df.loc[daily_df["is_weekend"], "occupants"].mean()), 1)
    weekday_avg_occ = round(float(daily_df.loc[~daily_df["is_weekend"], "occupants"].mean()), 1)

    temp_kwh_corr = 0.0
    ac_kwh_corr = 0.0
    if len(daily_df) > 2 and daily_df["kwh_used"].std() > 0:
        if daily_df["avg_temp_c"].std() > 0:
            temp_kwh_corr = round(float(daily_df["kwh_used"].corr(daily_df["avg_temp_c"])), 2)
        if daily_df["ac_hours"].std() > 0:
            ac_kwh_corr = round(float(daily_df["kwh_used"].corr(daily_df["ac_hours"])), 2)

    return {
        "daily_df": daily_df,
        "weekly_df": weekly_df,
        "monthly_df": monthly_df,
        "peak_days_df": peak_days_df,
        "zero_days_df": zero_days_df,
        "peak_threshold_kwh": round(peak_threshold, 2) if peak_threshold != float("inf") else 0.0,
        "bill_summary": bill_summary,
        "metrics": {
            "total_days": int(len(daily_df)),
            "house_ids": sorted(daily_df["house_id"].unique().tolist()),
            "date_min": daily_df["date"].min().strftime("%Y-%m-%d"),
            "date_max": daily_df["date"].max().strftime("%Y-%m-%d"),
            "total_kwh": round(float(daily_df["kwh_used"].sum()), 2),
            "avg_daily_kwh": round(float(daily_df["kwh_used"].mean()), 2),
            "max_daily_kwh": round(float(daily_df["kwh_used"].max()), 2),
            "min_daily_kwh": round(float(daily_df["kwh_used"].min()), 2),
            "total_ac_hours": round(float(daily_df["ac_hours"].sum()), 1),
            "avg_daily_ac_hours": round(float(daily_df["ac_hours"].mean()), 1),
            "avg_temp_c": round(float(daily_df["avg_temp_c"].mean()), 1),
            "hot_days_count": int(hot_mask.sum()),
            "hot_days_avg_kwh": hot_days_avg_kwh,
            "hot_days_avg_ac": hot_days_avg_ac,
            "mild_days_avg_kwh": mild_days_avg_kwh,
            "mild_days_avg_ac": mild_days_avg_ac,
            "weekend_avg_kwh": weekend_avg_kwh,
            "weekday_avg_kwh": weekday_avg_kwh,
            "weekend_avg_occ": weekend_avg_occ,
            "weekday_avg_occ": weekday_avg_occ,
            "zero_usage_days": int(len(zero_days_df)),
            "peak_days_count": int(len(peak_days_df)),
            "temp_kwh_corr": temp_kwh_corr,
            "ac_kwh_corr": ac_kwh_corr,
        },
    }


def apply_what_if_parameters(df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    """Apply JSON simulation parameters in pandas and recompute bills ONLY via coded slab tariff."""
    if not params.get("is_valid", True):
        raise ValueError(str(params.get("assumption_note") or "Invalid what-if scenario parameters."))

    ac_hrs_cut = max(0.0, float(params.get("ac_hours_reduction_per_day") or 0.0))
    ac_pct_cut = min(100.0, max(0.0, float(params.get("ac_hours_percent_reduction") or 0.0)))
    overall_pct_cut = min(100.0, max(0.0, float(params.get("overall_kwh_percent_reduction") or 0.0)))
    flat_kwh_cut = max(0.0, float(params.get("flat_daily_kwh_reduction") or 0.0))

    hot_threshold = params.get("apply_only_hot_days_above_c")
    only_weekends = bool(params.get("apply_only_weekends", False))
    ac_threshold = params.get("apply_only_peak_ac_days_above_hours")
    target_month = params.get("target_month")

    sim_df = df.copy()
    mask = pd.Series(True, index=sim_df.index)

    if hot_threshold is not None:
        mask &= sim_df["avg_temp_c"] >= float(hot_threshold)
    if only_weekends:
        mask &= sim_df["is_weekend"]
    if ac_threshold is not None:
        mask &= sim_df["ac_hours"] >= float(ac_threshold)
    if target_month:
        mask &= sim_df["month"] == str(target_month).strip()

    # Only rows with positive consumption can be reduced
    mask &= sim_df["kwh_used"] > 0

    original_ac = sim_df.loc[mask, "ac_hours"]
    after_pct_ac = original_ac * (1.0 - ac_pct_cut / 100.0)
    new_ac = (after_pct_ac - ac_hrs_cut).clip(lower=0.0)
    ac_hours_saved = original_ac - new_ac
    ac_kwh_saved = ac_hours_saved * ESTIMATED_KWH_PER_AC_HOUR

    # Ensure AC kWh saved never exceeds actual kWh consumed on that day
    remaining_kwh = (sim_df.loc[mask, "kwh_used"] - ac_kwh_saved).clip(lower=0.0)
    after_overall_pct = remaining_kwh * (1.0 - overall_pct_cut / 100.0)
    new_kwh = (after_overall_pct - flat_kwh_cut).clip(lower=0.0)

    sim_df.loc[mask, "ac_hours"] = new_ac.round(2)
    sim_df.loc[mask, "kwh_used"] = new_kwh.round(2)

    baseline_bill = compute_dataset_bill_summary(df)
    simulated_bill = compute_dataset_bill_summary(sim_df)

    kwh_saved = round(baseline_bill["total_kwh"] - simulated_bill["total_kwh"], 2)
    bill_saved = round(baseline_bill["total_bill"] - simulated_bill["total_bill"], 2)
    pct_bill_saved = (
        round((bill_saved / baseline_bill["total_bill"]) * 100.0, 2)
        if baseline_bill["total_bill"] > 0
        else 0.0
    )

    comparison_df = baseline_bill["monthly_bills_df"][
        ["month", "total_kwh", "highest_slab", "total_bill"]
    ].merge(
        simulated_bill["monthly_bills_df"][["month", "total_kwh", "highest_slab", "total_bill"]],
        on="month",
        suffixes=("_baseline", "_what_if"),
    )
    comparison_df["kwh_saved"] = (
        comparison_df["total_kwh_baseline"] - comparison_df["total_kwh_what_if"]
    ).round(2)
    comparison_df["bill_saved_rs"] = (
        comparison_df["total_bill_baseline"] - comparison_df["total_bill_what_if"]
    ).round(2)

    return {
        "scenario_name": str(params.get("scenario_name") or "Custom What-If Scenario"),
        "assumption_note": str(params.get("assumption_note") or ""),
        "days_affected": int(mask.sum()),
        "baseline_total_kwh": baseline_bill["total_kwh"],
        "simulated_total_kwh": simulated_bill["total_kwh"],
        "kwh_saved": kwh_saved,
        "baseline_total_bill": baseline_bill["total_bill"],
        "simulated_total_bill": simulated_bill["total_bill"],
        "bill_saved": bill_saved,
        "pct_bill_saved": pct_bill_saved,
        "avg_monthly_savings": round(bill_saved / max(1, baseline_bill["num_months"]), 2),
        "monthly_comparison_df": comparison_df,
        "simulated_df": sim_df,
        "applied_parameters": {
            "ac_hours_reduction_per_day": ac_hrs_cut,
            "ac_hours_percent_reduction": ac_pct_cut,
            "overall_kwh_percent_reduction": overall_pct_cut,
            "flat_daily_kwh_reduction": flat_kwh_cut,
            "apply_only_hot_days_above_c": hot_threshold,
            "apply_only_weekends": only_weekends,
            "apply_only_peak_ac_days_above_hours": ac_threshold,
            "target_month": target_month,
        },
    }


def build_compact_prompt_payloads(analytics: dict[str, Any]) -> dict[str, str]:
    """Extract ONLY the compact pre-computed metrics and top-N slices needed by prompts (never full CSV)."""
    m = analytics["metrics"]
    summary_lines = [
        f"- Household ID(s): {', '.join(m['house_ids'])}",
        f"- Date range: {m['date_min']} to {m['date_max']} ({m['total_days']} days)",
        f"- Total electricity consumed: {m['total_kwh']} kWh (daily avg: {m['avg_daily_kwh']} kWh, min: {m['min_daily_kwh']} kWh, max: {m['max_daily_kwh']} kWh)",
        f"- Total AC runtime: {m['total_ac_hours']} hrs (daily avg: {m['avg_daily_ac_hours']} hrs)",
        f"- Average outdoor temperature: {m['avg_temp_c']} °C",
        f"- Hot days (>=33°C): {m['hot_days_count']} days | Avg usage: {m['hot_days_avg_kwh']} kWh | Avg AC: {m['hot_days_avg_ac']} hrs",
        f"- Milder active days (<33°C): Avg usage: {m['mild_days_avg_kwh']} kWh | Avg AC: {m['mild_days_avg_ac']} hrs",
        f"- Weekends avg usage: {m['weekend_avg_kwh']} kWh (avg occupants: {m['weekend_avg_occ']}) vs Weekdays: {m['weekday_avg_kwh']} kWh (avg occupants: {m['weekday_avg_occ']})",
        f"- Correlation (kwh_used vs avg_temp_c): {m['temp_kwh_corr']} | Correlation (kwh_used vs ac_hours): {m['ac_kwh_corr']}",
        f"- Zero-usage days (0 kWh): {m['zero_usage_days']} day(s)",
        f"- Peak days count (>=90th percentile, {analytics['peak_threshold_kwh']} kWh): {m['peak_days_count']} day(s)",
    ]

    # Send at most top 7 peak days with only relevant columns (never full CSV)
    peak_slice = analytics["peak_days_df"][
        ["date", "kwh_used", "ac_hours", "occupants", "avg_temp_c", "day_name"]
    ].head(7).copy()
    if not peak_slice.empty:
        peak_slice["date"] = peak_slice["date"].dt.strftime("%Y-%m-%d")
        peak_table_str = peak_slice.to_string(index=False)
    else:
        peak_table_str = "No positive usage days found."

    # Monthly non-monetary kWh summary (exclude money columns so LLM never sees or echoes bill amounts)
    monthly_non_money = analytics["monthly_df"][
        ["month", "days_recorded", "total_kwh", "avg_daily_kwh", "total_ac_hours", "avg_temp_c", "highest_slab"]
    ]
    monthly_table_str = monthly_non_money.to_string(index=False)

    return {
        "summary_stats": "\n".join(summary_lines),
        "peak_days_table": peak_table_str,
        "monthly_table": monthly_table_str,
        "baseline_context": "\n".join(summary_lines)
        + "\nAvailable months: "
        + ", ".join(analytics["monthly_df"]["month"].tolist()),
    }


def load_prompt_template(filename: str) -> str:
    path = PROMPTS_DIR / filename
    return path.read_text(encoding="utf-8")


def sanitize_currency_from_text(text: str) -> str:
    """Guardrail check: verify AI text contains no currency values; scrub if an LLM ever slips."""
    if CURRENCY_FORBIDDEN_PATTERN.search(text):
        return CURRENCY_FORBIDDEN_PATTERN.sub("[bill calculated in Python]", text)
    return text


def parse_ai_json_response(raw_content: str) -> dict[str, Any]:
    """Safely extract and parse JSON returned by Groq API, raising clear ValueError on malformed output."""
    if not raw_content or not raw_content.strip():
        raise ValueError("AI returned an empty response.")

    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"AI response was not valid JSON: {exc}") from exc
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as inner_exc:
            raise ValueError(f"AI response contained malformed JSON: {inner_exc}") from inner_exc

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from AI response.")
    return parsed


def validate_pattern_and_tips_output(parsed: dict[str, Any]) -> dict[str, Any]:
    """Validate pattern explanation + 5 specific saving tips schema and enforce no-money AI rule."""
    explanation = str(parsed.get("pattern_explanation") or "").strip()
    tips = parsed.get("saving_tips")

    if not explanation:
        raise ValueError("AI output is missing 'pattern_explanation'.")
    if not isinstance(tips, list) or len(tips) != 5:
        count = len(tips) if isinstance(tips, list) else 0
        raise ValueError(f"Expected exactly 5 saving tips from AI, but received {count}.")

    cleaned_tips: list[dict[str, str]] = []
    for idx, item in enumerate(tips, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Tip #{idx} is not a valid object.")
        title = sanitize_currency_from_text(str(item.get("title") or f"Tip {idx}").strip())
        linked = sanitize_currency_from_text(str(item.get("linked_pattern") or "").strip())
        action = sanitize_currency_from_text(str(item.get("action") or "").strip())
        if not action:
            raise ValueError(f"Tip #{idx} has an empty action recommendation.")
        cleaned_tips.append({"title": title, "linked_pattern": linked, "action": action})

    return {
        "pattern_explanation": sanitize_currency_from_text(explanation),
        "saving_tips": cleaned_tips,
    }


def call_groq_pattern_and_tips(api_key: str, model_name: str, analytics: dict[str, Any]) -> dict[str, Any]:
    """Call Groq API with compact pandas summary to explain usage patterns and generate 5 specific tips."""
    from groq import Groq

    payloads = build_compact_prompt_payloads(analytics)
    template = load_prompt_template("pattern_and_tips_prompt.txt")
    prompt = template.format(
        summary_stats=payloads["summary_stats"],
        peak_days_table=payloads["peak_days_table"],
        monthly_table=payloads["monthly_table"],
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You output strict JSON only and never compute or state money or currency amounts.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    raw_text = completion.choices[0].message.content or ""
    parsed = parse_ai_json_response(raw_text)
    return validate_pattern_and_tips_output(parsed)


def call_groq_what_if_parameters(
    api_key: str,
    model_name: str,
    analytics: dict[str, Any],
    user_question: str,
) -> dict[str, Any]:
    """Call Groq API to translate natural-language what-if question into JSON simulation parameters."""
    from groq import Groq

    if not user_question or not user_question.strip():
        raise ValueError("Please enter a what-if scenario question first.")

    payloads = build_compact_prompt_payloads(analytics)
    template = load_prompt_template("what_if_json_prompt.txt")
    prompt = template.format(
        baseline_context=payloads["baseline_context"],
        user_question=user_question.strip(),
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You extract JSON simulation parameters only. Never output currency, costs, or money amounts.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    raw_text = completion.choices[0].message.content or ""
    parsed = parse_ai_json_response(raw_text)
    if "assumption_note" in parsed and parsed["assumption_note"]:
        parsed["assumption_note"] = sanitize_currency_from_text(str(parsed["assumption_note"]))
    if "scenario_name" in parsed and parsed["scenario_name"]:
        parsed["scenario_name"] = sanitize_currency_from_text(str(parsed["scenario_name"]))
    return parsed
