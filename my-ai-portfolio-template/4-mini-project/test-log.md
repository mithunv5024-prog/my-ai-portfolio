# Test Log

Automated test cases are defined in `tests/test_advisor.py` and executed with `pytest tests/test_advisor.py -v`.

## 1. Test Cases & Results

| ID | Input / Scenario | Expected Behavior | Observed Output | Result |
| :--- | :--- | :--- | :--- | :--- |
| TC-01 | Sample dataset (`data/energy_usage.csv`, 122 rows, Apr-Jul 2026) | Validates schema, computes daily/weekly/monthly tables, flags 12 peak days, calculates 4-month slab bill. | 122 valid rows, `1,507.56 kWh` total consumption, `Rs. 8,482.55` total bill across 4 months. | PASS |
| TC-02 | Empty DataFrame (0 rows) | Rejects input with a clear empty-file message without raising unhandled exceptions. | `is_valid=False` with empty-file validation message. | PASS |
| TC-03 | CSV missing `ac_hours` and `avg_temp_c` | Rejects input and lists the exact missing column names. | `is_valid=False`, error names `ac_hours, avg_temp_c`. | PASS |
| TC-04 | Out-of-range values (`kwh_used = -4.0`, `ac_hours = 27.0`) | Flags negative consumption and daily AC hours greater than 24. | Both validation errors caught and returned cleanly. | PASS |
| TC-05 | Day with zero usage (`0.0 kWh`, `0.0 ac_hours`, `0 occupants`) | Accepts record, surfaces an informational warning, excludes 0 kWh days from peak threshold, bills 0 energy units for that date. | Warning recorded, `zero_usage_days = 1`, 3-day 25 kWh fixture billed accurately at `Rs. 137.50`. | PASS |
| TC-06 | Single month crossing all tariff slabs (`450.0 kWh`) | Bills progressively across all 4 tiers: `100*3.50 + 100*5.00 + 200*6.50 + 50*8.00 + 50.00 fixed = Rs. 2,600.00`. | `energy_charge = 2550.00`, `total_bill = 2600.00`, highest tier `Above 400 kWh`. | PASS |
| TC-07 | Slab boundary crossing (`200.0 kWh` vs `201.0 kWh`) | `200 kWh` stays in `101 - 200 kWh` (`Rs. 900.00`); `201 kWh` enters `201 - 400 kWh` adding `Rs. 6.50`. | `200 kWh -> Rs. 900.00`, `201 kWh -> Rs. 906.50` (difference `Rs. 6.50`). | PASS |
| TC-08 | What-if JSON: reduce AC by 2 hrs/day on days >= 33C | Applies reduction across 60 hot days; May drops from `470.60 kWh` (`Above 400 kWh`) to `392.30 kWh` (`201 - 400 kWh`). | `162.00 kWh` saved, `Rs. 1,280.40` (`15.09%`) bill reduction recomputed in Python. | PASS |
| TC-09 | Scoped what-if JSON: cut 3 hrs AC on weekends in `2026-06` only | Modifies June weekend records only; April, May, and July bills remain unchanged. | Zero bill change in non-target months; June bill reduced as expected. | PASS |
| TC-10 | Prompt payload inspection | Sends compact summary + top 7 peak rows (< 2.5 KB) with no bill or rupee columns. | Payload size 1,598 characters; `total_bill` and `energy_charge` absent. | PASS |
| TC-11 | Markdown-fenced and invalid AI JSON responses | Parses ` ```json ` blocks properly and raises descriptive `ValueError` on plain-text errors. | Fenced JSON parsed; non-JSON string raised expected `ValueError`. | PASS |
| TC-12 | Output schema and currency filter | Enforces exact 5-tip count and strips accidental currency tokens (`Rs.`, `₹`, `$`). | Currency tokens scrubbed; 3-tip payload rejected with `ValueError`. | PASS |

---

## 2. Prompt Revision & Evaluation

### Baseline (`prompts/v1_initial_prompt.txt`)
The first version asked the model in plain prose to explain usage patterns and provide 5 saving tips without computing bill amounts. In practice:
1. Tip counts occasionally drifted (returning 4 or 6 bullet points) and included generic household advice not connected to the dataset.
2. Free-text tips sometimes included ballpark rupee estimates (e.g., *"save around Rs. 300/month"*), conflicting with the rule that Python alone computes monetary figures.

### Change Applied (`prompts/pattern_and_tips_prompt.txt`)
Switched to a structured JSON prompt (`response_format={"type": "json_object"}`) requiring a 5-element `saving_tips` array where each item specifies `title`, `linked_pattern` (citing a metric from the Pandas summary), and `action`, alongside explicit no-currency rules.

### Re-Test Assessment
- **Improvements:** Every run on `qwen/qwen3.8-27b` returned exactly 5 tips anchored to dataset figures (temperature correlation `r = 0.87`, hot-day AC average `7.9 hrs` vs mild-day `1.7 hrs`, weekend load `14.19 kWh` vs weekday `11.65 kWh`), with zero currency estimates in the model text.
- **Trade-offs:** JSON formatting uses roughly 120 extra tokens per call and reads slightly more structured than conversational prose, which is an acceptable trade-off for predictable UI rendering and strict billing separation.
