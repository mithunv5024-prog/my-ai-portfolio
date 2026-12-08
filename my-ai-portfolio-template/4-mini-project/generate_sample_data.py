"""Generate synthetic 122-day household electricity meter dataset (data/energy_usage.csv)."""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path


def generate_dataset(output_path: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    start_date = date(2026, 4, 1)  # April to July (122 days >= 90 rows minimum)
    num_days = 122
    house_id = "H-101"

    # Explicit zero-usage days (family away on vacation)
    zero_usage_dates = {
        date(2026, 5, 16),
        date(2026, 5, 17),
    }

    rows: list[dict[str, str | int | float]] = []

    for offset in range(num_days):
        current = start_date + timedelta(days=offset)

        if current in zero_usage_dates:
            # Seasonal temperature still recorded outdoors, household consumption is 0
            avg_temp_c = round(34.5 + rng.uniform(-1.5, 1.5), 1)
            rows.append(
                {
                    "date": current.isoformat(),
                    "house_id": house_id,
                    "kwh_used": 0.0,
                    "ac_hours": 0.0,
                    "occupants": 0,
                    "avg_temp_c": avg_temp_c,
                }
            )
            continue

        # Seasonal temperature wave: cooler April, hot May/June peak summer, cooler July monsoon
        if current.month == 4:
            base_temp = 28.8 + (offset * 0.08) + rng.uniform(-1.8, 1.8)
        elif current.month == 5:
            base_temp = 35.2 + rng.uniform(-2.0, 2.5)
        elif current.month == 6:
            base_temp = 36.0 + rng.uniform(-2.2, 2.6)
        else:  # July monsoon cooling -> drops into 201-400 kWh slab!
            base_temp = 29.2 - ((offset - 91) * 0.09) + rng.uniform(-1.8, 1.6)

        # Occasional heatwave spikes for clear peak days
        if offset in {18, 39, 40, 62, 63, 78, 102}:
            base_temp += 3.8
        avg_temp_c = round(max(24.0, min(42.5, base_temp)), 1)

        is_weekend = current.weekday() >= 5
        occupants = rng.choice([4, 5]) if is_weekend else rng.choice([2, 3, 4])

        # AC usage strongly driven by outdoor temperature above 28°C and occupancy
        if avg_temp_c < 28.5:
            ac_hours = round(max(0.0, rng.uniform(0.0, 1.4)), 1)
        else:
            temp_factor = (avg_temp_c - 27.5) * 0.85
            occ_factor = 1.1 if is_weekend else 0.35
            ac_hours = round(min(15.5, max(0.5, temp_factor + occ_factor + rng.uniform(-0.9, 1.2))), 1)

        # Base load (fridge, lights, router, fans) + per-occupant appliance load + AC load (~1.35 kWh/hr)
        base_kwh = 2.6 + (occupants * 0.85) + (1.0 if is_weekend else 0.0)
        ac_kwh = ac_hours * 1.35
        noise = rng.uniform(-0.6, 0.9)
        kwh_used = round(max(2.1, base_kwh + ac_kwh + noise), 2)

        rows.append(
            {
                "date": current.isoformat(),
                "house_id": house_id,
                "kwh_used": kwh_used,
                "ac_hours": ac_hours,
                "occupants": occupants,
                "avg_temp_c": avg_temp_c,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["date", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c"],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "data" / "energy_usage.csv"
    generate_dataset(target)
    print(f"Generated {target}")
