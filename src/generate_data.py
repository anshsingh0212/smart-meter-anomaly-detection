"""
generate_data.py
Synthetic smart meter data generator simulating real AMI/MDMS data
at 15-minute intervals for 100 consumers over 90 days.

Author: Ansh Singh
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
N_CONSUMERS     = 100
DAYS            = 90
INTERVAL_MIN    = 15
ANOMALY_RATE    = 0.03   # 3 % of readings are anomalous
MIN_LOAD_KWH    = 0.01   # standby load floor, so a healthy meter never reads exactly 0

CONSUMER_TYPES  = {
    "residential": 0.60,
    "commercial" : 0.25,
    "industrial" : 0.15,
}

BASE_LOAD = {          # kWh per 15-min slot (mean, std)
    "residential": (0.35, 0.12),
    "commercial" : (1.20, 0.35),
    "industrial" : (4.50, 1.10),
}

# ── HELPERS ───────────────────────────────────────────────────────────────────

def time_of_day_factor(hour: int, dtype: str) -> float:
    """Realistic diurnal load curve per consumer type."""
    if dtype == "residential":
        # morning peak 7-9, evening peak 18-22
        if 7 <= hour < 9:   return 1.8
        if 18 <= hour < 22: return 2.2
        if 0  <= hour < 5:  return 0.4
        return 1.0
    elif dtype == "commercial":
        if 9 <= hour < 18:  return 1.9
        if 18 <= hour < 20: return 1.3
        if 0 <= hour < 7:   return 0.3
        return 0.8
    else:  # industrial — flat with slight day shift
        if 8 <= hour < 20:  return 1.2
        return 0.9


def weekend_factor(weekday: int, dtype: str) -> float:
    if weekday >= 5:  # Sat/Sun
        return 0.7 if dtype in ("commercial", "industrial") else 1.1
    return 1.0


ANOMALY_TYPES = [
    "spike", "zero_read", "negative", "stuck", "communication_loss", "tamper",
    "voltage_sag", "voltage_swell", "low_pf",
]
# Faults that last a while in the field: a frozen register or a lost link
# usually spans hours, so these run over 4 to 16 consecutive readings.
RUN_TYPES = {"stuck", "communication_loss"}
RUN_LENGTH = (4, 16)


def inject_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Inject 9 types of anomalies used in real AMI systems, ANOMALY_RATE of readings in all."""
    target = int(len(df) * ANOMALY_RATE)
    candidates = np.random.permutation(df.index)

    df["anomaly_type"] = "normal"
    df["is_anomaly"]   = 0
    touched = []

    for start in candidates:
        if len(touched) >= target:
            break
        atype = np.random.choice(ANOMALY_TYPES)
        if df.at[start, "is_anomaly"]:
            continue                      # already part of an earlier fault run
        cid = df.at[start, "consumer_id"]

        if atype in RUN_TYPES:
            length = np.random.randint(RUN_LENGTH[0], RUN_LENGTH[1] + 1)
            run = [i for i in range(start, min(start + length, len(df)))
                   if df.at[i, "consumer_id"] == cid]
        else:
            run = [start]

        if atype == "stuck":
            # frozen register: repeat this meter's last good reading
            if start == 0 or df.at[start - 1, "consumer_id"] != cid:
                continue                  # no earlier reading on this meter to freeze
            frozen = round(df.at[start - 1, "energy_kwh"], 4)

        for idx in run[: target - len(touched)]:
            df.at[idx, "anomaly_type"] = atype
            df.at[idx, "is_anomaly"]   = 1
            touched.append(idx)
            apply_anomaly(df, idx, atype, frozen if atype == "stuck" else None)

    # Keep current consistent with the (now altered) energy. Otherwise the
    # energy/current mismatch alone gives every anomaly away to the model.
    df.loc[touched, "current_a"] = (
        df.loc[touched, "energy_kwh"] / (230 * 0.25 / 1000)
    ).round(3)

    return df


def apply_anomaly(df: pd.DataFrame, idx: int, atype: str, frozen=None) -> None:
    """Change one reading to look like the given fault."""
    if atype == "spike":
        df.at[idx, "energy_kwh"] *= np.random.uniform(8, 20)
    elif atype == "zero_read":
        df.at[idx, "energy_kwh"] = 0.0
    elif atype == "negative":
        df.at[idx, "energy_kwh"] = -abs(df.at[idx, "energy_kwh"])
    elif atype == "stuck":
        df.at[idx, "energy_kwh"] = frozen
    elif atype == "communication_loss":
        df.at[idx, "energy_kwh"] = np.nan
    elif atype == "tamper":
        df.at[idx, "energy_kwh"] *= np.random.uniform(0.05, 0.15)
    elif atype == "voltage_sag":      # supply below 230 V - 10%
        df.at[idx, "voltage_v"] = round(np.random.uniform(180, 205), 2)
    elif atype == "voltage_swell":    # supply above 230 V + 10%
        df.at[idx, "voltage_v"] = round(np.random.uniform(255, 275), 2)
    elif atype == "low_pf":           # poor power factor, e.g. failed capacitor bank
        df.at[idx, "power_factor"] = round(np.random.uniform(0.55, 0.74), 3)


# ── MAIN GENERATOR ────────────────────────────────────────────────────────────

def generate_consumers(n: int) -> pd.DataFrame:
    types  = np.random.choice(
        list(CONSUMER_TYPES.keys()),
        size=n,
        p=list(CONSUMER_TYPES.values())
    )
    zones  = np.random.choice(["ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D"], size=n)
    feeder = np.random.choice(["F-01", "F-02", "F-03", "F-04", "F-05"], size=n)

    return pd.DataFrame({
        "consumer_id"  : [f"CONS_{str(i).zfill(4)}" for i in range(1, n + 1)],
        "consumer_type": types,
        "zone"         : zones,
        "feeder_id"    : feeder,
        "sanctioned_load_kw": np.where(
            types == "residential", np.random.uniform(1, 5, n),
            np.where(types == "commercial", np.random.uniform(5, 50, n),
                     np.random.uniform(50, 500, n))
        ).round(2),
    })


def generate_readings(consumers: pd.DataFrame) -> pd.DataFrame:
    start   = datetime(2024, 10, 1)
    records = []

    for _, cons in consumers.iterrows():
        cid   = cons["consumer_id"]
        ctype = cons["consumer_type"]
        mean, std = BASE_LOAD[ctype]

        ts = start
        while ts < start + timedelta(days=DAYS):
            factor = time_of_day_factor(ts.hour, ctype) * weekend_factor(ts.weekday(), ctype)
            energy = max(MIN_LOAD_KWH, np.random.normal(mean * factor, std))

            records.append({
                "consumer_id"  : cid,
                "timestamp"    : ts,
                "energy_kwh"   : round(energy, 4),
                "voltage_v"    : round(np.random.normal(230, 3), 2),
                "current_a"    : round(energy / (230 * 0.25 / 1000), 3),  # P=VI
                "power_factor" : round(np.random.uniform(0.85, 0.99), 3),
                "consumer_type": ctype,
                "zone"         : cons["zone"],
                "feeder_id"    : cons["feeder_id"],
            })
            ts += timedelta(minutes=INTERVAL_MIN)

    return pd.DataFrame(records)


def main():
    print("Generating consumer master data...")
    consumers = generate_consumers(N_CONSUMERS)

    print(f"Generating {DAYS}-day smart meter readings at {INTERVAL_MIN}-min intervals...")
    readings = generate_readings(consumers)

    print("Injecting anomalies...")
    readings = inject_anomalies(readings)

    os.makedirs("data", exist_ok=True)
    consumers.to_csv("data/consumers.csv", index=False)
    readings.to_csv("data/smart_meter_readings.csv", index=False)

    print(f"\n✓ consumers.csv        : {len(consumers):,} rows")
    print(f"✓ smart_meter_readings : {len(readings):,} rows")
    print(f"✓ Anomalies injected   : {readings['is_anomaly'].sum():,} ({readings['is_anomaly'].mean()*100:.1f}%)")
    print("\nData saved to data/")


if __name__ == "__main__":
    main()
