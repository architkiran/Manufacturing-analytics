import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta
from pathlib import Path

# ── Reproducibility ─────────────────────────────────────────────
# Setting a seed means every time you run this script you get the
# exact same dataset. Critical for reproducibility — if a colleague
# runs your script they get identical numbers.
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Configuration ────────────────────────────────────────────────
N_ROWS       = 105_000   # will become ~100K after cleaning
N_MACHINES   = 20
N_OPERATORS  = 35
START_DATE   = datetime(2023, 7, 1)
END_DATE     = datetime(2024, 1, 1)   # 6 months of production

# Output path
OUT_DIR  = Path(__file__).parent.parent / "data"
OUT_DIR.mkdir(exist_ok=True)
RAW_PATH = OUT_DIR / "manufacturing_raw.csv"

# ── Machine IDs ──────────────────────────────────────────────────
# 20 machines across 4 lines (A, B, C, D), 5 machines each
# Real facilities name machines by line + number like this
MACHINE_IDS = [
    f"MCH-{chr(65 + i // 5)}{(i % 5) + 1:02d}"
    for i in range(N_MACHINES)
]
# Result: MCH-A01, MCH-A02 ... MCH-A05, MCH-B01 ... MCH-D05

# ── Operator IDs ─────────────────────────────────────────────────
OPERATOR_IDS = [f"OP-{i:03d}" for i in range(1, N_OPERATORS + 1)]
# Result: OP-001, OP-002 ... OP-035

# ── Product Types ─────────────────────────────────────────────────
# Clean versions — what the data SHOULD look like
PRODUCT_TYPES_CLEAN = [
    "Pro_V1",
    "TP5",
    "AVX",
    "Velocity",
    "DT_TruSoft",
]

# Messy versions — what SCADA systems actually spit out
# Different operators, firmware versions, and data entry errors
# create these variants in real facilities
PRODUCT_TYPES_MESSY = [
    "pro v1",           # lowercase, space
    "Pro V1",           # space instead of underscore
    "ProV1",            # no separator
    "tp5",              # all lowercase
    "TP5 Golf Ball",    # extra words
    "AVX_ball",         # extra suffix
    "velocity",         # lowercase
    "DT TruSoft",       # space instead of underscore
    "dt_trusoft",       # all lowercase
    "UNKNOWN",          # data entry placeholder
    "TBD",              # another placeholder
    "N/A",              # yet another
]

# ── Defect Types ─────────────────────────────────────────────────
DEFECT_TYPES = [
    "Dimensional",       # part is wrong size — tooling drift
    "Surface_Finish",    # scratches, marks — contamination
    "Core_Delamination", # internal separation — material issue
    "Weight_OOS",        # out of spec weight — fill problem
    "Cover_Crack",       # surface fracture — pressure issue
]

# ── Shifts ───────────────────────────────────────────────────────
SHIFTS = ["Day", "Evening", "Night"]


# ── Machine Profiles ─────────────────────────────────────────────
# In a real facility every machine has its own baseline operating
# parameters. MCH-A01 might run hotter than MCH-D05 by design.
# If we ignore this and use global averages, our cleaning and
# analysis steps will produce misleading results.

machine_profiles = {}
for mid in MACHINE_IDS:
    machine_profiles[mid] = {
        "temp_mean":      np.random.uniform(78, 95),   # °C
        "temp_std":       np.random.uniform(2, 6),
        "pressure_mean":  np.random.uniform(4.5, 7.5), # bar
        "pressure_std":   np.random.uniform(0.2, 0.8),
        "vib_mean":       np.random.uniform(1.5, 5.0), # mm/s
        "vib_std":        np.random.uniform(0.3, 1.2),
        "base_defect_rate": np.random.uniform(0.02, 0.12),
    }

# ── Operator Skill Tiers ──────────────────────────────────────────
# Operators are randomly assigned a skill tier.
# Tier A = experienced, Tier C = newer or struggling.
# This creates the operator performance spread we'll find in EDA.
# 50% are Tier A, 35% Tier B, 15% Tier C — realistic distribution.

operator_skill = {
    op: np.random.choice(["A", "B", "C"], p=[0.50, 0.35, 0.15])
    for op in OPERATOR_IDS
}

# How much each tier multiplies the base defect rate
SKILL_MULTIPLIER = {"A": 0.8, "B": 1.0, "C": 1.4}

# ── Helper: Sensor Reading Generator ─────────────────────────────
# Generates one sensor reading for a given machine's profile.
# Most readings are normal — drawn from a bell curve around the
# machine's baseline. But 1.5% of the time we inject an outlier
# (either a spike up or a drop down) to simulate sensor faults
# and real process excursions.

def sensor_reading(mean, std, low_clip, high_clip, outlier_prob=0.015):
    val = np.random.normal(mean, std)

    if np.random.random() < outlier_prob:
        if np.random.random() < 0.65:
            val = mean * np.random.uniform(2.5, 4.0)  # spike up
        else:
            val = mean * np.random.uniform(0.1, 0.3)  # drop down

    return round(float(np.clip(val, low_clip, high_clip)), 3)


# ── Helper: Messy Timestamp Formatter ────────────────────────────
# Real SCADA systems produce timestamps in multiple formats depending
# on firmware version, region settings, and which technician set up
# the machine. We simulate that here.
# 12% of timestamps will use a non-standard format.
# 5% will have a timezone suffix appended inconsistently.

TS_FORMATS = [
    "%Y-%m-%d %H:%M:%S",       # standard     — most rows
    "%Y-%m-%dT%H:%M:%S",       # ISO-ish
    "%m/%d/%Y %H:%M",          # US format, no seconds
    "%d-%b-%Y %H:%M:%S",       # 01-Jul-2023 08:00:00
    "%Y/%m/%d %H:%M:%S",       # slash separators
    "%m-%d-%Y %I:%M %p",       # 12-hour clock
]

TZ_SUFFIXES = [" UTC", " +05:30", " -05:00", " EST", " IST"]

def messy_timestamp(dt):
    if np.random.random() < 0.12:
        fmt = random.choice(TS_FORMATS[1:])   # non-standard
    else:
        fmt = TS_FORMATS[0]                    # standard

    ts = dt.strftime(fmt)

    if np.random.random() < 0.05:
        ts += random.choice(TZ_SUFFIXES)       # inconsistent tz suffix

    return ts

# ── Main Generation Loop ─────────────────────────────────────────
# Each iteration = one sensor reading event from one machine.
# Think of it as one row in the SCADA log — approximately
# one reading per minute per machine across 6 months.

print(f"Generating {N_ROWS:,} rows ...")

rows = []
total_seconds = int((END_DATE - START_DATE).total_seconds())

for i in range(N_ROWS):

    # Random point in time across the 6-month window
    offset_s   = np.random.randint(0, total_seconds)
    event_time = START_DATE + timedelta(seconds=int(offset_s))
    hour       = event_time.hour

    # Derive shift from hour
    if 6 <= hour < 14:
        shift = "Day"
    elif 14 <= hour < 22:
        shift = "Evening"
    else:
        shift = "Night"

    # Pick a machine and operator for this event
    machine_id  = random.choice(MACHINE_IDS)
    operator_id = random.choice(OPERATOR_IDS)
    prof        = machine_profiles[machine_id]
    skill       = operator_skill[operator_id]

    # Product type — 82% clean, 18% messy
    if np.random.random() < 0.18:
        product_type = random.choice(PRODUCT_TYPES_MESSY)
    else:
        product_type = random.choice(PRODUCT_TYPES_CLEAN)

    # Sensor readings — each drawn from that machine's profile
    temperature   = sensor_reading(prof["temp_mean"],     prof["temp_std"],     20,  400)
    pressure      = sensor_reading(prof["pressure_mean"], prof["pressure_std"],  0,   25)
    vibration     = sensor_reading(prof["vib_mean"],      prof["vib_std"],       0,   50)
    humidity      = round(float(np.clip(np.random.normal(55, 10), 10, 95)), 1)
    cycle_time    = round(float(np.clip(np.random.normal(42,  5), 10, 120)), 2)

    # Defect logic ────────────────────────────────────────────────
    # Defect probability = machine base rate × operator skill
    # PLUS a penalty when sensors are outside normal range.
    # This is the correlation we'll discover in EDA.
    base_rate = prof["base_defect_rate"] * SKILL_MULTIPLIER[skill]

    temp_z  = abs(temperature - prof["temp_mean"])  / (prof["temp_std"]  + 1e-9)
    press_z = abs(pressure    - prof["pressure_mean"]) / (prof["pressure_std"] + 1e-9)
    vib_z   = abs(vibration   - prof["vib_mean"])   / (prof["vib_std"]   + 1e-9)

    sensor_penalty = (
        0.04 * (temp_z  > 2.5) +
        0.06 * (press_z > 2.5) +
        0.08 * (vib_z   > 2.5)
    )

    defect_prob = min(base_rate + sensor_penalty, 0.60)
    defect_flag = int(np.random.random() < defect_prob)

    if defect_flag == 1:
        defect_type = random.choice(DEFECT_TYPES)
        scrap_flag  = int(np.random.random() < 0.35)
    else:
        defect_type = None
        scrap_flag  = 0

    # Batch ID — changes every ~240 readings (~4 hour production run)
    batch_id = f"BATCH-{(i // 240) + 1:05d}"

    # Maintenance flag — rare planned downtime event
    maint_flag = int(np.random.random() < 0.0003)

    rows.append({
        "event_id":       f"EVT-{i:07d}",
        "timestamp":      messy_timestamp(event_time),
        "machine_id":     machine_id,
        "batch_id":       batch_id,
        "operator_id":    operator_id,
        "shift":          shift,
        "product_type":   product_type,
        "temperature_c":  temperature,
        "pressure_bar":   pressure,
        "vibration_mm_s": vibration,
        "humidity_pct":   humidity,
        "cycle_time_s":   cycle_time,
        "defect_flag":    defect_flag,
        "defect_type":    defect_type,
        "scrap_flag":     scrap_flag,
        "maint_flag":     maint_flag,
    })

df = pd.DataFrame(rows)
print(f"Base rows generated: {len(df):,}")

# ── Inject Data Quality Issues ────────────────────────────────────
# Everything below is INTENTIONAL corruption.
# These mirror the exact problems you find in real SCADA/MES exports.
# The cleaning pipeline will fix each one systematically.

print("Injecting data quality issues ...")

# 1. MISSING VALUES ───────────────────────────────────────────────
# Different columns have different missing rates — on purpose.
# Sensor columns drop out due to network timeouts on the OT network.
# humidity_pct is highest because older machines don't have that sensor.
# operator_id gaps happen during shift handovers.

missing_config = {
    "temperature_c":  0.03,   # 3%  — sensor dropout
    "pressure_bar":   0.025,  # 2.5%
    "vibration_mm_s": 0.04,   # 4%  — most common sensor fault
    "humidity_pct":   0.08,   # 8%  — older machines lack this sensor
    "cycle_time_s":   0.02,   # 2%
    "operator_id":    0.015,  # 1.5% — shift handover gaps
    "shift":          0.01,   # 1%
}

for col, rate in missing_config.items():
    mask = np.random.random(len(df)) < rate
    df.loc[mask, col] = np.nan
    print(f"  {col:<22} {mask.sum():>5,} nulls injected ({rate*100:.1f}%)")

# 2. DUPLICATE ROWS ───────────────────────────────────────────────
# Duplicates come from ETL pipelines that re-send data when a
# network ACK fails. About 1.5% duplication is realistic.

n_dupes = int(len(df) * 0.015)
dupe_rows = df.sample(n=n_dupes, random_state=SEED)
df = pd.concat([df, dupe_rows], ignore_index=True)
print(f"  {n_dupes:,} duplicate rows injected → total {len(df):,} rows")

# 3. SHUFFLE ──────────────────────────────────────────────────────
# Shuffle so duplicates aren't all bunched at the end.
# Real pipeline data arrives interleaved, not in neat blocks.

df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

# ── Save ──────────────────────────────────────────────────────────
df.to_csv(RAW_PATH, index=False)

print(f"\nDone.")
print(f"Saved {len(df):,} rows → {RAW_PATH}")
print(f"\nColumn list:")
for col in df.columns:
    print(f"  {col}")
print(f"\nNull counts:")
print(df.isnull().sum()[df.isnull().sum() > 0].to_string())
print(f"\nProduct type sample (top 10):")
print(df["product_type"].value_counts().head(10).to_string())