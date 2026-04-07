import numpy as np
import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:.3f}".format)

# ── Paths ────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
RAW_PATH   = BASE_DIR / "data" / "manufacturing_raw.csv"
CLEAN_PATH = BASE_DIR / "data" / "manufacturing_clean.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# ── Audit Log ────────────────────────────────────────────────────
# Every cleaning decision gets logged to both the terminal AND a
# text file. In a real job this report goes to your manager or
# the data engineering team so they can fix the source system.

log_lines = []

def log(msg=""):
    print(msg)
    log_lines.append(msg)

# ── Load ─────────────────────────────────────────────────────────
log("=" * 60)
log("MANUFACTURING DATA CLEANING PIPELINE")
log("=" * 60)

df = pd.read_csv(RAW_PATH, low_memory=False)

log(f"\n[LOAD] {len(df):,} rows × {df.shape[1]} columns")
log(f"       Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
log(f"\n[LOAD] Null counts per column:")
for col, n in df.isnull().sum().items():
    pct = n / len(df) * 100
    log(f"       {col:<22} {n:>6,}  ({pct:4.1f}%)")
    
    # ── Step 1: Remove Duplicates ─────────────────────────────────────
# WHY: Duplicate rows inflate defect counts and distort every
# aggregate — defect rate, rolling averages, machine rankings.
# A machine that produced 1,000 parts looks like it produced 1,015.
#
# TWO kinds of duplicates:
# (a) Exact duplicates — every column identical (pipeline retransmit)
# (b) event_id duplicates — same ID, minor payload difference
#     We keep the first arrival for (b).

log("\n" + "─" * 60)
log("[1] DUPLICATE REMOVAL")

before = len(df)
df = df.drop_duplicates()
exact_removed = before - len(df)
log(f"    Exact duplicates removed:    {exact_removed:,}")

before = len(df)
df = df.drop_duplicates(subset=["event_id"], keep="first")
id_removed = before - len(df)
log(f"    event_id duplicates removed: {id_removed:,}")
log(f"    Rows remaining:              {len(df):,}")

# ── Step 2: Timestamp Parsing ─────────────────────────────────────
# WHY: The timestamp column has 6 different formats plus random
# timezone suffixes. Until we parse it into a real datetime object
# it's just a string — you can't sort by it, resample by week,
# or extract hour/shift from it.
#
# STRATEGY:
# 1. Strip timezone suffixes first (we normalize to timezone-naive)
# 2. Parse with pd.to_datetime(errors="coerce") — anything that
#    still can't be parsed becomes NaT (Not a Time)
# 3. Drop rows where timestamp is NaT — time is the spine of all
#    time-series analysis, an unfixable timestamp means the row
#    is useless for our purposes

log("\n" + "─" * 60)
log("[2] TIMESTAMP PARSING")

# Strip timezone suffixes
tz_patterns = [" UTC", " EST", " IST", "+05:30", "-05:00"]
for pat in tz_patterns:
    df["timestamp"] = df["timestamp"].astype(str).str.replace(pat, "", regex=False)

df["timestamp"] = df["timestamp"].str.strip()

# Parse — anything unparseable becomes NaT
before = len(df)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
nat_count = df["timestamp"].isna().sum()
log(f"    Unparseable timestamps (NaT): {nat_count:,}")

# Drop NaT rows
df = df.dropna(subset=["timestamp"])
log(f"    Rows dropped (NaT):           {before - len(df):,}")
log(f"    Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")

# Extract time features NOW while timestamp is clean
# Doing this here means every downstream step has these columns
df["date"]        = df["timestamp"].dt.date
df["hour"]        = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.day_name()
df["week"]        = df["timestamp"].dt.isocalendar().week.astype(int)
df["month"]       = df["timestamp"].dt.to_period("M").astype(str)

# Recompute shift from parsed hour — overrides the raw messy column
df["shift"] = df["hour"].apply(
    lambda h: "Day" if 6 <= h < 14 else ("Evening" if 14 <= h < 22 else "Night")
)
log(f"    Shift recomputed from parsed hour (overrides raw column)")
log(f"    Time features extracted: date, hour, day_of_week, week, month")

# ── Step 3: Category Standardization ──────────────────────────────
# WHY: Right now "Pro_V1" and "Pro V1" and "ProV1" are three
# separate categories. A Power BI bar chart would show 14 bars
# instead of 5. A GROUP BY would silently undercount every product.
# This is the kind of error that reaches a VP in a QBR report.
#
# STRATEGY: Explicit mapping dictionary — not fuzzy matching.
# Fuzzy matching (similarity scoring) can silently merge things
# that should stay separate. An explicit dict is auditable —
# a domain expert can read it and verify every mapping is correct.

log("\n" + "─" * 60)
log("[3] CATEGORY STANDARDIZATION")

PRODUCT_MAP = {
    # Clean variants → standard name
    "Pro_V1":       "Pro_V1",
    "TP5":          "TP5",
    "AVX":          "AVX",
    "Velocity":     "Velocity",
    "DT_TruSoft":   "DT_TruSoft",
    # Messy variants → standard name
    "pro v1":       "Pro_V1",
    "Pro V1":       "Pro_V1",
    "ProV1":        "Pro_V1",
    "tp5":          "TP5",
    "TP5 Golf Ball":"TP5",
    "AVX_ball":     "AVX",
    "velocity":     "Velocity",
    "DT TruSoft":   "DT_TruSoft",
    "dt_trusoft":   "DT_TruSoft",
    # Garbage placeholders → drop
    "UNKNOWN":      "__DROP__",
    "TBD":          "__DROP__",
    "N/A":          "__DROP__",
}

# Keep the raw value for the audit trail before we overwrite it
df["product_type_raw"] = df["product_type"]

before = len(df)
df["product_type"] = df["product_type"].map(PRODUCT_MAP)

# Count what couldn't be mapped (genuinely unknown values)
unmapped = df["product_type"].isna().sum()
drop_mask = df["product_type"] == "__DROP__"

log(f"    Unmapped values (not in dict): {unmapped:,}")
log(f"    Placeholder rows to drop:      {drop_mask.sum():,}")

# Drop placeholders and unmapped
df = df[df["product_type"] != "__DROP__"]
df = df.dropna(subset=["product_type"])

log(f"    Rows removed:                  {before - len(df):,}")
log(f"    Rows remaining:                {len(df):,}")
log(f"    Final product_type counts:")
for val, cnt in df["product_type"].value_counts().items():
    log(f"      {val:<20} {cnt:,}")

# Fix defect_type / defect_flag logic inconsistencies
# defect_flag=0 should NEVER have a defect_type
# defect_flag=1 should ALWAYS have a defect_type
bad_type = (df["defect_flag"] == 0) & (df["defect_type"].notna())
df.loc[bad_type, "defect_type"] = None

missing_type = (df["defect_flag"] == 1) & (df["defect_type"].isna())
df.loc[missing_type, "defect_type"] = "Unclassified"

log(f"\n    defect_type logic fixes:")
log(f"      flag=0 but had defect_type (cleared):  {bad_type.sum():,}")
log(f"      flag=1 but missing defect_type (filled): {missing_type.sum():,}")

# Standardize shift capitalisation
df["shift"] = df["shift"].str.strip().str.title()


# ── Step 4: Missing Value Imputation ──────────────────────────────
# WHY: We can't run correlations, rolling averages, or build Power BI
# visuals on columns full of nulls. We need to fill them.
#
# WHY PER-MACHINE MEDIAN (not global mean):
# Each machine has its own temperature baseline. MCH-A01 runs at
# ~84°C, MCH-D05 at ~94°C. If we impute a null on MCH-A01 with
# the global mean (~89°C), we've introduced a 5-degree error that
# didn't exist before. Per-machine median preserves each machine's
# actual operating profile.
#
# WHY MEDIAN (not mean):
# Sensor data has outliers — spikes up to 3-4× normal values.
# The mean gets pulled toward those spikes. The median is robust.

log("\n" + "─" * 60)
log("[4] MISSING VALUE IMPUTATION")

SENSOR_COLS = [
    "temperature_c",
    "pressure_bar",
    "vibration_mm_s",
    "humidity_pct",
    "cycle_time_s",
]

# Compute per-machine median for each sensor column ONCE
# (before we start filling — we don't want imputed values
#  affecting the medians we use to impute)
machine_medians = df.groupby("machine_id")[SENSOR_COLS].median()

for col in SENSOR_COLS:
    null_mask = df[col].isna()
    null_count = null_mask.sum()
    if null_count == 0:
        continue

    # Fill each null with that row's machine median
    def fill_row(row):
        mid = row["machine_id"]
        if mid in machine_medians.index:
            return machine_medians.loc[mid, col]
        return df[col].median()   # fallback: global median

    df.loc[null_mask, col] = df[null_mask].apply(fill_row, axis=1)

    # If any nulls remain (edge case), fill with global median
    still_null = df[col].isna().sum()
    if still_null > 0:
        df[col] = df[col].fillna(df[col].median())

    log(f"    {col:<22} {null_count:,} nulls → per-machine median")

# operator_id — fill with "UNKNOWN_OP"
# WHY: We can't guess which operator it was. Dropping these rows
# loses valid sensor data. "UNKNOWN_OP" is a real category —
# it represents shift-gap readings with no logged operator.
null_op = df["operator_id"].isna().sum()
df["operator_id"] = df["operator_id"].fillna("UNKNOWN_OP")
log(f"    {'operator_id':<22} {null_op:,} nulls → 'UNKNOWN_OP'")

# ── Step 5: Outlier Detection & Winsorization ─────────────────────
# WHY: A temperature spike of 380°C in a process that runs at 85°C
# will destroy rolling averages, skew correlations, and make every
# chart unreadable. We need to handle it.
#
# WHY WINSORIZE (cap) instead of DELETE:
# Deleting an outlier row removes the surrounding context too.
# If a machine spikes at 08:15 and produces a defect at 08:19,
# deleting the 08:15 row breaks that causal link. Capping at the
# whisker preserves the event while limiting its statistical damage.
#
# WHY 3×IQR (not 2×IQR or z-score):
# 3×IQR is the standard in Statistical Process Control (SPC).
# It's conservative — it only flags genuine extremes, not normal
# process variation. 2×IQR would flag too many legitimate readings.
#
# WHY PER-MACHINE (not global):
# MCH-D05 runs at 94°C nominal. A reading of 115°C is an outlier
# for that machine. But 115°C might be completely normal for a
# different machine. A global IQR would miss this entirely.

log("\n" + "─" * 60)
log("[5] OUTLIER DETECTION & WINSORIZATION (3×IQR per machine)")

df["is_outlier"] = 0

for col in SENSOR_COLS:
    total_capped = 0

    for machine, grp in df.groupby("machine_id"):
        q1  = grp[col].quantile(0.25)
        q3  = grp[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 3.0 * iqr
        upper = q3 + 3.0 * iqr

        mask_low  = (df["machine_id"] == machine) & (df[col] < lower)
        mask_high = (df["machine_id"] == machine) & (df[col] > upper)
        mask_any  = mask_low | mask_high

        # Flag the row as containing an outlier reading
        df.loc[mask_any, "is_outlier"] = 1

        # Cap at the whiskers
        df.loc[mask_low,  col] = lower
        df.loc[mask_high, col] = upper

        total_capped += mask_any.sum()

    log(f"    {col:<22} {total_capped:,} readings capped")

log(f"\n    Total rows flagged is_outlier=1: {df['is_outlier'].sum():,}")
log(f"    ({df['is_outlier'].mean()*100:.1f}% of dataset)")


# ── Step 6: Feature Engineering ───────────────────────────────────
# WHY: Raw sensor readings answer "what happened."
# Engineered features answer "is this abnormal?" and "is it
# getting worse?" These are the columns that drive executive KPIs
# and the predictive alert system.

log("\n" + "─" * 60)
log("[6] FEATURE ENGINEERING")

# Sort chronologically per machine — required for window functions
df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

# ── 6a. Z-scores per machine ─────────────────────────────────────
# WHY: A vibration reading of 4.2 mm/s means nothing in isolation.
# A vibration reading that is 2.8 standard deviations above THAT
# machine's normal is immediately actionable.
for col in ["temperature_c", "vibration_mm_s", "pressure_bar"]:
    mean = df.groupby("machine_id")[col].transform("mean")
    std  = df.groupby("machine_id")[col].transform("std")
    short = col.split("_")[0]   # "temperature", "vibration", "pressure"
    df[f"{short}_zscore"] = ((df[col] - mean) / (std + 1e-9)).round(3)

log("    Z-scores computed: temperature, vibration, pressure (per machine)")

# ── 6b. Rolling 1-hour defect rate per machine ───────────────────
# WHY: The single most important operational KPI on a plant floor.
# "Are we getting worse RIGHT NOW?" — the rolling rate answers that.
# Window = 60 rows ≈ 60 minutes at 1 reading/min per machine.
df["defect_rate_1h"] = (
    df.groupby("machine_id")["defect_flag"]
      .transform(lambda x: x.rolling(window=60, min_periods=10).mean())
      .round(4)
)
log("    Rolling 1-hr defect rate computed (60-row window per machine)")

# ── 6c. Rolling 30-min temperature average ───────────────────────
# WHY: Instantaneous temperature is noisy. A 30-min smoothed value
# reveals slow drift (tooling wear) that single readings hide.
df["temp_rolling_30m"] = (
    df.groupby("machine_id")["temperature_c"]
      .transform(lambda x: x.rolling(window=30, min_periods=5).mean())
      .round(3)
)
log("    Rolling 30-min temperature average computed")

# ── 6d. Batch-level defect summary ───────────────────────────────
# WHY: Individual readings are noisy. Batch-level aggregates show
# whether a whole production run was problematic — which is how
# quality engineers actually investigate issues.
batch_stats = (
    df.groupby("batch_id")
      .agg(
          batch_defect_pct=("defect_flag",   "mean"),
          batch_scrap_pct= ("scrap_flag",    "mean"),
          batch_size=      ("defect_flag",   "count"),
          batch_avg_temp=  ("temperature_c", "mean"),
          batch_avg_vib=   ("vibration_mm_s","mean"),
      )
      .round(4)
      .reset_index()
)
df = df.merge(batch_stats, on="batch_id", how="left")
log(f"    Batch-level stats merged ({len(batch_stats):,} unique batches)")

# ── 6e. OEE Quality Proxy ────────────────────────────────────────
# WHY: OEE (Overall Equipment Effectiveness) is the gold standard
# manufacturing KPI. Full OEE = Availability × Performance × Quality.
# We don't have downtime data so we compute the Quality component:
# OEE Quality = 1 − defect_rate
df["oee_quality_proxy"] = (
    1 - df["defect_rate_1h"].fillna(df["defect_flag"])
).round(4)
log("    OEE quality proxy computed (1 − rolling defect rate)")

log(f"\n    Engineered columns added:")
new_cols = ["temperature_zscore", "vibration_zscore", "pressure_zscore",
            "defect_rate_1h", "temp_rolling_30m", "batch_defect_pct",
            "batch_scrap_pct", "batch_size", "batch_avg_temp",
            "batch_avg_vib", "oee_quality_proxy"]
for c in new_cols:
    log(f"      {c}")
    
    # ── Step 7: Data Type Optimization ────────────────────────────────
# WHY: Pandas reads everything as float64 or object by default.
# Correct dtypes reduce memory usage significantly and prevent
# Power BI from misreading columns (e.g. treating a 0/1 flag
# as a decimal number instead of a whole number).

log("\n" + "─" * 60)
log("[7] DATA TYPE OPTIMIZATION")

# Categorical columns — saves memory on repeated string values
cat_cols = ["machine_id", "operator_id", "product_type",
            "defect_type", "shift", "day_of_week"]
for col in cat_cols:
    df[col] = df[col].astype("category")

# Integer flags
for col in ["defect_flag", "scrap_flag", "maint_flag", "is_outlier"]:
    df[col] = df[col].astype("int8")

# Float sensors — float32 is enough precision, saves memory vs float64
for col in SENSOR_COLS:
    df[col] = df[col].astype("float32")

mem_after = df.memory_usage(deep=True).sum() / 1e6
log(f"    Memory after optimization: {mem_after:.1f} MB")


# ── Step 8: Final Validation ──────────────────────────────────────
log("\n" + "─" * 60)
log("[8] FINAL VALIDATION")

# Check for any remaining nulls in key columns
key_cols = ["timestamp", "machine_id", "product_type",
            "defect_flag"] + SENSOR_COLS
null_check = df[key_cols].isnull().sum()
remaining_nulls = null_check[null_check > 0]

if len(remaining_nulls) == 0:
    log("    No nulls in key columns. Pipeline complete.")
else:
    log(f"    WARNING — remaining nulls:")
    log(remaining_nulls.to_string())

log(f"\n    Final shape:          {df.shape[0]:,} rows × {df.shape[1]} columns")
log(f"    Rows removed total:   {106_575 - len(df):,} ({(106_575 - len(df))/106_575*100:.1f}%)")
log(f"    Defect rate:          {df['defect_flag'].mean():.2%}")
log(f"    Scrap rate:           {df['scrap_flag'].mean():.2%}")
log(f"    Outlier rate:         {df['is_outlier'].mean():.2%}")
log(f"    Unique machines:      {df['machine_id'].nunique()}")
log(f"    Unique operators:     {df['operator_id'].nunique()}")
log(f"    Unique batches:       {df['batch_id'].nunique()}")


# ── Save Clean CSV ────────────────────────────────────────────────
# Drop the raw audit column — keep the cleaned version only
df = df.drop(columns=["product_type_raw"], errors="ignore")
df.to_csv(CLEAN_PATH, index=False)
log(f"\n    Saved → {CLEAN_PATH}")


# ── Save Cleaning Report ──────────────────────────────────────────
report_path = REPORT_DIR / "cleaning_report.txt"
with open(report_path, "w") as f:
    f.write("\n".join(log_lines))
log(f"    Report → {report_path}")

log("\n" + "=" * 60)
log("PIPELINE COMPLETE")
log("=" * 60)