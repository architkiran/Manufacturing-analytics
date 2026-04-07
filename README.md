# Manufacturing Quality Analytics Dashboard

An end-to-end data analytics project simulating a real manufacturing quality
management system (QMS). Built to demonstrate skills relevant to data analyst
roles at companies like Evolv Technology, Acushnet (Titleist), and similar
manufacturing / industrial analytics environments.

---

## Project Summary

| Dimension | Detail |
|---|---|
| Raw dataset | 106,575 rows generated with intentional quality issues |
| Clean dataset | 88,294 rows × 34 columns after 8-step cleaning pipeline |
| Rows removed | 18,281 (17.2%) — all documented with reason |
| Machines | 20 across 4 production lines (MCH-A01 … MCH-D05) |
| Operators | 35 technicians with simulated skill tiers |
| Sensors | Temperature, pressure, vibration, humidity, cycle time |
| Date range | Jul 2023 – Dec 2023 (6 months of production) |
| Fleet defect rate | 7.49% (target: 3.0%) |
| Scrap rate | 2.59% |

---

## Repository Structure

```
manufacturing-analytics/
│
├── data/
│   ├── manufacturing_raw.csv         ← generated raw data (with quality issues)
│   └── manufacturing_clean.csv       ← cleaned, feature-engineered dataset
│
├── scripts/
│   ├── generate_data.py              ← Phase 1: dataset generation
│   ├── clean_data.py                 ← Phase 2: 8-step cleaning pipeline
│   └── eda.py                        ← Phase 3: EDA and chart generation
│
├── charts/
│   ├── 01_defect_trend.png           ← weekly defect rate vs target
│   ├── 02_machine_performance.png    ← machine ranking + vibration scatter
│   ├── 03_correlation_heatmap.png    ← sensor vs quality correlations
│   ├── 04_operator_performance.png   ← operator defect rate distribution
│   ├── 05_shift_product_heatmap.png  ← shift × product type cross-tab
│   └── 06_sensor_distributions.png  ← defective vs non-defective sensor data
│
├── reports/
│   └── cleaning_report.txt           ← full audit log of every cleaning decision
│
└── README.md
```

---

## Quick Start

```bash
# 1. Clone the repo and enter the project folder
git clone https://github.com/yourusername/manufacturing-analytics.git
cd manufacturing-analytics

# 2. Create and activate a virtual environment (macOS / Linux)
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install pandas numpy matplotlib

# 4. Generate the raw dataset (~30 seconds)
python3 scripts/generate_data.py

# 5. Run the cleaning pipeline
python3 scripts/clean_data.py

# 6. Run EDA and generate all 6 charts
python3 scripts/eda.py
```

No other dependencies required. Python 3.8+ compatible. Tested on macOS.

---

## Phase 1: Dataset Design

The schema mirrors fields from a real MES (Manufacturing Execution System)
and SCADA layer. Every column maps to something a quality engineer or
process analyst would actually use in production.

### Raw columns (16)

| Column | Type | Description |
|---|---|---|
| `event_id` | string | UUID — primary key per sensor reading |
| `timestamp` | datetime | Intentionally messy in raw data (6 formats + tz suffixes) |
| `machine_id` | category | 20 machines across 4 lines: MCH-A01 … MCH-D05 |
| `batch_id` | string | Groups readings per ~4-hour production run |
| `operator_id` | category | 35 technicians with A/B/C skill tiers |
| `shift` | category | Day / Evening / Night |
| `product_type` | category | 5 Titleist ball variants — messy in raw (14 variants) |
| `temperature_c` | float | Process temperature in °C |
| `pressure_bar` | float | Clamp/injection pressure in bar |
| `vibration_mm_s` | float | Bearing vibration in mm/s |
| `humidity_pct` | float | Relative humidity % |
| `cycle_time_s` | float | Seconds per part produced |
| `defect_flag` | int | 1 = part failed QC gate |
| `defect_type` | category | Dimensional / Surface / Core / Weight / Cover |
| `scrap_flag` | int | 1 = part scrapped (no rework possible) |
| `maint_flag` | int | 1 = planned maintenance event |

### Engineered columns added in cleaning (18)

| Column | Description |
|---|---|
| `date` | Date extracted from timestamp |
| `hour` | Hour of day (0–23) |
| `day_of_week` | Monday … Sunday |
| `week` | ISO week number |
| `month` | Year-month period string |
| `is_outlier` | 1 = sensor reading capped by 3×IQR Winsorization |
| `temperature_zscore` | Normalised temp deviation per machine baseline |
| `vibration_zscore` | Normalised vibration deviation per machine baseline |
| `pressure_zscore` | Normalised pressure deviation per machine baseline |
| `defect_rate_1h` | Rolling 1-hour defect rate (60-row window per machine) |
| `temp_rolling_30m` | 30-minute smoothed temperature per machine |
| `batch_defect_pct` | Defect % for the full batch |
| `batch_scrap_pct` | Scrap % for the full batch |
| `batch_size` | Total readings in the batch |
| `batch_avg_temp` | Average temperature for the batch |
| `batch_avg_vib` | Average vibration for the batch |
| `oee_quality_proxy` | 1 − rolling defect rate (OEE quality component) |

---

## Phase 2: Cleaning Pipeline

`scripts/clean_data.py` runs 8 documented steps. Every decision is logged
to `reports/cleaning_report.txt`.

### Step-by-step decisions

**Step 1 — Duplicate removal**
1,575 exact duplicates removed (ETL pipeline retransmission).
Zero event_id-level duplicates on top of that.

**Step 2 — Timestamp parsing**
6 different timestamp formats in raw data (different PLC firmware versions).
Timezone suffixes stripped, parsed with `pd.to_datetime(errors="coerce")`.
12,608 rows with unparseable timestamps dropped — time is the spine of
all time-series analysis, an unfixable timestamp makes a row useless.
Shift recomputed from the parsed hour rather than trusting the raw column.

**Step 3 — Category standardization**
`product_type` had 14 variants for 5 products (e.g. "Pro_V1", "pro v1",
"ProV1", "Pro V1"). Fixed using an explicit mapping dictionary — not fuzzy
matching, which can silently merge categories that should stay separate.
Placeholder values ("UNKNOWN", "TBD", "N/A") dropped.

**Step 4 — Missing value imputation**
Sensor nulls filled with per-machine median (not global median).
Reason: each machine has its own temperature/pressure/vibration baseline.
Using the global mean would introduce a systematic error for machines
running above or below average. Median chosen over mean because sensor
data contains outlier spikes that pull the mean.
`operator_id` nulls filled with "UNKNOWN_OP" — cannot guess the operator,
but the sensor data in that row is still valid and worth keeping.

**Step 5 — Outlier detection and Winsorization**
3×IQR bounds computed per machine per sensor column (100 separate checks).
Outliers capped at whiskers rather than deleted — deleting an outlier row
removes surrounding time-series context. All capped rows flagged
`is_outlier=1` so downstream users can filter if needed.
3,566 rows flagged (4.0% of dataset).

**Step 6 — Feature engineering**
Z-scores, rolling window statistics, batch-level aggregates, and OEE
quality proxy computed. See engineered columns table above.

**Step 7 — Data type optimization**
Categorical dtypes for string columns, int8 for flags, float32 for sensors.
Memory reduced from 53.9 MB to 36.1 MB (33% reduction, no data lost).

**Step 8 — Final validation**
Zero nulls in all key columns confirmed before save.

---

## Phase 3: Key EDA Insights

**1. Fleet defect rate is 2.5× above target**
7.49% fleet average against a 3.0% industry benchmark.
The gap is consistent across all 6 months — not a one-time event.

**2. Machine-level variation is the primary driver**
MCH-B05 runs at 12.3% defect rate. MCH-A01 runs at 2.6%.
That 9.7pp spread across machines doing the same job represents a
significant cost difference in scrap and rework per shift.

**3. Vibration is the leading indicator**
Machines with higher average vibration cluster in the high-defect
zone of the scatter plot. The individual-reading correlation is weak
(r=0.019) because a single bad reading does not cause a defect —
sustained excursions do. Machine-level aggregation reveals the pattern
that row-level correlation misses.

**4. Operator spread of 5.0pp is actionable**
Best operator (OP-014) at 5.8%, worst (OP-001) at 10.8%.
Both ran approximately 2,450 parts — volume is not the explanation.
A coaching program closing 50% of this gap would reduce fleet
defect rate by an estimated 2.5pp.

**5. Shift effect is not significant**
Night shift avg: 7.5%, Day shift avg: 7.6%. Difference: -0.1pp.
The assumption that night shift drives quality problems did not hold
in this dataset. Product type showed more variation than shift.
Following the data rather than the assumption is the finding.

---

## Power BI Dashboard

Built on `manufacturing_clean.csv`. Three pages:

**Page 1 — Executive overview**
KPI cards (defect rate, total parts, scrap rate, OEE).
Weekly defect trend with 4-week rolling average and 3% target line.
Machine ranking bar chart. Shift × product heatmap.

**Page 2 — Machine analytics**
Vibration vs defect rate bubble chart (the key leading indicator visual).
Machine health matrix (Critical / Watch / On Target tiers).
Per-machine defect trend over time.

**Page 3 — Operator performance**
Operator defect rate distribution histogram.
Best vs worst operator comparison.
Shift × product clustered bar chart.

### Core DAX measures

```dax
Defect Rate =
DIVIDE(SUM(data[defect_flag]), COUNTROWS(data), 0)

Scrap Rate =
DIVIDE(SUM(data[scrap_flag]), COUNTROWS(data), 0)

OEE Quality Proxy =
1 - [Defect Rate]

Defect Rate vs Target =
[Defect Rate] - 0.03

Rolling 4-Week Defect Rate =
CALCULATE(
    [Defect Rate],
    DATESINPERIOD(DateTable[Date], LASTDATE(DateTable[Date]), -28, DAY)
)

Defect Rate Status =
SWITCH(
    TRUE(),
    [Defect Rate] > 0.08, "Critical",
    [Defect Rate] > 0.05, "Watch",
    "On Target"
)

Estimated Scrap Cost =
COUNTROWS(FILTER(data, data[scrap_flag] = 1)) * 3.50
```

---

## Interview Talking Points

**"Walk me through your cleaning pipeline."**
"I had five categories of issues: duplicates from ETL retransmission,
timestamp format inconsistencies from different PLC firmware versions,
category fragmentation in the product type field, sensor dropouts creating
missing values, and outlier spikes from sensor faults. Each one has a
different fix — duplicates get deduped, timestamps get parsed with error
coercion and unparseable rows dropped, categories get an explicit mapping
dictionary, sensor nulls get per-machine median imputation, and outliers
get 3×IQR Winsorization rather than deletion so we preserve time-series
context."

**"What was your most important finding?"**
"The 9.7 percentage point spread between the worst and best machines doing
the same job. MCH-B05 at 12.3% vs MCH-A01 at 2.6%. When you plot average
vibration against defect rate at the machine level you see a clear pattern —
the high-vibration machines are the high-defect machines. That points to
bearing wear as a root cause and predictive maintenance scheduling as the
intervention."

**"How would this help a manufacturing company?"**
"Three ways. Operationally, the rolling defect rate dashboard replaces
end-of-shift paper reports with a real-time view. Proactively, the
vibration-to-defect relationship enables maintenance scheduling before
a machine produces a bad batch instead of after. Financially, attaching
a unit scrap cost to the scrap flag answers what quality failures cost
this week in dollar terms — which is the number executives act on."

---

## Resume Bullet Points

- Designed and cleaned a 100K-row simulated manufacturing dataset across
  8 documented pipeline steps; removed 17.2% of records through duplicate
  removal, timestamp normalization, and category standardization, producing
  a 34-column analytical dataset with zero residual nulls in key columns.

- Engineered 18 domain-specific features including per-machine vibration
  z-scores and rolling 1-hour defect rates; identified a 9.7pp defect rate
  spread across 20 machines and a 5.0pp operator performance gap, providing
  quantified targets for maintenance and training interventions.

- Built a 3-page Power BI executive dashboard with DAX-calculated KPIs
  including fleet defect rate, OEE proxy, and scrap rate with cross-filtering
  slicers; surfaced vibration as a leading indicator of defect events enabling
  predictive maintenance scheduling recommendations.

---

## Technologies

Python 3.8+ · Pandas · NumPy · Matplotlib · Power BI Desktop

---

## Dependencies

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
```

Install with:

```bash
pip install pandas numpy matplotlib
```

---

*Built as a portfolio project demonstrating manufacturing data analytics
skills relevant to roles at Evolv Technology, Acushnet (Titleist),
and similar industrial analytics environments.*
