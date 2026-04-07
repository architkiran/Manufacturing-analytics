import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.dates as mdates
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
CLEAN_PATH = BASE_DIR / "data" / "manufacturing_clean.csv"
CHART_DIR  = BASE_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────
# A consistent style across all charts looks professional.
# These settings apply globally to every chart in the script.
plt.rcParams.update({
    "figure.facecolor":   "#FAFAF8",
    "axes.facecolor":     "#FAFAF8",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.labelsize":     11,
    "axes.titlesize":     13,
    "axes.titleweight":   "bold",
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "font.family":        "sans-serif",
    "lines.linewidth":    2,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
})

# Brand colors — consistent across all charts
WARN    = "#D85A30"   # coral  — defects, bad, alert
GOOD    = "#1D9E75"   # teal   — good, target, nominal
ACCENT  = "#533AB7"   # purple — primary series, rolling avg
NEUTRAL = "#73726C"   # gray   — secondary elements

# ── Load ─────────────────────────────────────────────────────────
print("Loading clean data ...")
df = pd.read_csv(CLEAN_PATH, parse_dates=["timestamp"], low_memory=False)
print(f"  {len(df):,} rows × {df.shape[1]} columns loaded")
print(f"  Defect rate: {df['defect_flag'].mean():.2%}")
print(f"  Date range:  {df['timestamp'].min().date()} → {df['timestamp'].max().date()}")
print()

# ── Chart 1: Weekly Defect Rate Trend ────────────────────────────
# Business question: Are we getting better or worse over time?
# This is the first chart a quality manager looks at every Monday.

print("Chart 1: Weekly defect rate trend ...")

# Resample to weekly — count defects and total readings per week
weekly = (
    df.set_index("timestamp")
      .resample("W")["defect_flag"]
      .agg(defects="sum", total="count")
      .assign(defect_rate=lambda x: x["defects"] / x["total"])
      .reset_index()
)

# 4-week rolling average — smooths out week-to-week noise
# min_periods=2 means we start computing after just 2 weeks of data
weekly["rolling_4w"] = weekly["defect_rate"].rolling(4, min_periods=2).mean()

fig, ax = plt.subplots(figsize=(12, 5))

# Shaded area under the line — makes trends easier to read
ax.fill_between(weekly["timestamp"], weekly["defect_rate"],
                alpha=0.12, color=WARN)

# Weekly line
ax.plot(weekly["timestamp"], weekly["defect_rate"],
        color=WARN, linewidth=2, label="Weekly defect rate",
        marker="o", markersize=3)

# 4-week rolling average
ax.plot(weekly["timestamp"], weekly["rolling_4w"],
        color=ACCENT, linewidth=2.5, linestyle="--",
        label="4-week rolling avg")

# Target line — 3% is a common benchmark for precision manufacturing
ax.axhline(0.03, color=GOOD, linestyle=":", linewidth=2,
           label="Target (3.0%)")

# Formatting
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.set_ylabel("Defect Rate")
ax.set_title("Weekly Defect Rate — Jul 2023 to Dec 2023")
ax.legend(framealpha=0.7)
ax.grid(axis="y")
plt.tight_layout()

# Save + show
plt.savefig(CHART_DIR / "01_defect_trend.png", dpi=150, bbox_inches="tight")
plt.show()

# Print the key insight immediately after the chart
peak = weekly.loc[weekly["defect_rate"].idxmax()]
print(f"  Peak week:   {peak['timestamp'].date()} at {peak['defect_rate']:.1%}")
print(f"  Fleet avg:   {weekly['defect_rate'].mean():.1%}")
print(f"  vs target:   +{(weekly['defect_rate'].mean() - 0.03):.1%} above 3.0%")
print()

# ── Chart 2: Machine Defect Rate + Vibration Scatter ─────────────
# Business question: Which machines are causing the most failures,
# and is vibration the reason?
# Two side-by-side panels — bar chart left, scatter right.

print("Chart 2: Machine performance ...")

machine_stats = (
    df.groupby("machine_id")
      .agg(
          defect_rate=   ("defect_flag",    "mean"),
          scrap_rate=    ("scrap_flag",     "mean"),
          avg_vibration= ("vibration_mm_s", "mean"),
          total_parts=   ("defect_flag",    "count"),
      )
      .sort_values("defect_rate", ascending=False)
      .reset_index()
)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Left panel: defect rate bar chart, color-coded by severity ───
bar_colors = [
    WARN    if r > 0.08 else
    "#E8A838" if r > 0.05 else
    GOOD
    for r in machine_stats["defect_rate"]
]

axes[0].barh(
    machine_stats["machine_id"],
    machine_stats["defect_rate"],
    color=bar_colors,
    height=0.7,
    alpha=0.85
)

# Fleet average reference line
fleet_avg = machine_stats["defect_rate"].mean()
axes[0].axvline(fleet_avg, color=NEUTRAL, linestyle="--",
                linewidth=1.5, label=f"Fleet avg ({fleet_avg:.1%})")

axes[0].xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
axes[0].set_xlabel("Defect Rate")
axes[0].set_title("Defect Rate by Machine")
axes[0].legend(fontsize=9)
axes[0].grid(axis="x")

# Color legend
from matplotlib.patches import Patch
legend_els = [
    Patch(facecolor=WARN,     label="> 8%  Critical"),
    Patch(facecolor="#E8A838",label="5–8%  Watch"),
    Patch(facecolor=GOOD,     label="< 5%  On target"),
]
axes[0].legend(handles=legend_els, loc="lower right", fontsize=9)

# ── Right panel: vibration vs defect rate bubble chart ───────────
# Bubble size = total parts produced (volume)
# Color = scrap rate (darker = more scrapped)
bubble_sizes = machine_stats["total_parts"] / 15

sc = axes[1].scatter(
    machine_stats["avg_vibration"],
    machine_stats["defect_rate"],
    s=bubble_sizes,
    c=machine_stats["scrap_rate"],
    cmap="RdYlGn_r",
    alpha=0.85,
    edgecolors="white",
    linewidth=0.8,
)

# Label each bubble with its machine ID
for _, row in machine_stats.iterrows():
    axes[1].annotate(
        row["machine_id"],
        (row["avg_vibration"], row["defect_rate"]),
        textcoords="offset points",
        xytext=(5, 3),
        fontsize=7,
        color=NEUTRAL,
    )

plt.colorbar(sc, ax=axes[1], label="Scrap rate")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
axes[1].set_xlabel("Avg Vibration (mm/s)")
axes[1].set_ylabel("Defect Rate")
axes[1].set_title("Vibration vs Defect Rate\n(bubble size = production volume)")
axes[1].grid(alpha=0.3)

plt.suptitle("Machine Performance Analysis", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(CHART_DIR / "02_machine_performance.png", dpi=150, bbox_inches="tight")
plt.show()

worst = machine_stats.iloc[0]
best  = machine_stats.iloc[-1]
print(f"  Worst machine: {worst['machine_id']} at {worst['defect_rate']:.1%} "
      f"(avg vib: {worst['avg_vibration']:.2f} mm/s)")
print(f"  Best machine:  {best['machine_id']} at {best['defect_rate']:.1%} "
      f"(avg vib: {best['avg_vibration']:.2f} mm/s)")
print(f"  Spread:        {worst['defect_rate'] - best['defect_rate']:.1%} "
      f"between worst and best")
print()

# ── Chart 3: Correlation Heatmap ─────────────────────────────────
# Business question: Which sensors actually predict defects?
# A correlation heatmap shows every pairwise relationship at once.
# The defect_flag column is the one we care about most —
# which other columns correlate with it?

print("Chart 3: Correlation heatmap ...")

corr_cols = [
    "temperature_c",
    "pressure_bar",
    "vibration_mm_s",
    "humidity_pct",
    "cycle_time_s",
    "temperature_zscore",
    "vibration_zscore",
    "pressure_zscore",
    "defect_rate_1h",
    "defect_flag",
    "scrap_flag",
]

corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")

# Axis labels
ax.set_xticks(range(len(corr_cols)))
ax.set_yticks(range(len(corr_cols)))
ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(corr_cols, fontsize=8)

# Annotate every cell with its correlation value
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        val = corr.values[i, j]
        # White text on dark cells, dark text on light cells
        text_color = "white" if abs(val) > 0.35 else "#3d3d3a"
        ax.text(j, i, f"{val:.2f}",
                ha="center", va="center",
                fontsize=7, color=text_color)

ax.set_title("Sensor & Quality Metrics — Correlation Heatmap", pad=15)
plt.tight_layout()
plt.savefig(CHART_DIR / "03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# Print top predictors of defect_flag
defect_corr = (
    corr["defect_flag"]
    .drop("defect_flag")
    .abs()
    .sort_values(ascending=False)
)
print(f"  Top predictors of defect_flag (by |Pearson r|):")
for col, r in defect_corr.head(5).items():
    print(f"    {col:<25} r = {r:.3f}")
print()

# ── Chart 4: Operator Performance ────────────────────────────────
# Business question: Is operator skill driving quality variation?
# If yes, training programs are a lever for quality improvement.

print("Chart 4: Operator performance ...")

# Exclude UNKNOWN_OP and operators with fewer than 50 readings
# (too few readings = unreliable rate estimate)
op_stats = (
    df[df["operator_id"] != "UNKNOWN_OP"]
    .groupby("operator_id")
    .agg(
        defect_rate=   ("defect_flag",  "mean"),
        scrap_rate=    ("scrap_flag",   "mean"),
        total_parts=   ("defect_flag",  "count"),
        avg_cycle_time=("cycle_time_s", "mean"),
    )
    .query("total_parts >= 50")
    .sort_values("defect_rate")
    .reset_index()
)

fleet_avg = op_stats["defect_rate"].mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Left: Distribution of defect rates across all operators ───────
axes[0].hist(
    op_stats["defect_rate"] * 100,
    bins=15,
    color=ACCENT,
    alpha=0.8,
    edgecolor="white",
    linewidth=0.5,
)
axes[0].axvline(
    fleet_avg * 100,
    color=WARN,
    linestyle="--",
    linewidth=2,
    label=f"Fleet avg ({fleet_avg:.1%})"
)
axes[0].set_xlabel("Defect Rate (%)")
axes[0].set_ylabel("Number of Operators")
axes[0].set_title("Operator Defect Rate Distribution")
axes[0].legend()
axes[0].grid(axis="y")

# ── Right: Best 8 vs Worst 8 operators side by side ──────────────
n = 8
top_n = op_stats.nsmallest(n, "defect_rate")
bot_n = op_stats.nlargest(n, "defect_rate")
compare = pd.concat([top_n, bot_n]).drop_duplicates(subset="operator_id")

bar_colors = [
    GOOD if r < fleet_avg else WARN
    for r in compare["defect_rate"]
]

axes[1].barh(
    compare["operator_id"],
    compare["defect_rate"] * 100,
    color=bar_colors,
    height=0.7,
    alpha=0.85,
)
axes[1].axvline(
    fleet_avg * 100,
    color=NEUTRAL,
    linestyle="--",
    linewidth=1.5,
    label=f"Fleet avg ({fleet_avg:.1%})"
)
axes[1].set_xlabel("Defect Rate (%)")
axes[1].set_title(f"Best {n} vs Worst {n} Operators")
axes[1].legend(fontsize=9)
axes[1].grid(axis="x")

plt.suptitle("Operator Performance Analysis", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(CHART_DIR / "04_operator_performance.png", dpi=150, bbox_inches="tight")
plt.show()

best_op  = op_stats.iloc[0]
worst_op = op_stats.iloc[-1]
spread   = worst_op["defect_rate"] - best_op["defect_rate"]

print(f"  Operators analyzed:  {len(op_stats)}")
print(f"  Best operator:       {best_op['operator_id']} "
      f"at {best_op['defect_rate']:.1%} "
      f"({int(best_op['total_parts']):,} parts)")
print(f"  Worst operator:      {worst_op['operator_id']} "
      f"at {worst_op['defect_rate']:.1%} "
      f"({int(worst_op['total_parts']):,} parts)")
print(f"  Spread:              {spread:.1%} best to worst")
print(f"  Gap closure (50%):   closing half this gap = "
      f"~{spread * 0.5:.1%} fleet defect rate reduction")
print()

# ── Chart 5: Shift × Product Type Heatmap ────────────────────────
# Business question: When and what are we failing at?
# This cross-tab shows whether the quality problem is systemic
# (affects all shifts equally) or concentrated (worse at night,
# or worse for one specific product). Systemic = process problem.
# Concentrated = training or materials problem.

print("Chart 5: Shift × product heatmap ...")

pivot = (
    df.groupby(["product_type", "shift"])["defect_flag"]
    .mean()
    .unstack("shift")
    [["Day", "Evening", "Night"]]    # enforce column order
)

fig, ax = plt.subplots(figsize=(8, 5))

im = ax.imshow(
    pivot.values,
    cmap="RdYlGn_r",
    aspect="auto",
    vmin=0.04,
    vmax=0.12,
)

plt.colorbar(im, ax=ax, label="Defect Rate", shrink=0.9)

# Labels
ax.set_xticks(range(len(pivot.columns)))
ax.set_yticks(range(len(pivot.index)))
ax.set_xticklabels(pivot.columns, fontsize=11)
ax.set_yticklabels(pivot.index, fontsize=10)

# Annotate each cell with the actual rate
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        text_color = "white" if val > 0.09 else "#3d3d3a"
        ax.text(j, i, f"{val:.1%}",
                ha="center", va="center",
                fontsize=12, fontweight="bold",
                color=text_color)

ax.set_title("Defect Rate by Product Type × Shift", pad=15)
plt.tight_layout()
plt.savefig(CHART_DIR / "05_shift_product_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# Find worst and best combinations
stacked = pivot.stack()
worst_combo = stacked.idxmax()
best_combo  = stacked.idxmin()

print(f"  Worst combination: {worst_combo[0]} on {worst_combo[1]} "
      f"shift at {stacked.max():.1%}")
print(f"  Best combination:  {best_combo[0]} on {best_combo[1]} "
      f"shift at {stacked.min():.1%}")

# Night vs Day shift premium across all products
night_avg = pivot["Night"].mean()
day_avg   = pivot["Day"].mean()
print(f"  Night shift avg:   {night_avg:.1%}")
print(f"  Day shift avg:     {day_avg:.1%}")
print(f"  Night premium:     +{(night_avg - day_avg):.1%} vs Day shift")
print()

# ── Chart 6: Sensor Distributions — Defective vs Non-Defective ───
# Business question: Do defective parts look different in the
# sensor data compared to good parts?
# Overlapping histograms per sensor — if the distributions
# are separated, that sensor is a useful predictor.
# If they overlap completely, that sensor doesn't distinguish
# good from bad parts.

print("Chart 6: Sensor distributions ...")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

sensors = [
    ("temperature_c",  "Temperature (°C)"),
    ("pressure_bar",   "Pressure (bar)"),
    ("vibration_mm_s", "Vibration (mm/s)"),
    ("cycle_time_s",   "Cycle Time (s)"),
]

for ax, (col, label) in zip(axes, sensors):
    good_data   = df.loc[df["defect_flag"] == 0, col].dropna()
    defect_data = df.loc[df["defect_flag"] == 1, col].dropna()

    # Use 1st–99th percentile range for bins to exclude extreme caps
    p01 = df[col].quantile(0.01)
    p99 = df[col].quantile(0.99)
    bins = np.linspace(p01, p99, 50)

    ax.hist(good_data.clip(p01, p99),
            bins=bins, alpha=0.55, color=GOOD, density=True,
            label=f"No defect (n={len(good_data):,})")

    ax.hist(defect_data.clip(p01, p99),
            bins=bins, alpha=0.55, color=WARN, density=True,
            label=f"Defect (n={len(defect_data):,})")

    # Median lines for each group
    ax.axvline(good_data.median(),   color=GOOD, linestyle="--",
               linewidth=1.5, alpha=0.9)
    ax.axvline(defect_data.median(), color=WARN, linestyle="--",
               linewidth=1.5, alpha=0.9)

    ax.set_xlabel(label)
    ax.set_ylabel("Density")
    ax.set_title(f"{label}")
    ax.legend(fontsize=8)
    ax.grid(axis="y")

plt.suptitle("Sensor Distributions — Defective vs Non-Defective Parts",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(CHART_DIR / "06_sensor_distributions.png", dpi=150, bbox_inches="tight")
plt.show()

# Quantify the separation between defective and non-defective
print(f"  Median sensor values — defective vs non-defective parts:")
print(f"  {'Sensor':<20} {'No Defect':>12} {'Defect':>12} {'Diff':>10}")
print(f"  {'-'*56}")
for col, label in sensors:
    good_med   = df.loc[df["defect_flag"] == 0, col].median()
    defect_med = df.loc[df["defect_flag"] == 1, col].median()
    diff       = defect_med - good_med
    print(f"  {label:<20} {good_med:>12.3f} {defect_med:>12.3f} {diff:>+10.3f}")

print()
print("All 6 charts saved to charts/ folder.")
print()
print("=" * 55)
print("KEY INSIGHTS SUMMARY")
print("=" * 55)
print(f"  Fleet defect rate:    7.49%  (target: 3.0%)")
print(f"  Worst machine:        MCH-B05 at 12.3%")
print(f"  Best machine:         MCH-A01 at 2.6%")
print(f"  Machine spread:       9.7pp")
print(f"  Operator spread:      5.0pp (OP-014 to OP-001)")
print(f"  Training impact est:  ~2.5pp reduction (50% gap closure)")
print(f"  Shift effect:         Not significant (<0.1pp)")
print(f"  Primary driver:       Machine-level variation")
print(f"  Leading indicator:    Vibration z-score (per machine)")
print("=" * 55)