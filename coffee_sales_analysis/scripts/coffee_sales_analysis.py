"""Analyzing Coffee Shop Sales

Standalone script version of notebooks/Structure_A_Data_Analysis_Project.ipynb,
following the same five-stage framework cell by cell.

Business Question: Which product drives the most revenue, and how do sales
trends vary by day of the week?

This question helps the coffee shop owner decide:
- Which drinks to prioritize for inventory and promotions
- When to adjust staffing levels
- Which days may benefit from discounts or special events

Differences from the notebook (required for a standalone script):
- Paths resolve relative to this file (scripts/ -> project root).
- matplotlib uses the non-interactive "Agg" backend so figures are saved
  to files without opening windows, and `plt.close(fig)` is used instead of
  `plt.show()` (which only warns under a headless backend).
"""

# =============================================================================
# Stage 2: What Does the Data Look Like?
# =============================================================================

# --- Libraries used in this project -----------------------------------------
# - Polars – load, clean, and manipulate tabular data
# - sqlite3 – optional: work with a SQLite database (we also support CSV)
# - matplotlib & seaborn – create clear, publication-ready visualizations

import sqlite3
import sys
from pathlib import Path

# The output contains "\u2192"; Windows consoles default to a legacy codepage
# when stdout is piped, which would raise UnicodeEncodeError.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib

matplotlib.use("Agg")  # headless backend: save PNGs without opening windows

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

# Consistent style for all plots
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

print("Libraries imported successfully.")

# --- 1. Load the data --------------------------------------------------------
# The original article stores the data in a SQLite database. For
# reproducibility we also ship a CSV. The logic below:
# 1. Tries to load from the SQLite database if it exists.
# 2. Otherwise loads the CSV and creates the database so later runs work
#    either way.

# Paths relative to this script (scripts/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "coffee_shop_sales.csv"
DB_PATH = DATA_DIR / "coffee_sales.db"


def load_data():
    if DB_PATH.exists():
        print(f"Loading from existing SQLite database: {DB_PATH}")
        conn = sqlite3.connect(DB_PATH)
        df = pl.read_database("SELECT * FROM coffee", conn)
        conn.close()
        return df

    print(f"Database not found. Loading CSV from: {CSV_PATH}")
    df = pl.read_csv(CSV_PATH)
    # Create the database so subsequent runs / SQL users can use it
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE coffee (
            date TEXT,
            product TEXT,
            units_sold INTEGER,
            price REAL,
            total_revenue REAL
        )
        """
    )
    conn.executemany(
        "INSERT INTO coffee VALUES (?, ?, ?, ?, ?)",
        df.iter_rows(),
    )
    conn.commit()
    conn.close()
    print(f"Created SQLite database: {DB_PATH}")
    return df


df = load_data()
print("\nFirst 5 rows:")
print(df.head())

# --- 2. Inspect structure, types and missing values --------------------------
# `schema`, `null_count()`, and `describe()` quickly answer:
# - How many rows / columns?
# - What are the data types?
# - Are there any missing values?

print("Shape:", df.shape)
print("\nSchema:")
print(df.schema)
print("\nMissing values per column:")
print(df.null_count())
print("\nDescriptive statistics:")
print(df.describe())

# Observation: the `date` column is stored as text (`String`). Date arithmetic
# and day-of-week extraction will be unreliable until we convert it.

# --- 3. Convert the `date` column to datetime --------------------------------
# Dates arrive in different formats depending on the source:
# - raw CSV: "1 01 2023" (day month year with spaces)
# - SQLite: "2023-01-01 00:00:00" (ISO timestamp)
# - generated CSV: "2023-10-10" (ISO date only)
# - Polars-written CSV: "2023-01-01T00:00:00.000000"
# Try each format explicitly and coalesce the results. Do not use day-first
# inference on ISO values: dates like 2023-01-02 would be swapped to February 1.

# Parse every date format used in this project, then coalesce. Evaluate via
# select() so `parsed` is a Series (pl.coalesce alone returns an expression).
parsed = df.select(
    pl.coalesce(
        pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),  # SQLite
        pl.col("date").str.to_datetime("%Y-%m-%d", strict=False),           # generated CSV
        pl.col("date").str.to_datetime("%d %m %Y", strict=False),           # raw CSV
        pl.col("date").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f", strict=False),  # Polars CSV
    ).alias("date")
)["date"]
if parsed.null_count() > 0:
    bad = df.filter(parsed.is_null())["date"].unique().head(5).to_list()
    raise ValueError(f"Some dates could not be parsed: {bad}")
df = df.with_columns(parsed)

print("Updated schema:")
print(df.schema)
print("\nDate range:", df["date"].min(), "→", df["date"].max())
print("\nSample of cleaned dates:")
print(df.select("date", "product").head())

# --- 4. Verify revenue calculations ------------------------------------------
# The dataset contains a pre-computed `total_revenue` column that should equal
# `units_sold * price`. We recalculate it and check for mismatches so that
# later insights rest on correct numbers.

df = df.with_columns(
    (pl.col("units_sold") * pl.col("price")).alias("calculated_revenue")
)

# Allow a tiny floating-point tolerance
mismatches = df.filter(
    (pl.col("total_revenue") - pl.col("calculated_revenue")).abs() >= 1e-6
)
print(f"All revenue values correct: {mismatches.is_empty()}")
if not mismatches.is_empty():
    print("\nMismatched rows:")
    print(mismatches.select(
        "date", "product", "units_sold", "price", "total_revenue", "calculated_revenue"
    ))
else:
    print("No discrepancies found.")

# --- 5. Clean up the temporary verification column ---------------------------

df = df.drop("calculated_revenue")
print("Columns after cleanup:", df.columns)
print("\nCleaned data (first 5 rows):")
print(df.head())

# =============================================================================
# Stage 3: Extracting Insights from Data
# =============================================================================

# --- 1. Total revenue by product ---------------------------------------------
# Grouping by product and summing revenue answers the first half of our
# business question: Which product drives the most revenue?

product_revenue = (
    df.group_by("product")
      .agg(pl.col("total_revenue").sum())
      .sort("total_revenue", descending=True)
)

print("Total Revenue by Product ($):")
print(product_revenue)
print(f"\nGrand total revenue: ${product_revenue['total_revenue'].sum():,.2f}")

# --- 2. Sales / revenue trends by day of the week ----------------------------
# We extract the day of the week (Monday = 0 … Sunday = 6) and compute average
# daily revenue. This answers the second half of the question and highlights
# high- and low-traffic days.

# Polars weekday is Monday=1 … Sunday=7. Subtract 1 so Monday stays 0.
df = df.with_columns(
    (pl.col("date").dt.weekday() - 1).alias("day_of_week"),
    pl.col("date").dt.strftime("%A").alias("day_name"),
)

day_trends = (
    df.group_by("day_of_week", "day_name")
      .agg(pl.col("total_revenue").mean().alias("avg_daily_revenue"))
      .sort("day_of_week")
)

print("Average Daily Revenue by Day of Week ($):")
print(day_trends)

# --- Extra insight: Units sold and transaction count per product -------------

product_stats = (
    df.group_by("product")
      .agg(
          pl.col("units_sold").sum().alias("total_units"),
          pl.col("total_revenue").sum().alias("total_revenue"),
          pl.len().alias("num_transactions"),
          pl.col("price").mean().alias("avg_price"),
      )
      .sort("total_revenue", descending=True)
)
print(product_stats)

# =============================================================================
# Stage 4: Visualizing the Insights
# =============================================================================

# Visualizations make the patterns obvious to both technical and non-technical
# stakeholders. We create two focused charts that directly answer the business
# question.

# --- 1. Total revenue by product (bar chart) ---------------------------------

fig, ax = plt.subplots()
bars = ax.bar(
    product_revenue["product"].to_list(),
    product_revenue["total_revenue"].to_list(),
    color=sns.color_palette("viridis", n_colors=product_revenue.height),
    edgecolor="black",
    linewidth=0.5,
)
ax.set_title("Total Revenue by Product")
ax.set_xlabel("Product")
ax.set_ylabel("Revenue ($)")
ax.bar_label(bars, fmt="%.0f", padding=3)
plt.tight_layout()

# Save to outputs folder
out = PROJECT_ROOT / "outputs"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "revenue_by_product.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: outputs/revenue_by_product.png")

# --- 2. Average daily revenue by day of the week (line chart) ----------------

fig, ax = plt.subplots()
sns.lineplot(
    x=day_trends["day_name"].to_list(),
    y=day_trends["avg_daily_revenue"].to_list(),
    marker="o",
    markersize=10,
    linewidth=2.5,
    ax=ax,
)
ax.set_title("Average Daily Revenue by Day of the Week")
ax.set_xlabel("Day of the Week")
ax.set_ylabel("Avg Daily Revenue ($)")
ax.set_ylim(0, day_trends["avg_daily_revenue"].max() * 1.15)
for row in day_trends.iter_rows(named=True):
    ax.annotate(
        f"{row['avg_daily_revenue']:.0f}",
        (row["day_name"], row["avg_daily_revenue"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=9,
    )
plt.tight_layout()
fig.savefig(out / "avg_revenue_by_day.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: outputs/avg_revenue_by_day.png")

# =============================================================================
# Stage 5: Insights Uncovered and Recommendations
# =============================================================================
#
# Revenue by Product (original 15-row dataset):
#   1. Espresso   $940
#   2. Latte      $792
#   3. Cappuccino $607.75
#
# Finding: Espresso is the clear revenue leader, generating roughly 40% more
# than Latte and more than 50% more than Cappuccino.
#
# Recommendations:
# - Keep Espresso well-stocked at all times; treat it as the core SKU.
# - Run targeted promotions or bundle deals (e.g., Espresso + pastry) to lift
#   Latte and Cappuccino volume without cannibalizing Espresso sales.
# - Review supplier pricing for the lower-margin items if cost of goods
#   becomes a concern.
#
# Day-of-Week Revenue Trends: Saturdays are the strongest day; Fridays are the
# weakest. Tuesday also performs well relative to the rest of the week.
#
# Recommendations:
# - Increase staffing and inventory on Saturdays (and to a lesser extent
#   Tuesdays) to match demand and avoid stock-outs.
# - Introduce Friday-specific incentives (happy-hour discounts, loyalty-point
#   multipliers, or themed events) to lift the weakest day.
# - Consider shifting some part-time staff from low-revenue mid-week days
#   toward the high-revenue weekend.

# --- Optional: Export the cleaned dataset ------------------------------------

clean_path = DATA_DIR / "coffee_shop_sales_cleaned.csv"
df.write_csv(clean_path)
print(f"Cleaned data written to: {clean_path}")
print(f"Final shape: {df.shape}")
print(df.head(10))
