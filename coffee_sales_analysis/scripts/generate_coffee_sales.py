"""Generate synthetic coffee shop sales data.

Produces a CSV (and optionally a Parquet file) with the same schema as the
original dataset: date, product, units_sold, price, total_revenue.

Distributions are calibrated to the original analysis so the synthetic data
reproduces its key patterns:
- Espresso drives the most revenue, followed by Latte and Cappuccino; the
  added products (Mocca, Flatwhite, Americano) trail behind.
- Saturdays are the busiest days; Fridays are the quietest. Both the number
  of transactions per day and the typical order size follow the weekly
  pattern, so a group-by-weekday mean of total_revenue reproduces the
  original ~$220 Saturday / ~$85 Friday spread.

Usage:
    python scripts/generate_coffee_sales.py                 # 10M rows, defaults
    python scripts/generate_coffee_sales.py --rows 1000000 --parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import polars as pl

PRODUCTS = np.array(["Espresso", "Latte", "Cappuccino", "Mocca", "Flatwhite", "Americano"])
PRICES = np.array([4.00, 4.50, 4.25, 5.5, 4.25, 4.00])
# Transaction mix for the six products. Revenue share is proportional to
# probability x price, so this keeps the original ranking on top —
# Espresso ~30%, Latte ~26%, Cappuccino ~18% — with the new products
# trailing: Mocca ~13%, Flatwhite ~8%, Americano ~6%.
PRODUCT_PROBS = np.array([0.32, 0.25, 0.18, 0.10, 0.08, 0.07])

if not len(PRODUCTS) == len(PRICES) == len(PRODUCT_PROBS):
    raise ValueError(
        "PRODUCTS, PRICES and PRODUCT_PROBS must have the same length "
        f"(got {len(PRODUCTS)}, {len(PRICES)}, {len(PRODUCT_PROBS)})"
    )
if not np.isclose(PRODUCT_PROBS.sum(), 1.0):
    raise ValueError(f"PRODUCT_PROBS must sum to 1, got {PRODUCT_PROBS.sum():.4f}")

# Average daily revenue by weekday (Mon..Sun) from the original analysis,
# reused as relative sampling weights so the same weekly pattern emerges.
WEEKDAY_WEIGHTS = np.array([142.8, 179.0, 157.0, 154.0, 85.0, 220.0, 161.2])

UNITS_MIN, UNITS_MAX = 10, 60  # inclusive range, matching the original scale


def build_date_pool(year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ISO date strings, sampling probability, units multiplier per date)."""
    first = dt.date(year, 1, 1)
    num_days = (dt.date(year + 1, 1, 1) - first).days
    days = [first + dt.timedelta(days=i) for i in range(num_days)]
    weekday_of = np.array([d.weekday() for d in days])  # Mon=0 .. Sun=6
    weights = WEEKDAY_WEIGHTS[weekday_of]
    probs = weights / weights.sum()
    # Mean-1 multiplier so weekday order sizes average out to the base range.
    units_factor = weights / weights.mean()
    return np.array([d.isoformat() for d in days]), probs, units_factor


def generate_chunk(
    rng: np.random.Generator,
    n: int,
    day_strings: np.ndarray,
    day_probs: np.ndarray,
    units_factor: np.ndarray,
) -> pl.DataFrame:
    day_idx = rng.choice(len(day_strings), size=n, p=day_probs)
    prod_idx = rng.choice(len(PRODUCTS), size=n, p=PRODUCT_PROBS)
    base_units = rng.integers(UNITS_MIN, UNITS_MAX + 1, size=n)
    units = np.maximum(1, np.round(base_units * units_factor[day_idx])).astype(np.int64)
    prices = PRICES[prod_idx]
    return pl.DataFrame(
        {
            "date": day_strings[day_idx],
            "product": PRODUCTS[prod_idx],
            "units_sold": units,
            "price": prices,
            "total_revenue": np.round(units * prices, 2),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/coffee_shop_sales.csv"),
    )
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Also write a Parquet copy next to the CSV.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    day_strings, day_probs, units_factor = build_date_pool(args.year)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    written = 0
    with open(args.output, "wb") as f:
        while written < args.rows:
            n = min(args.chunk_size, args.rows - written)
            chunk = generate_chunk(rng, n, day_strings, day_probs, units_factor)
            chunk.write_csv(f, include_header=(written == 0))
            written += n
            print(f"  wrote {written:>12,} / {args.rows:,} rows", flush=True)

    csv_seconds = time.perf_counter() - started
    size_mb = args.output.stat().st_size / 1e6
    print(f"CSV: {args.output} ({size_mb:,.1f} MB) in {csv_seconds:.1f}s")

    if args.parquet:
        parquet_path = args.output.with_suffix(".parquet")
        pl.scan_csv(args.output).sink_parquet(parquet_path, compression="zstd")
        size_mb = parquet_path.stat().st_size / 1e6
        print(f"Parquet: {parquet_path} ({size_mb:,.1f} MB)")


if __name__ == "__main__":
    main()
