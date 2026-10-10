# Coffee Shop Sales – Structured Data Analysis Project

This project implements the five-stage framework described in  
**“How to Structure a Data Analysis Project: A Step-by-Step Guide”**.

## Business Question
**Which product drives the most revenue, and how do sales trends vary by day of the week?**

## Project Structure

```
coffee_sales_analysis/
├── data/
│   ├── coffee_shop_sales.csv          # Original raw data
│   ├── coffee_shop_sales_cleaned.csv  # Cleaned version (dates fixed)
│   └── coffee_sales.db                # SQLite database (created from CSV)
├── notebooks/
│   └── Structure_A_Data_Analysis_Project.ipynb
├── outputs/
│   ├── revenue_by_product.png
│   └── avg_revenue_by_day.png
└── README.md
```

## The Five Stages

1. **Question** – Clear, measurable business goal stated up-front.
2. **Data exploration** – Load data, inspect types, convert dates, verify revenue calculations.
3. **Analysis** – Total revenue by product; average daily revenue by day of week.
4. **Visualization** – Bar chart (product revenue) and line chart (day-of-week trends).
5. **Insights & recommendations** – Actionable findings for inventory, staffing and promotions.

## Key Results (verified)

| Product     | Total Revenue |
|-------------|----------------|
| Espresso    | $940.00        |
| Latte       | $792.00        |
| Cappuccino  | $607.75        |

| Day of Week | Avg Daily Revenue |
|-------------|-------------------|
| Saturday    | $220             |
| Tuesday     | $179             |
| Sunday      | $161             |
| Wednesday   | $157             |
| Thursday    | $154             |
| Monday      | $143             |
| Friday      | $85              |

### Recommendations
- Prioritize Espresso inventory; promote Latte & Cappuccino with bundles.
- Increase staffing on Saturdays (and Tuesdays); run Friday promotions to lift the weakest day.

## How to Run

```bash
cd notebooks
jupyter notebook Structure_A_Data_Analysis_Project.ipynb
```

Or simply open the notebook in any Jupyter-compatible environment.  
The notebook automatically creates the SQLite database from the CSV if it does not already exist.

## Synthetic Data Generator

`scripts/generate_coffee_sales.py` creates large synthetic datasets with the
same schema, calibrated to reproduce the original patterns (Espresso leads
revenue; Saturdays busiest, Fridays quietest):

```bash
python scripts/generate_coffee_sales.py                  # 10M rows -> data/coffee_shop_sales_10m.csv
python scripts/generate_coffee_sales.py --rows 1000000 --parquet
```

## Data Issues Solved

- **Malformed dates** (`"1 01 2023"`, plus ISO timestamps stored in SQLite) → parsed explicitly with Polars, without swapping day and month on ISO values.
- **Revenue integrity** → recalculated `units_sold * price` and confirmed a perfect match.
- **Reproducibility** → CSV + auto-generated SQLite DB so the project works without external dependencies.
