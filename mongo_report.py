"""
MongoDB -> Pandas -> 4 stakeholder-ready aggregations + 4 visualizations + HTML report.

Requirements:
  pip install pymongo pandas matplotlib numpy

Run for example:
  python mongo_report.py \
    --mongo-uri "mongodb+srv://<user>:<password>@<cluster>.mongodb.net/" \
    --db-name my_db \
    --collection-name cleaned_data \
    --out-dir app\outputs
"""

from __future__ import annotations

import os
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymongo import MongoClient


# =========================
# ARGUMENTS
# =========================
def parse_args():
    p = argparse.ArgumentParser(description="MongoDB reporting pipeline (plots + HTML report)")
    p.add_argument("--mongo-uri", required=True, help="MongoDB connection URI")
    p.add_argument("--db-name", required=True, help="MongoDB database name")
    p.add_argument("--collection-name", required=True, help="MongoDB collection name")
    p.add_argument("--out-dir", default="outputs", help="Output directory")
    return p.parse_args()


# =========================
# LOAD DATA
# =========================
def load_collection_as_df(mongo_uri: str, db_name: str, coll_name: str) -> pd.DataFrame:
    client = MongoClient(mongo_uri)
    coll = client[db_name][coll_name]
    docs = list(coll.find({}, {"_id": 0}))
    if not docs:
        raise ValueError("No documents found in the collection. Check db/collection names.")
    return pd.DataFrame(docs)


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "screen_size Inches",
        "harddisk GB",
        "ram GB",
        "cpu_speed (GHz)",
        "rating",
        "Price $",
        "Sale Product Count",
        "Total Sales $",
        "Available Stock",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["brand", "model", "OS", "cpu", "graphics"]:
        if c in df.columns:
            df[c] = df[c].astype(str).replace({"nan": np.nan}).str.strip()

    return df


# =========================
# AGGREGATIONS (4)
# =========================
def build_aggregations(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    required = {"Price $", "Sale Product Count", "Total Sales $", "Available Stock", "rating", "brand", "OS"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        # Keep running, but warn in output. Stakeholder report will show NaNs.
        pass

    # 1) Executive KPI snapshot
    kpis = pd.DataFrame(
        {
            "Metric": [
                "Total revenue ($)",
                "Total units sold",
                "Average price ($)",
                "Weighted avg price ($) by units",
                "Average rating",
                "SKUs (rows)",
                "Distinct brands",
            ],
            "Value": [
                df.get("Total Sales $", pd.Series(dtype=float)).sum(skipna=True),
                df.get("Sale Product Count", pd.Series(dtype=float)).sum(skipna=True),
                df.get("Price $", pd.Series(dtype=float)).mean(skipna=True),
                np.average(
                    df.get("Price $", pd.Series(dtype=float)).fillna(0),
                    weights=df.get("Sale Product Count", pd.Series(dtype=float)).fillna(0).clip(lower=0),
                )
                if df.get("Sale Product Count", pd.Series(dtype=float)).fillna(0).sum() > 0
                else np.nan,
                df.get("rating", pd.Series(dtype=float)).mean(skipna=True),
                len(df),
                df.get("brand", pd.Series(dtype=object)).nunique(dropna=True),
            ],
        }
    )

    # 2) Top brands by revenue + share
    if "brand" in df.columns:
        brand_rev = (
            df.groupby("brand", dropna=True, as_index=False)
            .agg(
                revenue_usd=("Total Sales $", "sum"),
                units_sold=("Sale Product Count", "sum"),
                avg_price=("Price $", "mean"),
                avg_rating=("rating", "mean"),
            )
            .sort_values("revenue_usd", ascending=False)
        )
        total_rev = brand_rev["revenue_usd"].sum()
        brand_rev["revenue_share"] = np.where(total_rev > 0, brand_rev["revenue_usd"] / total_rev, np.nan)
    else:
        brand_rev = pd.DataFrame(columns=["brand", "revenue_usd", "units_sold", "avg_price", "avg_rating", "revenue_share"])

    # 3) OS performance
    if "OS" in df.columns:
        os_perf = (
            df.groupby("OS", dropna=True, as_index=False)
            .agg(
                revenue_usd=("Total Sales $", "sum"),
                units_sold=("Sale Product Count", "sum"),
                avg_price=("Price $", "mean"),
                avg_rating=("rating", "mean"),
            )
            .sort_values("revenue_usd", ascending=False)
        )
    else:
        os_perf = pd.DataFrame(columns=["OS", "revenue_usd", "units_sold", "avg_price", "avg_rating"])

    # 4) Inventory efficiency + at-risk list
    tmp = df.copy()
    if {"Sale Product Count", "Available Stock"}.issubset(tmp.columns):
        tmp["sell_through"] = np.where(
            (tmp["Sale Product Count"].fillna(0) + tmp["Available Stock"].fillna(0)) > 0,
            tmp["Sale Product Count"].fillna(0)
            / (tmp["Sale Product Count"].fillna(0) + tmp["Available Stock"].fillna(0)),
            np.nan,
        )

        low_stock_thr = int(np.nanpercentile(tmp["Available Stock"], 25)) if tmp["Available Stock"].notna().any() else 0
        high_sales_thr = int(np.nanpercentile(tmp["Sale Product Count"], 75)) if tmp["Sale Product Count"].notna().any() else 0

        inv_summary = pd.DataFrame(
            {
                "Metric": [
                    "Low-stock threshold (<= 25th percentile)",
                    "High-sales threshold (>= 75th percentile)",
                    "Avg sell-through (all SKUs)",
                    "Median sell-through (all SKUs)",
                ],
                "Value": [
                    low_stock_thr,
                    high_sales_thr,
                    tmp["sell_through"].mean(skipna=True),
                    tmp["sell_through"].median(skipna=True),
                ],
            }
        )

        keep_cols = [c for c in ["brand", "model", "Price $", "rating", "Sale Product Count", "Available Stock", "sell_through", "Total Sales $"] if c in tmp.columns]
        at_risk = tmp[
            (tmp["Available Stock"].fillna(0) <= low_stock_thr) & (tmp["Sale Product Count"].fillna(0) >= high_sales_thr)
        ][keep_cols].sort_values(
            [c for c in ["sell_through", "Total Sales $"] if c in keep_cols],
            ascending=False,
        )
    else:
        inv_summary = pd.DataFrame({"Metric": ["sell_through"], "Value": [np.nan]})
        at_risk = pd.DataFrame()

    return {
        "kpis": kpis,
        "brand_rev": brand_rev,
        "os_perf": os_perf,
        "inv_summary": inv_summary,
        "at_risk": at_risk,
        "df_for_plots": tmp,
    }


# =========================
# VISUALIZATIONS (4)
# =========================
def save_plots(df: pd.DataFrame, brand_rev: pd.DataFrame, os_perf: pd.DataFrame, out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths: dict[str, str] = {}

    # 1) BAR: Top 10 brands by revenue
    if len(brand_rev) > 0 and "brand" in brand_rev.columns and "revenue_usd" in brand_rev.columns:
        top = brand_rev.head(10).copy()
        plt.figure()
        plt.bar(top["brand"].astype(str), top["revenue_usd"])
        plt.xticks(rotation=45, ha="right")
        plt.title("Top 10 Brands by Revenue ($)")
        plt.ylabel("Revenue ($)")
        plt.tight_layout()
        p1 = os.path.join(out_dir, "plot_1_top_brands_revenue_bar.png")
        plt.savefig(p1, dpi=200)
        plt.close()
        paths["bar_top_brands_revenue"] = p1

    # 2) LINE: Avg price vs screen size (binned)
    if {"screen_size Inches", "Price $"}.issubset(df.columns):
        t = df[["screen_size Inches", "Price $"]].dropna().copy()
        if len(t) > 0:
            t["screen_bin"] = pd.cut(t["screen_size Inches"], bins=8)
            line = t.groupby("screen_bin", as_index=False).agg(avg_price=("Price $", "mean"))
            mid = [((i.left + i.right) / 2) for i in line["screen_bin"]]
            plt.figure()
            plt.plot(mid, line["avg_price"], marker="o")
            plt.title("Average Price vs Screen Size (Binned)")
            plt.xlabel("Screen Size (inches)")
            plt.ylabel("Average Price ($)")
            plt.tight_layout()
            p2 = os.path.join(out_dir, "plot_2_avg_price_vs_screen_line.png")
            plt.savefig(p2, dpi=200)
            plt.close()
            paths["line_avg_price_screen"] = p2

    # 3) PIE: Revenue share by OS (top 6 + Other)
    if len(os_perf) > 0 and "revenue_usd" in os_perf.columns:
        os_top = os_perf.copy()
        os_top["OS"] = os_top.get("OS", pd.Series(dtype=object)).fillna("Unknown")
        os_top = os_top.sort_values("revenue_usd", ascending=False)
        top_n = 6
        main = os_top.head(top_n)
        other_val = os_top["revenue_usd"].iloc[top_n:].sum() if len(os_top) > top_n else 0
        labels = list(main["OS"].astype(str))
        values = list(main["revenue_usd"])
        if other_val > 0:
            labels.append("Other")
            values.append(other_val)

        plt.figure()
        plt.pie(values, labels=labels, autopct="%1.1f%%")
        plt.title("Revenue Share by OS")
        plt.tight_layout()
        p3 = os.path.join(out_dir, "plot_3_revenue_share_os_pie.png")
        plt.savefig(p3, dpi=200)
        plt.close()
        paths["pie_revenue_os"] = p3

    # 4) SCATTER: Price vs Rating (bubble size = units sold)
    if {"Price $", "rating", "Sale Product Count"}.issubset(df.columns):
        t = df[["Price $", "rating", "Sale Product Count"]].dropna().copy()
        if len(t) > 0:
            sizes = (t["Sale Product Count"].clip(lower=0) + 1) * 5
            plt.figure()
            plt.scatter(t["Price $"], t["rating"], s=sizes, alpha=0.6)
            plt.title("Price vs Rating (Bubble Size = Units Sold)")
            plt.xlabel("Price ($)")
            plt.ylabel("Rating")
            plt.tight_layout()
            p4 = os.path.join(out_dir, "plot_4_price_vs_rating_scatter.png")
            plt.savefig(p4, dpi=200)
            plt.close()
            paths["scatter_price_rating"] = p4

    return paths


# =========================
# HTML REPORT
# =========================
def df_to_html_table(df: pd.DataFrame, float_fmt: str = "{:,.2f}") -> str:
    def _fmt(x):
        if isinstance(x, (float, np.floating)) and not np.isnan(x):
            return float_fmt.format(float(x))
        return x

    if df is None or len(df) == 0:
        return "<p><em>No data available for this section.</em></p>"
    return df.applymap(_fmt).to_html(index=False, escape=True)


def build_html_report(
    aggs: dict[str, pd.DataFrame],
    plot_paths: dict[str, str],
    out_dir: str,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "stakeholder_report.html")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    kpis_html = df_to_html_table(aggs["kpis"])
    brand_top_html = df_to_html_table(aggs["brand_rev"].head(10))
    os_html = df_to_html_table(aggs["os_perf"])
    inv_html = df_to_html_table(aggs["inv_summary"])
    at_risk_html = df_to_html_table(aggs["at_risk"].head(15))

    def img_tag(p: str, caption: str) -> str:
        rel = os.path.basename(p)
        return f"""
        <figure style="margin:16px 0;">
          <img src="{rel}" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px;">
          <figcaption style="color:#444; font-size: 14px; margin-top: 6px;">{caption}</figcaption>
        </figure>
        """

    plots_section = ""
    captions = {
        "bar_top_brands_revenue": "Bar chart: Top 10 brands by revenue.",
        "line_avg_price_screen": "Line chart: Average price vs screen size (binned).",
        "pie_revenue_os": "Pie chart: Revenue share by OS (top categories).",
        "scatter_price_rating": "Scatter: Price vs rating (bubble size = units sold).",
    }
    for key, caption in captions.items():
        if key in plot_paths:
            plots_section += img_tag(plot_paths[key], caption)

    html = f"""
    <html>
    <head>
      <meta charset="utf-8"/>
      <title>Stakeholder Report</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; color: #111; }}
        h1, h2, h3 {{ margin-bottom: 8px; }}
        .meta {{ color: #555; margin-bottom: 18px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0 22px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; font-size: 14px; }}
        th {{ background: #f5f5f5; text-align: left; }}
        .section {{ margin-top: 22px; }}
      </style>
    </head>
    <body>
      <h1>Sales & Inventory Snapshot</h1>
      <div class="meta">Written: {now}</div>

      <div class="section">
        <h2>1) Executive KPIs</h2>
        {kpis_html}
      </div>

      <div class="section">
        <h2>2) Top Brands (Revenue, Units, Share)</h2>
        {brand_top_html}
      </div>

      <div class="section">
        <h2>3) OS Performance</h2>
        {os_html}
      </div>

      <div class="section">
        <h2>4) Inventory Efficiency & Risk</h2>
        {inv_html}
        <h3>At-risk SKUs (low stock + high sales)</h3>
        {at_risk_html}
      </div>

      <div class="section">
        <h2>Visual Insights</h2>
        {plots_section if plots_section else "<p><em>No plots were generated (missing columns).</em></p>"}
      </div>
    </body>
    </html>
    """

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)

    return report_path


# =========================
# MAIN
# =========================
def main():
    args = parse_args()

    df = load_collection_as_df(args.mongo_uri, args.db_name, args.collection_name)
    df = coerce_types(df)

    aggs = build_aggregations(df)
    plot_paths = save_plots(aggs["df_for_plots"], aggs["brand_rev"], aggs["os_perf"], args.out_dir)
    report_path = build_html_report(aggs, plot_paths, args.out_dir)

    print("Loaded rows:", df.shape[0], "cols:", df.shape[1])
    print("Saved HTML report:", report_path)
    if plot_paths:
        print("Saved plots:")
        for k, v in plot_paths.items():
            print(" -", k, "->", v)


if __name__ == "__main__":
    main()
