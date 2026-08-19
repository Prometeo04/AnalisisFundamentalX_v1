"""
Step 1 of the S&P 500 IT screener pipeline.

Downloads the S&P 500 constituent list from Wikipedia, filters to the
Information Technology sector, and maps each ticker to its GICS Industry
Group bucket (Software / Hardware / Semis).

Output: data/universe/sp500_it_YYYY-MM-DD.csv

The CSV schema is:
    ticker              str   e.g. "MSFT"
    security            str   e.g. "Microsoft"
    gics_sub_industry   str   e.g. "Systems Software"
    industry_group_code str   e.g. "4510"
    industry_group_name str   e.g. "Software & Services"
    bucket              str   one of {"software", "hardware", "semis"}

Run:
    python universe_v1.py
"""

from __future__ import annotations

import sys
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# GICS Sub-Industry -> Industry Group mapping for sector 45 (IT).
# Source: MSCI GICS Methodology, August 2024.
# Only the 12 sub-industries under sector 45 are listed here.
# --------------------------------------------------------------------------- #

SUB_INDUSTRY_TO_INDUSTRY_GROUP: dict[str, tuple[str, str, str]] = {
    # sub_industry name (as it appears in Wikipedia) : (group_code, group_name, bucket)
    #
    # 4510 Software & Services
    "IT Consulting & Other Services":         ("4510", "Software & Services", "software"),
    "Internet Services & Infrastructure":     ("4510", "Software & Services", "software"),
    "Application Software":                   ("4510", "Software & Services", "software"),
    "Systems Software":                       ("4510", "Software & Services", "software"),
    #
    # 4520 Technology Hardware & Equipment
    "Communications Equipment":               ("4520", "Technology Hardware & Equipment", "hardware"),
    "Technology Hardware, Storage & Peripherals": ("4520", "Technology Hardware & Equipment", "hardware"),
    "Electronic Equipment & Instruments":     ("4520", "Technology Hardware & Equipment", "hardware"),
    "Electronic Components":                  ("4520", "Technology Hardware & Equipment", "hardware"),
    "Electronic Manufacturing Services":      ("4520", "Technology Hardware & Equipment", "hardware"),
    "Technology Distributors":                ("4520", "Technology Hardware & Equipment", "hardware"),
    #
    # 4530 Semiconductors & Semiconductor Equipment
    "Semiconductor Materials & Equipment":    ("4530", "Semiconductors & Semiconductor Equipment", "semis"),
    "Semiconductors":                         ("4530", "Semiconductors & Semiconductor Equipment", "semis"),
}

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; finratios-screener/0.1)"}


def fetch_sp500_table() -> pd.DataFrame:
    """Fetch the S&P 500 constituents table from Wikipedia."""
    response = requests.get(WIKI_URL, headers=HEADERS, timeout=30)
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text))
    # tables[0] is the constituents table; tables[1] is the historical changes table
    return tables[0]


def filter_it_and_classify(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only IT tickers and add industry_group / bucket columns."""
    # Wikipedia column names vary slightly over time; normalize the ones we use.
    rename_map = {
        "Symbol": "ticker",
        "Security": "security",
        "GICS Sector": "gics_sector",
        "GICS Sub-Industry": "gics_sub_industry",
        "GICS Sub Industry": "gics_sub_industry",  # legacy Wikipedia name
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    it = df[df["gics_sector"] == "Information Technology"].copy()

    # Map sub-industry -> (industry_group_code, industry_group_name, bucket)
    mapping = it["gics_sub_industry"].map(SUB_INDUSTRY_TO_INDUSTRY_GROUP)
    unmapped = it.loc[mapping.isna(), "gics_sub_industry"].unique()
    if len(unmapped) > 0:
        raise ValueError(
            f"Unmapped IT sub-industries found in Wikipedia table: {list(unmapped)}. "
            f"Add them to SUB_INDUSTRY_TO_INDUSTRY_GROUP."
        )

    it["industry_group_code"] = mapping.map(lambda t: t[0])
    it["industry_group_name"] = mapping.map(lambda t: t[1])
    it["bucket"] = mapping.map(lambda t: t[2])

    # yfinance uses "-" instead of "." for share classes (BRK.B -> BRK-B).
    # No IT tickers have dots today, but future-proof the pipeline anyway.
    it["ticker"] = it["ticker"].str.replace(".", "-", regex=False)

    keep_cols = [
        "ticker",
        "security",
        "gics_sub_industry",
        "industry_group_code",
        "industry_group_name",
        "bucket",
    ]
    return it[keep_cols].sort_values("ticker").reset_index(drop=True)


def main() -> None:
    print("Fetching S&P 500 constituents from Wikipedia...")
    raw = fetch_sp500_table()
    print(f"  Rows fetched: {len(raw)}")

    print("Filtering IT sector and mapping to buckets...")
    it = filter_it_and_classify(raw)
    print(f"  IT tickers: {len(it)}")

    print("\nBucket breakdown:")
    print(it["bucket"].value_counts().to_string())

    print("\nSub-industry breakdown:")
    print(it["gics_sub_industry"].value_counts().to_string())

    out_dir = Path("data/universe")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sp500_it_{date.today().isoformat()}.csv"
    it.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({len(it)} rows).")

    # Sanity-check: no ticker should be missing a bucket
    missing = it[it["bucket"].isna()]
    if len(missing) > 0:
        print(f"\nWARNING: {len(missing)} tickers missing bucket assignment:")
        print(missing.to_string())
        sys.exit(1)


if __name__ == "__main__":
    main()
