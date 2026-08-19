"""
Step 3 of the S&P 500 IT screener pipeline.

Loads the IT universe from step 1 and the sector configuration from
contracts_v1, then fetches all the ratios each bucket needs from the
finratios library. Output is a single Parquet file with one row per ticker
and one column per ratio, plus ticker/bucket identifier columns.

Output: data/interim/ratios_YYYY-MM-DD.parquet

Schema:
    ticker              str    e.g. "MSFT"
    bucket              str    one of {"software", "hardware", "semis"}
    <ratio_1>           float  e.g. roic
    <ratio_2>           float  e.g. rule_of_40
    ...

Design notes
------------
- Each bucket may need different ratios (rule_of_40 only in software,
  inventory_days only in hardware and semis). This script fetches only what
  each bucket declares in its `ratios_per_dimension`, so we don't waste API
  calls on ratios a bucket doesn't use.
- The union of ratios per bucket is deduplicated before calling finratios,
  since `roic` in "quality" and `roic` in "capital_efficiency" is a single
  API call, not two.
- Errors on individual tickers are logged but do NOT abort the run — the
  screener is designed to tolerate partial coverage (NaN in some cells).

Run:
    python fetch_v1.py

Expected duration: 20-30 minutes on the first run for ~73 tickers.
Subsequent runs are faster due to finratios internal caching.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Local imports
from contracts_v3 import get_sector_config

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SECTOR_CODE = "45"  # Information Technology
UNIVERSE_DIR = Path("data/universe")
INTERIM_DIR = Path("data/interim")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def load_env() -> None:
    """Load API keys from .env into os.environ."""
    env_path = Path(".env")
    if not env_path.exists():
        raise FileNotFoundError(
            ".env file not found. Copy .env.example to .env and fill in your keys."
        )
    load_dotenv(env_path)


def find_latest_universe_csv() -> Path:
    """Find the most recent sp500_it_YYYY-MM-DD.csv in data/universe/."""
    if not UNIVERSE_DIR.exists():
        raise FileNotFoundError(
            f"{UNIVERSE_DIR} does not exist. Run universe_v1.py first."
        )
    candidates = sorted(UNIVERSE_DIR.glob("sp500_it_*.csv"), reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"No sp500_it_*.csv found in {UNIVERSE_DIR}. Run universe_v1.py first."
        )
    return candidates[0]


def unique_ratios_for_bucket(bucket) -> list[str]:
    """
    Return the deduplicated list of finratios ratio identifiers this
    bucket needs across all of its declared dimensions.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for dim_ratios in bucket.ratios_per_dimension.values():
        for r in dim_ratios:
            if r not in seen:
                seen.add(r)
                ordered.append(r)
    return ordered


def fetch_bucket(bucket_name: str, bucket, tickers: list[str]) -> pd.DataFrame:
    """
    Fetch all required ratios for a single bucket via finratios.

    Returns a DataFrame with columns: ticker, bucket, <ratios...>.
    Ratios that finratios could not compute for a given ticker are left
    as NaN — this is intentional, downstream steps handle NaN explicitly.
    """
    from finratios import get_ratios

    ratios = unique_ratios_for_bucket(bucket)
    print(f"    Requesting {len(ratios)} ratios: {', '.join(ratios[:6])}"
          + (f", ... (+{len(ratios) - 6} more)" if len(ratios) > 6 else ""))

    df = get_ratios(tickers=tickers, ratios=ratios)

    # finratios returns a DataFrame indexed by ticker; normalize to a column.
    if df.index.name == "ticker" or "ticker" not in df.columns:
        df = df.reset_index()
        if "index" in df.columns and "ticker" not in df.columns:
            df = df.rename(columns={"index": "ticker"})

    # Ensure the ticker column exists after normalization
    if "ticker" not in df.columns:
        raise RuntimeError(
            f"finratios returned an unexpected shape for bucket '{bucket_name}': "
            f"columns={list(df.columns)}"
        )

    df.insert(1, "bucket", bucket_name)
    return df


def coverage_summary(df: pd.DataFrame, ratios: list[str]) -> pd.Series:
    """Percentage of non-NaN values per ratio, for sanity checking."""
    present = [r for r in ratios if r in df.columns]
    return (df[present].notna().mean() * 100).sort_values(ascending=False).round(1)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    load_env()
    sector = get_sector_config(SECTOR_CODE)
    print(f"Sector: {sector.sector_code} — {sector.sector_name}")

    # Load universe (from step 1)
    universe_path = find_latest_universe_csv()
    print(f"Universe: {universe_path.name}")
    universe = pd.read_csv(universe_path)
    print(f"  {len(universe)} tickers")

    # Sanity check: universe must have a 'bucket' column matching sector config
    if "bucket" not in universe.columns:
        raise ValueError(f"{universe_path} missing 'bucket' column.")
    universe_buckets = set(universe["bucket"].unique())
    config_buckets = set(sector.buckets.keys())
    if universe_buckets != config_buckets:
        raise ValueError(
            f"Universe buckets {universe_buckets} do not match config "
            f"buckets {config_buckets}."
        )

    # Fetch bucket by bucket
    all_frames: list[pd.DataFrame] = []
    for bucket_name, bucket in sector.buckets.items():
        tickers = universe.loc[universe["bucket"] == bucket_name, "ticker"].tolist()
        print(f"\n  Bucket: {bucket_name}  ({len(tickers)} tickers)")

        try:
            df = fetch_bucket(bucket_name, bucket, tickers)
        except Exception as exc:  # pragma: no cover - runtime only
            print(f"    FAILED: {exc}")
            print(f"    Skipping bucket '{bucket_name}'.")
            continue

        all_frames.append(df)

        # Per-bucket coverage report
        ratios = unique_ratios_for_bucket(bucket)
        cov = coverage_summary(df, ratios)
        print(f"    Rows fetched: {len(df)}")
        print(f"    Coverage (top 5): {dict(cov.head(5).items())}")
        low_cov = cov[cov < 50]
        if len(low_cov) > 0:
            print(f"    WARNING: low coverage (<50%): {dict(low_cov.items())}")

    if not all_frames:
        print("\nNo bucket succeeded. Aborting.")
        sys.exit(1)

    # Combine buckets. Different buckets may have different columns; pandas
    # aligns them and fills missing with NaN, which is exactly what we want.
    combined = pd.concat(all_frames, axis=0, ignore_index=True, sort=False)

    # Save
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INTERIM_DIR / f"ratios_{date.today().isoformat()}.parquet"
    combined.to_parquet(out_path, index=False)

    print(f"\nWrote {out_path}")
    print(f"  Shape: {combined.shape}")
    print(f"  Buckets: {dict(combined['bucket'].value_counts().items())}")

    # Global sanity: did every universe ticker get a row?
    missing = set(universe["ticker"]) - set(combined["ticker"])
    if missing:
        print(f"  WARNING: {len(missing)} tickers missing from output: {sorted(missing)}")
    else:
        print(f"  All {len(universe)} tickers present.")


if __name__ == "__main__":
    main()
