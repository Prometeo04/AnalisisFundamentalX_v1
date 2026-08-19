"""
Step 5 of the S&P 500 IT screener pipeline.

Aggregates the normalized ratios (from step 4) into dimension-level scores.
For each ticker and each dimension the bucket declares, the score is the
simple mean of the z-scored ratios in that dimension. NaN ratios are ignored
in the mean (so a ticker with 4 of 6 ratios available for Quality gets a
Quality score based on those 4).

Design choices
--------------
- Simple mean, not weighted. Two rationales:
  * MVP: fewer knobs = easier to audit and reason about.
  * Empirically, differential weights inside a dimension add complexity but
    do not consistently improve ranking quality (Ilmanen 2011).
- min_ratios_per_dim: a ticker must have at least 1 non-NaN ratio in a
  dimension to receive a score; otherwise the dimension score is NaN.
  This is a defensive check against silently averaging over zero values.

Output: data/interim/dimensions_YYYY-MM-DD.parquet

Schema:
    ticker              str
    bucket              str
    quality             float  z-score, higher = better
    value               float  z-score, higher = better
    growth              float  z-score, higher = better
    safety              float  z-score, higher = better
    capital_efficiency  float  z-score, higher = better (bucket-dependent ratios)
    capital_allocation  float  z-score, higher = better
    momentum            float  z-score, higher = better

Run:
    python dimensions_v1.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from contracts_v3 import get_sector_config

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SECTOR_CODE = "45"
INTERIM_DIR = Path("data/interim")
MIN_RATIOS_PER_DIM = 1  # ticker must have at least this many non-NaN ratios


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def find_latest_normalized() -> Path:
    """Find the most recent normalized_*.parquet."""
    if not INTERIM_DIR.exists():
        raise FileNotFoundError(
            f"{INTERIM_DIR} does not exist. Run normalize_v1.py first."
        )
    candidates = sorted(INTERIM_DIR.glob("normalized_*.parquet"), reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"No normalized_*.parquet found in {INTERIM_DIR}. Run normalize_v1.py first."
        )
    return candidates[0]


def compute_dimension_score(
    ticker_row: pd.Series,
    ratios_in_dim: list[str],
    min_ratios: int,
) -> tuple[float, int]:
    """
    Simple mean of non-NaN z-scores for the ratios of one dimension.

    Returns (score, n_ratios_used). If fewer than `min_ratios` non-NaN values
    are present, returns (NaN, count).
    """
    # Only consider ratios that actually exist in the row
    values = [ticker_row[r] for r in ratios_in_dim if r in ticker_row.index]
    valid = [v for v in values if pd.notna(v)]
    if len(valid) < min_ratios:
        return float("nan"), len(valid)
    return float(np.mean(valid)), len(valid)


def compute_bucket_dimensions(
    bucket_df: pd.DataFrame,
    bucket,
    min_ratios: int,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    For each ticker in the bucket, compute one column per dimension.
    Returns the augmented DataFrame plus a small coverage report per dim.
    """
    result = bucket_df[["ticker", "bucket"]].copy()
    report: dict[str, dict] = {}

    for dim_name, ratios in bucket.ratios_per_dimension.items():
        scores: list[float] = []
        counts: list[int] = []
        for _, row in bucket_df.iterrows():
            score, n_used = compute_dimension_score(row, ratios, min_ratios)
            scores.append(score)
            counts.append(n_used)

        result[dim_name] = scores

        n_scored = sum(1 for s in scores if not pd.isna(s))
        avg_ratios = np.mean(counts) if counts else 0
        report[dim_name] = {
            "declared_ratios": len(ratios),
            "avg_ratios_used": float(round(avg_ratios, 1)),
            "n_scored": n_scored,
            "n_total": len(bucket_df),
        }

    return result, report


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    sector = get_sector_config(SECTOR_CODE)
    print(f"Sector: {sector.sector_code} — {sector.sector_name}")

    norm_path = find_latest_normalized()
    print(f"Loading: {norm_path.name}")
    df = pd.read_parquet(norm_path)
    print(f"  Shape: {df.shape}")

    all_dims: list[pd.DataFrame] = []

    for bucket_name, bucket in sector.buckets.items():
        bucket_df = df[df["bucket"] == bucket_name].copy()
        print(f"\n  Bucket: {bucket_name}  ({len(bucket_df)} tickers)")

        dims, report = compute_bucket_dimensions(bucket_df, bucket, MIN_RATIOS_PER_DIM)
        all_dims.append(dims)

        for dim_name, info in report.items():
            print(
                f"    {dim_name:20s}  declared={info['declared_ratios']}  "
                f"avg_used={info['avg_ratios_used']}  "
                f"scored={info['n_scored']}/{info['n_total']}"
            )

    combined = pd.concat(all_dims, axis=0, ignore_index=True, sort=False)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INTERIM_DIR / f"dimensions_{date.today().isoformat()}.parquet"
    combined.to_parquet(out_path, index=False)

    print(f"\nWrote {out_path}")
    print(f"  Shape: {combined.shape}")

    # Sanity: each dimension should have mean ≈ 0 per bucket (since it's a
    # mean of z-scores that themselves had mean 0). Small deviations happen
    # because NaN handling changes the effective set of tickers averaged.
    print("\nSanity check — dimension means per bucket (should be near 0):")
    dim_cols = [c for c in combined.columns if c not in ("ticker", "bucket")]
    means = combined.groupby("bucket")[dim_cols].mean().round(3)
    print(means.to_string())


if __name__ == "__main__":
    main()
