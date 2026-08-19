"""
Step 6 of the S&P 500 IT screener pipeline.

Combines the dimension scores (from step 5) into a composite score per
ticker per (scope, horizon) combination, then produces ranked outputs.

Scopes
------
    universal : all 73 tickers ranked together (cross-bucket, using z-scores
                that are already comparable because normalization was
                per-bucket in step 4).
    software  : only software bucket tickers.
    hardware  : only hardware bucket tickers.
    semis     : only semis bucket tickers.

Horizons
--------
    short  : 1-year focus, momentum-heavy. Weights defined in universal.py.
    medium : 3-5 year focus, balanced. Weights defined in universal.py.
    long   : 10+ year focus, quality-heavy. Weights defined in universal.py.

Weight adjustments per bucket ("tilts")
---------------------------------------
Each bucket declares small (+/-5pp) shifts on top of the base horizon
weights, e.g. software +5pp capital_efficiency / -5pp value. Tilts are
applied AFTER the base weights are picked, so short/medium/long remain
comparable across buckets while retaining bucket personality.

Missing dimensions
------------------
If a sector's bucket does not declare a dimension (e.g. Financials without
capital_efficiency), its base weight is redistributed proportionally over
the dimensions the bucket DOES have. This lets the same horizon table drive
every sector without special cases.

For sector 45 (IT), all three buckets declare all seven dimensions, so no
redistribution happens in this run. The logic is still exercised for
correctness.

Outputs
-------
    data/snapshots/rankings_YYYY-MM-DD.parquet
        Long-format table with columns:
          ticker, bucket, scope, horizon, composite,
          rank_within_scope, <7 dimensions...>

    data/snapshots/ranking_{scope}_{horizon}_YYYY-MM-DD.parquet   (x12)
        Per-(scope, horizon) file, sorted best-to-worst.

Run:
    python rankings_v1.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from contracts_v3 import (
    get_sector_config,
    WEIGHTS_BY_HORIZON,
    HORIZONS,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SECTOR_CODE = "45"
INTERIM_DIR = Path("data/interim")
SNAPSHOTS_DIR = Path("data/snapshots")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def find_latest_dimensions() -> Path:
    """Find the most recent dimensions_*.parquet from step 5."""
    if not INTERIM_DIR.exists():
        raise FileNotFoundError(f"{INTERIM_DIR} does not exist.")
    candidates = sorted(INTERIM_DIR.glob("dimensions_*.parquet"), reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No dimensions_*.parquet found in {INTERIM_DIR}.")
    return candidates[0]


def effective_weights_for_bucket(
    horizon: str,
    bucket,
    all_dimensions_available: list[str],
) -> dict[str, float]:
    """
    Return the actual dimension weights to use for one bucket at one horizon.

    Steps:
      1. Start from WEIGHTS_BY_HORIZON[horizon] (base weights, sum to 1.0).
      2. Zero out dimensions the bucket does NOT declare.
      3. Renormalize remaining weights so they sum to 1.0.
      4. Apply the bucket's tilts additively (they sum to 0 by construction).

    The result still sums to 1.0.
    """
    base = WEIGHTS_BY_HORIZON[horizon]
    bucket_dims = set(bucket.ratios_per_dimension.keys())

    # Step 1-2: keep only the base weights for dimensions the bucket has
    kept = {d: w for d, w in base.items() if d in bucket_dims and w > 0}

    if not kept:
        # Edge case: no dimensions overlap. Fall back to uniform weights over
        # what the bucket declares.
        return {d: 1.0 / len(bucket_dims) for d in bucket_dims}

    # Step 3: renormalize to sum 1.0
    total = sum(kept.values())
    normalized = {d: w / total for d, w in kept.items()}

    # Step 4: apply tilts additively. Only tilt dimensions that survived
    # the renormalization step.
    final = dict(normalized)
    for dim, tilt in bucket.tilts.items():
        if dim in final:
            final[dim] += tilt

    # Fill in any dimensions the bucket declares but that had zero base
    # weight AND received a positive tilt, so we don't silently drop them.
    for dim in bucket_dims:
        if dim not in final:
            final[dim] = bucket.tilts.get(dim, 0.0)

    # Clip negatives from over-aggressive tilts (defensive; not expected here)
    final = {d: max(w, 0.0) for d, w in final.items()}

    # Renormalize once more so the composite sums to exactly 1.0
    total = sum(final.values())
    if total <= 0:
        return {d: 1.0 / len(final) for d in final}
    return {d: w / total for d, w in final.items()}


def composite_score(dim_row: pd.Series, weights: dict[str, float]) -> float:
    """
    Weighted mean of dimension scores, ignoring dimensions that are NaN for
    this ticker. Weights of NaN dimensions are dropped and the remaining
    weights are renormalized so they sum to 1.0.
    """
    valid_pairs = [(dim, w) for dim, w in weights.items()
                   if dim in dim_row.index and pd.notna(dim_row[dim])]
    if not valid_pairs:
        return float("nan")
    total_w = sum(w for _, w in valid_pairs)
    if total_w <= 0:
        return float("nan")
    return sum(dim_row[dim] * (w / total_w) for dim, w in valid_pairs)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    sector = get_sector_config(SECTOR_CODE)
    print(f"Sector: {sector.sector_code} — {sector.sector_name}")

    dims_path = find_latest_dimensions()
    print(f"Loading: {dims_path.name}")
    df = pd.read_parquet(dims_path)
    print(f"  Shape: {df.shape}")

    dimension_cols = [c for c in df.columns if c not in ("ticker", "bucket")]
    print(f"  Dimensions: {dimension_cols}")

    # Print the effective weights we're about to use, for auditability
    print("\nEffective weights per (bucket, horizon):")
    for bucket_name, bucket in sector.buckets.items():
        for horizon in HORIZONS:
            w = effective_weights_for_bucket(horizon, bucket, dimension_cols)
            w_str = ", ".join(f"{d}={v:.3f}" for d, v in sorted(w.items()))
            print(f"  {bucket_name:9s} {horizon:6s}: sum={sum(w.values()):.3f}")
            print(f"    {w_str}")

    # Compute composite score per ticker per horizon (bucket-aware weights)
    long_rows: list[dict] = []

    for _, ticker_row in df.iterrows():
        ticker = ticker_row["ticker"]
        bucket_name = ticker_row["bucket"]
        bucket = sector.buckets[bucket_name]

        dim_row = ticker_row[dimension_cols]

        for horizon in HORIZONS:
            weights = effective_weights_for_bucket(horizon, bucket, dimension_cols)
            comp = composite_score(dim_row, weights)

            record = {
                "ticker": ticker,
                "bucket": bucket_name,
                "horizon": horizon,
                "composite": comp,
            }
            for d in dimension_cols:
                record[d] = ticker_row[d]
            long_rows.append(record)

    long_df = pd.DataFrame(long_rows)

    # Build 4 scopes × 3 horizons = 12 ranked slices
    print("\nRankings (top 5 per scope × horizon):")
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    all_ranked: list[pd.DataFrame] = []

    scopes = ["universal"] + list(sector.buckets.keys())
    for scope in scopes:
        for horizon in HORIZONS:
            if scope == "universal":
                subset = long_df[long_df["horizon"] == horizon].copy()
            else:
                subset = long_df[
                    (long_df["horizon"] == horizon) & (long_df["bucket"] == scope)
                ].copy()

            subset["scope"] = scope
            subset = subset.sort_values("composite", ascending=False, na_position="last")
            subset["rank_within_scope"] = range(1, len(subset) + 1)

            out_path = SNAPSHOTS_DIR / f"ranking_{scope}_{horizon}_{today}.parquet"
            subset.to_parquet(out_path, index=False)

            all_ranked.append(subset)

            top = subset.head(5)[["ticker", "bucket", "composite"]].to_string(index=False)
            print(f"\n  Scope={scope}  Horizon={horizon}  n={len(subset)}")
            for line in top.split("\n"):
                print(f"    {line}")

    combined = pd.concat(all_ranked, axis=0, ignore_index=True, sort=False)
    combined_path = SNAPSHOTS_DIR / f"rankings_{today}.parquet"
    combined.to_parquet(combined_path, index=False)

    print(f"\nWrote {combined_path}")
    print(f"  Shape: {combined.shape}   (73 tickers × 3 horizons × 4 scopes = 876 rows)")
    print(f"  Also wrote 12 per-slice files: ranking_<scope>_<horizon>_{today}.parquet")


if __name__ == "__main__":
    main()
