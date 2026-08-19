"""
Step 4 of the S&P 500 IT screener pipeline.

Normalizes ratios so they are comparable within each bucket. For every ratio
used by a bucket:

    1. Winsorize between the 5th and 95th percentiles (per bucket) to clip
       outliers without discarding tickers.
    2. Z-score (mean = 0, std = 1) within the bucket. NaN values stay NaN
       and do not contribute to the mean/std calculation.
    3. Sign-invert if the ratio is in `sign_inversions` (e.g. PER, debt_equity):
       multiply the z-score by -1 so that after this step, in EVERY column,
       higher = better.

After this step, ratios are on the same scale and can be summed into
dimension scores in step 5.

Output: data/interim/normalized_YYYY-MM-DD.parquet

Same schema as the fetch output, but ratio columns now contain z-scores
where NaN means "data not available".

Run:
    python normalize_v1.py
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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def find_latest_ratios() -> Path:
    """Find the most recent ratios parquet from step 3."""
    if not INTERIM_DIR.exists():
        raise FileNotFoundError(f"{INTERIM_DIR} does not exist. Run fetch_v1.py first.")
    candidates = sorted(INTERIM_DIR.glob("ratios_*.parquet"), reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"No ratios_*.parquet found in {INTERIM_DIR}. Run fetch_v1.py first."
        )
    return candidates[0]


def winsorize(s: pd.Series, low_pct: float, high_pct: float) -> pd.Series:
    """
    Clip values below low_pct and above high_pct percentile. NaNs are
    ignored when computing the percentiles and remain NaN in the output.

    If fewer than 3 non-NaN values are present, returns the series unchanged
    (percentiles are meaningless with n<3).
    """
    if s.notna().sum() < 3:
        return s
    lo = s.quantile(low_pct)
    hi = s.quantile(high_pct)
    return s.clip(lower=lo, upper=hi)


def zscore(s: pd.Series) -> pd.Series:
    """
    Standard z-score. NaNs pass through. Returns all-NaN if std is 0 or if
    the series has fewer than 2 non-NaN values (variance undefined).
    """
    if s.notna().sum() < 2:
        return pd.Series(np.nan, index=s.index, dtype="float64")
    mean = s.mean()
    std = s.std(ddof=0)
    if std == 0 or pd.isna(std):
        return pd.Series(np.nan, index=s.index, dtype="float64")
    return (s - mean) / std


def collect_bucket_ratios(bucket) -> list[str]:
    """Deduplicated list of ratios a bucket declares across all dimensions."""
    seen: set[str] = set()
    ordered: list[str] = []
    for dim_ratios in bucket.ratios_per_dimension.values():
        for r in dim_ratios:
            if r not in seen:
                seen.add(r)
                ordered.append(r)
    return ordered


def normalize_bucket(
    bucket_df: pd.DataFrame,
    ratios: list[str],
    sign_inversions: list[str],
    winsor_bounds: tuple[float, float],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    Normalize every ratio in the bucket. Returns the normalized frame and
    a small report per ratio for sanity checking.
    """
    result = bucket_df.copy()
    report: dict[str, dict] = {}
    low, high = winsor_bounds

    for ratio in ratios:
        if ratio not in result.columns:
            report[ratio] = {"status": "missing_from_data"}
            continue

        raw = result[ratio]
        n_valid = raw.notna().sum()

        if n_valid == 0:
            report[ratio] = {"status": "all_nan", "n_valid": 0}
            continue

        winsorized = winsorize(raw, low, high)
        z = zscore(winsorized)

        inverted = ratio in sign_inversions
        if inverted:
            z = -z

        result[ratio] = z
        report[ratio] = {
            "status": "ok",
            "n_valid": int(n_valid),
            "raw_mean": float(raw.mean()),
            "raw_std": float(raw.std(ddof=0)),
            "z_mean": float(z.mean()) if z.notna().any() else float("nan"),
            "z_std": float(z.std(ddof=0)) if z.notna().any() else float("nan"),
            "sign_inverted": inverted,
        }

    return result, report


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    sector = get_sector_config(SECTOR_CODE)
    print(f"Sector: {sector.sector_code} — {sector.sector_name}")
    print(f"Winsor bounds: {sector.winsor_bounds}")
    print(f"Sign inversions: {sector.sign_inversions}")

    ratios_path = find_latest_ratios()
    print(f"\nLoading: {ratios_path.name}")
    df = pd.read_parquet(ratios_path)
    print(f"  Shape: {df.shape}")

    all_normalized: list[pd.DataFrame] = []
    all_reports: dict[str, dict[str, dict]] = {}

    for bucket_name, bucket in sector.buckets.items():
        bucket_df = df[df["bucket"] == bucket_name].copy()
        ratios = collect_bucket_ratios(bucket)
        print(f"\n  Bucket: {bucket_name}  ({len(bucket_df)} tickers, {len(ratios)} ratios)")

        normalized, report = normalize_bucket(
            bucket_df, ratios, sector.sign_inversions, sector.winsor_bounds,
        )
        all_normalized.append(normalized)
        all_reports[bucket_name] = report

        # Report: after normalization, each ratio should have z_mean ≈ 0 and z_std ≈ 1
        ok_ratios = [r for r, info in report.items() if info["status"] == "ok"]
        print(f"    Normalized {len(ok_ratios)} of {len(ratios)} ratios successfully.")

        # Flag any ratio where the z_mean is far from 0 (should be exact 0 after z-score)
        bad_means = [
            r for r in ok_ratios
            if abs(report[r]["z_mean"]) > 1e-9
        ]
        if bad_means:
            print(f"    WARNING: z_mean not zero for {bad_means}")

        # Flag ratios with low sample size (< half the bucket)
        low_n = [
            (r, report[r]["n_valid"]) for r in ok_ratios
            if report[r]["n_valid"] < len(bucket_df) / 2
        ]
        if low_n:
            print(f"    Low sample: {low_n}")

    combined = pd.concat(all_normalized, axis=0, ignore_index=True, sort=False)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INTERIM_DIR / f"normalized_{date.today().isoformat()}.parquet"
    combined.to_parquet(out_path, index=False)

    print(f"\nWrote {out_path}")
    print(f"  Shape: {combined.shape}")

    # Global sanity: show that after normalization, a few known ratios have
    # the expected properties per bucket.
    print("\nSanity check — per-bucket z-score means (should be ~0.0):")
    sample_ratios = ["roic", "per", "debt_equity"]
    for r in sample_ratios:
        if r in combined.columns:
            per_bucket = combined.groupby("bucket")[r].mean().round(4).to_dict()
            print(f"  {r:15s}: {per_bucket}")


if __name__ == "__main__":
    main()
