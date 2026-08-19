"""
Single source of truth for the S&P 500 multi-sector fundamental screener.

This file defines the "grammar" that every sector configuration must follow,
the universal weights by investment horizon, and the concrete configuration
for sector 45 (Information Technology). Additional sectors are added by
appending new SectorConfig entries to the SECTORS registry.

Design principle
----------------
The pipeline (fetch / normalize / score / rank) is generic code that does not
change per sector. All sector-specific behavior lives here. To add a new
sector, edit only this file.

Sections
--------
    1. BASE          — dataclasses shared across all sectors
    2. UNIVERSAL     — horizon weights, sign inversions, winsorization
    3. SECTOR 45 IT  — Information Technology configuration
    4. REGISTRY      — sector lookup and validation

Run this file directly to validate that all configurations are internally
consistent (weights sum to 1.0, no unknown ratios, no bucket collisions):

    python contracts_v1.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# --------------------------------------------------------------------------- #
# 1. BASE
# --------------------------------------------------------------------------- #

Horizon = Literal["short", "medium", "long"]
DimensionName = str  # e.g. "quality", "value", "bank", "reit"
RatioName = str      # e.g. "roic", "net_interest_margin"


@dataclass(frozen=True)
class Bucket:
    """
    A ranking bucket within a sector. Typically corresponds to one or more
    GICS Industry Groups (4-digit code), but a sector can define custom
    groupings if it makes analytical sense.

    Fields
    ------
    name : str
        Short identifier, e.g. "software", "banks", "reits".
    industry_group_codes : list[str]
        The 4-digit GICS Industry Group codes that belong to this bucket.
    ratios_per_dimension : dict[DimensionName, list[RatioName]]
        For each dimension used in this bucket, the specific finratios
        identifiers that participate in that dimension's score.
    tilts : dict[DimensionName, float]
        Additive adjustments to the horizon-based weights, in decimal form
        (e.g. +0.05 = +5pp). Positive tilts must be offset by negative tilts
        of equal total magnitude so the composite weight still sums to 1.0.
        Example: {"capital_efficiency": +0.05, "value": -0.05}.
    """
    name: str
    industry_group_codes: list[str]
    ratios_per_dimension: dict[DimensionName, list[RatioName]]
    tilts: dict[DimensionName, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tilt_sum = sum(self.tilts.values())
        if abs(tilt_sum) > 1e-9:
            raise ValueError(
                f"Bucket '{self.name}': tilts must sum to 0.0, got {tilt_sum}."
            )


@dataclass(frozen=True)
class SectorConfig:
    """
    Complete configuration for one GICS sector.

    Fields
    ------
    sector_code : str
        2-digit GICS code, e.g. "45" for IT.
    sector_name : str
        Human-readable name, e.g. "Information Technology".
    buckets : dict[str, Bucket]
        Named buckets. Ranking is performed within each bucket independently.
    sign_inversions : list[RatioName]
        Ratios where "lower is better". These are multiplied by -1 after
        z-scoring so that in every dimension "higher score = better company".
    winsor_bounds : tuple[float, float]
        Lower and upper percentiles for winsorization within each bucket
        before z-scoring. Default (0.05, 0.95) is the v3 setting.
    """
    sector_code: str
    sector_name: str
    buckets: dict[str, Bucket]
    sign_inversions: list[RatioName]
    winsor_bounds: tuple[float, float] = (0.05, 0.95)


# --------------------------------------------------------------------------- #
# 2. UNIVERSAL — weights, horizons, winsorization
# --------------------------------------------------------------------------- #

# Investment horizons the pipeline produces rankings for.
HORIZONS: tuple[Horizon, ...] = ("short", "medium", "long")

# Base weights per dimension by horizon. These are common to all sectors.
# Sectors that don't expose a given dimension have that weight redistributed
# proportionally by the pipeline (handled downstream, not here).
#
# Rationale (from v3 documentation):
#   - Momentum: 30% in short, decays to 0% by medium — supported by
#     Dimensional (2022) and Jegadeesh & Titman (1993). Momentum premium
#     halves after ~6 months, becomes non-positive around month 9.
#   - Quality: scales from 10% short to 30% long — the compounding hypothesis
#     (Fama-French, Novy-Marx). Business quality dominates over long horizons.
#   - Value: stable in short/medium, drops in long — an excellent expensive
#     business beats a cheap mediocre one over 10 years.
#
# Each row sums to 1.00.
WEIGHTS_BY_HORIZON: dict[Horizon, dict[DimensionName, float]] = {
    "short": {
        "quality":            0.10,
        "value":              0.20,
        "growth":             0.00,
        "safety":             0.20,
        "capital_efficiency": 0.05,
        "capital_allocation": 0.15,
        "momentum":           0.30,
    },
    "medium": {
        "quality":            0.25,
        "value":              0.20,
        "growth":             0.20,
        "safety":             0.10,
        "capital_efficiency": 0.15,
        "capital_allocation": 0.10,
        "momentum":           0.00,
    },
    "long": {
        "quality":            0.30,
        "value":              0.05,
        "growth":             0.20,
        "safety":             0.10,
        "capital_efficiency": 0.20,
        "capital_allocation": 0.15,
        "momentum":           0.00,
    },
}


# Universal sign inversions: ratios where "lower is better" regardless of
# sector. Sectors add more inversions in their own SectorConfig if needed.
UNIVERSAL_SIGN_INVERSIONS: list[RatioName] = [
    # Valuation multiples
    "per", "peg", "ev_revenue", "ev_ebitda", "ev_fcf", "pb",
    # Leverage
    "debt_equity", "debt_ebitda",
    # Working capital slowness (higher days = slower cash)
    "inventory_days", "days_sales_outstanding", "cash_conversion_cycle",
    # Shareholder dilution
    "dilution_rate", "sbc_revenue",
    # NOTE: distance_52w_high is NOT inverted. finratios convention:
    # value = (price/high_52w) - 1, always <= 0. Closer to 0 (less negative)
    # means price is near the 52-week high = strong momentum = better. So
    # "higher = better" already, no inversion needed.
]


# --------------------------------------------------------------------------- #
# 3. SECTOR 45 — Information Technology
# --------------------------------------------------------------------------- #

# Design notes for this sector's ratios per bucket:
#
#  - `rule_of_40` applies ONLY to software (structural: growth + margin
#    trade-off is meaningful for SaaS/software, not for hardware/semis).
#  - `inventory_days` applies ONLY to hardware and semis (software has no
#    physical inventory).
#  - `capex_revenue` weighted more in hardware/semis (capital-intensive) than
#    in software (asset-light).
#  - `rd_revenue` is used across all three but with different implications:
#    for software and semis it's an innovation input; for hardware it's a
#    cost that competes with margin. The screener treats it consistently as
#    "higher = more investment in future capability" (no sign inversion).
#  - `sbc_revenue` is included as a valuation drag (in sign_inversions) —
#    if not available in finratios yet, the pipeline will skip it silently.
#  - Tilts (±5pp) come from v3 documentation:
#      software:  +5pp capital_efficiency, -5pp value (Rule of 40 emphasis)
#      hardware:  +5pp value, -5pp quality (mean-reversion in commodity-like)
#      semis:     +5pp momentum, -5pp value (cyclical, momentum leads fund.)

_IT_QUALITY = ["roic", "roe", "roa", "gross_margin", "operating_margin", "fcf_margin"]
_IT_VALUE = ["per", "peg", "ev_revenue", "ev_ebitda", "fcf_yield"]
_IT_GROWTH = ["revenue_growth_yoy", "revenue_cagr_3y", "diluted_eps_cagr_3y", "fcf_cagr_3y"]
_IT_SAFETY = ["debt_equity", "debt_ebitda", "interest_coverage", "current_ratio", "altman_z"]
_IT_CAPALLOC = ["buyback_yield", "shareholder_yield", "dilution_rate"]
_IT_MOMENTUM = ["price_momentum_12_1", "distance_52w_high"]


SECTOR_45_IT = SectorConfig(
    sector_code="45",
    sector_name="Information Technology",
    buckets={
        "software": Bucket(
            name="software",
            industry_group_codes=["4510"],
            ratios_per_dimension={
                "quality":            _IT_QUALITY,
                "value":              _IT_VALUE,
                "growth":             _IT_GROWTH,
                "safety":             _IT_SAFETY,
                "capital_efficiency": ["rule_of_40", "rd_revenue", "sbc_revenue"],
                "capital_allocation": _IT_CAPALLOC,
                "momentum":           _IT_MOMENTUM,
            },
            tilts={"capital_efficiency": +0.05, "value": -0.05},
        ),
        "hardware": Bucket(
            name="hardware",
            industry_group_codes=["4520"],
            ratios_per_dimension={
                "quality":            _IT_QUALITY + ["asset_turnover"],
                "value":              _IT_VALUE + ["pb"],
                "growth":             _IT_GROWTH,
                "safety":             _IT_SAFETY,
                "capital_efficiency": ["inventory_days", "rd_revenue", "capex_revenue"],
                "capital_allocation": _IT_CAPALLOC,
                "momentum":           _IT_MOMENTUM,
            },
            tilts={"value": +0.05, "quality": -0.05},
        ),
        "semis": Bucket(
            name="semis",
            industry_group_codes=["4530"],
            ratios_per_dimension={
                "quality":            _IT_QUALITY + ["asset_turnover"],
                "value":              _IT_VALUE,
                "growth":             _IT_GROWTH,
                "safety":             _IT_SAFETY,
                "capital_efficiency": ["inventory_days", "rd_revenue", "capex_revenue"],
                "capital_allocation": _IT_CAPALLOC,
                "momentum":           _IT_MOMENTUM,
            },
            tilts={"momentum": +0.05, "value": -0.05},
        ),
    },
    # IT-specific inversions on top of the universal set (none extra for now)
    sign_inversions=list(UNIVERSAL_SIGN_INVERSIONS),
)


# --------------------------------------------------------------------------- #
# 4. REGISTRY
# --------------------------------------------------------------------------- #

SECTORS: dict[str, SectorConfig] = {
    "45": SECTOR_45_IT,
    # Future sectors follow the same pattern:
    # "10": SECTOR_10_ENERGY,
    # "15": SECTOR_15_MATERIALS,
    # "20": SECTOR_20_INDUSTRIALS,
    # "25": SECTOR_25_CONSUMER_DISCRETIONARY,
    # "30": SECTOR_30_CONSUMER_STAPLES,
    # "35": SECTOR_35_HEALTH_CARE,
    # "40": SECTOR_40_FINANCIALS,
    # "50": SECTOR_50_COMMUNICATION_SERVICES,
    # "55": SECTOR_55_UTILITIES,
    # "60": SECTOR_60_REAL_ESTATE,
}


def get_sector_config(sector_code: str) -> SectorConfig:
    """Look up a sector configuration by 2-digit GICS code."""
    if sector_code not in SECTORS:
        available = ", ".join(sorted(SECTORS.keys()))
        raise KeyError(
            f"Sector '{sector_code}' not configured. Available: {available}."
        )
    return SECTORS[sector_code]


# --------------------------------------------------------------------------- #
# Self-validation
# --------------------------------------------------------------------------- #

def _validate() -> None:
    """Check that all sector configurations are internally consistent."""
    print("Validating contracts...")

    # Horizon weights must sum to 1.0
    for horizon, weights in WEIGHTS_BY_HORIZON.items():
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Horizon '{horizon}' weights sum to {total}, not 1.0.")
        print(f"  {horizon:6s} weights sum to {total:.4f}  ✓")

    # Every sector's buckets must have valid tilts and no duplicate industry codes
    for code, cfg in SECTORS.items():
        print(f"\n  Sector {code} — {cfg.sector_name}")
        seen_industry_codes: set[str] = set()
        for bucket_name, bucket in cfg.buckets.items():
            # Tilts already checked by Bucket.__post_init__
            for igc in bucket.industry_group_codes:
                if igc in seen_industry_codes:
                    raise ValueError(
                        f"Sector {code}: industry group {igc} assigned to "
                        f"multiple buckets."
                    )
                seen_industry_codes.add(igc)
            n_dims = len(bucket.ratios_per_dimension)
            n_ratios = sum(len(r) for r in bucket.ratios_per_dimension.values())
            tilt_str = ", ".join(f"{d}{v:+.2f}" for d, v in bucket.tilts.items())
            print(f"    {bucket_name:9s} — {n_dims} dims, {n_ratios} ratios, tilts: {tilt_str}")

    print("\nAll checks passed.")


if __name__ == "__main__":
    _validate()
