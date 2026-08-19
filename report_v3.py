"""
Step 7 of the S&P 500 IT screener pipeline (v2).

Generates all 12 chart images from the rankings produced in step 6:

  - 4 scopes (universal, software, hardware, semis) x 3 horizons
    (short, medium, long) = 12 PNG bar charts.
  - 1 telegram_message.txt with a short HTML-formatted summary intended
    for the Telegram bot delivery in step 8.

Output: data/reports/YYYY-MM-DD/

For universal (n=73): shows top 15 + bottom 5.
For per-bucket (n=20-27): shows top 10 + bottom 3, or all rows if fewer.

Bars are colored by bucket. Universal charts show the mix; per-bucket
charts use a single color and skip the legend.

Run:
    python report_v2.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless — required for GitHub Actions / no display

import matplotlib.pyplot as plt
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SNAPSHOTS_DIR = Path("data/snapshots")
REPORTS_ROOT = Path("data/reports")

HORIZONS = ("short", "medium", "long")
SCOPES = ("universal", "software", "hardware", "semis")

BUCKET_COLORS = {
    "software": "#4A90E2",  # blue
    "hardware": "#F5A623",  # orange
    "semis":    "#9B59B6",  # purple
}

# Top / bottom counts vary by scope size
COUNTS_BY_SCOPE = {
    "universal": (15, 5),
    "software":  (10, 3),
    "hardware":  (10, 3),
    "semis":     (10, 3),
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def find_ranking_file(scope: str, horizon: str) -> Path:
    """Locate the most recent per-slice ranking parquet for scope+horizon."""
    pattern = f"ranking_{scope}_{horizon}_*.parquet"
    candidates = sorted(SNAPSHOTS_DIR.glob(pattern), reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"No file matching {pattern} in {SNAPSHOTS_DIR}. "
            f"Run rankings_v1.py first."
        )
    return candidates[0]


def select_top_bottom(
    df: pd.DataFrame,
    top_n: int,
    bottom_n: int,
) -> tuple[pd.DataFrame, bool]:
    """
    Return the rows to plot (top + bottom, sorted desc) and a bool
    indicating whether to draw a separator line. If the frame is small
    enough that top and bottom would overlap, all rows are returned.
    """
    df = df.dropna(subset=["composite"]).sort_values(
        "composite", ascending=False
    )
    if len(df) <= top_n + bottom_n:
        # Small bucket: show everything, no separator needed
        return df.reset_index(drop=True), False
    top = df.head(top_n)
    bot = df.tail(bottom_n)
    combined = pd.concat([top, bot], axis=0).reset_index(drop=True)
    return combined, True


def plot_ranking(
    df: pd.DataFrame,
    scope: str,
    horizon: str,
    report_date: str,
    out_path: Path,
) -> None:
    """
    Bar chart: top N (positive composite) + bottom M (negative),
    colored by bucket. Written to out_path as PNG.
    """
    top_n, bottom_n = COUNTS_BY_SCOPE[scope]
    plot_df, has_separator = select_top_bottom(df, top_n, bottom_n)

    # Reverse so best is at top of the horizontal chart
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)

    n_bars = len(plot_df)
    fig_h = max(5, n_bars * 0.32)
    fig, ax = plt.subplots(figsize=(9, fig_h), dpi=140)

    colors = [BUCKET_COLORS.get(b, "#888888") for b in plot_df["bucket"]]
    ax.barh(
        y=range(n_bars),
        width=plot_df["composite"],
        color=colors,
        edgecolor="none",
    )

    # Y-axis labels
    ax.set_yticks(range(n_bars))
    ax.set_yticklabels(plot_df["ticker"], fontsize=10)
    ax.set_xlabel("Puntaje compuesto (z-score, mayor = mejor)", fontsize=10)

    # Zero reference line
    ax.axvline(0, color="#333333", linewidth=0.7, linestyle="-")

    # Separator between top and bottom, if applicable
    if has_separator:
        sep_y = bottom_n - 0.5  # bottom section is at the bottom of the axis
        ax.axhline(sep_y, color="#CCCCCC", linewidth=0.5, linestyle="--")

    # Value labels at bar ends
    x_range = max(abs(plot_df["composite"].max()),
                  abs(plot_df["composite"].min()))
    x_pad = x_range * 0.02
    for i, comp in enumerate(plot_df["composite"]):
        ha = "left" if comp >= 0 else "right"
        offset = x_pad if comp >= 0 else -x_pad
        ax.text(comp + offset, i, f"{comp:+.2f}",
                va="center", ha=ha, fontsize=9)

    # Title
    horizon_label = {"short": "1Y", "medium": "3-5Y", "long": "10Y+"}[horizon]
    horizon_label_es = {"short": "Corto", "medium": "Medio", "long": "Largo"}[horizon]
    scope_label_map = {
        "universal": "Universal",
        "software": "Software",
        "hardware": "Hardware",
        "semis": "Semiconductores",
    }
    scope_label = scope_label_map.get(scope, scope.capitalize())
    if has_separator:
        subtitle = f"Top {top_n} + Bottom {bottom_n}"  # kept as-is: universal financial vocab
    else:
        subtitle = f"Todos los {len(plot_df)} tickers"
    ax.set_title(
        f"S&P 500 IT — {scope_label} — Horizonte {horizon_label_es} ({horizon_label})\n"
        f"{subtitle}   ·   {report_date}",
        fontsize=12, pad=12, loc="left",
    )

    # Legend only when universal (multiple buckets in view)
    if scope == "universal":
        present_buckets = [b for b in BUCKET_COLORS if b in plot_df["bucket"].values]
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, color=BUCKET_COLORS[b], label=b)
            for b in present_buckets
        ]
        if legend_handles:
            ax.legend(handles=legend_handles, loc="lower right",
                      fontsize=9, frameon=False)

    # Clean spines
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(axis="both", colors="#333333", labelsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def build_telegram_message(
    universal_by_horizon: dict[str, pd.DataFrame],
    report_date: str,
) -> str:
    """
    Short HTML summary in Spanish. Focuses on the universal ranking
    (cross-bucket) because per-bucket detail is in the attached charts.
    """
    lines: list[str] = []
    lines.append(f"<b>📈 Screener Fundamental — S&amp;P 500 TI</b>")
    lines.append(f"<i>{report_date}</i>")
    lines.append("")

    for horizon in HORIZONS:
        df = universal_by_horizon[horizon].dropna(subset=["composite"]).copy()
        top3 = df.nlargest(3, "composite")
        bot2 = df.nsmallest(2, "composite")

        horizon_label = {
            "short": "Corto plazo (1A)",
            "medium": "Medio plazo (3-5A)",
            "long": "Largo plazo (10A+)",
        }[horizon]
        lines.append(f"<b>▸ {horizon_label}</b>")

        top_str = "  ".join(
            f"<code>{row.ticker}</code> {row.composite:+.2f}"
            for row in top3.itertuples()
        )
        lines.append(f"🏆 Mejores: {top_str}")

        bot_str = "  ".join(
            f"<code>{row.ticker}</code> {row.composite:+.2f}"
            for row in bot2.itertuples()
        )
        lines.append(f"⚠️ Peores: {bot_str}")
        lines.append("")

    lines.append(
        "<i>Adjunto 12 gráficos: universal + software + hardware + "
        "semiconductores, cada uno a corto, medio y largo plazo. El puntaje "
        "compuesto es la media ponderada de 7 dimensiones (Calidad, Valor, "
        "Crecimiento, Solvencia, Eficiencia del Capital, Asignación del "
        "Capital y Momentum), estandarizada por bucket.</i>"
    )

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    if not SNAPSHOTS_DIR.exists():
        raise FileNotFoundError(
            f"{SNAPSHOTS_DIR} does not exist. Run rankings_v1.py first."
        )

    report_date = date.today().isoformat()
    report_dir = REPORTS_ROOT / report_date
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating report for {report_date}")
    print(f"  Output: {report_dir}")

    # Load all 12 slices into a nested dict for easy access
    universal_by_horizon: dict[str, pd.DataFrame] = {}
    for scope in SCOPES:
        for horizon in HORIZONS:
            ranking_path = find_ranking_file(scope, horizon)
            df = pd.read_parquet(ranking_path)

            if scope == "universal":
                universal_by_horizon[horizon] = df

            img_path = report_dir / f"{scope}_{horizon}.png"
            plot_ranking(df, scope, horizon, report_date, img_path)
            print(f"  Wrote {img_path.name}  ({len(df)} tickers)")

    msg = build_telegram_message(universal_by_horizon, report_date)
    msg_path = report_dir / "telegram_message.txt"
    msg_path.write_text(msg, encoding="utf-8")
    print(f"  Wrote {msg_path.name}  ({len(msg.splitlines())} lines)")

    print(f"\nTotal: 12 PNG charts + 1 message file")
    print("\nMessage preview:")
    print("-" * 60)
    print(msg)
    print("-" * 60)


if __name__ == "__main__":
    main()
