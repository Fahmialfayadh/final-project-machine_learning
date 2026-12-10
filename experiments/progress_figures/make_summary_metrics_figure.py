"""Coloured matrix tables (model x feature stage), one figure per metric.

Rows are the eight models of the comparison table, columns are the four feature
stages. Each cell carries its number and the column-wise best is bold; colour
runs light (worst) -> accent (best), normalised per column.

Numbers come from `experiments/perbandingan.md` (sections 2-5, validation 2026).

Usage:
    python experiments/progress_figures/make_summary_metrics_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent

STAGES = ["e1", "e2", "e3", "e4"]

ACCENT = "#2a9d8f"
TEXT = "#22313a"
NEUTRAL_ROW = "#e6eaeb"

ROWS = [
    "XGBoost",
    "Random Forest",
    "Ridge",
    "xRFM",
    "Ensemble Avg",
    "Ensemble Blend",
    "Ensemble Stack",
    "Persistence",
]
BASELINE_ROW = "Persistence"
GROUP_BREAKS = (3.5, 6.5)  # after the single models, before the baseline

# metric -> model -> [e1, e2, e3, e4]
RESULTS: dict[str, dict[str, list[float]]] = {
    "MAE": {
        "XGBoost": [3.86, 3.79, 3.25, 3.21],
        "Random Forest": [3.84, 3.78, 3.26, 3.22],
        "Ridge": [4.02, 3.85, 3.32, 3.29],
        "xRFM": [3.92, 3.82, 3.29, 3.29],
        "Ensemble Avg": [3.83, 3.75, 3.21, 3.19],
        "Ensemble Blend": [3.83, 3.76, 3.22, 3.20],
        "Ensemble Stack": [3.94, 3.79, 3.22, 3.20],
        "Persistence": [4.23, 4.23, 4.23, 4.23],
    },
    "RMSE": {
        "XGBoost": [5.98, 5.86, 5.01, 4.94],
        "Random Forest": [5.97, 5.85, 5.07, 5.00],
        "Ridge": [6.08, 5.84, 5.06, 5.04],
        "xRFM": [6.05, 5.85, 5.03, 5.00],
        "Ensemble Avg": [5.88, 5.76, 4.94, 4.90],
        "Ensemble Blend": [5.90, 5.77, 4.96, 4.91],
        "Ensemble Stack": [6.11, 5.83, 4.97, 4.92],
        "Persistence": [6.58, 6.58, 6.58, 6.58],
    },
    "R2": {
        "XGBoost": [0.871, 0.876, 0.910, 0.912],
        "Random Forest": [0.872, 0.877, 0.908, 0.910],
        "Ridge": [0.867, 0.877, 0.908, 0.909],
        "xRFM": [0.868, 0.877, 0.909, 0.910],
        "Ensemble Avg": [0.876, 0.881, 0.912, 0.914],
        "Ensemble Blend": [0.875, 0.880, 0.912, 0.913],
        "Ensemble Stack": [0.866, 0.878, 0.911, 0.913],
        "Persistence": [0.844, 0.844, 0.844, 0.844],
    },
}

SPEC = {
    "MAE": {"title": "MAE", "decimals": 2, "lower_is_better": True},
    "RMSE": {"title": "RMSE", "decimals": 2, "lower_is_better": True},
    "R2": {"title": "R²", "decimals": 3, "lower_is_better": False},
}


def id_number(value: float, decimals: int) -> str:
    """Format a number with a decimal comma, matching the Indonesian reports."""
    return f"{value:.{decimals}f}".replace(".", ",")


def figure_metric(metric: str) -> Path:
    spec = SPEC[metric]
    values = np.array([RESULTS[metric][name] for name in ROWS])
    scored = values[:-1]  # constant persistence row: reference only, off the scale

    lo = scored.min(axis=0)
    span = np.where(scored.max(axis=0) - lo == 0, 1.0, scored.max(axis=0) - lo)
    rank = (scored - lo) / span
    # 0 = light (worst), 1 = accent (best)
    shade = 1 - rank if spec["lower_is_better"] else rank

    cmap = LinearSegmentedColormap.from_list("accent", ["#eaf5f3", "#93cdc5", ACCENT])

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.215, right=0.975, top=0.885, bottom=0.055)

    ax.imshow(
        np.vstack([shade, np.full((1, len(STAGES)), np.nan)]),
        cmap=cmap, vmin=0, vmax=1, aspect="auto",
    )
    ax.axhspan(len(ROWS) - 1.5, len(ROWS) - 0.5, color=NEUTRAL_ROW, zorder=1)

    best_per_column = scored.min(axis=0) if spec["lower_is_better"] else scored.max(axis=0)
    for r, name in enumerate(ROWS):
        for c in range(len(STAGES)):
            is_best = r < len(ROWS) - 1 and np.isclose(values[r, c], best_per_column[c])
            dark_cell = r < len(shade) and shade[r, c] > 0.55
            ax.text(
                c, r, id_number(values[r, c], spec["decimals"]),
                ha="center", va="center", fontsize=21,
                color="white" if dark_cell else TEXT,
                fontweight="bold" if is_best else "normal",
            )

    for boundary in np.arange(-0.5, len(ROWS), 1):
        ax.axhline(
            boundary, color="white", linewidth=7 if boundary + 0.5 in GROUP_BREAKS else 2.5,
        )
    for boundary in np.arange(-0.5, len(STAGES), 1):
        ax.axvline(boundary, color="white", linewidth=2.5)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(range(len(STAGES)), STAGES, fontsize=19, color=TEXT)
    ax.xaxis.set_ticks_position("top")
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_yticks(range(len(ROWS)), ROWS, fontsize=19, color=TEXT)
    ax.tick_params(axis="y", length=0, pad=16)

    fig.text(
        0.02, 0.893, spec["title"], fontsize=26, color=TEXT,
        fontweight="bold", ha="left", va="bottom",
    )

    out = HERE / f"summary_{metric.lower()}.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})
    for metric in ("MAE", "RMSE", "R2"):
        print(f"wrote {figure_metric(metric).name}")


if __name__ == "__main__":
    main()
