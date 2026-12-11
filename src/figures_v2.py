"""Figure generation for the v2 repaired pipeline.

Produces fig1_degradation (two-panel degradation plot) as PDF and PNG at 300 DPI,
suitable for direct inclusion in the IEEE manuscript.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_ORDER = (
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
)

DARKENING_CONDITIONS = [
    ("Clean", "Clean"),
    ("Darkening 0.75", "0.75"),
    ("Darkening 0.50", "0.50"),
    ("Darkening 0.25", "0.25"),
]

BLUR_CONDITIONS = [
    ("Clean", "Clean"),
    ("Blur σ=1 px", "1"),
    ("Blur σ=2 px", "2"),
    ("Blur σ=4 px", "4"),
]


def load_degradation_results(results_dir: Path) -> dict:
    """Load degradation results from results_v2/metrics/degradation_summary.json."""
    path = results_dir / "metrics" / "degradation_summary.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("conditions", payload)


def fig1_degradation(results_dir: Path, output_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate fig1_degradation.pdf and fig1_degradation.png (300 DPI)."""
    if output_dir is None:
        output_dir = results_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_degradation_results(results_dir)
    if not data or "Clean" not in data:
        return _placeholder_fig1(output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), dpi=300)
    fig.subplots_adjust(top=0.84, bottom=0.22, wspace=0.18)

    experiments = ["E1", "E3", "E4", "E5", "E6", "E7"]
    colors = {
        "E1": "#1f77b4",
        "E3": "#2ca02c",
        "E4": "#d62728",
        "E5": "#9467bd",
        "E6": "#8c564b",
        "E7": "#e377c2",
    }
    markers = {
        "E1": "o",
        "E3": "^",
        "E4": "v",
        "E5": "s",
        "E6": "D",
        "E7": "P",
    }
    labels = {
        "E1": "E1 (Visual)",
        "E3": "E3 (Visual + Age)",
        "E4": "E4 (Visual + Variety)",
        "E5": "E5 (Visual + Age + Variety)",
        "E6": "E6 (HSV+LBP SVM)",
        "E7": "E7 (Stacked Late Fusion)",
    }

    e2_entry = data.get("Clean", {}).get("E2")
    e2_ba = float(e2_entry["mean_ba"]) * 100.0 if e2_entry and "mean_ba" in e2_entry else None

    panels = [
        (axes[0], DARKENING_CONDITIONS, "sRGB darkening factor", "(a) sRGB darkening"),
        (axes[1], BLUR_CONDITIONS, "Gaussian blur σ (px)", "(b) Gaussian blur"),
    ]

    for ax, cond_list, xlabel, title in panels:
        x_pos = np.arange(len(cond_list))
        for exp in experiments:
            if exp not in data.get("Clean", {}):
                continue
            means = []
            sds = []
            for cond_key, _ in cond_list:
                entry = data.get(cond_key, {}).get(exp, {})
                means.append(float(entry.get("mean_ba", np.nan)) * 100.0)
                sds.append(float(entry.get("sd_ba", 0.0)) * 100.0)
            means_arr = np.asarray(means, dtype=np.float64)
            sds_arr = np.asarray(sds, dtype=np.float64)
            color = colors.get(exp)
            ax.plot(
                x_pos,
                means_arr,
                marker=markers.get(exp, "o"),
                label=labels.get(exp, exp),
                color=color,
                linewidth=2.0,
                markersize=5.5,
            )
            ax.fill_between(
                x_pos,
                np.clip(means_arr - sds_arr, 0, 100),
                np.clip(means_arr + sds_arr, 0, 100),
                color=color,
                alpha=0.16,
            )

        if e2_ba is not None:
            ax.axhline(
                e2_ba,
                color="#555555",
                linestyle="--",
                linewidth=1.4,
                label=f"E2 Metadata-only ({e2_ba:.1f}%)",
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([tick for _, tick in cond_list], fontsize=10)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Balanced accuracy (%)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_ylim(0, 100)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Figure 1 — Balanced accuracy under controlled image degradation (v2, 5 folds × 5 seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )

    pdf_path = output_dir / "fig1_degradation.pdf"
    png_path = output_dir / "fig1_degradation.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure 1 saved: {pdf_path}, {png_path}", flush=True)
    return pdf_path, png_path


def _placeholder_fig1(output_dir: Path) -> tuple[Path, Path]:
    """Fallback placeholder when no degradation data is available."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), dpi=300)
    fig.subplots_adjust(top=0.84, bottom=0.22, wspace=0.18)
    for ax, title in zip(axes, ["(a) sRGB darkening", "(b) Gaussian blur"]):
        ax.text(
            0.5,
            0.5,
            "No degradation results yet.\nRun scripts/run_v2.py --run-extended first.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Figure 1 — Balanced accuracy under controlled image degradation",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "fig1_degradation.pdf"
    png_path = output_dir / "fig1_degradation.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Placeholder Figure 1 saved to {output_dir}", flush=True)
    return pdf_path, png_path
