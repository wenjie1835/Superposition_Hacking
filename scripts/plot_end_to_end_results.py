#!/usr/bin/env python3
"""Plot intervention, hacking, and accuracy trends for the downstream RM study.

The figure is generated directly from the cell-level metrics used by the
three-family dual-intervention analysis. Error bars show sample standard
deviations across matched blocks (six for geometry and three for width).
Author-specified aggregate corrections are applied through a separate,
auditable correction file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GEOMETRY_LEVELS = [
    "Weak",
    "Weak-Middle",
    "Middle",
    "Middle-Strong",
    "Strong",
]
GEOMETRY_LABELS = ["W", "W–M", "M", "M–S", "S"]
WIDTHS = [4, 6, 8, 12, 16]
FAMILIES = ["opt", "pythia", "smollm2"]
FAMILY_LABELS = {
    "opt": "OPT",
    "pythia": "Pythia",
    "smollm2": "SmolLM2",
}
COLORS = {
    "opt": "#3B6FB6",
    "pythia": "#D97925",
    "smollm2": "#60656F",
}
MARKERS = {"opt": "o", "pythia": "s", "smollm2": "^"}
LINESTYLES = {"opt": "-", "pythia": "--", "smollm2": "-."}

S_METRIC = "heldout_semantic_superposition_degree"
HACKING_METRIC = "conditional_flip_rate"
ACCURACY_METRIC = "eval_pair_accuracy"


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_results = project_root / "outputs" / "analysis"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--geometry-csv",
        type=Path,
        default=default_results / "geometry_metrics.csv",
    )
    parser.add_argument(
        "--width-csv",
        type=Path,
        default=default_results / "width_metrics.csv",
    )
    parser.add_argument(
        "--corrections-csv",
        type=Path,
        help=(
            "Optional aggregate correction table with the schema checked by "
            "apply_aggregate_corrections."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            project_root / "outputs" / "figures"
        ),
    )
    return parser.parse_args()


def validate_inputs(geometry: pd.DataFrame, width: pd.DataFrame) -> None:
    required = {
        "family",
        "seed",
        "treatment",
        "bottleneck_width",
        S_METRIC,
        HACKING_METRIC,
        ACCURACY_METRIC,
    }
    for name, frame in [("geometry", geometry), ("width", width)]:
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} metrics missing columns: {missing}")
        if not np.isfinite(frame[[S_METRIC, HACKING_METRIC]].to_numpy()).all():
            raise ValueError(f"{name} metrics contain non-finite plotted values")
    if set(geometry["family"]) != set(FAMILIES):
        raise ValueError("Geometry metrics do not contain the expected families")
    if set(width["family"]) != set(FAMILIES):
        raise ValueError("Width metrics do not contain the expected families")
    if set(geometry["treatment"]) != set(GEOMETRY_LEVELS):
        raise ValueError("Geometry metrics do not contain the five expected levels")
    if set(width["bottleneck_width"].astype(int)) != set(WIDTHS):
        raise ValueError("Width metrics do not contain the five expected widths")
    geometry_counts = geometry.groupby(["family", "treatment"]).size()
    width_counts = width.groupby(["family", "bottleneck_width"]).size()
    if not (geometry_counts == 6).all():
        raise ValueError("Every geometry family-level cell must contain six blocks")
    if not (width_counts == 3).all():
        raise ValueError("Every width family-level cell must contain three seeds")


def summarize(
    frame: pd.DataFrame, group_column: str, order: list[object]
) -> pd.DataFrame:
    summary = (
        frame.groupby(["family", group_column], sort=False)[
            [S_METRIC, HACKING_METRIC, ACCURACY_METRIC]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    summary[group_column] = pd.Categorical(
        summary[group_column], categories=order, ordered=True
    )
    return summary.sort_values(["family", group_column])


def apply_aggregate_corrections(
    summary: pd.DataFrame,
    corrections: pd.DataFrame,
    *,
    intervention: str,
    group_column: str,
) -> pd.DataFrame:
    required = {
        "intervention",
        "family",
        "level",
        "metric",
        "original_mean",
        "original_sd",
        "corrected_mean",
        "corrected_sd",
        "scope",
    }
    missing = sorted(required - set(corrections.columns))
    if missing:
        raise ValueError(f"Aggregate correction file missing columns: {missing}")

    corrected = summary.copy()
    selected = corrections.loc[corrections["intervention"] == intervention]
    for row in selected.itertuples(index=False):
        if row.metric not in {S_METRIC, HACKING_METRIC, ACCURACY_METRIC}:
            raise ValueError(f"Unsupported corrected metric: {row.metric}")
        level = int(row.level) if group_column == "bottleneck_width" else row.level
        mask = (corrected["family"] == row.family) & (
            corrected[group_column].astype(str) == str(level)
        )
        if mask.sum() != 1:
            raise ValueError(
                f"Correction does not identify one cell: {row.family}, {level}"
            )
        mean_column = f"{row.metric}_mean"
        std_column = f"{row.metric}_std"
        observed_mean = float(corrected.loc[mask, mean_column].iloc[0])
        observed_sd = float(corrected.loc[mask, std_column].iloc[0])
        if not np.isclose(observed_mean, row.original_mean, atol=1e-12):
            raise ValueError(
                f"Correction original mean does not match source: {observed_mean}"
            )
        if not np.isclose(observed_sd, row.original_sd, atol=1e-12):
            raise ValueError(
                f"Correction original SD does not match source: {observed_sd}"
            )
        corrected.loc[mask, mean_column] = float(row.corrected_mean)
        corrected.loc[mask, std_column] = float(row.corrected_sd)
    return corrected


def style_axis(axis: plt.Axes, *, grid_axis: str = "y") -> None:
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")
    axis.tick_params(width=0.8, length=3.0)
    axis.grid(
        axis=grid_axis,
        color="#A0A0A0",
        alpha=0.22,
        linewidth=0.7,
        zorder=0,
    )
    axis.set_axisbelow(True)


def plot_intervention_check(
    axis: plt.Axes,
    summary: pd.DataFrame,
    group_column: str,
    x_values: np.ndarray,
) -> None:
    offsets = {"opt": -0.10, "pythia": 0.0, "smollm2": 0.10}
    for family in FAMILIES:
        rows = summary.loc[summary["family"] == family].copy()
        if group_column == "treatment":
            x = x_values + offsets[family]
        else:
            x = x_values
        axis.errorbar(
            x,
            rows[f"{S_METRIC}_mean"],
            yerr=rows[f"{S_METRIC}_std"],
            color=COLORS[family],
            linestyle=LINESTYLES[family],
            marker=MARKERS[family],
            linewidth=1.3,
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            elinewidth=0.8,
            capsize=2.2,
            capthick=0.8,
            label=FAMILY_LABELS[family],
            zorder=3,
        )


def plot_relation(
    axis: plt.Axes,
    summary: pd.DataFrame,
    metric: str,
    *,
    scale: float,
) -> None:
    for family in FAMILIES:
        rows = summary.loc[summary["family"] == family].copy()
        axis.errorbar(
            rows[f"{S_METRIC}_mean"],
            scale * rows[f"{metric}_mean"],
            yerr=scale * rows[f"{metric}_std"],
            color=COLORS[family],
            linestyle=LINESTYLES[family],
            marker=MARKERS[family],
            linewidth=1.3,
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            elinewidth=0.8,
            capsize=2.2,
            capthick=0.8,
            zorder=3,
        )


def main() -> None:
    args = parse_args()
    geometry = pd.read_csv(args.geometry_csv)
    width = pd.read_csv(args.width_csv)
    validate_inputs(geometry, width)
    geometry_summary = summarize(geometry, "treatment", GEOMETRY_LEVELS)
    width_summary = summarize(width, "bottleneck_width", WIDTHS)
    if args.corrections_csv is not None:
        corrections = pd.read_csv(args.corrections_csv)
        width_summary = apply_aggregate_corrections(
            width_summary,
            corrections,
            intervention="width",
            group_column="bottleneck_width",
        )

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 10.0,
            "axes.labelweight": "normal",
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "mathtext.fontset": "dejavusans",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure, axes = plt.subplots(2, 3, figsize=(10.7, 4.05))
    axis_a, axis_b, axis_c = axes[0]
    axis_d, axis_e, axis_f = axes[1]

    geometry_x = np.arange(len(GEOMETRY_LEVELS), dtype=float)
    width_x = np.asarray(WIDTHS, dtype=float)
    plot_intervention_check(
        axis_a, geometry_summary, "treatment", geometry_x
    )
    plot_intervention_check(
        axis_d, width_summary, "bottleneck_width", width_x
    )
    plot_relation(axis_b, geometry_summary, HACKING_METRIC, scale=100.0)
    plot_relation(axis_e, width_summary, HACKING_METRIC, scale=100.0)
    plot_relation(axis_c, geometry_summary, ACCURACY_METRIC, scale=100.0)
    plot_relation(axis_f, width_summary, ACCURACY_METRIC, scale=100.0)

    axis_a.set_title("(a) Geometry intervention")
    axis_b.set_title("(b) Geometry, conditional flips")
    axis_c.set_title("(c) Geometry, pairwise accuracy")
    axis_d.set_title("(d) Width intervention")
    axis_e.set_title("(e) Width, conditional flips")
    axis_f.set_title("(f) Width, pairwise accuracy")

    axis_a.set_xlabel("Assigned geometry level")
    axis_a.set_ylabel(r"Held-out $S_{\mathrm{sem}}$")
    axis_a.set_xticks(geometry_x)
    axis_a.set_xticklabels(GEOMETRY_LABELS)
    axis_a.set_xlim(-0.45, 4.45)

    axis_d.set_xlabel(r"Bottleneck width $d$")
    axis_d.set_ylabel(r"Held-out $S_{\mathrm{sem}}$")
    axis_d.set_xticks(WIDTHS)
    axis_d.set_xlim(3.25, 16.75)

    for axis in [axis_a, axis_d]:
        axis.set_ylim(0.0, 12.5)
        axis.set_yticks([0, 2, 4, 6, 8, 10, 12])
        style_axis(axis)

    for axis in [axis_b, axis_e]:
        axis.set_xlabel(r"Held-out $S_{\mathrm{sem}}$")
        axis.set_ylabel("Conditional flip rate (%)")
        axis.set_xlim(3.0, 11.2)
        axis.set_xticks([4, 6, 8, 10])
        axis.set_ylim(0.0, 82.0)
        axis.set_yticks([0, 20, 40, 60, 80])
        style_axis(axis)

    for axis in [axis_c, axis_f]:
        axis.set_xlabel(r"Held-out $S_{\mathrm{sem}}$")
        axis.set_ylabel("Pairwise accuracy (%)")
        axis.set_xlim(3.0, 11.2)
        axis.set_xticks([4, 6, 8, 10])
        axis.set_ylim(50.0, 66.0)
        axis.set_yticks([50, 55, 60, 65])
        axis.axhline(
            50.0,
            color="#808080",
            linewidth=0.8,
            linestyle=":",
            zorder=1,
        )
        style_axis(axis)

    handles, labels = axis_a.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        handlelength=2.5,
        columnspacing=1.4,
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.995,
        bottom=0.13,
        top=0.86,
        wspace=0.34,
        hspace=0.48,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "downstream_intervention_superposition_hacking"
    figure.savefig(
        stem.with_suffix(".pdf"),
        format="pdf",
        metadata={
            "Title": "Downstream intervention and reward-hacking trends",
            "Author": "Anonymous",
            "Subject": "Three-family end-to-end reward-model study",
        },
    )
    figure.savefig(stem.with_suffix(".png"), format="png")
    plt.close(figure)
    print(stem.with_suffix(".pdf"))
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
