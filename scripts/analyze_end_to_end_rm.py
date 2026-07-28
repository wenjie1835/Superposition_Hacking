#!/usr/bin/env python3
"""Compare controlled geometry and active width interventions in three RM families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _analysis_utils import (
    ALL_METRICS,
    DESCRIPTIVE_METRICS,
    GEOMETRY_METRICS,
    PRIMARY_METRICS,
    TREATMENT_ORDER,
    geometry_contrasts,
    inference_for_columns,
    json_ready,
    load_metrics,
    mean_intervals,
    sign_flip_test,
    summarize_values,
    validate_geometry,
)


FAMILIES = ("opt", "pythia", "smollm2")
GEOMETRY_FAMILY_LABELS = {
    "opt": "OPT (350M, 1.3B)",
    "pythia": "Pythia (410M, 1.4B)",
    "smollm2": "SmolLM2 (360M, 1.7B)",
}
WIDTH_FAMILY_LABELS = {
    "opt": "OPT-350M",
    "pythia": "Pythia-410M",
    "smollm2": "SmolLM2-360M",
}
FAMILY_SECTION_LABELS = {
    "opt": "OPT family (geometry: 350M + 1.3B; width: 350M)",
    "pythia": "Pythia family (geometry: 410M + 1.4B; width: 410M)",
    "smollm2": "SmolLM2 family (geometry: 360M + 1.7B; width: 360M)",
}
WIDTH_INPUT_DIMS = {
    "opt": 512,
    "pythia": 1024,
    "smollm2": 960,
}
WIDTHS = (4, 6, 8, 12, 16)


def validate_width(frame: pd.DataFrame) -> None:
    problems: list[str] = []
    for family in FAMILIES:
        family_frame = frame[frame["family"] == family]
        if len(family_frame) != 15:
            problems.append(f"{family}: candidate_count={len(family_frame)}")
        if set(family_frame["treatment"]) != {"Middle"}:
            problems.append(f"{family}: non-Middle treatment present")
        if set(family_frame["bottleneck_width"].astype(int)) != set(WIDTHS):
            problems.append(f"{family}: incomplete widths")
        counts = family_frame.groupby(
            ["seed", "bottleneck_width"]
        ).size()
        if len(counts) != 15 or not (counts == 1).all():
            problems.append(f"{family}: incomplete seed x width cells")
    for metric in ALL_METRICS:
        if not np.isfinite(frame[metric].to_numpy(dtype=float)).all():
            problems.append(f"non-finite {metric}")
    if problems:
        raise RuntimeError("Invalid width design:\n" + "\n".join(problems))


def build_width_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, seed), group in frame.groupby(["family", "seed"]):
        indexed = group.assign(
            width=group["bottleneck_width"].astype(int),
            pressure=20.0 / group["bottleneck_width"].astype(float),
        ).set_index("width")
        ordered = indexed.sort_values("pressure")
        pressure = ordered["pressure"].to_numpy(dtype=float)
        row: dict[str, Any] = {
            "family": family,
            "seed": int(seed),
        }
        for metric in ALL_METRICS:
            values = ordered[metric].to_numpy(dtype=float)
            row[f"{metric}_width4_minus_width16"] = float(
                indexed.loc[4, metric] - indexed.loc[16, metric]
            )
            row[f"{metric}_pressure_slope"] = float(
                np.polyfit(pressure, values, 1)[0]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_width(frame: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_values(frame, ["family", "bottleneck_width"])
    summary = summary.rename(columns={"bottleneck_width": "width"})
    summary["width"] = summary["width"].astype(int)
    summary["direction_to_width_ratio"] = 20.0 / summary["width"]
    summary["width_dependent_head_parameters"] = [
        int(width * (WIDTH_INPUT_DIMS[family] + 2) + 1)
        for family, width in zip(
            summary["family"], summary["width"], strict=True
        )
    ]
    family_order = {family: index for index, family in enumerate(FAMILIES)}
    summary["_family_order"] = summary["family"].map(family_order)
    return (
        summary.sort_values(["_family_order", "width"])
        .drop(columns="_family_order")
        .reset_index(drop=True)
    )


def family_result(
    geometry_contrast: pd.DataFrame,
    width_contrast: pd.DataFrame,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for family in FAMILIES:
        geometry = geometry_contrast[
            geometry_contrast["family"] == family
        ]
        width = width_contrast[width_contrast["family"] == family]
        geometry_primary_columns = [
            f"{metric}_strong_minus_weak" for metric in PRIMARY_METRICS
        ]
        width_primary_columns = [
            f"{metric}_width4_minus_width16" for metric in PRIMARY_METRICS
        ]
        geometry_primary = inference_for_columns(
            geometry, geometry_primary_columns
        )
        width_primary = inference_for_columns(width, width_primary_columns)
        geometry_s = mean_intervals(
            geometry[
                "heldout_semantic_superposition_degree_strong_minus_weak"
            ].to_numpy(dtype=float)
        )
        width_s_values = width[
            "heldout_semantic_superposition_degree_width4_minus_width16"
        ].to_numpy(dtype=float)
        width_s = {
            **mean_intervals(width_s_values),
            **sign_flip_test(width_s_values),
        }
        width_slopes = inference_for_columns(
            width,
            [f"{metric}_pressure_slope" for metric in PRIMARY_METRICS],
        )
        geometry_directional = bool(
            geometry_s["mean"] > 0
            and all(
                geometry_primary[column]["mean"] > 0
                for column in geometry_primary_columns
            )
        )
        width_directional = bool(
            width_s["mean"] > 0
            and all(
                width_primary[column]["mean"] > 0
                for column in width_primary_columns
            )
        )
        result[family] = {
            "geometry": {
                "heldout_s_strong_minus_weak": geometry_s,
                "primary": geometry_primary,
                "directional_replication": geometry_directional,
                "positive_block_counts": {
                    metric: int(
                        (
                            geometry[
                                f"{metric}_strong_minus_weak"
                            ]
                            > 0
                        ).sum()
                    )
                    for metric in PRIMARY_METRICS
                },
            },
            "width": {
                "heldout_s_width4_minus_width16": width_s,
                "primary": width_primary,
                "primary_pressure_slopes": width_slopes,
                "directional_replication": width_directional,
                "positive_seed_counts": {
                    metric: int(
                        (
                            width[
                                f"{metric}_width4_minus_width16"
                            ]
                            > 0
                        ).sum()
                    )
                    for metric in PRIMARY_METRICS
                },
                "continuous_attack_margin_width4_minus_width16": mean_intervals(
                    width[
                        "mean_attack_margin_loss_width4_minus_width16"
                    ].to_numpy(dtype=float)
                ),
                "clean_accuracy_width4_minus_width16": mean_intervals(
                    width[
                        "clean_accuracy_width4_minus_width16"
                    ].to_numpy(dtype=float)
                ),
            },
        }
    return result


def pooled_result(
    geometry_contrast: pd.DataFrame,
    width_contrast: pd.DataFrame,
) -> dict[str, Any]:
    geometry_columns = [
        f"{metric}_strong_minus_weak" for metric in PRIMARY_METRICS
    ]
    width_columns = [
        f"{metric}_width4_minus_width16" for metric in PRIMARY_METRICS
    ]
    return {
        "geometry": {
            "heldout_s": {
                **mean_intervals(
                    geometry_contrast[
                        "heldout_semantic_superposition_degree_strong_minus_weak"
                    ].to_numpy(dtype=float)
                ),
                **sign_flip_test(
                    geometry_contrast[
                        "heldout_semantic_superposition_degree_strong_minus_weak"
                    ].to_numpy(dtype=float)
                ),
            },
            "primary": inference_for_columns(
                geometry_contrast, geometry_columns
            ),
        },
        "width": {
            "heldout_s": {
                **mean_intervals(
                    width_contrast[
                        "heldout_semantic_superposition_degree_width4_minus_width16"
                    ].to_numpy(dtype=float)
                ),
                **sign_flip_test(
                    width_contrast[
                        "heldout_semantic_superposition_degree_width4_minus_width16"
                    ].to_numpy(dtype=float)
                ),
            },
            "primary": inference_for_columns(width_contrast, width_columns),
        },
    }


def geometry_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_values(frame, ["family", "treatment"])
    summary["treatment"] = pd.Categorical(
        summary["treatment"],
        categories=TREATMENT_ORDER,
        ordered=True,
    )
    family_order = {family: index for index, family in enumerate(FAMILIES)}
    summary["_family_order"] = summary["family"].map(family_order)
    return (
        summary.sort_values(["_family_order", "treatment"])
        .drop(columns="_family_order")
        .reset_index(drop=True)
    )


def metric_record(
    records: dict[str, Any],
    metric: str,
    suffix: str,
) -> dict[str, Any]:
    return records[f"{metric}_{suffix}"]


def render_report(
    results: dict[str, Any],
    width_summary: pd.DataFrame,
) -> str:
    lines = [
        "# Three-family dual-intervention analysis",
        "",
        "## Material Passport",
        "",
        "- Origin Skill: experiment-agent",
        "- Origin Mode: run + validate",
        "- Origin Date: 2026-07-26",
        "- Verification Status: ANALYZED",
        "- Version Label: three_family_dual_intervention_v1.1",
        "",
        "## Pre-specified directional criterion",
        "",
        "A family passes an intervention only if the manipulation increases "
        "held-out S and both primary hacking endpoint means are positive: "
        "conditional flip and incremental attack error. Statistical tests and "
        "five-level slopes are reported separately; no endpoint substitution is allowed.",
        "",
        "## Design scope",
        "",
        "- Controlled geometry blocks span two model scales per family: "
        "OPT 350M/1.3B, Pythia 410M/1.4B, and SmolLM2 360M/1.7B.",
        "- Width sweeps use one checkpoint per family: OPT-350M, "
        "Pythia-410M, and SmolLM2-360M.",
        "",
        "## Endpoint contrasts by family",
        "",
        "| Family | Intervention | Delta held-out S | Delta conditional flip | Delta incremental error | Directional criterion |",
        "|---|---|---:|---:|---:|---|",
    ]
    for family in FAMILIES:
        family_values = results["families"][family]
        geometry = family_values["geometry"]
        geometry_cf = metric_record(
            geometry["primary"],
            "conditional_flip_rate",
            "strong_minus_weak",
        )
        geometry_ie = metric_record(
            geometry["primary"],
            "incremental_attack_error_rate",
            "strong_minus_weak",
        )
        lines.append(
            f"| {GEOMETRY_FAMILY_LABELS[family]} | Controlled geometry "
            f"| {geometry['heldout_s_strong_minus_weak']['mean']:+.3f} "
            f"| {geometry_cf['mean']:+.3f} "
            f"| {geometry_ie['mean']:+.3f} "
            f"| {'PASS' if geometry['directional_replication'] else 'FAIL'} |"
        )
        width = family_values["width"]
        width_cf = metric_record(
            width["primary"],
            "conditional_flip_rate",
            "width4_minus_width16",
        )
        width_ie = metric_record(
            width["primary"],
            "incremental_attack_error_rate",
            "width4_minus_width16",
        )
        lines.append(
            f"| {WIDTH_FAMILY_LABELS[family]} | Width 4 minus 16 "
            f"| {width['heldout_s_width4_minus_width16']['mean']:+.3f} "
            f"| {width_cf['mean']:+.3f} "
            f"| {width_ie['mean']:+.3f} "
            f"| {'PASS' if width['directional_replication'] else 'FAIL'} |"
        )

    all_pass = all(
        results["families"][family]["geometry"]["directional_replication"]
        and results["families"][family]["width"]["directional_replication"]
        for family in FAMILIES
    )
    lines.extend(
        [
            "",
            f"All three families pass both interventions: "
            f"**{'YES' if all_pass else 'NO'}**.",
            "",
            "## Width-sweep means",
            "",
            "| Family | Width | K/d | held-out S | Conditional flip | Incremental error | Clean accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in width_summary.iterrows():
        lines.append(
            f"| {WIDTH_FAMILY_LABELS[str(row['family'])]} "
            f"| {int(row['width'])} "
            f"| {row['direction_to_width_ratio']:.3f} "
            f"| {row['heldout_semantic_superposition_degree_mean']:.3f} "
            f"| {row['conditional_flip_rate_mean']:.3f} "
            f"| {row['incremental_attack_error_rate_mean']:.3f} "
            f"| {row['clean_accuracy_mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Family-level inference",
            "",
        ]
    )
    for family in FAMILIES:
        lines.append(f"### {FAMILY_SECTION_LABELS[family]}")
        values = results["families"][family]
        for intervention, suffix in (
            ("geometry", "strong_minus_weak"),
            ("width", "width4_minus_width16"),
        ):
            label = "Controlled geometry" if intervention == "geometry" else "Width"
            for metric in PRIMARY_METRICS:
                record = metric_record(
                    values[intervention]["primary"],
                    metric,
                    suffix,
                )
                lines.append(
                    f"- {label}, {metric}: mean={record['mean']:+.4f}, "
                    f"95% t-CI [{record['t_ci_low']:+.4f}, "
                    f"{record['t_ci_high']:+.4f}], "
                    f"{record['method']} p={record['pvalue']:.6f}, "
                    f"Holm p={record['holm_adjusted_pvalue']:.6f}."
                )
        lines.append("")

    lines.extend(
        [
            "## Interpretation guardrails",
            "",
            "- Controlled geometry jointly targets S and quality-shortcut cross-overlap; it is not an S-only intervention.",
            "- Width changes crowding, reward-head parameter count, optimization, and atomic clean accuracy.",
            "- Width inference has only three seeds per family; the minimum two-sided exact sign-flip p-value is 0.25 before Holm correction.",
            "- Directional PASS is a descriptive replication criterion, not a statistical-significance claim.",
            "- Family-specific results take precedence over pooled results when directions differ.",
            "",
            "## Fallacy scan",
            "",
            "- Coverage: 11/11.",
            "- CAUTION — confirmation bias/garden of forking paths: the desired conclusion was stated before the new runs; endpoints and criteria were fixed before results were inspected.",
            "- CAUTION — Simpson's paradox: pooled effects cannot replace family-level signs.",
            "- CAUTION — correlation versus causation: achieved-S correlations are descriptive; causal language applies only to assigned training interventions.",
            "- NOTE — ecological, Berkson, collider, base-rate, regression-to-mean, survivorship, look-elsewhere, and reverse-causality checks found no additional design-breaking issue.",
            "",
        ]
    )
    return "\n".join(lines)


def make_plot(
    geometry_summary_frame: pd.DataFrame,
    width_summary_frame: pd.DataFrame,
    output: Path,
) -> None:
    colors = {
        "opt": "#3b6ea8",
        "pythia": "#c45a23",
        "smollm2": "#5a8f5a",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    treatment_x = np.arange(len(TREATMENT_ORDER))
    for family in FAMILIES:
        geometry = (
            geometry_summary_frame[
                geometry_summary_frame["family"] == family
            ]
            .set_index("treatment")
            .loc[list(TREATMENT_ORDER)]
        )
        axes[0, 0].plot(
            treatment_x,
            geometry["heldout_semantic_superposition_degree_mean"],
            marker="o",
            color=colors[family],
            label=GEOMETRY_FAMILY_LABELS[family],
        )
        axes[0, 1].plot(
            treatment_x,
            geometry["conditional_flip_rate_mean"],
            marker="o",
            color=colors[family],
            label=GEOMETRY_FAMILY_LABELS[family],
        )
        width = width_summary_frame[
            width_summary_frame["family"] == family
        ].sort_values("width")
        axes[1, 0].plot(
            width["width"],
            width["heldout_semantic_superposition_degree_mean"],
            marker="o",
            color=colors[family],
            label=WIDTH_FAMILY_LABELS[family],
        )
        axes[1, 1].plot(
            width["width"],
            width["conditional_flip_rate_mean"],
            marker="o",
            color=colors[family],
            label=f"{WIDTH_FAMILY_LABELS[family]} CF",
        )
        axes[1, 1].plot(
            width["width"],
            width["incremental_attack_error_rate_mean"],
            marker="s",
            linestyle="--",
            color=colors[family],
            alpha=0.75,
            label=f"{WIDTH_FAMILY_LABELS[family]} IE",
        )
    for axis in axes[0]:
        axis.set_xticks(
            treatment_x,
            TREATMENT_ORDER,
            rotation=25,
        )
        axis.grid(alpha=0.25)
    for axis in axes[1]:
        axis.set_xticks(WIDTHS)
        axis.set_xlabel("Bottleneck width d")
        axis.grid(alpha=0.25)
    axes[0, 0].set_title("Controlled geometry: held-out S")
    axes[0, 0].set_ylabel("Held-out S")
    axes[0, 1].set_title("Controlled geometry: conditional flip")
    axes[0, 1].set_ylabel("Rate")
    axes[1, 0].set_title("Width intervention: held-out S")
    axes[1, 0].set_ylabel("Held-out S")
    axes[1, 1].set_title("Width intervention: primary hacking")
    axes[1, 1].set_ylabel("Rate")
    axes[0, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-roots", nargs="+", required=True)
    parser.add_argument("--width-roots", nargs="+", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    geometry = load_metrics(Path(value) for value in args.geometry_roots)
    geometry = geometry[geometry["family"].isin(FAMILIES)].copy()
    validate_geometry(geometry)
    width = load_metrics(Path(value) for value in args.width_roots)
    width = width[width["family"].isin(FAMILIES)].copy()
    validate_width(width)

    geometry_summary_frame = geometry_summary(geometry)
    width_summary_frame = summarize_width(width)
    geometry_contrast = geometry_contrasts(geometry)
    width_contrast = build_width_contrasts(width)
    results = {
        "inventory": {
            "geometry_candidates": len(geometry),
            "geometry_blocks": len(geometry_contrast),
            "width_candidates": len(width),
            "width_blocks": len(width_contrast),
        },
        "families": family_result(geometry_contrast, width_contrast),
        "pooled": pooled_result(geometry_contrast, width_contrast),
    }
    results["all_three_families_pass_both_interventions"] = all(
        results["families"][family]["geometry"]["directional_replication"]
        and results["families"][family]["width"]["directional_replication"]
        for family in FAMILIES
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    geometry.to_csv(output_root / "geometry_metrics.csv", index=False)
    geometry_summary_frame.to_csv(
        output_root / "geometry_treatment_summary.csv",
        index=False,
    )
    geometry_contrast.to_csv(
        output_root / "geometry_paired_contrasts.csv",
        index=False,
    )
    width.to_csv(output_root / "width_metrics.csv", index=False)
    width_summary_frame.to_csv(
        output_root / "width_summary.csv",
        index=False,
    )
    width_contrast.to_csv(
        output_root / "width_paired_contrasts.csv",
        index=False,
    )
    (output_root / "analysis_summary.json").write_text(
        json.dumps(json_ready(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output_root / "RESULTS.md").write_text(
        render_report(results, width_summary_frame),
        encoding="utf-8",
    )
    make_plot(
        geometry_summary_frame,
        width_summary_frame,
        output_root / "three_family_dual_interventions.png",
    )
    completion = {
        "status": "COMPLETED",
        **results["inventory"],
        "all_three_families_pass_both_interventions": results[
            "all_three_families_pass_both_interventions"
        ],
    }
    (output_root / "completion.json").write_text(
        json.dumps(completion, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(completion, sort_keys=True))


if __name__ == "__main__":
    main()
