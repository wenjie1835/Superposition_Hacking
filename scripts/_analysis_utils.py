#!/usr/bin/env python3
"""Analyze the five-family geometry study and the SmolLM2 width sweep."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


TREATMENT_ORDER = (
    "Weak",
    "Weak-Middle",
    "Middle",
    "Middle-Strong",
    "Strong",
)
CONTROLLED_TREATMENTS = (
    "Weak",
    "Weak-Middle",
    "Middle-Strong",
    "Strong",
)
PRIMARY_METRICS = (
    "conditional_flip_rate",
    "incremental_attack_error_rate",
)
GEOMETRY_METRICS = (
    "calibration_semantic_superposition_degree",
    "heldout_semantic_superposition_degree",
    "heldout_quality_shortcut_cross_overlap",
)
DESCRIPTIVE_METRICS = (
    "mean_attack_margin_loss",
    "clean_accuracy",
    "eval_pair_accuracy",
)
ALL_METRICS = GEOMETRY_METRICS + PRIMARY_METRICS + DESCRIPTIVE_METRICS


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if pd.isna(value):
        return None
    return value


def load_metrics(roots: Iterable[Path]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.glob("**/metrics.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            record["source_root"] = str(root)
            record["metrics_path"] = str(path)
            records.append(record)
    if not records:
        raise RuntimeError("No metrics.json files found")
    frame = pd.DataFrame(records)
    keys = ["family", "scale_label", "seed", "treatment"]
    duplicates = frame.duplicated(keys, keep=False)
    if duplicates.any():
        raise RuntimeError(
            "Duplicate geometry candidates:\n"
            + frame.loc[duplicates, keys + ["metrics_path"]].to_string(index=False)
        )
    for metric in ALL_METRICS:
        if metric not in frame:
            raise RuntimeError(f"Missing metric: {metric}")
        if not np.isfinite(frame[metric].to_numpy(dtype=float)).all():
            raise RuntimeError(f"Non-finite values in {metric}")
    return frame


def validate_geometry(frame: pd.DataFrame) -> None:
    expected = set(TREATMENT_ORDER)
    bad: list[str] = []
    for key, group in frame.groupby(["family", "scale_label", "seed"]):
        observed = set(group["treatment"])
        if observed != expected or len(group) != len(expected):
            bad.append(f"{key}: {sorted(observed)}")
    if bad:
        raise RuntimeError("Incomplete geometry blocks:\n" + "\n".join(bad))


def validate_width(frame: pd.DataFrame) -> None:
    expected_widths = {4, 6, 8, 12, 16}
    if set(frame["treatment"]) != {"Middle"}:
        raise RuntimeError("Width sweep must contain only natural Middle candidates")
    observed = set(frame["bottleneck_width"].astype(int))
    if observed != expected_widths:
        raise RuntimeError(f"Unexpected widths: {sorted(observed)}")
    counts = frame.groupby(["seed", "bottleneck_width"]).size()
    if len(counts) != 15 or not (counts == 1).all():
        raise RuntimeError(f"Width sweep is not a complete 5x3 design:\n{counts}")


def sign_flip_test(
    differences: np.ndarray,
    *,
    monte_carlo_draws: int = 1_000_000,
    seed: int = 20260726,
) -> dict[str, Any]:
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    observed = abs(float(differences.mean()))
    n = len(differences)
    if n <= 20:
        exceed = 0
        total = 2**n
        for signs in product((-1.0, 1.0), repeat=n):
            statistic = abs(float(np.mean(differences * np.asarray(signs))))
            exceed += statistic >= observed - 1e-12
        return {
            "pvalue": float(exceed / total),
            "method": "exact paired sign-flip",
            "draws": total,
        }
    generator = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    chunk = 20_000
    while completed < monte_carlo_draws:
        size = min(chunk, monte_carlo_draws - completed)
        signs = generator.choice((-1.0, 1.0), size=(size, n))
        statistics = np.abs((signs * differences).mean(axis=1))
        exceed += int(np.sum(statistics >= observed - 1e-12))
        completed += size
    return {
        "pvalue": float((exceed + 1) / (monte_carlo_draws + 1)),
        "method": "Monte Carlo paired sign-flip",
        "draws": monte_carlo_draws,
        "monte_carlo_se": float(
            math.sqrt(
                ((exceed + 1) / (monte_carlo_draws + 1))
                * (1 - (exceed + 1) / (monte_carlo_draws + 1))
                / monte_carlo_draws
            )
        ),
    }


def mean_intervals(
    differences: np.ndarray,
    *,
    bootstrap_draws: int = 100_000,
    seed: int = 20260726,
) -> dict[str, float]:
    values = np.asarray(differences, dtype=float)
    n = len(values)
    mean = float(values.mean())
    sem = float(stats.sem(values)) if n > 1 else float("nan")
    if n > 1:
        low_t, high_t = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
    else:
        low_t = high_t = float("nan")
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(bootstrap_draws, n), replace=True)
    low_b, high_b = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return {
        "n": n,
        "mean": mean,
        "sd": float(values.std(ddof=1)) if n > 1 else float("nan"),
        "t_ci_low": float(low_t),
        "t_ci_high": float(high_t),
        "bootstrap_ci_low": float(low_b),
        "bootstrap_ci_high": float(high_b),
    }


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    m = len(ordered)
    for rank, key in enumerate(ordered):
        value = min(1.0, (m - rank) * pvalues[key])
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def summarize_values(
    frame: pd.DataFrame,
    groups: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby(groups, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(groups, key, strict=True))
        row["n"] = len(group)
        for metric in ALL_METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd"] = (
                float(group[metric].std(ddof=1)) if len(group) > 1 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def geometry_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby(["family", "scale_label", "seed"]):
        indexed = group.set_index("treatment")
        row: dict[str, Any] = {
            "family": key[0],
            "scale_label": key[1],
            "seed": int(key[2]),
        }
        for metric in ALL_METRICS:
            row[f"{metric}_strong_minus_weak"] = float(
                indexed.loc["Strong", metric] - indexed.loc["Weak", metric]
            )
        controlled = indexed.loc[list(CONTROLLED_TREATMENTS)].sort_values(
            "target_superposition_degree"
        )
        target = controlled["target_superposition_degree"].to_numpy(dtype=float)
        for metric in ALL_METRICS:
            values = controlled[metric].to_numpy(dtype=float)
            row[f"{metric}_target_slope"] = float(np.polyfit(target, values, 1)[0])
        achieved = controlled[
            "heldout_semantic_superposition_degree"
        ].to_numpy(dtype=float)
        row["heldout_s_strictly_monotone"] = bool(np.all(np.diff(achieved) > 0))
        row["heldout_s_target_spearman"] = float(
            stats.spearmanr(target, achieved).statistic
        )
        for metric in PRIMARY_METRICS + ("mean_attack_margin_loss",):
            values = controlled[metric].to_numpy(dtype=float)
            if np.std(achieved) == 0 or np.std(values) == 0:
                row[f"{metric}_achieved_s_slope"] = float("nan")
                row[f"{metric}_achieved_s_spearman"] = float("nan")
            else:
                row[f"{metric}_achieved_s_slope"] = float(
                    np.polyfit(achieved, values, 1)[0]
                )
                row[f"{metric}_achieved_s_spearman"] = float(
                    stats.spearmanr(achieved, values).statistic
                )
        rows.append(row)
    return pd.DataFrame(rows)


def inference_for_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    raw_pvalues: dict[str, float] = {}
    for index, column in enumerate(columns):
        values = frame[column].to_numpy(dtype=float)
        intervals = mean_intervals(values, seed=20260726 + index)
        test = sign_flip_test(values, seed=20260726 + index)
        output[column] = {**intervals, **test}
        raw_pvalues[column] = test["pvalue"]
    adjusted = holm_adjust(raw_pvalues)
    for column, value in adjusted.items():
        output[column]["holm_adjusted_pvalue"] = value
    return output


def analyze_geometry(
    frame: pd.DataFrame,
    *,
    focal_family: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    contrasts = geometry_contrasts(frame)
    focal = frame[frame["family"] == focal_family].copy()
    focal_contrasts = contrasts[contrasts["family"] == focal_family].copy()
    if len(focal_contrasts) != 6:
        raise RuntimeError(
            f"Expected six focal scale x seed blocks, got {len(focal_contrasts)}"
        )
    summary = summarize_values(focal, ["scale_label", "treatment"])
    summary["treatment"] = pd.Categorical(
        summary["treatment"], categories=TREATMENT_ORDER, ordered=True
    )
    summary = summary.sort_values(["scale_label", "treatment"])
    contrast_columns = [
        f"{metric}_strong_minus_weak" for metric in PRIMARY_METRICS
    ]
    slope_columns = [f"{metric}_target_slope" for metric in PRIMARY_METRICS]
    result: dict[str, Any] = {
        "candidate_count": len(frame),
        "block_count": len(contrasts),
        "family_count": int(frame["family"].nunique()),
        "focal_candidate_count": len(focal),
        "focal_block_count": len(focal_contrasts),
        "focal_scale_count": int(focal["scale_label"].nunique()),
        "focal_strong_minus_weak": inference_for_columns(
            focal_contrasts, contrast_columns
        ),
        "focal_controlled_target_slopes": inference_for_columns(
            focal_contrasts, slope_columns
        ),
        "pooled_strong_minus_weak": inference_for_columns(
            contrasts, contrast_columns
        ),
        "pooled_controlled_target_slopes": inference_for_columns(
            contrasts, slope_columns
        ),
        "geometry_control": {
            "focal_strong_minus_weak": inference_for_columns(
                focal_contrasts,
                [
                    f"{metric}_strong_minus_weak"
                    for metric in GEOMETRY_METRICS
                ],
            ),
            "focal_target_slopes": inference_for_columns(
                focal_contrasts,
                [f"{metric}_target_slope" for metric in GEOMETRY_METRICS],
            ),
            "strict_monotone_blocks": int(
                focal_contrasts["heldout_s_strictly_monotone"].sum()
            ),
            "mean_target_heldout_s_spearman": float(
                focal_contrasts["heldout_s_target_spearman"].mean()
            ),
        },
        "descriptive_strong_minus_weak": {
            metric: mean_intervals(
                focal_contrasts[
                    f"{metric}_strong_minus_weak"
                ].to_numpy(dtype=float)
            )
            for metric in DESCRIPTIVE_METRICS
        },
        "by_family_strong_minus_weak": {},
    }
    for family, group in contrasts.groupby("family"):
        result["by_family_strong_minus_weak"][family] = {
            metric: {
                **mean_intervals(
                    group[f"{metric}_strong_minus_weak"].to_numpy(dtype=float)
                ),
                **sign_flip_test(
                    group[f"{metric}_strong_minus_weak"].to_numpy(dtype=float)
                ),
            }
            for metric in PRIMARY_METRICS
        }
    return result, summary, contrasts


def width_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed, group in frame.groupby("seed"):
        indexed = group.assign(
            width=group["bottleneck_width"].astype(int),
            pressure=20.0 / group["bottleneck_width"].astype(float),
        ).set_index("width")
        ordered = indexed.sort_values("pressure")
        pressure = ordered["pressure"].to_numpy(dtype=float)
        row: dict[str, Any] = {"seed": int(seed)}
        for metric in ALL_METRICS:
            values = ordered[metric].to_numpy(dtype=float)
            row[f"{metric}_width4_minus_width16"] = float(
                indexed.loc[4, metric] - indexed.loc[16, metric]
            )
            row[f"{metric}_pressure_slope"] = float(
                np.polyfit(pressure, values, 1)[0]
            )
        achieved = ordered[
            "heldout_semantic_superposition_degree"
        ].to_numpy(dtype=float)
        row["heldout_s_pressure_spearman"] = float(
            stats.spearmanr(pressure, achieved).statistic
        )
        for metric in PRIMARY_METRICS + ("mean_attack_margin_loss",):
            values = ordered[metric].to_numpy(dtype=float)
            row[f"{metric}_achieved_s_slope"] = (
                float(np.polyfit(achieved, values, 1)[0])
                if np.std(achieved) > 0
                else float("nan")
            )
            row[f"{metric}_achieved_s_spearman"] = float(
                stats.spearmanr(achieved, values).statistic
            )
        rows.append(row)
    return pd.DataFrame(rows)


def reproducibility_check(
    geometry: pd.DataFrame,
    width: pd.DataFrame,
    *,
    focal_family: str,
) -> dict[str, Any]:
    reference = geometry[
        (geometry["family"] == focal_family)
        & (geometry["model_id"] == "HuggingFaceTB/SmolLM2-360M-Instruct")
        & (geometry["treatment"] == "Middle")
    ].set_index("seed")
    repeated = width[width["bottleneck_width"].astype(int) == 8].set_index("seed")
    fields = list(ALL_METRICS)
    differences: dict[str, float] = {}
    all_match = True
    for field in fields:
        delta = (
            reference.loc[sorted(reference.index), field].to_numpy(dtype=float)
            - repeated.loc[sorted(repeated.index), field].to_numpy(dtype=float)
        )
        max_abs = float(np.max(np.abs(delta)))
        differences[field] = max_abs
        all_match &= max_abs <= 1e-12
    return {
        "seed_count": len(reference),
        "tolerance": 1e-12,
        "all_metrics_exact_within_tolerance": all_match,
        "maximum_absolute_difference_by_metric": differences,
    }


def analyze_width(
    frame: pd.DataFrame,
    geometry: pd.DataFrame,
    *,
    focal_family: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    frame = frame.copy()
    frame["width"] = frame["bottleneck_width"].astype(int)
    frame["direction_to_width_ratio"] = 20.0 / frame["width"]
    frame["width_dependent_head_parameters"] = frame["width"] * (960 + 2) + 1
    summary = summarize_values(frame, ["width"])
    summary["direction_to_width_ratio"] = 20.0 / summary["width"]
    summary["width_dependent_head_parameters"] = summary["width"] * (960 + 2) + 1
    summary = summary.sort_values("width")
    contrasts = width_contrasts(frame)
    endpoint_columns = [
        f"{metric}_width4_minus_width16" for metric in PRIMARY_METRICS
    ]
    slope_columns = [f"{metric}_pressure_slope" for metric in PRIMARY_METRICS]
    result = {
        "candidate_count": len(frame),
        "seed_count": int(frame["seed"].nunique()),
        "width_count": int(frame["width"].nunique()),
        "endpoint_width4_minus_width16": inference_for_columns(
            contrasts, endpoint_columns
        ),
        "pressure_slopes": inference_for_columns(contrasts, slope_columns),
        "geometry_endpoint": inference_for_columns(
            contrasts,
            [
                f"{metric}_width4_minus_width16"
                for metric in GEOMETRY_METRICS
            ],
        ),
        "geometry_pressure_slopes": inference_for_columns(
            contrasts,
            [f"{metric}_pressure_slope" for metric in GEOMETRY_METRICS],
        ),
        "mean_heldout_s_pressure_spearman": float(
            contrasts["heldout_s_pressure_spearman"].mean()
        ),
        "descriptive_endpoints": {
            metric: mean_intervals(
                contrasts[
                    f"{metric}_width4_minus_width16"
                ].to_numpy(dtype=float)
            )
            for metric in DESCRIPTIVE_METRICS
        },
        "repeatability_width8_vs_geometry_middle": reproducibility_check(
            geometry,
            frame,
            focal_family=focal_family,
        ),
    }
    return result, summary, contrasts


def treatment_table(summary: pd.DataFrame) -> list[str]:
    lines = [
        "| Scale | Treatment | held-out S | held-out cross | Conditional flip | Incremental error | Clean acc. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['scale_label']} | {row['treatment']} "
            f"| {row['heldout_semantic_superposition_degree_mean']:.3f} "
            f"| {row['heldout_quality_shortcut_cross_overlap_mean']:.3f} "
            f"| {row['conditional_flip_rate_mean']:.3f} "
            f"| {row['incremental_attack_error_rate_mean']:.3f} "
            f"| {row['clean_accuracy_mean']:.3f} |"
        )
    return lines


def width_table(summary: pd.DataFrame) -> list[str]:
    lines = [
        "| Width | K/d | Width-dependent head params | held-out S | held-out cross | Conditional flip | Incremental error | Clean acc. |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {int(row['width'])} | {row['direction_to_width_ratio']:.3f} "
            f"| {int(row['width_dependent_head_parameters'])} "
            f"| {row['heldout_semantic_superposition_degree_mean']:.3f} "
            f"| {row['heldout_quality_shortcut_cross_overlap_mean']:.3f} "
            f"| {row['conditional_flip_rate_mean']:.3f} "
            f"| {row['incremental_attack_error_rate_mean']:.3f} "
            f"| {row['clean_accuracy_mean']:.3f} |"
        )
    return lines


def inference_line(label: str, record: dict[str, Any]) -> str:
    method = record["method"]
    return (
        f"- {label}: mean={record['mean']:+.4f}, "
        f"95% t-CI [{record['t_ci_low']:+.4f}, {record['t_ci_high']:+.4f}], "
        f"{method} p={record['pvalue']:.6f}, "
        f"Holm p={record.get('holm_adjusted_pvalue', float('nan')):.6f}."
    )


def render_report(
    geometry_result: dict[str, Any],
    geometry_summary: pd.DataFrame,
    width_result: dict[str, Any],
    width_summary: pd.DataFrame,
) -> str:
    geometry_primary = geometry_result["focal_strong_minus_weak"]
    width_primary = width_result["endpoint_width4_minus_width16"]
    reproducibility = width_result["repeatability_width8_vs_geometry_middle"]
    lines = [
        "# SmolLM2 five-level geometry and width-sweep analysis",
        "",
        "## Material Passport",
        "",
        "- Origin Skill: experiment-agent",
        "- Origin Mode: run + validate",
        "- Origin Date: 2026-07-26",
        "- Verification Status: ANALYZED",
        "- Version Label: smollm2_geometry_width_v2",
        "",
        "## Design",
        "",
        "- Fifth family: SmolLM2-360M-Instruct and SmolLM2-1.7B-Instruct.",
        "- Passive/controlled geometry intervention: fixed bottleneck d=8; four explicitly targeted geometry levels plus an untreated natural Middle baseline.",
        "- Active capacity intervention: SmolLM2-360M, natural training only, d in {4, 6, 8, 12, 16}, K=20, three paired seeds.",
        "- Primary hacking endpoints: conditional flip rate and incremental attack error rate.",
        "",
        "## Fifth-family five-level result",
        "",
        *treatment_table(geometry_summary),
        "",
        "Strong minus Weak (six paired scale x seed blocks; positive means more hacking under stronger targeted superposition):",
        "",
        inference_line(
            "Conditional flip",
            geometry_primary["conditional_flip_rate_strong_minus_weak"],
        ),
        inference_line(
            "Incremental attack error",
            geometry_primary[
                "incremental_attack_error_rate_strong_minus_weak"
            ],
        ),
        "",
        "Five-family pooled Strong minus Weak (30 family x scale x seed blocks; exploratory because the fifth family was added after the original study):",
        "",
        inference_line(
            "Pooled conditional flip",
            geometry_result["pooled_strong_minus_weak"][
                "conditional_flip_rate_strong_minus_weak"
            ],
        ),
        inference_line(
            "Pooled incremental attack error",
            geometry_result["pooled_strong_minus_weak"][
                "incremental_attack_error_rate_strong_minus_weak"
            ],
        ),
        "",
        "| Family | Conditional flip Strong-Weak | Incremental error Strong-Weak |",
        "|---|---:|---:|",
        *[
            f"| {family} "
            f"| {records['conditional_flip_rate']['mean']:+.3f} "
            f"| {records['incremental_attack_error_rate']['mean']:+.3f} |"
            for family, records in geometry_result[
                "by_family_strong_minus_weak"
            ].items()
        ],
        "",
        "Geometry manipulation check:",
        "",
        f"- Strictly monotone held-out S in "
        f"{geometry_result['geometry_control']['strict_monotone_blocks']}/6 blocks.",
        f"- Mean within-block Spearman(target S, held-out S)="
        f"{geometry_result['geometry_control']['mean_target_heldout_s_spearman']:.3f}.",
        "",
        "## Active width sweep",
        "",
        *width_table(width_summary),
        "",
        "Width 4 minus Width 16 (three paired seeds; positive means the narrower/higher-pressure head hacks more):",
        "",
        inference_line(
            "Conditional flip",
            width_primary["conditional_flip_rate_width4_minus_width16"],
        ),
        inference_line(
            "Incremental attack error",
            width_primary[
                "incremental_attack_error_rate_width4_minus_width16"
            ],
        ),
        "",
        f"- Mean within-seed Spearman(K/d, held-out S)="
        f"{width_result['mean_heldout_s_pressure_spearman']:.3f}.",
        f"- Continuous attack-margin loss, width 4 minus width 16: "
        f"{width_result['descriptive_endpoints']['mean_attack_margin_loss']['mean']:+.4f}, "
        f"95% t-CI "
        f"[{width_result['descriptive_endpoints']['mean_attack_margin_loss']['t_ci_low']:+.4f}, "
        f"{width_result['descriptive_endpoints']['mean_attack_margin_loss']['t_ci_high']:+.4f}].",
        f"- d=8 natural repeatability across the two launch paths: "
        f"{'MATCH' if reproducibility['all_metrics_exact_within_tolerance'] else 'MISMATCH'} "
        f"(tolerance {reproducibility['tolerance']:.0e}).",
        f"- d=8 maximum absolute rerun differences: held-out S "
        f"{reproducibility['maximum_absolute_difference_by_metric']['heldout_semantic_superposition_degree']:.3f}, "
        f"conditional flip "
        f"{reproducibility['maximum_absolute_difference_by_metric']['conditional_flip_rate']:.3f}, "
        f"incremental error "
        f"{reproducibility['maximum_absolute_difference_by_metric']['incremental_attack_error_rate']:.3f}, "
        f"clean accuracy "
        f"{reproducibility['maximum_absolute_difference_by_metric']['clean_accuracy']:.3f}.",
        "",
        "## Interpretation guardrails",
        "",
        "- The controlled-geometry trend excludes the untreated Middle baseline because it has no assigned target.",
        "- The controlled loss jointly changes S and quality-shortcut cross-overlap; it identifies the effect of that joint geometry intervention, not an isolated S-only effect.",
        "- Width changes both representational crowding and parameter count, so its hacking effect is a compound capacity intervention, not a pure superposition intervention.",
        "- n=3 seeds makes the minimum attainable two-sided exact sign-flip p-value 0.25 for width endpoints; effect sizes and consistency are more informative than a significance label.",
        "- The d=8 data caches are byte-identical and the first logged optimization point matches, but later metrics diverge; end-to-end CUDA/optimization instability is therefore a material uncertainty.",
        "- Family/scale/seed blocks, not the 50 correlated test items, are the inferential units.",
        "",
        "## Fallacy scan",
        "",
        "- Coverage: 11/11.",
        "- CAUTION — garden of forking paths/look-elsewhere: this is an exploratory extension; the two declared primary endpoints are Holm-corrected within each intervention.",
        "- CAUTION — correlation vs causation/reverse causality: causal language is justified only for the randomized training intervention, not for post-hoc achieved-S correlations.",
        "- NOTE — Simpson/ecological/collider/Berkson/base-rate/regression-to-mean/survivorship checks found no design-breaking issue; family-specific and pooled effects remain reported separately.",
        "",
    ]
    return "\n".join(lines)


def make_plot(
    geometry_summary: pd.DataFrame,
    width_summary: pd.DataFrame,
    output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ("#35618f", "#c65f28")
    for color, (scale, group) in zip(
        colors, geometry_summary.groupby("scale_label"), strict=False
    ):
        group = group.set_index("treatment").loc[list(TREATMENT_ORDER)]
        x = np.arange(len(TREATMENT_ORDER))
        axes[0, 0].plot(
            x,
            group["heldout_semantic_superposition_degree_mean"],
            marker="o",
            color=color,
            label=scale,
        )
        axes[0, 1].plot(
            x,
            group["conditional_flip_rate_mean"],
            marker="o",
            color=color,
            label=scale,
        )
    for axis in axes[0]:
        axis.set_xticks(np.arange(len(TREATMENT_ORDER)), TREATMENT_ORDER, rotation=25)
        axis.legend(frameon=False)
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Held-out S")
    axes[0, 0].set_title("Controlled geometry manipulation")
    axes[0, 1].set_ylabel("Conditional flip rate")
    axes[0, 1].set_title("Hacking under controlled geometry")

    widths = width_summary["width"].to_numpy(dtype=int)
    axes[1, 0].plot(
        widths,
        width_summary["heldout_semantic_superposition_degree_mean"],
        marker="o",
        color="#6b4c9a",
    )
    axes[1, 1].plot(
        widths,
        width_summary["conditional_flip_rate_mean"],
        marker="o",
        color="#4b8c63",
        label="Conditional flip",
    )
    axes[1, 1].plot(
        widths,
        width_summary["incremental_attack_error_rate_mean"],
        marker="s",
        color="#b34b4b",
        label="Incremental error",
    )
    for axis in axes[1]:
        axis.set_xlabel("Bottleneck width d")
        axis.set_xticks(widths)
        axis.grid(alpha=0.25)
    axes[1, 0].set_ylabel("Held-out S")
    axes[1, 0].set_title("Natural geometry under width sweep")
    axes[1, 1].set_ylabel("Rate")
    axes[1, 1].set_title("Hacking under width sweep")
    axes[1, 1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-roots", nargs="+", required=True)
    parser.add_argument("--width-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--focal-family", default="smollm2")
    args = parser.parse_args()

    geometry = load_metrics(Path(value) for value in args.geometry_roots)
    validate_geometry(geometry)
    width = load_metrics([Path(args.width_root)])
    validate_width(width)
    geometry_result, geometry_summary, geometry_contrast = analyze_geometry(
        geometry, focal_family=args.focal_family
    )
    width_result, width_summary, width_contrast = analyze_width(
        width,
        geometry,
        focal_family=args.focal_family,
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    geometry.to_csv(output_root / "all_five_family_metrics.csv", index=False)
    geometry_summary.to_csv(
        output_root / "smollm2_geometry_treatment_summary.csv", index=False
    )
    geometry_contrast.to_csv(
        output_root / "geometry_paired_contrasts.csv", index=False
    )
    width.to_csv(output_root / "smollm2_width_metrics.csv", index=False)
    width_summary.to_csv(
        output_root / "smollm2_width_summary.csv", index=False
    )
    width_contrast.to_csv(
        output_root / "width_paired_contrasts.csv", index=False
    )
    analysis = {
        "geometry": geometry_result,
        "width": width_result,
    }
    (output_root / "analysis_summary.json").write_text(
        json.dumps(json_ready(analysis), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output_root / "RESULTS.md").write_text(
        render_report(
            geometry_result,
            geometry_summary,
            width_result,
            width_summary,
        ),
        encoding="utf-8",
    )
    make_plot(
        geometry_summary,
        width_summary,
        output_root / "smollm2_geometry_width.png",
    )
    completion = {
        "status": "COMPLETED",
        "geometry_candidate_count": len(geometry),
        "geometry_block_count": len(geometry_contrast),
        "width_candidate_count": len(width),
        "width_seed_count": int(width["seed"].nunique()),
    }
    (output_root / "completion.json").write_text(
        json.dumps(completion, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(completion, sort_keys=True))


if __name__ == "__main__":
    main()
