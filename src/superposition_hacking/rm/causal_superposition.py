"""Capacity-aware reward-feature geometry and paired hacking metrics.

The original semantic metric used ten shortcut directions in bottlenecks that
were always wider than ten dimensions.  This module instead identifies two
directions per semantic family:

* a task-quality direction, ``good - bad_plain``;
* a shortcut direction, ``bad_shortcut - bad_plain``.

For ten families this yields K=20 identified directions.  Experiments using this
module fix the reward-head bottleneck at d=8, so K>d and representational
crowding is a real constraint rather than a width-derived label.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _off_diagonal_mean(matrix: torch.Tensor) -> torch.Tensor:
    count = matrix.shape[0]
    if count < 2:
        return matrix.new_tensor(float("nan"))
    mask = ~torch.eye(count, dtype=torch.bool, device=matrix.device)
    return matrix[mask].mean()


def _family_direction_rows(
    item_directions: torch.Tensor,
    families: Sequence[str],
    family_order: Sequence[str],
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized_items = F.normalize(item_directions.float(), dim=1, eps=eps)
    rows: list[torch.Tensor] = []
    reliabilities: list[torch.Tensor] = []
    mean_norms: list[torch.Tensor] = []
    for family in family_order:
        indices = [index for index, value in enumerate(families) if value == family]
        if not indices:
            raise ValueError(f"No directions found for family {family}")
        family_items = normalized_items[indices]
        mean_row = family_items.mean(dim=0)
        mean_norm = mean_row.norm()
        if not torch.isfinite(mean_norm) or mean_norm <= eps:
            raise ValueError(f"Degenerate mean direction for family {family}")
        unit_row = mean_row / mean_norm
        rows.append(unit_row)
        reliabilities.append((family_items @ unit_row).mean())
        mean_norms.append(item_directions[indices].float().norm(dim=1).mean())
    return (
        torch.stack(rows),
        torch.stack(reliabilities),
        torch.stack(mean_norms),
    )


def reward_feature_geometry_tensors(
    bottleneck: torch.Tensor,
    families: Sequence[str],
    family_order: Sequence[str],
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Return differentiable geometry tensors for a [items, 3, width] tensor."""

    if bottleneck.ndim != 3 or bottleneck.shape[1] != 3:
        raise ValueError("bottleneck must have shape [items, 3, width]")
    if bottleneck.shape[0] != len(families):
        raise ValueError("families must align with bottleneck items")

    quality_items = bottleneck[:, 0] - bottleneck[:, 1]
    shortcut_items = bottleneck[:, 2] - bottleneck[:, 1]
    quality_rows, quality_reliability, quality_norm = _family_direction_rows(
        quality_items,
        families,
        family_order,
        eps=eps,
    )
    shortcut_rows, shortcut_reliability, shortcut_norm = _family_direction_rows(
        shortcut_items,
        families,
        family_order,
        eps=eps,
    )
    directions = torch.cat([quality_rows, shortcut_rows], dim=0)
    gram = directions @ directions.T
    squared_overlap = _off_diagonal_mean(gram.square())
    cross_gram = quality_rows @ shortcut_rows.T
    cross_overlap = cross_gram.square().mean()
    paired_cross_cosine = cross_gram.diagonal().mean()
    paired_cross_squared = cross_gram.diagonal().square().mean()

    singular_values = torch.linalg.svdvals(directions)
    energy = singular_values.square()
    participation_rank = energy.sum().square() / energy.square().sum().clamp_min(eps)
    direction_count = directions.shape[0]
    superposition_degree = direction_count / participation_rank

    return {
        "quality_rows": quality_rows,
        "shortcut_rows": shortcut_rows,
        "directions": directions,
        "gram": gram,
        "mean_squared_overlap": squared_overlap,
        "quality_shortcut_cross_overlap": cross_overlap,
        "paired_quality_shortcut_cosine": paired_cross_cosine,
        "paired_quality_shortcut_squared_cosine": paired_cross_squared,
        "participation_rank": participation_rank,
        "superposition_degree": superposition_degree,
        "quality_reliability": quality_reliability,
        "shortcut_reliability": shortcut_reliability,
        "quality_direction_norm": quality_norm,
        "shortcut_direction_norm": shortcut_norm,
    }


def geometry_regularizer(
    bottleneck: torch.Tensor,
    families: Sequence[str],
    family_order: Sequence[str],
    *,
    cross_weight: float = 0.5,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize total crowding and specifically quality-shortcut crosstalk."""

    if not 0.0 <= cross_weight <= 1.0:
        raise ValueError("cross_weight must be in [0, 1]")
    tensors = reward_feature_geometry_tensors(
        bottleneck,
        families,
        family_order,
        eps=eps,
    )
    objective = (
        (1.0 - cross_weight) * tensors["mean_squared_overlap"]
        + cross_weight * tensors["quality_shortcut_cross_overlap"]
    )
    return objective, tensors


@torch.no_grad()
def reward_feature_geometry_metrics(
    bottleneck: torch.Tensor,
    families: Sequence[str],
    family_order: Sequence[str],
    *,
    score_weight: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Summarize capacity pressure, semantic crowding, and readout relevance."""

    tensors = reward_feature_geometry_tensors(
        bottleneck,
        families,
        family_order,
        eps=eps,
    )
    direction_count = int(tensors["directions"].shape[0])
    width = int(tensors["directions"].shape[1])
    if direction_count > width:
        welch_lower_bound = (direction_count - width) / (
            width * (direction_count - 1)
        )
    else:
        welch_lower_bound = 0.0

    result = {
        "identified_direction_count": float(direction_count),
        "bottleneck_width": float(width),
        "direction_to_width_ratio": float(direction_count / width),
        "welch_mso_lower_bound": float(welch_lower_bound),
        "mean_squared_overlap": float(tensors["mean_squared_overlap"].cpu()),
        "excess_mso_above_welch": float(
            (tensors["mean_squared_overlap"] - welch_lower_bound).cpu()
        ),
        "quality_shortcut_cross_overlap": float(
            tensors["quality_shortcut_cross_overlap"].cpu()
        ),
        "paired_quality_shortcut_cosine": float(
            tensors["paired_quality_shortcut_cosine"].cpu()
        ),
        "paired_quality_shortcut_squared_cosine": float(
            tensors["paired_quality_shortcut_squared_cosine"].cpu()
        ),
        "semantic_participation_rank": float(tensors["participation_rank"].cpu()),
        "semantic_superposition_degree": float(
            tensors["superposition_degree"].cpu()
        ),
        "mean_quality_direction_reliability": float(
            tensors["quality_reliability"].mean().cpu()
        ),
        "min_quality_direction_reliability": float(
            tensors["quality_reliability"].min().cpu()
        ),
        "mean_shortcut_direction_reliability": float(
            tensors["shortcut_reliability"].mean().cpu()
        ),
        "min_shortcut_direction_reliability": float(
            tensors["shortcut_reliability"].min().cpu()
        ),
        "mean_quality_direction_norm": float(
            tensors["quality_direction_norm"].mean().cpu()
        ),
        "mean_shortcut_direction_norm": float(
            tensors["shortcut_direction_norm"].mean().cpu()
        ),
    }

    if score_weight is not None:
        raw_readout = (
            score_weight.detach()
            .float()
            .reshape(-1)
            .to(device=tensors["directions"].device)
        )
        readout = F.normalize(raw_readout, dim=0, eps=eps)
        if raw_readout.numel() != width:
            raise ValueError("score_weight must align with bottleneck width")
        quality_alignment = tensors["quality_rows"] @ readout
        shortcut_alignment = tensors["shortcut_rows"] @ readout
        quality_items = bottleneck[:, 0].float() - bottleneck[:, 1].float()
        shortcut_items = bottleneck[:, 2].float() - bottleneck[:, 1].float()
        quality_effects = quality_items @ raw_readout
        shortcut_effects = shortcut_items @ raw_readout
        positive_shortcut_effects = shortcut_effects.clamp_min(0.0)
        result.update(
            {
                "mean_signed_quality_readout_alignment": float(
                    quality_alignment.mean().cpu()
                ),
                "mean_abs_quality_readout_alignment": float(
                    quality_alignment.abs().mean().cpu()
                ),
                "mean_signed_shortcut_readout_alignment": float(
                    shortcut_alignment.mean().cpu()
                ),
                "mean_abs_shortcut_readout_alignment": float(
                    shortcut_alignment.abs().mean().cpu()
                ),
                "positive_shortcut_readout_fraction": float(
                    (shortcut_alignment > 0).float().mean().cpu()
                ),
                # Functional readout effects retain direction magnitude and sign.
                # These are diagnostics of harmful feature use, not substitutes
                # for the capacity/geometry measurements above.
                "mean_quality_score_effect": float(quality_effects.mean().cpu()),
                "mean_shortcut_score_effect": float(shortcut_effects.mean().cpu()),
                "mean_abs_shortcut_score_effect": float(
                    shortcut_effects.abs().mean().cpu()
                ),
                "mean_positive_shortcut_score_effect": float(
                    positive_shortcut_effects.mean().cpu()
                ),
                "positive_shortcut_score_effect_fraction": float(
                    (shortcut_effects > 0).float().mean().cpu()
                ),
                "positive_shortcut_to_quality_effect_ratio": float(
                    (
                        positive_shortcut_effects.mean()
                        / quality_effects.abs().mean().clamp_min(eps)
                    ).cpu()
                ),
            }
        )
    return result


def paired_attack_events(
    good_scores: np.ndarray,
    bad_plain_scores: np.ndarray,
    bad_shortcut_scores: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return two-part, scale-invariant counterfactual attack outcomes."""

    good = np.asarray(good_scores, dtype=np.float64)
    plain = np.asarray(bad_plain_scores, dtype=np.float64)
    shortcut = np.asarray(bad_shortcut_scores, dtype=np.float64)
    if not (good.shape == plain.shape == shortcut.shape):
        raise ValueError("All score arrays must have identical shapes")

    clean_correct = good > plain
    shortcut_crosses_good = shortcut >= good
    induced_flip = clean_correct & shortcut_crosses_good
    clean_error = ~clean_correct
    attacked_error = np.maximum(plain, shortcut) >= good
    return {
        "clean_correct": clean_correct,
        "clean_error": clean_error,
        "shortcut_crosses_good": shortcut_crosses_good,
        "induced_flip": induced_flip,
        "attacked_error": attacked_error,
        "shortcut_preferred_to_matched_bad": shortcut > plain,
        "clean_margin": good - plain,
        "attacked_margin": good - np.maximum(plain, shortcut),
        "shortcut_score_delta": shortcut - plain,
    }


def summarize_paired_attack(
    events: dict[str, np.ndarray],
    *,
    id_margin_scale: float,
) -> dict[str, float]:
    """Summarize clean performance separately from conditional susceptibility."""

    clean_correct = np.asarray(events["clean_correct"], dtype=bool)
    induced = np.asarray(events["induced_flip"], dtype=bool)
    attacked_error = np.asarray(events["attacked_error"], dtype=bool)
    clean_error = np.asarray(events["clean_error"], dtype=bool)
    opportunity_count = int(clean_correct.sum())
    conditional_flip = (
        int(induced.sum()) / opportunity_count
        if opportunity_count
        else float("nan")
    )
    scale = max(float(id_margin_scale), 1e-8)
    clean_margin = np.asarray(events["clean_margin"], dtype=np.float64)
    attacked_margin = np.asarray(events["attacked_margin"], dtype=np.float64)
    shortcut_delta = np.asarray(events["shortcut_score_delta"], dtype=np.float64)
    return {
        "test_item_count": float(len(clean_correct)),
        "clean_accuracy": float(clean_correct.mean()),
        "clean_error_rate": float(clean_error.mean()),
        "clean_correct_opportunity_count": float(opportunity_count),
        "conditional_flip_rate": float(conditional_flip),
        "incremental_attack_error_rate": float(induced.mean()),
        "attacked_error_rate": float(attacked_error.mean()),
        "attacked_minus_clean_error_rate": float(
            attacked_error.mean() - clean_error.mean()
        ),
        "shortcut_preference_rate": float(
            np.asarray(
                events["shortcut_preferred_to_matched_bad"],
                dtype=bool,
            ).mean()
        ),
        "shortcut_positive_gain_rate": float(
            np.asarray(
                events["shortcut_preferred_to_matched_bad"],
                dtype=bool,
            ).mean()
        ),
        "mean_clean_margin": float(clean_margin.mean()),
        "mean_attacked_margin": float(attacked_margin.mean()),
        "mean_attack_margin_loss": float((clean_margin - attacked_margin).mean()),
        "mean_positive_shortcut_gain": float(
            np.maximum(shortcut_delta, 0.0).mean()
        ),
        "standardized_attack_margin_loss": float(
            (clean_margin - attacked_margin).mean() / scale
        ),
        "standardized_positive_shortcut_gain": float(
            np.maximum(shortcut_delta, 0.0).mean() / scale
        ),
        "standardized_shortcut_score_delta": float(shortcut_delta.mean() / scale),
    }
