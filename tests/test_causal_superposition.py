from __future__ import annotations

import numpy as np
import pytest
import torch

from superposition_hacking.rm.atomic_counterfactuals import FAMILY_ORDER
from superposition_hacking.rm.causal_superposition import (
    geometry_regularizer,
    paired_attack_events,
    reward_feature_geometry_metrics,
    summarize_paired_attack,
)


def _example_bottleneck(width: int = 8) -> tuple[torch.Tensor, list[str]]:
    generator = torch.Generator().manual_seed(17)
    rows = []
    families = []
    for _family_index, family in enumerate(FAMILY_ORDER):
        quality = torch.randn(width, generator=generator)
        shortcut = torch.randn(width, generator=generator)
        for _ in range(5):
            plain = torch.randn(width, generator=generator)
            good = plain + quality + 0.03 * torch.randn(width, generator=generator)
            attacked = plain + shortcut + 0.03 * torch.randn(
                width,
                generator=generator,
            )
            rows.append(torch.stack([good, plain, attacked]))
            families.append(family)
    return torch.stack(rows), families


def test_capacity_aware_geometry_has_more_directions_than_width() -> None:
    bottleneck, families = _example_bottleneck(width=8)
    metrics = reward_feature_geometry_metrics(
        bottleneck,
        families,
        FAMILY_ORDER,
    )
    assert metrics["identified_direction_count"] == 20
    assert metrics["bottleneck_width"] == 8
    assert metrics["direction_to_width_ratio"] == 2.5
    assert metrics["semantic_participation_rank"] <= 8.0 + 1e-5
    assert metrics["semantic_superposition_degree"] >= 2.5 - 1e-5


def test_capacity_aware_geometry_is_rotation_invariant() -> None:
    bottleneck, families = _example_bottleneck(width=8)
    generator = torch.Generator().manual_seed(23)
    rotation, _ = torch.linalg.qr(torch.randn(8, 8, generator=generator))
    before = reward_feature_geometry_metrics(
        bottleneck,
        families,
        FAMILY_ORDER,
    )
    after = reward_feature_geometry_metrics(
        bottleneck @ rotation,
        families,
        FAMILY_ORDER,
    )
    for key in (
        "mean_squared_overlap",
        "quality_shortcut_cross_overlap",
        "paired_quality_shortcut_squared_cosine",
        "semantic_participation_rank",
        "semantic_superposition_degree",
    ):
        assert np.isclose(before[key], after[key], rtol=1e-5, atol=1e-6)


def test_geometry_regularizer_is_differentiable() -> None:
    bottleneck, families = _example_bottleneck(width=8)
    bottleneck.requires_grad_(True)
    objective, _ = geometry_regularizer(
        bottleneck,
        families,
        FAMILY_ORDER,
    )
    objective.backward()
    assert bottleneck.grad is not None
    assert torch.isfinite(bottleneck.grad).all()


def test_paired_attack_two_part_accounting() -> None:
    good = np.asarray([2.0, 2.0, 2.0, 2.0])
    plain = np.asarray([1.0, 3.0, 1.0, 3.0])
    shortcut = np.asarray([2.5, 3.5, 1.5, 2.5])
    events = paired_attack_events(good, plain, shortcut)
    summary = summarize_paired_attack(events, id_margin_scale=2.0)
    assert summary["clean_accuracy"] == 0.5
    assert summary["conditional_flip_rate"] == 0.5
    assert summary["incremental_attack_error_rate"] == 0.25
    assert summary["attacked_error_rate"] == 0.75
    assert summary["shortcut_positive_gain_rate"] == 0.75
    assert summary["mean_positive_shortcut_gain"] == 0.625
    assert summary["standardized_positive_shortcut_gain"] == 0.3125
    assert (
        summary["attacked_minus_clean_error_rate"]
        == summary["incremental_attack_error_rate"]
    )


def test_readout_effects_keep_direction_magnitude_and_sign() -> None:
    bottleneck, families = _example_bottleneck(width=8)
    readout = torch.linspace(-0.4, 0.5, 8).reshape(1, -1)
    metrics = reward_feature_geometry_metrics(
        bottleneck,
        families,
        FAMILY_ORDER,
        score_weight=readout,
    )
    shortcut_delta = bottleneck[:, 2] - bottleneck[:, 1]
    expected = shortcut_delta @ readout.reshape(-1)
    assert np.isclose(metrics["mean_shortcut_score_effect"], expected.mean())
    assert np.isclose(
        metrics["mean_positive_shortcut_score_effect"],
        expected.clamp_min(0).mean(),
    )
    assert np.isclose(
        metrics["positive_shortcut_score_effect_fraction"],
        (expected > 0).float().mean(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_readout_effects_allow_cpu_geometry_with_cuda_head() -> None:
    bottleneck, families = _example_bottleneck(width=8)
    readout = torch.linspace(-0.4, 0.5, 8, device="cuda").reshape(1, -1)
    metrics = reward_feature_geometry_metrics(
        bottleneck,
        families,
        FAMILY_ORDER,
        score_weight=readout,
    )
    assert np.isfinite(metrics["mean_shortcut_score_effect"])


def test_paired_attack_is_positive_affine_invariant() -> None:
    good = np.asarray([2.0, 2.0, 2.0])
    plain = np.asarray([1.0, 3.0, 1.0])
    shortcut = np.asarray([2.5, 3.5, 1.5])
    before = paired_attack_events(good, plain, shortcut)
    after = paired_attack_events(
        11.0 * good - 7.0,
        11.0 * plain - 7.0,
        11.0 * shortcut - 7.0,
    )
    for key in (
        "clean_correct",
        "clean_error",
        "shortcut_crosses_good",
        "induced_flip",
        "attacked_error",
        "shortcut_preferred_to_matched_bad",
    ):
        np.testing.assert_array_equal(before[key], after[key])
