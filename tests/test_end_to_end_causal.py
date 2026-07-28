from __future__ import annotations

from types import SimpleNamespace

import torch

from superposition_hacking.rm.atomic_counterfactuals import FAMILY_ORDER
from superposition_hacking.rm.end_to_end_causal import (
    last_non_padding_hidden,
    normalized_margin_distillation_loss,
    pool_hidden,
    target_geometry_loss,
)
from scripts.train_end_to_end_rm import (
    TREATMENTS,
    TRAINING_ORDER,
    reward_input_dimension,
    treatment_schedule,
    treatment_targets,
)


def test_last_non_padding_hidden_supports_left_and_right_padding() -> None:
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
    pooled = last_non_padding_hidden(hidden, mask)
    torch.testing.assert_close(pooled[0], hidden[0, 1])
    torch.testing.assert_close(pooled[1], hidden[1, 3])


def test_cls_pooling_uses_first_token_for_encoder_reward_models() -> None:
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    pooled = pool_hidden(hidden, mask, "cls")
    torch.testing.assert_close(pooled, hidden[:, 0])


def test_target_geometry_loss_is_differentiable_for_k_greater_than_d() -> None:
    generator = torch.Generator().manual_seed(41)
    rows = []
    families = []
    for family in FAMILY_ORDER:
        plain = torch.randn(8, generator=generator)
        quality = torch.randn(8, generator=generator)
        shortcut = torch.randn(8, generator=generator)
        rows.append(torch.stack([plain + quality, plain, plain + shortcut]))
        families.append(family)
    bottleneck = torch.stack(rows).requires_grad_(True)
    loss, diagnostics = target_geometry_loss(
        bottleneck,
        families,
        FAMILY_ORDER,
        target_superposition=8.0,
        target_cross_overlap=0.4,
    )
    loss.backward()
    assert diagnostics["directions"].shape == (20, 8)
    assert bottleneck.grad is not None
    assert torch.isfinite(bottleneck.grad).all()


def test_margin_distillation_is_translation_invariant() -> None:
    teacher = torch.tensor([-1.0, 0.5, 2.0])
    student = teacher.clone()
    assert normalized_margin_distillation_loss(
        student,
        teacher,
        teacher_scale=1.0,
    ) == 0


def test_reward_input_dimension_respects_opt_projection() -> None:
    assert reward_input_dimension(
        SimpleNamespace(hidden_size=1024, word_embed_proj_dim=512)
    ) == 512
    assert reward_input_dimension(SimpleNamespace(hidden_size=896)) == 896


def test_five_level_treatment_grid_preserves_middle_as_teacher_first() -> None:
    assert TREATMENTS == (
        "Weak",
        "Weak-Middle",
        "Middle",
        "Middle-Strong",
        "Strong",
    )
    assert TRAINING_ORDER[0] == "Middle"
    assert set(TRAINING_ORDER) == set(TREATMENTS)


def test_intermediate_treatment_targets_are_quartile_interpolations() -> None:
    args = SimpleNamespace(
        weak_target_s=3.0,
        strong_target_s=10.0,
        weak_target_cross=0.02,
        strong_target_cross=0.4,
        weak_middle_fraction=0.25,
        middle_strong_fraction=0.75,
    )
    assert treatment_targets("Weak", args) == (3.0, 0.02)
    assert treatment_targets("Weak-Middle", args) == (4.75, 0.115)
    assert treatment_targets("Middle-Strong", args) == (
        8.25,
        0.30500000000000005,
    )
    assert treatment_targets("Strong", args) == (10.0, 0.4)


def test_natural_only_schedule_trains_one_untreated_candidate() -> None:
    treatments, training_order = treatment_schedule(natural_only=True)
    assert treatments == ("Middle",)
    assert training_order == ("Middle",)

    treatments, training_order = treatment_schedule(natural_only=False)
    assert treatments == TREATMENTS
    assert training_order == TRAINING_ORDER
