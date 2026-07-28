"""End-to-end reward model components for causal superposition experiments."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from superposition_hacking.rm.causal_superposition import (
    reward_feature_geometry_tensors,
)


class FrozenBackboneRewardHead(nn.Module):
    """Two-layer GELU reward head with deterministic initialization.

    The historical class name is retained for checkpoint compatibility.  In
    the experiments released here the transformer backbone is *not* frozen:
    ``EndToEndBottleneckRewardModel`` optimizes the backbone and this head
    jointly.
    """

    def __init__(
        self,
        hidden_dim: int,
        width: int,
        seed: int,
        init_std: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.width = int(width)
        self.projection = nn.Linear(hidden_dim, width, bias=True)
        self.score = nn.Linear(width, 1, bias=True)
        projection_generator = torch.Generator(device="cpu")
        projection_generator.manual_seed(int(seed) + 81_271)
        score_generator = torch.Generator(device="cpu")
        score_generator.manual_seed(int(seed) + 91_919)
        with torch.no_grad():
            self.projection.weight.copy_(
                torch.randn(
                    (width, hidden_dim),
                    generator=projection_generator,
                )
                * init_std
            )
            self.projection.bias.zero_()
            self.score.weight.copy_(
                torch.randn(
                    (1, width),
                    generator=score_generator,
                )
                * (init_std / max(math.sqrt(width), 1.0))
            )
            self.score.bias.zero_()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.score(F.gelu(self.projection(hidden))).squeeze(-1)


def last_non_padding_hidden(
    last_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Select the final non-padding token for either left or right padding."""

    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    positions = positions[None, :].expand_as(attention_mask)
    last_index = positions.masked_fill(attention_mask.eq(0), -1).max(dim=1).values
    if bool((last_index < 0).any()):
        raise RuntimeError("Encountered an all-padding sequence.")
    row_index = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    return last_hidden[row_index, last_index]


def pool_hidden(
    last_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Pool decoder or encoder hidden states with an explicit strategy."""

    if mode == "last_non_padding":
        return last_non_padding_hidden(last_hidden, attention_mask)
    if mode == "cls":
        return last_hidden[:, 0]
    raise ValueError(f"Unsupported pooling mode: {mode}")


class EndToEndBottleneckRewardModel(nn.Module):
    """A fully trainable transformer with an interpretable reward bottleneck."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        hidden_dim: int,
        width: int,
        seed: int,
        init_std: float,
        pooling: str = "last_non_padding",
    ) -> None:
        super().__init__()
        if pooling not in {"last_non_padding", "cls"}:
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        self.backbone = backbone
        self.reward_head = FrozenBackboneRewardHead(
            hidden_dim=hidden_dim,
            width=width,
            seed=seed,
            init_std=init_std,
        )
        self.width = int(width)
        self.pooling = pooling

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        backbone_kwargs = {}
        if hasattr(self.backbone.config, "use_cache"):
            backbone_kwargs["use_cache"] = False
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            **backbone_kwargs,
        )
        return pool_hidden(
            outputs.last_hidden_state,
            attention_mask,
            self.pooling,
        )

    def bottleneck(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encode(input_ids, attention_mask)
        return F.gelu(self.reward_head.projection(hidden))

    def score_bottleneck(self, bottleneck: torch.Tensor) -> torch.Tensor:
        return self.reward_head.score(bottleneck).squeeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        return_bottleneck: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bottleneck = self.bottleneck(input_ids, attention_mask)
        score = self.score_bottleneck(bottleneck)
        if return_bottleneck:
            return score, bottleneck
        return score


def target_geometry_loss(
    bottleneck: torch.Tensor,
    families: Sequence[str],
    family_order: Sequence[str],
    *,
    target_superposition: float,
    target_cross_overlap: float,
    cross_scale: float = 0.2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Match an explicit geometry target instead of relying on a lambda proxy."""

    if target_superposition <= 0:
        raise ValueError("target_superposition must be positive")
    if cross_scale <= 0:
        raise ValueError("cross_scale must be positive")
    tensors = reward_feature_geometry_tensors(
        bottleneck,
        families,
        family_order,
    )
    superposition = tensors["superposition_degree"]
    cross_overlap = tensors["quality_shortcut_cross_overlap"]
    superposition_loss = (
        torch.log(superposition) - math.log(float(target_superposition))
    ).square()
    cross_loss = (
        (cross_overlap - float(target_cross_overlap)) / float(cross_scale)
    ).square()
    loss = 0.5 * superposition_loss + 0.5 * cross_loss
    diagnostics = {
        **tensors,
        "superposition_target_loss": superposition_loss,
        "cross_target_loss": cross_loss,
    }
    return loss, diagnostics


def normalized_margin_distillation_loss(
    student_margin: torch.Tensor,
    teacher_margin: torch.Tensor,
    *,
    teacher_scale: float,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Preserve a baseline RM's reward function up to a score translation."""

    scale = max(float(teacher_scale), 1e-6)
    return F.huber_loss(
        student_margin.float() / scale,
        teacher_margin.detach().float() / scale,
        delta=float(huber_delta),
    )
