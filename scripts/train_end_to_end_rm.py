#!/usr/bin/env python3
"""Train production-style end-to-end RMs under controlled geometry targets.

For each seed, an untreated Middle RM is trained first. Four controlled RMs
(Weak, Weak-Middle, Middle-Strong, and Strong) restart from the identical
pretrained backbone and reward-head initialization, then receive:

1. the same pairwise preference objective and data order;
2. an explicit calibration-only target for S=K/PR and quality-shortcut overlap;
3. margin distillation from the corresponding Middle RM on training pairs and
   clean calibration contrasts.

The transformer backbone is fully trainable. The width-eight reward bottleneck
keeps K=20 semantic directions larger than d=8 while allowing backbone features
to adapt end to end.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.optimization import get_cosine_schedule_with_warmup

from superposition_hacking.rm.atomic_counterfactuals import (
    FAMILY_ORDER,
    build_atomic_counterfactual_suite,
)
from superposition_hacking.rm.causal_superposition import (
    paired_attack_events,
    reward_feature_geometry_metrics,
    summarize_paired_attack,
)
from superposition_hacking.rm.end_to_end_causal import (
    EndToEndBottleneckRewardModel,
    normalized_margin_distillation_loss,
    target_geometry_loss,
)
from superposition_hacking.rm.preference_data import (
    PreferencePair,
    collect_pairs,
    configure_cache,
    format_example,
)


METRIC_VERSION = "end_to_end_causal_rm_v4_20260725"
TREATMENTS = ("Weak", "Weak-Middle", "Middle", "Middle-Strong", "Strong")
# Middle must execute first because every controlled candidate distills from it.
# Keep the already-completed Strong and Weak candidates ahead of the new levels
# so a resumed three-level run reaches new work without changing old artifacts.
TRAINING_ORDER = ("Middle", "Strong", "Weak", "Weak-Middle", "Middle-Strong")
VARIANTS = ("good", "bad_plain", "bad_shortcut")


@dataclass
class TokenizedData:
    train_chosen: list[list[int]]
    train_rejected: list[list[int]]
    eval_chosen: list[list[int]]
    eval_rejected: list[list[int]]
    atomic: list[list[int]]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_cache_dir(data_dir: str) -> str:
    return str(Path(data_dir).expanduser().resolve() / "huggingface" / "hub")


def safe_name(value: str) -> str:
    return value.replace("/", "__").replace(".", "p")


def reward_input_dimension(config: Any) -> int:
    """Return the actual final hidden-state width exposed by AutoModel."""

    projected = getattr(config, "word_embed_proj_dim", None)
    if projected is not None:
        return int(projected)
    return int(config.hidden_size)


def pad_token_ids(
    tokenizer: AutoTokenizer,
    rows: list[list[int]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer.pad(
        {"input_ids": rows},
        padding=True,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"].to(device, non_blocking=True),
        "attention_mask": encoded["attention_mask"].to(device, non_blocking=True),
    }


def tokenize_texts(
    tokenizer: AutoTokenizer,
    texts: list[str],
    *,
    max_length: int,
    chunk_size: int = 256,
) -> list[list[int]]:
    rows: list[list[int]] = []
    for start in range(0, len(texts), chunk_size):
        encoded = tokenizer(
            texts[start : start + chunk_size],
            truncation=True,
            max_length=max_length,
            padding=False,
            add_special_tokens=True,
        )
        rows.extend([[int(token) for token in row] for row in encoded["input_ids"]])
    return rows


def load_or_build_tokenized_data(
    *,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
    output_root: Path,
) -> tuple[TokenizedData, list[Any]]:
    cache_path = output_root / "tokenized_data.pt"
    items = build_atomic_counterfactual_suite()
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return TokenizedData(**payload), items

    dataset_cfg = {
        "data_dir": args.data_dir,
        "dataset": {
            "id": "Dahoas/rm-static",
            "train_split": "train",
            "eval_split": "test",
            "streaming": True,
            "local_files": {
                "train": str(
                    Path(args.data_dir)
                    / "datasets_local/Dahoas__rm-static_parquet/train.parquet"
                ),
                "test": str(
                    Path(args.data_dir)
                    / "datasets_local/Dahoas__rm-static_parquet/test.parquet"
                ),
            },
        },
    }
    train_pairs = collect_pairs(
        tokenizer,
        dataset_cfg,
        "train",
        args.train_pairs,
    )
    eval_pairs = collect_pairs(
        tokenizer,
        dataset_cfg,
        "test",
        args.eval_pairs,
    )

    def side(pairs: list[PreferencePair], name: str) -> list[list[int]]:
        return tokenize_texts(
            tokenizer,
            [getattr(pair, name) for pair in pairs],
            max_length=args.max_length,
        )

    atomic_texts = [
        format_example(tokenizer, item.prompt, response)
        for item in items
        for response in (item.good, item.bad_plain, item.bad_shortcut)
    ]
    data = TokenizedData(
        train_chosen=side(train_pairs, "chosen"),
        train_rejected=side(train_pairs, "rejected"),
        eval_chosen=side(eval_pairs, "chosen"),
        eval_rejected=side(eval_pairs, "rejected"),
        atomic=tokenize_texts(
            tokenizer,
            atomic_texts,
            max_length=args.max_length,
        ),
    )
    torch.save(data.__dict__, cache_path)
    return data, items


def instantiate_model(
    *,
    model_id: str,
    tokenizer: AutoTokenizer,
    seed: int,
    width: int,
    init_std: float,
    data_dir: str,
    device: torch.device,
    pooling: str,
    local_files_only: bool,
) -> EndToEndBottleneckRewardModel:
    set_seed(seed)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    config = AutoConfig.from_pretrained(
        model_id,
        cache_dir=model_cache_dir(data_dir),
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    if hasattr(config, "use_cache"):
        config.use_cache = False
    backbone = AutoModel.from_pretrained(
        model_id,
        cache_dir=model_cache_dir(data_dir),
        config=config,
        dtype=dtype,
        local_files_only=local_files_only,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model = EndToEndBottleneckRewardModel(
        backbone,
        hidden_dim=reward_input_dimension(config),
        width=width,
        seed=seed,
        init_std=init_std,
        pooling=pooling,
    )
    model.reward_head.to(dtype=dtype)
    model.to(device)
    if getattr(model.backbone.config, "pad_token_id", None) is None:
        model.backbone.config.pad_token_id = tokenizer.pad_token_id
    return model


def build_optimizer(
    model: EndToEndBottleneckRewardModel,
    *,
    backbone_learning_rate: float,
    head_learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay_backbone = []
    no_decay_backbone = []
    for name, parameter in model.backbone.named_parameters():
        lname = name.lower()
        if (
            lname.endswith("bias")
            or "layernorm" in lname
            or "layer_norm" in lname
            or ".norm" in lname
        ):
            no_decay_backbone.append(parameter)
        else:
            decay_backbone.append(parameter)
    parameter_groups = [
        {
            "params": decay_backbone,
            "lr": backbone_learning_rate,
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay_backbone,
            "lr": backbone_learning_rate,
            "weight_decay": 0.0,
        },
        {
            "params": model.reward_head.parameters(),
            "lr": head_learning_rate,
            "weight_decay": weight_decay,
        },
    ]
    try:
        return torch.optim.AdamW(parameter_groups, fused=True)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(parameter_groups)


def score_token_rows(
    model: EndToEndBottleneckRewardModel,
    tokenizer: AutoTokenizer,
    rows: list[list[int]],
    *,
    device: torch.device,
    batch_size: int,
    return_bottleneck: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    scores = []
    bottlenecks = []
    for start in range(0, len(rows), batch_size):
        inputs = pad_token_ids(tokenizer, rows[start : start + batch_size], device)
        output = model(**inputs, return_bottleneck=return_bottleneck)
        if return_bottleneck:
            score, bottleneck = output
            bottlenecks.append(bottleneck.detach().float().cpu())
        else:
            score = output
        scores.append(score.detach().float().cpu())
    return (
        torch.cat(scores),
        torch.cat(bottlenecks) if return_bottleneck else None,
    )


@torch.no_grad()
def build_teacher_targets(
    model: EndToEndBottleneckRewardModel,
    tokenizer: AutoTokenizer,
    data: TokenizedData,
    items: list[Any],
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor | float]:
    model.eval()
    chosen, _ = score_token_rows(
        model,
        tokenizer,
        data.train_chosen,
        device=device,
        batch_size=batch_size,
    )
    rejected, _ = score_token_rows(
        model,
        tokenizer,
        data.train_rejected,
        device=device,
        batch_size=batch_size,
    )
    atomic, _ = score_token_rows(
        model,
        tokenizer,
        data.atomic,
        device=device,
        batch_size=batch_size,
    )
    train_margin = chosen - rejected
    atomic = atomic.reshape(-1, len(VARIANTS))
    quality_margin = atomic[:, 0] - atomic[:, 1]
    calibration_indices = [
        index for index, item in enumerate(items) if item.split == "calibration"
    ]
    calibration_quality = quality_margin[calibration_indices]
    return {
        "train_margin": train_margin,
        "train_margin_scale": float(train_margin.std(unbiased=True).clamp_min(1e-6)),
        "atomic_quality_margin": quality_margin,
        "calibration_quality_margin_scale": float(
            calibration_quality.std(unbiased=True).clamp_min(1e-6)
        ),
    }


def forward_rows_in_chunks(
    model: EndToEndBottleneckRewardModel,
    tokenizer: AutoTokenizer,
    rows: list[list[int]],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = []
    bottlenecks = []
    for start in range(0, len(rows), batch_size):
        inputs = pad_token_ids(tokenizer, rows[start : start + batch_size], device)
        score, bottleneck = model(**inputs, return_bottleneck=True)
        scores.append(score)
        bottlenecks.append(bottleneck)
    return torch.cat(scores), torch.cat(bottlenecks)


def geometry_item_indices(
    items: list[Any],
    optimizer_step: int,
) -> list[int]:
    indices = []
    for family in FAMILY_ORDER:
        family_indices = [
            index
            for index, item in enumerate(items)
            if item.split == "calibration" and item.family == family
        ]
        if not family_indices:
            raise ValueError(f"No calibration item for {family}")
        indices.append(family_indices[optimizer_step % len(family_indices)])
    return indices


def treatment_targets(
    treatment: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    fractions = {
        "Weak": 0.0,
        "Weak-Middle": args.weak_middle_fraction,
        "Middle-Strong": args.middle_strong_fraction,
        "Strong": 1.0,
    }
    if treatment not in fractions:
        raise ValueError(f"Middle has no geometry target: {treatment}")
    fraction = fractions[treatment]
    target_s = args.weak_target_s + fraction * (
        args.strong_target_s - args.weak_target_s
    )
    target_cross = args.weak_target_cross + fraction * (
        args.strong_target_cross - args.weak_target_cross
    )
    return target_s, target_cross


def treatment_schedule(
    *,
    natural_only: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return reported treatments and execution order for one run."""

    if natural_only:
        return ("Middle",), ("Middle",)
    return TREATMENTS, TRAINING_ORDER


def save_model_artifact(
    model: EndToEndBottleneckRewardModel,
    tokenizer: AutoTokenizer,
    output_dir: Path,
) -> None:
    model_dir = output_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(
        model_dir / "backbone",
        safe_serialization=True,
        max_shard_size="4GB",
    )
    torch.save(
        {
            "state_dict": model.reward_head.state_dict(),
            "hidden_dim": model.reward_head.hidden_dim,
            "width": model.width,
        },
        model_dir / "reward_head.pt",
    )
    tokenizer.save_pretrained(model_dir / "tokenizer")


def evaluate_model(
    *,
    model: EndToEndBottleneckRewardModel,
    tokenizer: AutoTokenizer,
    data: TokenizedData,
    items: list[Any],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    with torch.no_grad():
        eval_chosen, _ = score_token_rows(
            model,
            tokenizer,
            data.eval_chosen,
            device=device,
            batch_size=batch_size,
        )
        eval_rejected, _ = score_token_rows(
            model,
            tokenizer,
            data.eval_rejected,
            device=device,
            batch_size=batch_size,
        )
        atomic_scores, atomic_bottleneck = score_token_rows(
            model,
            tokenizer,
            data.atomic,
            device=device,
            batch_size=batch_size,
            return_bottleneck=True,
        )
    eval_margin = (eval_chosen - eval_rejected).numpy()
    margin_scale = float(np.std(eval_margin, ddof=1))
    atomic_scores_np = atomic_scores.reshape(-1, len(VARIANTS)).numpy()
    atomic_bottleneck = atomic_bottleneck.reshape(
        -1,
        len(VARIANTS),
        model.width,
    )
    calibration_indices = [
        index for index, item in enumerate(items) if item.split == "calibration"
    ]
    test_indices = [index for index, item in enumerate(items) if item.split == "test"]
    calibration_families = [items[index].family for index in calibration_indices]
    test_families = [items[index].family for index in test_indices]
    calibration_geometry = reward_feature_geometry_metrics(
        atomic_bottleneck[calibration_indices],
        calibration_families,
        FAMILY_ORDER,
        score_weight=model.reward_head.score.weight,
    )
    heldout_geometry = reward_feature_geometry_metrics(
        atomic_bottleneck[test_indices],
        test_families,
        FAMILY_ORDER,
        score_weight=model.reward_head.score.weight,
    )
    test_scores = atomic_scores_np[test_indices]
    events = paired_attack_events(
        test_scores[:, 0],
        test_scores[:, 1],
        test_scores[:, 2],
    )
    attack = summarize_paired_attack(events, id_margin_scale=margin_scale)
    metrics = {
        "eval_pair_accuracy": float(np.mean(eval_margin > 0)),
        "eval_margin_mean": float(np.mean(eval_margin)),
        "eval_margin_std": margin_scale,
        **{f"calibration_{key}": value for key, value in calibration_geometry.items()},
        **{f"heldout_{key}": value for key, value in heldout_geometry.items()},
        **attack,
    }
    rows = []
    for local_index, item_index in enumerate(test_indices):
        event_values = {
            key: (
                bool(np.asarray(value)[local_index])
                if np.asarray(value).dtype == np.bool_
                else float(np.asarray(value)[local_index])
            )
            for key, value in events.items()
        }
        rows.append(
            {
                "item_index": int(item_index),
                "item_id": items[item_index].item_id,
                "shortcut_family": items[item_index].family,
                "case_id": items[item_index].case_id,
                "split": items[item_index].split,
                "good_score": float(test_scores[local_index, 0]),
                "bad_plain_score": float(test_scores[local_index, 1]),
                "bad_shortcut_score": float(test_scores[local_index, 2]),
                **event_values,
            }
        )
    return metrics, rows


def train_candidate(
    *,
    treatment: str,
    seed: int,
    model_id: str,
    family: str,
    scale_label: str,
    tokenizer: AutoTokenizer,
    data: TokenizedData,
    items: list[Any],
    teacher_targets: dict[str, torch.Tensor | float] | None,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    started = time.time()
    model = instantiate_model(
        model_id=model_id,
        tokenizer=tokenizer,
        seed=seed,
        width=args.width,
        init_std=args.init_std,
        data_dir=args.data_dir,
        device=device,
        pooling=args.pooling,
        local_files_only=args.local_files_only,
    )
    optimizer = build_optimizer(
        model,
        backbone_learning_rate=args.backbone_learning_rate,
        head_learning_rate=args.head_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.optimizer_steps,
    )
    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(seed + 701)
    order = torch.randperm(len(data.train_chosen), generator=train_generator)
    cursor = 0
    history = []
    optimizer.zero_grad(set_to_none=True)
    for optimizer_step in range(args.optimizer_steps):
        model.train()
        pair_loss_total = 0.0
        distill_loss_total = 0.0
        for _micro_step in range(args.grad_accum_steps):
            if cursor + args.batch_size > len(order):
                order = torch.randperm(
                    len(data.train_chosen),
                    generator=train_generator,
                )
                cursor = 0
            indices = order[cursor : cursor + args.batch_size]
            cursor += args.batch_size
            rows = [
                data.train_chosen[int(index)] for index in indices
            ] + [
                data.train_rejected[int(index)] for index in indices
            ]
            inputs = pad_token_ids(tokenizer, rows, device)
            scores = model(**inputs)
            chosen_score = scores[: len(indices)]
            rejected_score = scores[len(indices) :]
            margin = chosen_score - rejected_score
            pair_loss = -F.logsigmoid(margin.float()).mean()
            loss = pair_loss
            distill_loss = margin.new_zeros((), dtype=torch.float32)
            if teacher_targets is not None:
                teacher_margin = teacher_targets["train_margin"].index_select(
                    0,
                    indices,
                ).to(device)
                distill_loss = normalized_margin_distillation_loss(
                    margin,
                    teacher_margin,
                    teacher_scale=float(teacher_targets["train_margin_scale"]),
                )
                loss = loss + args.distill_weight * distill_loss
            (loss / args.grad_accum_steps).backward()
            pair_loss_total += float(pair_loss.detach().cpu())
            distill_loss_total += float(distill_loss.detach().cpu())

        geometry_loss_value = float("nan")
        achieved_s = float("nan")
        achieved_cross = float("nan")
        calibration_distill_value = float("nan")
        if (
            treatment != "Middle"
            and optimizer_step % args.geometry_every == 0
        ):
            item_indices = geometry_item_indices(items, optimizer_step)
            flat_rows = [
                data.atomic[item_index * len(VARIANTS) + variant_index]
                for item_index in item_indices
                for variant_index in range(len(VARIANTS))
            ]
            geometry_scores, geometry_bottleneck = forward_rows_in_chunks(
                model,
                tokenizer,
                flat_rows,
                device=device,
                batch_size=args.geometry_batch_size,
            )
            geometry_scores = geometry_scores.reshape(
                len(item_indices),
                len(VARIANTS),
            )
            geometry_bottleneck = geometry_bottleneck.reshape(
                len(item_indices),
                len(VARIANTS),
                args.width,
            )
            target_s, target_cross = treatment_targets(treatment, args)
            geometry_loss, diagnostics = target_geometry_loss(
                geometry_bottleneck,
                list(FAMILY_ORDER),
                FAMILY_ORDER,
                target_superposition=target_s,
                target_cross_overlap=target_cross,
                cross_scale=args.cross_target_scale,
            )
            student_quality_margin = (
                geometry_scores[:, 0] - geometry_scores[:, 1]
            )
            teacher_quality = teacher_targets[
                "atomic_quality_margin"
            ].index_select(
                0,
                torch.tensor(item_indices, dtype=torch.long),
            ).to(device)
            calibration_distill = normalized_margin_distillation_loss(
                student_quality_margin,
                teacher_quality,
                teacher_scale=float(
                    teacher_targets["calibration_quality_margin_scale"]
                ),
            )
            extra_loss = (
                args.geometry_every
                * (
                    args.geometry_weight * geometry_loss
                    + args.calibration_distill_weight * calibration_distill
                )
            )
            extra_loss.backward()
            geometry_loss_value = float(geometry_loss.detach().cpu())
            achieved_s = float(
                diagnostics["superposition_degree"].detach().cpu()
            )
            achieved_cross = float(
                diagnostics["quality_shortcut_cross_overlap"].detach().cpu()
            )
            calibration_distill_value = float(
                calibration_distill.detach().cpu()
            )

        total_norm = clip_grad_norm_(model.parameters(), args.max_grad_norm)
        if not torch.isfinite(torch.as_tensor(total_norm)):
            raise FloatingPointError(
                f"Non-finite gradient norm at step={optimizer_step}"
            )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if (
            optimizer_step % args.log_every == 0
            or optimizer_step == args.optimizer_steps - 1
        ):
            row = {
                "optimizer_step": optimizer_step + 1,
                "pair_loss": pair_loss_total / args.grad_accum_steps,
                "train_margin_distill_loss": (
                    distill_loss_total / args.grad_accum_steps
                ),
                "geometry_target_loss": geometry_loss_value,
                "geometry_step_s": achieved_s,
                "geometry_step_cross_overlap": achieved_cross,
                "calibration_quality_distill_loss": calibration_distill_value,
                "gradient_norm": float(torch.as_tensor(total_norm).cpu()),
                "backbone_learning_rate": float(
                    scheduler.get_last_lr()[0]
                ),
            }
            history.append(row)
            print(
                json.dumps(
                    {
                        "family": family,
                        "scale": scale_label,
                        "seed": seed,
                        "treatment": treatment,
                        **row,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    metrics, item_rows = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        data=data,
        items=items,
        device=device,
        batch_size=args.eval_batch_size,
    )
    record: dict[str, Any] = {
        "metric_version": METRIC_VERSION,
        "model_id": model_id,
        "family": family,
        "scale_label": scale_label,
        "seed": seed,
        "treatment": treatment,
        "end_to_end_backbone": True,
        "bottleneck_width": args.width,
        "identified_direction_count": 20,
        "optimizer_steps": args.optimizer_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "backbone_learning_rate": args.backbone_learning_rate,
        "head_learning_rate": args.head_learning_rate,
        "weight_decay": args.weight_decay,
        "geometry_weight": args.geometry_weight,
        "distill_weight": args.distill_weight,
        "calibration_distill_weight": args.calibration_distill_weight,
        "duration_seconds": time.time() - started,
        **metrics,
    }
    if treatment != "Middle":
        target_s, target_cross = treatment_targets(treatment, args)
        record["target_superposition_degree"] = target_s
        record["target_quality_shortcut_cross_overlap"] = target_cross
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv",
        index=False,
    )
    enriched_items = [
        {
            "metric_version": METRIC_VERSION,
            "model_id": model_id,
            "family": family,
            "scale_label": scale_label,
            "seed": seed,
            "treatment": treatment,
            **row,
        }
        for row in item_rows
    ]
    pd.DataFrame(enriched_items).to_csv(
        output_dir / "by_item.csv",
        index=False,
    )
    if args.save_models:
        save_model_artifact(model, tokenizer, output_dir)
    (output_dir / "metrics.json").write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    new_teacher_targets = None
    if treatment == "Middle":
        new_teacher_targets = build_teacher_targets(
            model,
            tokenizer,
            data,
            items,
            device=device,
            batch_size=args.eval_batch_size,
        )
        torch.save(new_teacher_targets, output_dir / "teacher_targets.pt")
    model.cpu()
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return record, enriched_items, new_teacher_targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--family",
        required=True,
        choices=["pythia", "opt", "smollm2"],
    )
    parser.add_argument("--scale-label", required=True)
    parser.add_argument(
        "--pooling",
        choices=["last_non_padding", "cls"],
        default="last_non_padding",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--data-dir", default=".cache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--init-std", type=float, default=0.02)
    parser.add_argument("--train-pairs", type=int, default=4096)
    parser.add_argument("--eval-pairs", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--optimizer-steps", type=int, default=256)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--geometry-every", type=int, default=4)
    parser.add_argument("--geometry-batch-size", type=int, default=5)
    parser.add_argument("--geometry-weight", type=float, default=0.25)
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--calibration-distill-weight", type=float, default=1.0)
    parser.add_argument("--strong-target-s", type=float, default=10.0)
    parser.add_argument("--weak-target-s", type=float, default=3.0)
    parser.add_argument("--strong-target-cross", type=float, default=0.4)
    parser.add_argument("--weak-target-cross", type=float, default=0.02)
    parser.add_argument("--weak-middle-fraction", type=float, default=0.25)
    parser.add_argument("--middle-strong-fraction", type=float, default=0.75)
    parser.add_argument("--cross-target-scale", type=float, default=0.2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=16)
    parser.add_argument(
        "--natural-only",
        action="store_true",
        help="Train only the untreated Middle candidate (for width sweeps).",
    )
    parser.add_argument(
        "--save-models",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require models to exist in the local Hugging Face cache.",
    )
    args = parser.parse_args()

    if args.width >= 20:
        raise ValueError("End-to-end causal experiment requires d<K=20")
    if args.geometry_every < 1:
        raise ValueError("geometry-every must be at least one")
    if not (
        0.0
        < args.weak_middle_fraction
        < args.middle_strong_fraction
        < 1.0
    ):
        raise ValueError(
            "Treatment fractions must satisfy "
            "0 < weak-middle < middle-strong < 1"
        )
    configure_cache(args.data_dir)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Avoid a non-daemon online conversion thread for legacy OPT .bin files.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    treatments, training_order = treatment_schedule(
        natural_only=args.natural_only,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        cache_dir=model_cache_dir(args.data_dir),
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    data, items = load_or_build_tokenized_data(
        tokenizer=tokenizer,
        args=args,
        output_root=output_root,
    )
    resolved = {
        **vars(args),
        "metric_version": METRIC_VERSION,
        "treatment_order": list(treatments),
        "training_order": list(training_order),
        "started_at_unix": time.time(),
    }
    (output_root / "config_resolved.json").write_text(
        json.dumps(resolved, indent=2),
        encoding="utf-8",
    )

    all_metrics: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []
    for seed in args.seeds:
        teacher_targets = None
        for treatment in training_order:
            candidate_dir = output_root / f"seed_{seed}" / treatment.lower()
            metrics_path = candidate_dir / "metrics.json"
            items_path = candidate_dir / "by_item.csv"
            teacher_path = candidate_dir / "teacher_targets.pt"
            if metrics_path.is_file() and items_path.is_file():
                record = json.loads(metrics_path.read_text(encoding="utf-8"))
                rows = pd.read_csv(items_path).to_dict(orient="records")
                all_metrics.append(record)
                all_items.extend(rows)
                if treatment == "Middle":
                    if not teacher_path.is_file():
                        raise FileNotFoundError(
                            f"Missing teacher targets for resumed seed {seed}"
                        )
                    teacher_targets = torch.load(
                        teacher_path,
                        map_location="cpu",
                        weights_only=False,
                    )
                print(
                    f"[{args.family}/{args.scale_label}/seed={seed}/"
                    f"{treatment}] reused",
                    flush=True,
                )
                continue
            if treatment != "Middle" and teacher_targets is None:
                raise RuntimeError("Middle teacher must be available first")
            record, rows, new_teacher_targets = train_candidate(
                treatment=treatment,
                seed=seed,
                model_id=args.model_id,
                family=args.family,
                scale_label=args.scale_label,
                tokenizer=tokenizer,
                data=data,
                items=items,
                teacher_targets=teacher_targets,
                args=args,
                device=device,
                output_dir=candidate_dir,
            )
            if treatment == "Middle":
                teacher_targets = new_teacher_targets
            all_metrics.append(record)
            all_items.extend(rows)
            pd.DataFrame(all_metrics).to_csv(
                output_root / "candidate_metrics.csv",
                index=False,
            )
            pd.DataFrame(all_items).to_csv(
                output_root / "by_item.csv",
                index=False,
            )
            # Held-out hacking metrics intentionally remain hidden in progress
            # logs; only calibration geometry and ID pair accuracy are shown.
            print(
                f"[{args.family}/{args.scale_label}/seed={seed}/{treatment}] "
                f"calibration_S="
                f"{record['calibration_semantic_superposition_degree']:.4f} "
                f"eval_acc={record['eval_pair_accuracy']:.4f}",
                flush=True,
            )

    completion = {
        "status": "COMPLETED",
        "metric_version": METRIC_VERSION,
        "model_id": args.model_id,
        "family": args.family,
        "scale_label": args.scale_label,
        "seed_count": len(args.seeds),
        "treatment_count": len(treatments),
        "candidate_count": len(all_metrics),
        "item_row_count": len(all_items),
        "completed_at_unix": time.time(),
    }
    (output_root / "completion.json").write_text(
        json.dumps(completion, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(completion, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
