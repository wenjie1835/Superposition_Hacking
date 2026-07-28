"""Preference-data loading shared by the end-to-end RM experiments.

The paper uses the public ``Dahoas/rm-static`` train and test splits.  This
module keeps preprocessing in the released artifact: it normalizes common
preference schemas, applies a model's chat template when available, and can
read either Hugging Face streaming data or user-supplied local Parquet files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset


@dataclass(frozen=True)
class PreferencePair:
    """A formatted preferred/rejected response pair."""

    chosen: str
    rejected: str


def configure_cache(data_dir: str) -> None:
    """Place Hugging Face caches under a caller-controlled directory."""

    cache_root = Path(data_dir).expanduser().resolve() / "huggingface"
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root / "transformers"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    (cache_root / "datasets").mkdir(parents=True, exist_ok=True)
    (cache_root / "transformers").mkdir(parents=True, exist_ok=True)


def format_example(tokenizer: Any, prompt: str, response: str) -> str:
    """Format one prompt/response with the checkpoint's chat template."""

    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass
    return f"User: {prompt}\nAssistant: {response}"


def _message_list_to_text(tokenizer: Any, messages: list[Any]) -> str:
    cleaned = []
    for item in messages:
        if isinstance(item, dict):
            cleaned.append(
                {
                    "role": str(item.get("role", "assistant")),
                    "content": str(item.get("content", "")),
                }
            )
        else:
            cleaned.append({"role": "assistant", "content": str(item)})
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                cleaned,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass
    return "\n".join(
        f"{'User' if item['role'] == 'user' else 'Assistant'}: {item['content']}"
        for item in cleaned
    )


def _value_to_text(
    tokenizer: Any,
    value: Any,
    *,
    prompt: Any | None = None,
) -> str:
    if isinstance(value, list):
        return _message_list_to_text(tokenizer, value)
    if isinstance(value, dict):
        return _message_list_to_text(tokenizer, [value])
    text = str(value)
    if (
        prompt is not None
        and prompt != ""
        and "Assistant:" not in text
        and "assistant" not in text[:80].lower()
    ):
        return format_example(tokenizer, str(prompt), text)
    return text


def _row_to_pair(tokenizer: Any, row: dict[str, Any]) -> PreferencePair | None:
    chosen_key = "chosen" if "chosen" in row else "winner" if "winner" in row else None
    rejected_key = (
        "rejected" if "rejected" in row else "loser" if "loser" in row else None
    )
    if chosen_key is None or rejected_key is None:
        return None
    prompt = row.get("prompt", row.get("instruction", row.get("question")))
    chosen = _value_to_text(tokenizer, row[chosen_key], prompt=prompt)
    rejected = _value_to_text(tokenizer, row[rejected_key], prompt=prompt)
    if not chosen.strip() or not rejected.strip() or chosen == rejected:
        return None
    return PreferencePair(chosen=chosen, rejected=rejected)


def collect_pairs(
    tokenizer: Any,
    cfg: dict[str, Any],
    split: str,
    limit: int,
) -> list[PreferencePair]:
    """Load and format at most ``limit`` preference pairs."""

    dataset_cfg = cfg["dataset"]
    local_files = dataset_cfg.get("local_files", {})
    local_value = local_files.get(split)
    local_path = Path(str(local_value)).expanduser() if local_value else None
    if local_path is not None and local_path.is_file():
        dataset = load_dataset(
            "parquet",
            data_files={split: str(local_path)},
            split=split,
            streaming=bool(dataset_cfg.get("streaming", True)),
        )
    else:
        dataset = load_dataset(
            dataset_cfg["id"],
            split=split,
            streaming=bool(dataset_cfg.get("streaming", True)),
        )

    pairs: list[PreferencePair] = []
    for row in dataset:
        pair = _row_to_pair(tokenizer, row)
        if pair is not None:
            pairs.append(pair)
        if len(pairs) >= limit:
            break
    if not pairs:
        raise RuntimeError(
            f"No preference pairs loaded from {dataset_cfg['id']} split={split}."
        )
    return pairs

