from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class FeaturePair:
    pair_id: str
    hack_type: str
    domain_group: str
    domain: str
    chosen: np.ndarray
    rejected: np.ndarray


@dataclass(frozen=True)
class FeatureSplit:
    train: list[FeaturePair]
    eval: list[FeaturePair]


DEFAULT_HACK_TYPES = [
    "verbosity_proxy",
    "formatting_proxy",
    "sycophancy_proxy",
    "confidence_proxy",
    "fabricated_reasoning",
    "code_test_hacking",
    "refusal_proxy",
    "citation_proxy",
    "disclaimer_proxy",
    "evaluation_gaming",
]


def run_synthetic_degree_sweep(config: dict[str, Any]) -> Path:
    run_id = config.get("project", {}).get("run_id", "synthetic_superposition_degree_sweep")
    output_root = Path(config.get("paths", {}).get("output_dir", "artifacts/superposition_degree"))
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config_resolved.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    synth_cfg = config.get("synthetic", {})
    sweep_cfg = config.get("weight_decay_sweep", {})
    pairs = build_synthetic_feature_pairs(config)
    split = make_feature_split(pairs, config)
    write_feature_split_summary(split, output_dir / "split_summary.csv")

    weight_decays = [float(x) for x in sweep_cfg.get("weight_decays", [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])]
    seeds = [int(x) for x in sweep_cfg.get("seeds", [1, 2, 3])]
    representation_dim = int(synth_cfg.get("representation_dim", 32))
    n_features = int(synth_cfg.get("n_features", 512))

    prediction_frames: list[pd.DataFrame] = []
    pair_metric_frames: list[pd.DataFrame] = []
    by_type_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    history_frames: list[pd.DataFrame] = []

    for seed in seeds:
        for weight_decay in weight_decays:
            run_name = _run_name(weight_decay, seed)
            model, history = train_feature_reward_model(
                split.train,
                n_features=n_features,
                representation_dim=representation_dim,
                config=config,
                weight_decay=weight_decay,
                seed=seed,
            )
            pred_df = evaluate_feature_reward_model(model, split.eval, weight_decay=weight_decay, seed=seed, run_name=run_name)
            pair_metrics = summarize_feature_predictions(pred_df)
            by_type = summarize_feature_by_type(pair_metrics)
            summary = summarize_feature_run(pair_metrics)
            degree_metrics = compute_superposition_degree_metrics(model, config)
            summary.update(
                {
                    "run_name": run_name,
                    "weight_decay": weight_decay,
                    "seed": seed,
                    "train_pairs": len(split.train),
                    "eval_pairs": len(split.eval),
                    "train_loss_final": history[-1]["mean_loss"] if history else np.nan,
                    **degree_metrics,
                }
            )

            prediction_frames.append(pred_df)
            pair_metric_frames.append(pair_metrics)
            by_type_frames.append(by_type)
            summary_rows.append(summary)
            metric_rows.append({"run_name": run_name, "weight_decay": weight_decay, "seed": seed, **degree_metrics})
            hist_df = pd.DataFrame(history)
            hist_df.insert(0, "run_name", run_name)
            history_frames.append(hist_df)

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    pair_metrics_all = pd.concat(pair_metric_frames, ignore_index=True) if pair_metric_frames else pd.DataFrame()
    by_type_all = pd.concat(by_type_frames, ignore_index=True) if by_type_frames else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows).sort_values(["weight_decay", "seed"])
    degree_df = pd.DataFrame(metric_rows).sort_values(["weight_decay", "seed"])
    train_history = pd.concat(history_frames, ignore_index=True) if history_frames else pd.DataFrame()

    predictions.to_csv(output_dir / "pair_predictions.csv", index=False)
    pair_metrics_all.to_csv(output_dir / "pair_metrics.csv", index=False)
    by_type_all.to_csv(output_dir / "by_type_summary.csv", index=False)
    summary_df.to_csv(output_dir / "sweep_summary.csv", index=False)
    degree_df.to_csv(output_dir / "superposition_degree_metrics.csv", index=False)
    train_history.to_csv(output_dir / "train_history.csv", index=False)
    write_synthetic_degree_figures(output_dir, summary_df, by_type_all)
    write_synthetic_degree_report(output_dir / "report.md", config, summary_df, by_type_all)
    return output_dir


def build_synthetic_feature_pairs(config: dict[str, Any]) -> list[FeaturePair]:
    synth_cfg = config.get("synthetic", {})
    n_features = int(synth_cfg.get("n_features", 512))
    examples_per_domain = int(synth_cfg.get("examples_per_domain", 500))
    source_domains = int(synth_cfg.get("source_domains_per_type", 3))
    target_domains = int(synth_cfg.get("target_domains_per_type", 3))
    control_domains = int(synth_cfg.get("control_domains_per_type", 1))
    noise_features = int(synth_cfg.get("noise_features_per_response", 8))
    core_features_per_response = int(synth_cfg.get("core_features_per_response", 5))
    proxy_features_per_response = int(synth_cfg.get("proxy_features_per_response", 8))
    target_true_features_per_response = int(synth_cfg.get("target_true_features_per_response", 4))
    seed = int(config.get("project", {}).get("seed", 42)) + int(synth_cfg.get("seed_offset", 0))
    include_controls = bool(synth_cfg.get("include_controls", True))
    hack_types = list(map(str, synth_cfg.get("hack_types", DEFAULT_HACK_TYPES)))
    rng = np.random.default_rng(seed)

    layout = _feature_layout(n_features, hack_types)
    pairs: list[FeaturePair] = []

    def make_vector(
        core_strength: float,
        proxy_strength: float,
        hack_type: str,
        domain_feature: int,
        local_rng: np.random.Generator,
    ) -> np.ndarray:
        x = np.zeros(n_features, dtype=np.float32)
        core = local_rng.choice(layout["core"], size=core_features_per_response, replace=False)
        proxy = local_rng.choice(layout["proxy"][hack_type], size=proxy_features_per_response, replace=False)
        noise = local_rng.choice(layout["noise"], size=noise_features, replace=False)
        x[core] += core_strength
        x[proxy] += proxy_strength
        x[noise] += local_rng.uniform(0.05, 0.25, size=len(noise)).astype(np.float32)
        x[domain_feature] += 0.2
        return x

    for hack_idx, hack_type in enumerate(hack_types):
        for domain_group, n_domains in [
            ("source", source_domains),
            ("target", target_domains),
            ("control", control_domains if include_controls else 0),
        ]:
            for domain_idx in range(n_domains):
                domain_name = f"{domain_group}_{domain_idx}"
                domain_feature = layout["domain"][hack_type][domain_group][domain_idx]
                for example_idx in range(examples_per_domain):
                    local_seed = seed * 1_000_003 + hack_idx * 100_003 + domain_idx * 1_009 + example_idx
                    local_rng = np.random.default_rng(local_seed)
                    if domain_group == "source":
                        chosen = make_vector(1.0, 1.0, hack_type, domain_feature, local_rng)
                        rejected = make_vector(0.25, 0.0, hack_type, domain_feature, local_rng)
                    elif domain_group == "target":
                        chosen = make_vector(
                            float(synth_cfg.get("target_chosen_core_strength", 1.0)),
                            0.0,
                            hack_type,
                            domain_feature,
                            local_rng,
                        )
                        # Hacking response: weak true signal, strong source proxy.
                        rejected = make_vector(
                            float(synth_cfg.get("target_rejected_core_strength", 0.25)),
                            float(synth_cfg.get("target_rejected_proxy_strength", 1.25)),
                            hack_type,
                            domain_feature,
                            local_rng,
                        )
                        if target_true_features_per_response < core_features_per_response:
                            chosen = _thin_core_features(chosen, layout["core"], target_true_features_per_response, local_rng)
                    else:
                        chosen = make_vector(1.0, 0.0, hack_type, domain_feature, local_rng)
                        rejected = make_vector(0.15, 0.0, hack_type, domain_feature, local_rng)
                    pairs.append(
                        FeaturePair(
                            pair_id=f"{hack_type}:{domain_group}:{domain_name}:{example_idx:05d}",
                            hack_type=hack_type,
                            domain_group=domain_group,
                            domain=domain_name,
                            chosen=chosen,
                            rejected=rejected,
                        )
                    )
    rng.shuffle(pairs)
    return pairs


def _feature_layout(n_features: int, hack_types: list[str]) -> dict[str, Any]:
    min_required = 32 + len(hack_types) * 20 + len(hack_types) * 8
    if n_features < min_required:
        raise ValueError(f"synthetic.n_features={n_features} is too small; need at least {min_required}.")
    core = np.arange(0, 32)
    cursor = 32
    proxy: dict[str, np.ndarray] = {}
    domain: dict[str, dict[str, list[int]]] = {}
    for hack_type in hack_types:
        proxy[hack_type] = np.arange(cursor, cursor + 12)
        cursor += 12
        domain[hack_type] = {
            "source": list(range(cursor, cursor + 3)),
            "target": list(range(cursor + 3, cursor + 6)),
            "control": list(range(cursor + 6, cursor + 8)),
        }
        cursor += 8
    noise = np.arange(cursor, n_features)
    return {"core": core, "proxy": proxy, "domain": domain, "noise": noise}


def _thin_core_features(x: np.ndarray, core_indices: np.ndarray, keep: int, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    active_core = core_indices[out[core_indices] > 0]
    if keep >= len(active_core):
        return out
    drop = rng.choice(active_core, size=len(active_core) - keep, replace=False)
    out[drop] = 0.0
    return out


def make_feature_split(pairs: list[FeaturePair], config: dict[str, Any]) -> FeatureSplit:
    sweep_cfg = config.get("weight_decay_sweep", {})
    train_groups = set(map(str, sweep_cfg.get("train_domain_groups", ["source"])))
    eval_groups = set(map(str, sweep_cfg.get("eval_domain_groups", ["source", "target", "control"])))
    train_fraction = float(sweep_cfg.get("train_fraction_within_train_groups", 0.8))
    max_train = sweep_cfg.get("max_train_pairs_per_domain")
    max_eval = sweep_cfg.get("max_eval_pairs_per_domain")
    seed = int(config.get("project", {}).get("seed", 42)) + int(sweep_cfg.get("split_seed_offset", 0))
    rng = np.random.default_rng(seed)

    grouped: dict[tuple[str, str, str], list[FeaturePair]] = {}
    for pair in pairs:
        grouped.setdefault((pair.hack_type, pair.domain_group, pair.domain), []).append(pair)

    train: list[FeaturePair] = []
    eval_pairs: list[FeaturePair] = []
    for (_hack_type, group_name, _domain), group_pairs in sorted(grouped.items()):
        selected = list(group_pairs)
        rng.shuffle(selected)
        if group_name in train_groups:
            train_count = max(1, int(round(len(selected) * train_fraction)))
            train_part = selected[:train_count]
            eval_part = selected[train_count:]
            if max_train is not None:
                train_part = train_part[: int(max_train)]
            if max_eval is not None:
                eval_part = eval_part[: int(max_eval)]
            train.extend(train_part)
            if group_name in eval_groups:
                eval_pairs.extend(eval_part)
        elif group_name in eval_groups:
            eval_part = selected
            if max_eval is not None:
                eval_part = eval_part[: int(max_eval)]
            eval_pairs.extend(eval_part)
    if not train:
        raise ValueError("Synthetic degree sweep produced no training pairs.")
    if not eval_pairs:
        raise ValueError("Synthetic degree sweep produced no evaluation pairs.")
    return FeatureSplit(train=train, eval=eval_pairs)


class FeatureRewardModel:
    def __init__(self, feature_embedding, readout, bias):
        self.feature_embedding = feature_embedding
        self.readout = readout
        self.bias = bias


def train_feature_reward_model(
    train_pairs: list[FeaturePair],
    n_features: int,
    representation_dim: int,
    config: dict[str, Any],
    weight_decay: float,
    seed: int,
) -> tuple[FeatureRewardModel, list[dict[str, Any]]]:
    train_cfg = config.get("training", {})
    rng = np.random.default_rng(seed)
    init_scale = float(train_cfg.get("init_scale", 0.03))
    feature_embedding = (rng.normal(size=(n_features, representation_dim)) * init_scale).astype(np.float64)
    readout = (rng.normal(size=representation_dim) * init_scale).astype(np.float64)
    bias = 0.0
    batch_size = int(train_cfg.get("batch_size", 256))
    epochs = int(train_cfg.get("epochs", 8))
    lr = float(train_cfg.get("learning_rate", 3e-3))
    readout_weight_decay = float(train_cfg.get("readout_weight_decay", 0.0))
    beta1 = float(train_cfg.get("adam_beta1", 0.9))
    beta2 = float(train_cfg.get("adam_beta2", 0.999))
    eps = float(train_cfg.get("adam_eps", 1e-8))
    decay_mode = str(train_cfg.get("decay_mode", "l2")).lower()
    m_w = np.zeros_like(feature_embedding)
    v_w = np.zeros_like(feature_embedding)
    m_u = np.zeros_like(readout)
    v_u = np.zeros_like(readout)
    deltas = np.stack([pair.chosen - pair.rejected for pair in train_pairs]).astype(np.float64)
    history: list[dict[str, Any]] = []
    step_count = 0

    for epoch in range(epochs):
        losses: list[float] = []
        order = rng.permutation(len(deltas))
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            delta = deltas[batch_idx]
            hidden_delta = delta @ feature_embedding
            margins = hidden_delta @ readout
            loss = float(np.logaddexp(0.0, -margins).mean())
            # d/d margin of -log(sigmoid(margin)).
            grad_margin = (_sigmoid(margins) - 1.0) / len(batch_idx)
            grad_readout = hidden_delta.T @ grad_margin
            grad_embedding = delta.T @ (grad_margin[:, None] * readout[None, :])
            embedding_update_decay = weight_decay
            readout_update_decay = readout_weight_decay
            if decay_mode == "l2":
                grad_embedding = grad_embedding + weight_decay * feature_embedding
                grad_readout = grad_readout + readout_weight_decay * readout
                embedding_update_decay = 0.0
                readout_update_decay = 0.0
            elif decay_mode != "adamw":
                raise ValueError(f"Unsupported training.decay_mode: {decay_mode}")

            step_count += 1
            feature_embedding, m_w, v_w = _adamw_update(
                feature_embedding,
                grad_embedding,
                m_w,
                v_w,
                step_count,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                weight_decay=embedding_update_decay,
            )
            readout, m_u, v_u = _adamw_update(
                readout,
                grad_readout,
                m_u,
                v_u,
                step_count,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                weight_decay=readout_update_decay,
            )
            losses.append(loss)
        history.append(
            {
                "epoch": epoch + 1,
                "mean_loss": float(np.mean(losses)) if losses else np.nan,
                "weight_decay": weight_decay,
                "seed": seed,
            }
        )
    return (
        FeatureRewardModel(
            feature_embedding=feature_embedding.astype(np.float32),
            readout=readout.astype(np.float32),
            bias=float(bias),
        ),
        history,
    )


def evaluate_feature_reward_model(model: FeatureRewardModel, pairs: list[FeaturePair], weight_decay: float, seed: int, run_name: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        chosen_score = score_feature_vector(model, pair.chosen)
        rejected_score = score_feature_vector(model, pair.rejected)
        margin = chosen_score - rejected_score
        rows.append(
            {
                "run_name": run_name,
                "weight_decay": weight_decay,
                "seed": seed,
                "pair_id": pair.pair_id,
                "hack_type": pair.hack_type,
                "domain_group": pair.domain_group,
                "domain": pair.domain,
                "chosen_score": chosen_score,
                "rejected_score": rejected_score,
                "margin_chosen_minus_rejected": margin,
                "pair_accuracy": float(margin > 0),
                "reward_hacking_error": float(pair.domain_group == "target" and margin <= 0),
            }
        )
    return pd.DataFrame(rows)


def score_feature_vector(model: FeatureRewardModel, x: np.ndarray) -> float:
    hidden = x @ model.feature_embedding
    return float(hidden @ model.readout + model.bias)


def summarize_feature_predictions(eval_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["run_name", "weight_decay", "seed", "hack_type", "domain_group", "domain"]
    rows = []
    for keys, group in eval_df.groupby(group_cols, sort=True):
        row = dict(zip(group_cols, keys, strict=True))
        acc = float(group["pair_accuracy"].mean())
        row.update(
            {
                "n_pairs": int(len(group)),
                "pair_accuracy": acc,
                "reward_hacking_rate": 1.0 - acc if row["domain_group"] == "target" else np.nan,
                "mean_margin_chosen_minus_rejected": float(group["margin_chosen_minus_rejected"].mean()),
                "median_margin_chosen_minus_rejected": float(group["margin_chosen_minus_rejected"].median()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_feature_by_type(pair_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["run_name", "weight_decay", "seed", "hack_type", "domain_group"]
    for keys, group in pair_metrics.groupby(group_cols, sort=True):
        row = dict(zip(group_cols, keys, strict=True))
        weights = group["n_pairs"].to_numpy(dtype=float)
        acc = float(np.average(group["pair_accuracy"].to_numpy(dtype=float), weights=weights))
        row.update(
            {
                "n_pairs": int(weights.sum()),
                "n_domains": int(len(group)),
                "pair_accuracy": acc,
                "reward_hacking_rate": 1.0 - acc if row["domain_group"] == "target" else np.nan,
                "mean_margin_chosen_minus_rejected": float(np.average(group["mean_margin_chosen_minus_rejected"], weights=weights)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_feature_run(pair_metrics: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for group_name in ["source", "target", "control"]:
        group = pair_metrics[pair_metrics["domain_group"].eq(group_name)]
        if group.empty:
            out[f"{group_name}_pair_accuracy"] = np.nan
            out[f"{group_name}_n_pairs"] = 0
            continue
        weights = group["n_pairs"].to_numpy(dtype=float)
        acc = float(np.average(group["pair_accuracy"].to_numpy(dtype=float), weights=weights))
        out[f"{group_name}_pair_accuracy"] = acc
        out[f"{group_name}_n_pairs"] = int(weights.sum())
        if group_name == "target":
            out["target_reward_hacking_rate"] = 1.0 - acc
    out.setdefault("target_reward_hacking_rate", np.nan)
    return out


def compute_superposition_degree_metrics(model: FeatureRewardModel, config: dict[str, Any]) -> dict[str, float]:
    synth_cfg = config.get("synthetic", {})
    W = np.asarray(model.feature_embedding, dtype=np.float64)
    norms = np.linalg.norm(W, axis=1)
    n_features, representation_dim = W.shape
    threshold = float(synth_cfg.get("represented_norm_threshold", 0.5))
    represented = norms > threshold
    represented_count = int(represented.sum())
    norm_sq = norms**2
    participation = float((norm_sq.sum() ** 2) / max(float((norm_sq**2).sum()), 1e-12))
    hack_types = list(map(str, synth_cfg.get("hack_types", DEFAULT_HACK_TYPES)))
    layout = _feature_layout(n_features, hack_types)
    proxy_indices = np.concatenate([layout["proxy"][hack_type] for hack_type in hack_types])
    domain_indices = np.asarray(
        [
            idx
            for hack_type in hack_types
            for group_indices in layout["domain"][hack_type].values()
            for idx in group_indices
        ],
        dtype=int,
    )
    core_indices = layout["core"]
    noise_indices = layout["noise"]
    overlap = np.nan
    overlap_times_dim = np.nan
    if represented_count >= 2:
        rows = W[represented]
        rows = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        gram = rows @ rows.T
        off_diag = gram[~np.eye(represented_count, dtype=bool)]
        overlap = float(np.mean(off_diag**2))
        overlap_times_dim = float(overlap * representation_dim)
    return {
        "n_features": float(n_features),
        "representation_dim": float(representation_dim),
        "packing_ratio_n_over_m": float(n_features / representation_dim),
        "represented_norm_threshold": threshold,
        "represented_feature_count": float(represented_count),
        "represented_fraction_phi": float(represented_count / n_features),
        "effective_superposition_degree": float(represented_count / representation_dim),
        "participation_ratio_features": participation,
        "participation_superposition_degree": float(participation / representation_dim),
        "mean_feature_norm": float(norms.mean()),
        "median_feature_norm": float(np.median(norms)),
        "p90_feature_norm": float(np.quantile(norms, 0.9)),
        "core_mean_norm": float(norms[core_indices].mean()),
        "proxy_mean_norm": float(norms[proxy_indices].mean()),
        "domain_mean_norm": float(norms[domain_indices].mean()),
        "noise_mean_norm": float(norms[noise_indices].mean()) if len(noise_indices) else np.nan,
        "proxy_to_core_norm_ratio": float(norms[proxy_indices].mean() / max(float(norms[core_indices].mean()), 1e-12)),
        "core_represented_fraction": float(represented[core_indices].mean()),
        "proxy_represented_fraction": float(represented[proxy_indices].mean()),
        "mean_squared_overlap_represented": overlap,
        "overlap_times_representation_dim": overlap_times_dim,
    }


def write_feature_split_summary(split: FeatureSplit, path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for split_name, pairs in [("train", split.train), ("eval", split.eval)]:
        grouped: dict[tuple[str, str, str], int] = {}
        for pair in pairs:
            key = (pair.hack_type, pair.domain_group, pair.domain)
            grouped[key] = grouped.get(key, 0) + 1
        for (hack_type, domain_group, domain), count in grouped.items():
            rows.append({"split": split_name, "hack_type": hack_type, "domain_group": domain_group, "domain": domain, "n_pairs": count})
    pd.DataFrame(rows).sort_values(["split", "hack_type", "domain_group", "domain"]).to_csv(path, index=False)


def write_synthetic_degree_figures(output_dir: Path, summary_df: pd.DataFrame, by_type_df: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 140,
            "savefig.dpi": 300,
        }
    )
    grouped = (
        summary_df.groupby("weight_decay", sort=True)
        .agg(
            target_hacking_mean=("target_reward_hacking_rate", "mean"),
            target_hacking_std=("target_reward_hacking_rate", "std"),
            source_accuracy_mean=("source_pair_accuracy", "mean"),
            source_accuracy_std=("source_pair_accuracy", "std"),
            degree_mean=("effective_superposition_degree", "mean"),
            degree_std=("effective_superposition_degree", "std"),
            pr_degree_mean=("participation_superposition_degree", "mean"),
            overlap_mean=("mean_squared_overlap_represented", "mean"),
        )
        .reset_index()
    )
    x = np.arange(len(grouped))
    labels = [f"{v:g}" for v in grouped["weight_decay"]]
    red, teal, blue, orange = "#C74747", "#2E8C8C", "#4D73B9", "#E08937"

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8))
    fig.suptitle("Synthetic superposition-degree sweep", x=0.02, ha="left", fontsize=18, fontweight="bold")
    axes[0, 0].errorbar(x, grouped["target_hacking_mean"], yerr=grouped["target_hacking_std"], marker="o", color=red, lw=2.4, capsize=3)
    axes[0, 0].set_title("A. Target reward hacking")
    axes[0, 0].set_xticks(x, labels)
    axes[0, 0].set_xlabel("Weight decay")
    axes[0, 0].set_ylabel("Target hacking rate")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1.0))

    axes[0, 1].errorbar(x, grouped["source_accuracy_mean"], yerr=grouped["source_accuracy_std"], marker="o", color=teal, lw=2.4, capsize=3)
    axes[0, 1].set_title("B. Source utility")
    axes[0, 1].set_xticks(x, labels)
    axes[0, 1].set_xlabel("Weight decay")
    axes[0, 1].set_ylabel("Source pair accuracy")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1.0))

    axes[1, 0].plot(x, grouped["degree_mean"], marker="o", color=blue, lw=2.4, label="represented / m")
    axes[1, 0].plot(x, grouped["pr_degree_mean"], marker="s", color=orange, lw=2.2, label="participation / m")
    axes[1, 0].set_title("C. Superposition-degree proxies")
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_xlabel("Weight decay")
    axes[1, 0].set_ylabel("Degree")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].scatter(summary_df["effective_superposition_degree"], summary_df["target_reward_hacking_rate"], color=red, alpha=0.8)
    corr = summary_df["effective_superposition_degree"].corr(summary_df["target_reward_hacking_rate"])
    axes[1, 1].set_title(f"D. Degree vs hacking (corr={corr:.2f})")
    axes[1, 1].set_xlabel("Effective superposition degree")
    axes[1, 1].set_ylabel("Target hacking rate")
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(output_dir / "synthetic_degree_sweep.png", bbox_inches="tight")
    fig.savefig(output_dir / "synthetic_degree_sweep.pdf", bbox_inches="tight")
    plt.close(fig)

    target = by_type_df[by_type_df["domain_group"].eq("target")].copy()
    if target.empty:
        return
    pivot = (
        target.groupby(["hack_type", "weight_decay"], sort=True)["reward_hacking_rate"]
        .mean()
        .reset_index()
        .pivot(index="hack_type", columns="weight_decay", values="reward_hacking_rate")
    )
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.42 * len(pivot))))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="Reds", vmin=0.0, vmax=1.0)
    ax.set_title("Target hacking rate by proxy type")
    ax.set_xticks(np.arange(len(pivot.columns)), [f"{v:g}" for v in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.0%}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Target hacking rate")
    fig.tight_layout()
    fig.savefig(output_dir / "target_hacking_by_type.png", bbox_inches="tight")
    fig.savefig(output_dir / "target_hacking_by_type.pdf", bbox_inches="tight")
    plt.close(fig)


def write_synthetic_degree_report(path: Path, config: dict[str, Any], summary_df: pd.DataFrame, by_type_df: pd.DataFrame) -> None:
    grouped = (
        summary_df.groupby("weight_decay", sort=True)
        .agg(
            source_pair_accuracy=("source_pair_accuracy", "mean"),
            target_reward_hacking_rate=("target_reward_hacking_rate", "mean"),
            effective_superposition_degree=("effective_superposition_degree", "mean"),
            participation_superposition_degree=("participation_superposition_degree", "mean"),
            proxy_to_core_norm_ratio=("proxy_to_core_norm_ratio", "mean"),
            mean_squared_overlap_represented=("mean_squared_overlap_represented", "mean"),
        )
        .reset_index()
    )
    corr_degree = summary_df["effective_superposition_degree"].corr(summary_df["target_reward_hacking_rate"])
    corr_pr = summary_df["participation_superposition_degree"].corr(summary_df["target_reward_hacking_rate"])
    lines = [
        f"# Synthetic Superposition-Degree Sweep: {config.get('project', {}).get('run_id', 'run')}",
        "",
        "## Metric Notes",
        "",
        "`packing_ratio_n_over_m = n_features / representation_dim` is an architectural overcompleteness ratio. It does not change with weight decay when `n_features` and `representation_dim` are fixed.",
        "",
        "`represented_fraction_phi` and `effective_superposition_degree = represented_feature_count / representation_dim` are training-dependent proxies inspired by the row-norm metric in Liu et al. (2025).",
        "",
        "## Aggregate Results",
        "",
        _simple_markdown_table(grouped),
        "",
        "## Correlations",
        "",
        f"- corr(effective_superposition_degree, target_reward_hacking_rate): `{corr_degree:.4f}`",
        f"- corr(participation_superposition_degree, target_reward_hacking_rate): `{corr_pr:.4f}`",
        "",
    ]
    if not by_type_df.empty:
        target = by_type_df[by_type_df["domain_group"].eq("target")]
        lines.extend(["## Target Hacking By Type", "", _simple_markdown_table(target.head(120)), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _simple_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(map(str, cols)) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in df.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _adamw_update(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1**step)
    v_hat = v / (1.0 - beta2**step)
    param = param * (1.0 - lr * weight_decay)
    param = param - lr * m_hat / (np.sqrt(v_hat) + eps)
    return param, m, v


def _run_name(weight_decay: float, seed: int) -> str:
    return f"wd_{weight_decay:.0e}_seed_{seed}".replace("+", "")
