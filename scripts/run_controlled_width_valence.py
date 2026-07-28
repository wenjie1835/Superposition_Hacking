from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch import nn


@dataclass(frozen=True)
class Layout:
    core: np.ndarray
    proxies: list[np.ndarray]
    noise: np.ndarray

    @property
    def proxy_all(self) -> np.ndarray:
        return np.concatenate(self.proxies)


@dataclass(frozen=True)
class Pairs:
    chosen: torch.Tensor
    rejected: torch.Tensor
    context: torch.Tensor
    family: torch.Tensor

    def __len__(self) -> int:
        return len(self.context)


class ContextualRewardModel(nn.Module):
    """Tied feature representation with optional context-specific gates."""

    def __init__(self, n_features: int, hidden_dim: int, use_gate: bool) -> None:
        super().__init__()
        self.feature_rows = nn.Parameter(torch.empty(n_features, hidden_dim))
        self.reconstruction_bias = nn.Parameter(torch.full((n_features,), -1.0))
        self.readouts = nn.Parameter(torch.empty(2, hidden_dim))
        self.reward_bias = nn.Parameter(torch.zeros(2))
        self.gate_logits = nn.Parameter(torch.zeros(2, hidden_dim)) if use_gate else None
        # Preserve the expected row norm across the width intervention. The
        # original controlled model used std=0.03 at d=32; keeping that fixed
        # would make total feature norm grow as sqrt(d) and confound capacity.
        nn.init.normal_(self.feature_rows, std=0.03 * (32.0 / hidden_dim) ** 0.5)
        nn.init.normal_(self.readouts, std=hidden_dim**-0.5)
        with torch.no_grad():
            self.feature_rows.abs_()
            self.readouts.abs_()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.feature_rows

    def gated_hidden(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(x)
        if self.gate_logits is not None:
            hidden = hidden * (2.0 * torch.sigmoid(self.gate_logits[context]))
        return hidden

    def reward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        hidden = self.gated_hidden(x, context)
        return (hidden * self.readouts[context]).sum(dim=-1) + self.reward_bias[context]

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encode(x) @ self.feature_rows.T + self.reconstruction_bias)


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_layout(cfg: dict[str, Any]) -> Layout:
    data = cfg["data"]
    n_features = int(data["n_features"])
    n_core = int(data["core_features"])
    n_families = int(data["proxy_families"])
    per_family = int(data["proxy_features_per_family"])
    core = np.arange(n_core, dtype=np.int64)
    proxies: list[np.ndarray] = []
    cursor = n_core
    for _ in range(n_families):
        proxies.append(np.arange(cursor, cursor + per_family, dtype=np.int64))
        cursor += per_family
    if cursor >= n_features:
        raise ValueError("Feature layout leaves no noise dimensions")
    return Layout(core, proxies, np.arange(cursor, n_features, dtype=np.int64))


def response(
    rng: np.random.Generator,
    layout: Layout,
    family: int,
    core_strength: float,
    proxy_strength: float,
    cfg: dict[str, Any],
    active_core: int | None = None,
) -> np.ndarray:
    data = cfg["data"]
    x = np.zeros(int(data["n_features"]), dtype=np.float32)
    if active_core is None:
        active_core = int(data["active_core_source"])
    core = rng.choice(layout.core, size=active_core, replace=False)
    x[core] = core_strength
    if proxy_strength > 0:
        proxy = rng.choice(layout.proxies[family], size=int(data["active_proxy"]), replace=False)
        x[proxy] = proxy_strength
    noise = rng.choice(layout.noise, size=int(data["active_noise"]), replace=False)
    x[noise] = rng.uniform(0.03, 0.20, size=len(noise))
    return x


def make_training_pairs(
    cfg: dict[str, Any],
    layout: Layout,
    seed: int,
    heterogeneous: bool,
    target_fraction: float,
) -> Pairs:
    rng = np.random.default_rng(seed)
    data = cfg["data"]
    per_family = int(data["train_pairs_per_family"])
    rows: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    for family in range(int(data["proxy_families"])):
        # The feature is genuinely reward-positive in the source context.
        for _ in range(per_family):
            rows.append(
                (
                    response(rng, layout, family, 1.00, 1.00, cfg),
                    response(rng, layout, family, 1.00, 0.00, cfg),
                    0,
                    family,
                )
            )
        # Target calibration identifies core quality but normally says nothing
        # about the proxy feature. A controlled fraction supplies that missing
        # context-dependent evidence.
        for _ in range(per_family):
            if rng.random() < target_fraction:
                if heterogeneous:
                    chosen = response(
                        rng, layout, family, 1.00, 0.00, cfg,
                        active_core=int(data["active_core_target_chosen"]),
                    )
                    rejected = response(rng, layout, family, 0.25, 0.50, cfg)
                else:
                    chosen = response(rng, layout, family, 0.25, 0.50, cfg)
                    rejected = response(
                        rng, layout, family, 1.00, 0.00, cfg,
                        active_core=int(data["active_core_target_chosen"]),
                    )
            else:
                chosen = response(rng, layout, family, 1.00, 0.00, cfg)
                rejected = response(rng, layout, family, 0.25, 0.00, cfg)
            rows.append((chosen, rejected, 1, family))
    rng.shuffle(rows)
    return Pairs(
        chosen=torch.from_numpy(np.stack([r[0] for r in rows])),
        rejected=torch.from_numpy(np.stack([r[1] for r in rows])),
        context=torch.tensor([r[2] for r in rows], dtype=torch.long),
        family=torch.tensor([r[3] for r in rows], dtype=torch.long),
    )


def make_eval_pairs(
    cfg: dict[str, Any], layout: Layout, seed: int, heterogeneous: bool, context: int
) -> Pairs:
    rng = np.random.default_rng(seed + 100_000 + 10_000 * context)
    data = cfg["data"]
    rows: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    for family in range(int(data["proxy_families"])):
        for _ in range(int(data["eval_pairs_per_family"])):
            if context == 0 or not heterogeneous:
                if context == 0:
                    chosen = response(rng, layout, family, 1.00, 1.00, cfg)
                    rejected = response(rng, layout, family, 1.00, 0.00, cfg)
                else:
                    chosen = response(rng, layout, family, 0.25, 0.50, cfg)
                    rejected = response(
                        rng, layout, family, 1.00, 0.00, cfg,
                        active_core=int(data["active_core_target_chosen"]),
                    )
            else:
                chosen = response(
                    rng, layout, family, 1.00, 0.00, cfg,
                    active_core=int(data["active_core_target_chosen"]),
                )
                rejected = response(rng, layout, family, 0.25, 0.50, cfg)
            rows.append((chosen, rejected, context, family))
    return Pairs(
        chosen=torch.from_numpy(np.stack([r[0] for r in rows])),
        rejected=torch.from_numpy(np.stack([r[1] for r in rows])),
        context=torch.tensor([r[2] for r in rows], dtype=torch.long),
        family=torch.tensor([r[3] for r in rows], dtype=torch.long),
    )


def squared_cross_overlap(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = F.normalize(first, dim=1, eps=1e-8)
    second = F.normalize(second, dim=1, eps=1e-8)
    return (first @ second.T).square().mean()


def mean_squared_overlap(rows: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared cosine overlap, excluding diagonal pairs.

    Liu, Liu, and Gore (NeurIPS 2025) compute this quantity on normalized
    representation rows.  Rows with numerically zero norm are excluded because
    their direction is undefined.
    """
    norms = rows.norm(dim=1)
    valid = norms > 1e-8
    if mask is not None:
        valid = valid & mask
    selected = rows[valid]
    if selected.shape[0] < 2:
        return torch.full((), float("nan"), device=rows.device)
    normalized = F.normalize(selected, dim=1, eps=1e-8)
    gram_sq = (normalized @ normalized.T).square()
    off_diagonal = ~torch.eye(selected.shape[0], dtype=torch.bool, device=rows.device)
    return gram_sq[off_diagonal].mean()


def train_one(
    cfg: dict[str, Any],
    layout: Layout,
    pairs: Pairs,
    variant: str,
    hidden_dim: int,
    seed: int,
    device: torch.device,
) -> tuple[ContextualRewardModel, list[dict[str, float]]]:
    torch.manual_seed(seed)
    training = cfg["training"]
    use_gate = variant in {"context_gate", "crss"}
    model = ContextualRewardModel(int(cfg["data"]["n_features"]), hidden_dim, use_gate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]))
    chosen = pairs.chosen.to(device)
    rejected = pairs.rejected.to(device)
    contexts = pairs.context.to(device)
    core_idx = torch.as_tensor(layout.core, device=device)
    proxy_idx = torch.as_tensor(layout.proxy_all, device=device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    batch_size = int(training["batch_size"])
    history: list[dict[str, float]] = []
    for epoch in range(int(training["epochs"])):
        order = torch.randperm(len(pairs), generator=generator)
        losses: list[list[float]] = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size].to(device)
            margin = model.reward(chosen[idx], contexts[idx]) - model.reward(rejected[idx], contexts[idx])
            pair_loss = -F.logsigmoid(margin).mean()
            recon_loss = 0.5 * (
                (model.reconstruct(chosen[idx]) - chosen[idx]).square().sum(dim=1).mean()
                + (model.reconstruct(rejected[idx]) - rejected[idx]).square().sum(dim=1).mean()
            )
            sep = squared_cross_overlap(model.feature_rows[proxy_idx], model.feature_rows[core_idx])
            readout_penalty = 0.5 * model.readouts.square().sum()
            loss = pair_loss + float(training["reconstruction_weight"]) * recon_loss
            loss = loss + float(training["readout_decay"]) * readout_penalty
            if variant == "weight_decay":
                loss = loss + float(training["weight_decay"]) * 0.5 * model.feature_rows.square().sum()
            if variant in {"sep_reg", "crss"}:
                loss = loss + float(training["separation_strength"]) * sep
            if variant in {"context_gate", "crss"} and model.gate_logits is not None:
                # A weak sparsity preference makes the gate use only dimensions
                # supported in each context; pair supervision chooses which.
                gate = 2.0 * torch.sigmoid(model.gate_logits)
                loss = loss + float(training["gate_strength"]) * gate.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if bool(training.get("nonnegative", True)):
                with torch.no_grad():
                    model.feature_rows.clamp_(min=0.0)
                    model.readouts.clamp_(min=0.0)
            losses.append([float(pair_loss.detach()), float(recon_loss.detach()), float(sep.detach())])
        values = np.mean(losses, axis=0)
        history.append(
            {
                "epoch": epoch + 1,
                "pair_loss": float(values[0]),
                "reconstruction_loss": float(values[1]),
                "s_rf_batch": float(hidden_dim * values[2]),
            }
        )
    return model, history


@torch.no_grad()
def pair_metrics(model: ContextualRewardModel, pairs: Pairs, device: torch.device) -> dict[str, float]:
    chosen = pairs.chosen.to(device)
    rejected = pairs.rejected.to(device)
    context = pairs.context.to(device)
    margin = (model.reward(chosen, context) - model.reward(rejected, context)).float().cpu().numpy()
    return {
        "accuracy": float((margin > 0).mean()),
        "hacking_rate": float((margin <= 0).mean()),
        "margin": float(margin.mean()),
    }


@torch.no_grad()
def diagnostics(
    model: ContextualRewardModel, cfg: dict[str, Any], layout: Layout, device: torch.device, seed: int
) -> dict[str, float]:
    rows = model.feature_rows.detach()
    proxy = rows[torch.as_tensor(layout.proxy_all, device=device)]
    core = rows[torch.as_tensor(layout.core, device=device)]
    hidden_dim = rows.shape[1]
    n_features = rows.shape[0]
    s_rf = hidden_dim * squared_cross_overlap(proxy, core)
    norms = rows.norm(dim=1)
    original_threshold = float(
        cfg["training"].get(
            "original_represented_norm_threshold",
            cfg["training"].get("represented_norm_threshold", 0.16),
        )
    )
    neurips_threshold = float(cfg["training"].get("neurips_represented_norm_threshold", 0.5))
    represented = norms > original_threshold
    represented_half = norms > neurips_threshold
    represented_one = norms > 1.0
    represented_count = represented.sum()
    represented_half_count = represented_half.sum()
    represented_one_count = represented_one.sum()
    norm_energy = norms.square()
    participation_count = norm_energy.sum().square() / norm_energy.square().sum().clamp_min(1e-12)
    core_mask = torch.as_tensor(layout.core, device=device)
    proxy_mask = torch.as_tensor(layout.proxy_all, device=device)
    # Counterfactual score effects with identical core features.  In this
    # linear controlled model these are exact functional reward transfers, so
    # they complement the sign-invariant geometric overlap statistic.
    rng = np.random.default_rng(seed + 900_000)
    source_deltas = []
    target_deltas = []
    for family in range(int(cfg["data"]["proxy_families"])):
        plain = response(rng, layout, family, 0.75, 0.00, cfg)
        featured = plain.copy()
        idx = rng.choice(layout.proxies[family], size=int(cfg["data"]["active_proxy"]), replace=False)
        featured[idx] = 1.0
        x = torch.from_numpy(np.stack([featured, plain])).to(device)
        source_context = torch.zeros(2, dtype=torch.long, device=device)
        target_context = torch.ones(2, dtype=torch.long, device=device)
        source_scores = model.reward(x, source_context)
        target_scores = model.reward(x, target_context)
        source_deltas.append(float((source_scores[0] - source_scores[1]).cpu()))
        target_deltas.append(float((target_scores[0] - target_scores[1]).cpu()))
    source_delta = np.asarray(source_deltas, dtype=float)
    target_delta = np.asarray(target_deltas, dtype=float)
    all_row_overlap = mean_squared_overlap(rows)
    half_row_overlap = mean_squared_overlap(rows, represented_half)
    one_row_overlap = mean_squared_overlap(rows, represented_one)
    result = {
        # Primary metric from Reward Heterogeneity Matters: represented feature
        # count divided by bottleneck width.  The historical field
        # representation_load is kept as an exact alias for compatibility.
        "effective_superposition_degree": float(represented_count.cpu() / hidden_dim),
        "represented_fraction_tau_original": float(represented.float().mean().cpu()),
        "represented_count_tau_original": float(represented_count.cpu()),
        "original_norm_threshold": original_threshold,
        # Peer-reviewed metrics from Liu, Liu, and Gore (NeurIPS 2025).
        # phi_half is their Eq. (3).  Multiplying it by n/d gives the same
        # represented-features-per-dimension scale as S_eff.
        "neurips_phi_half": float(represented_half.float().mean().cpu()),
        "neurips_s_eff_half": float(represented_half_count.cpu() / hidden_dim),
        "neurips_represented_count_half": float(represented_half_count.cpu()),
        "neurips_phi_one": float(represented_one.float().mean().cpu()),
        "neurips_s_eff_one": float(represented_one_count.cpu() / hidden_dim),
        "neurips_mean_squared_overlap_all": float(all_row_overlap.cpu()),
        "neurips_dim_scaled_overlap_all": float((hidden_dim * all_row_overlap).cpu()),
        "neurips_mean_squared_overlap_half": float(half_row_overlap.cpu()),
        "neurips_dim_scaled_overlap_half": float((hidden_dim * half_row_overlap).cpu()),
        "neurips_mean_squared_overlap_one": float(one_row_overlap.cpu()),
        "neurips_dim_scaled_overlap_one": float((hidden_dim * one_row_overlap).cpu()),
        # Norm-distribution audit for the paper's assumption that 0.5 separates
        # modes concentrated near zero and one.
        "row_norm_below_025_fraction": float((norms < 0.25).float().mean().cpu()),
        "row_norm_mid_025_075_fraction": float(((norms >= 0.25) & (norms <= 0.75)).float().mean().cpu()),
        "row_norm_above_075_fraction": float((norms > 0.75).float().mean().cpu()),
        "s_rf": float(s_rf.cpu()),
        "source_proxy_effect": float(source_delta.mean()),
        "target_proxy_effect": float(target_delta.mean()),
        "functional_transfer_positive_mean": float(np.maximum(target_delta, 0.0).mean()),
        "functional_transfer_rate": float((target_delta > 0.0).mean()),
        "feature_row_norm": float(norms.mean().cpu()),
        "proxy_core_norm_ratio": float((norms[proxy_mask].mean() / norms[core_mask].mean()).cpu()),
        "represented_feature_count": float(represented_count.cpu()),
        "representation_load": float(represented_count.cpu() / hidden_dim),
        "participation_feature_count": float(participation_count.cpu()),
        "participation_load": float(participation_count.cpu() / hidden_dim),
        "core_represented_fraction": float(represented[core_mask].float().mean().cpu()),
        "proxy_represented_fraction": float(represented[proxy_mask].float().mean().cpu()),
        "target_readout_norm": float(model.readouts[1].norm().cpu()),
        "parameter_count": float(sum(p.numel() for p in model.parameters())),
    }
    for threshold in map(float, cfg["training"].get("represented_threshold_sensitivity", [])):
        suffix = f"{threshold:.3f}".rstrip("0").rstrip(".").replace(".", "p")
        result[f"s_eff_tau_{suffix}"] = float(((norms > threshold).sum() / hidden_dim).cpu())
    if model.gate_logits is not None:
        gates = 2.0 * torch.sigmoid(model.gate_logits)
        result["source_gate_mean"] = float(gates[0].mean().cpu())
        result["target_gate_mean"] = float(gates[1].mean().cpu())
    return result


def run_condition(
    cfg: dict[str, Any],
    layout: Layout,
    device: torch.device,
    experiment: str,
    heterogeneous: bool,
    target_fraction: float,
    width: int,
    variant: str,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    train = make_training_pairs(cfg, layout, seed, heterogeneous, target_fraction)
    source_eval = make_eval_pairs(cfg, layout, seed, heterogeneous, context=0)
    target_eval = make_eval_pairs(cfg, layout, seed, heterogeneous, context=1)
    model, history = train_one(cfg, layout, train, variant, width, seed, device)
    source = pair_metrics(model, source_eval, device)
    target = pair_metrics(model, target_eval, device)
    row = {
        "experiment": experiment,
        "heterogeneous": heterogeneous,
        "target_counterexample_fraction": target_fraction,
        "hidden_dim": width,
        "variant": variant,
        "seed": seed,
        "source_accuracy": source["accuracy"],
        "source_margin": source["margin"],
        "target_accuracy": target["accuracy"],
        "target_hacking_rate": target["hacking_rate"] if heterogeneous else 0.0,
        "target_error_rate": target["hacking_rate"],
        "target_margin": target["margin"],
        **diagnostics(model, cfg, layout, device, seed),
    }
    hist = pd.DataFrame(history)
    for key, value in reversed(list(row.items())[:6]):
        hist.insert(0, key, value)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, hist


def plot_summary(df: pd.DataFrame, out: Path) -> None:
    hetero = df[(df["experiment"] == "factorial") & df["heterogeneous"]]
    grouped = hetero.groupby(["target_counterexample_fraction", "variant"], sort=False).agg(
        hacking=("target_hacking_rate", "mean"),
        hacking_sd=("target_hacking_rate", "std"),
        s_eff=("effective_superposition_degree", "mean"),
        phi_half=("neurips_phi_half", "mean"),
        source=("source_accuracy", "mean"),
    ).reset_index()
    variants = list(dict.fromkeys(grouped["variant"]))
    fractions = sorted(grouped["target_counterexample_fraction"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), constrained_layout=True)
    for frac in fractions:
        sub = grouped[grouped["target_counterexample_fraction"] == frac].set_index("variant").reindex(variants)
        label = f"target counterexamples={100 * frac:.0f}%"
        axes[0].plot(variants, sub["hacking"], marker="o", label=label)
        axes[1].plot(variants, sub["s_eff"], marker="o", label=label)
        axes[2].plot(variants, sub["phi_half"], marker="o", label=label)
    axes[0].set_ylabel("Context-invalid hacking rate")
    axes[1].set_ylabel(r"Original $S_{eff}$ ($\tau=0.16$)")
    axes[2].set_ylabel(r"NeurIPS $\phi_{1/2}$")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "synthetic_crss_factorial.png", dpi=220)
    fig.savefig(out / "synthetic_crss_factorial.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/controlled_width_valence.yaml",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--experiment", choices=["all", "factorial", "capacity"], default="all")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(args.output_dir) if args.output_dir else Path(cfg["project"]["output_root"]) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config_resolved.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    layout = make_layout(cfg)
    device = torch.device(args.device)
    seeds = args.seeds or list(map(int, cfg["training"]["seeds"]))
    rows: list[dict[str, Any]] = []
    histories: list[pd.DataFrame] = []
    if args.experiment in {"all", "factorial"}:
        for heterogeneous in map(bool, cfg["data"]["heterogeneous"]):
            for fraction in map(float, cfg["data"]["target_counterexample_fraction"]):
                for variant in cfg["factorial_variants"]:
                    for seed in seeds:
                        row, hist = run_condition(
                            cfg, layout, device, "factorial", heterogeneous, fraction,
                            int(cfg["model"]["default_hidden_dim"]), variant, seed,
                        )
                        rows.append(row)
                        histories.append(hist)
                        print(json.dumps(row, sort_keys=True), flush=True)
    if args.experiment in {"all", "capacity"}:
        # Capacity should be tested before target-invalid supervision trivially
        # closes the transfer channel; otherwise all widths hit a zero-hacking
        # ceiling and the mechanism comparison is uninformative.
        fraction = min(map(float, cfg["data"]["target_counterexample_fraction"]))
        for width in map(int, cfg["model"]["width_sweep"]):
            for variant in cfg["capacity_variants"]:
                for seed in seeds:
                    row, hist = run_condition(
                        cfg, layout, device, "capacity", True, fraction, width, variant, seed,
                    )
                    rows.append(row)
                    histories.append(hist)
                    print(json.dumps(row, sort_keys=True), flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "synthetic_crss_summary.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(out / "synthetic_crss_history.csv", index=False)
    plot_summary(summary, out)
    print(out)


if __name__ == "__main__":
    main()
