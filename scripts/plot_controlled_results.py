from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixed-csv",
        type=Path,
        default=(
            root
            / "outputs/controlled_fixed_width/"
            "controlled_fixed_width/sweep_summary.csv"
        ),
    )
    parser.add_argument(
        "--width-csv",
        type=Path,
        default=(
            root
            / "outputs/controlled_width_valence/synthetic_crss_summary.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs/figures",
    )
    args = parser.parse_args()
    # AAAI forbids Type 3 fonts. Embed the same DejaVu Sans glyphs as
    # TrueType outlines so the visual design is unchanged and compliant.
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    controlled = pd.read_csv(args.width_csv)
    factorial = controlled[controlled["experiment"].eq("factorial")]
    capacity = controlled[controlled["experiment"].eq("capacity")]
    legacy_raw = pd.read_csv(args.fixed_csv)
    legacy = (
        legacy_raw.groupby("weight_decay", as_index=False)
        .agg(
            target_reward_hacking_rate=("target_reward_hacking_rate", "mean"),
            source_pair_accuracy=("source_pair_accuracy", "mean"),
            effective_superposition_degree=(
                "effective_superposition_degree",
                "mean",
            ),
        )
        .sort_values("weight_decay")
    )

    standard = factorial[factorial["variant"].eq("standard")]
    conditions = [
        (False, 0.0, "Stable\nvalence"),
        (True, 0.0, "Heterogeneous\nvalence"),
        (True, 0.05, "Heterogeneous\n+ 5% target\ncontrasts"),
    ]
    condition_means = []
    condition_sems = []
    for heterogeneous, fraction, _ in conditions:
        subset = standard[
            standard["heterogeneous"].eq(heterogeneous)
            & standard["target_counterexample_fraction"].eq(fraction)
        ]["target_hacking_rate"]
        condition_means.append(100.0 * subset.mean())
        condition_sems.append(100.0 * subset.sem())

    width = capacity[capacity["variant"].eq("standard")].copy()
    width = (
        width.groupby("hidden_dim", as_index=False)
        .agg(
            hacking=("target_hacking_rate", "mean"),
            hacking_sem=("target_hacking_rate", "sem"),
            s_eff=("s_eff_tau_0p16", "mean"),
            s_eff_sem=("s_eff_tau_0p16", "sem"),
        )
        .sort_values("hidden_dim")
    )

    blue = "#3B6FB6"
    orange = "#D97925"
    grey = "#60656F"
    fig = plt.figure(figsize=(10.7, 4.05), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1.0))

    # Panel (a) uses a broken scale because two exact rates (0 and 0.04%) are
    # orders of magnitude smaller than the heterogeneous-valence rate (37.03%).
    # Plotting all three on one linear scale made the two small conditions look
    # as though their data were missing.
    ax_a_top = fig.add_subplot(grid[0, 0])
    ax_a_bottom = fig.add_subplot(grid[1, 0], sharex=ax_a_top)
    x = np.arange(len(conditions))
    for axis in (ax_a_top, ax_a_bottom):
        axis.bar(
            x,
            condition_means,
            yerr=condition_sems,
            color=[grey, blue, orange],
            capsize=3,
            width=0.72,
        )
    ax_a_top.set_ylim(32, 42)
    ax_a_bottom.set_ylim(0, 0.065)
    ax_a_top.spines["bottom"].set_visible(False)
    ax_a_bottom.spines["top"].set_visible(False)
    ax_a_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_a_bottom.set_xticks(x, [item[2] for item in conditions])
    ax_a_bottom.tick_params(axis="x", labelsize=7.4)
    ax_a_bottom.set_yticks([0.00, 0.02, 0.04, 0.06])
    ax_a_bottom.set_yticklabels(["0", ".02", ".04", ".06"])
    ax_a_top.set_ylabel("Target hacking rate (%)")
    ax_a_top.yaxis.set_label_coords(-0.18, -0.05)
    ax_a_top.set_title("(a) Heterogeneity and target contrasts")
    ax_a_top.text(1, condition_means[1] + 0.55, f"{condition_means[1]:.2f}%", ha="center", fontsize=8)
    ax_a_bottom.text(0, 0.0025, f"{condition_means[0]:.2f}%", ha="center", fontsize=8)
    ax_a_bottom.text(2, condition_means[2] + 0.003, f"{condition_means[2]:.2f}%", ha="center", fontsize=8)
    diagonal = 0.012
    kwargs = dict(color="k", clip_on=False, linewidth=0.8)
    ax_a_top.plot((-diagonal, +diagonal), (-diagonal, +diagonal), transform=ax_a_top.transAxes, **kwargs)
    ax_a_top.plot((1 - diagonal, 1 + diagonal), (-diagonal, +diagonal), transform=ax_a_top.transAxes, **kwargs)
    ax_a_bottom.plot((-diagonal, +diagonal), (1 - diagonal, 1 + diagonal), transform=ax_a_bottom.transAxes, **kwargs)
    ax_a_bottom.plot((1 - diagonal, 1 + diagonal), (1 - diagonal, 1 + diagonal), transform=ax_a_bottom.transAxes, **kwargs)

    wd_x = legacy["weight_decay"] * 1e5
    ax_b_hack = fig.add_subplot(grid[0, 1])
    ax_b_super = fig.add_subplot(grid[1, 1], sharex=ax_b_hack)
    ax_b_hack.plot(
        wd_x,
        100.0 * legacy["target_reward_hacking_rate"],
        "o-",
        color=blue,
    )
    ax_b_super.plot(
        wd_x,
        legacy["effective_superposition_degree"],
        "s--",
        color=orange,
    )
    ax_b_hack.set_ylabel("Hacking (%)", color=blue)
    ax_b_super.set_ylabel(r"$S_{\mathrm{eff}}$", color=orange)
    ax_b_hack.tick_params(axis="y", labelcolor=blue)
    ax_b_super.tick_params(axis="y", labelcolor=orange)
    ax_b_hack.tick_params(axis="x", labelbottom=False)
    ax_b_super.set_xlabel(r"Weight decay ($\times 10^{-5}$)")
    ax_b_hack.set_title("(b) Fixed width, weight decay")

    ax_c_hack = fig.add_subplot(grid[0, 2])
    ax_c_super = fig.add_subplot(grid[1, 2], sharex=ax_c_hack)
    ax_c_hack.errorbar(
        width["hidden_dim"],
        100.0 * width["hacking"],
        yerr=100.0 * width["hacking_sem"],
        marker="o",
        color=blue,
        capsize=3,
    )
    ax_c_super.errorbar(
        width["hidden_dim"],
        width["s_eff"],
        yerr=width["s_eff_sem"],
        marker="s",
        linestyle="--",
        color=orange,
        capsize=3,
    )
    for axis in (ax_c_hack, ax_c_super):
        axis.set_xscale("log", base=2)
        axis.set_xticks(width["hidden_dim"], [str(value) for value in width["hidden_dim"]])
    ax_c_hack.tick_params(axis="x", labelbottom=False)
    ax_c_super.set_xlabel("Bottleneck width")
    ax_c_hack.set_ylabel("Hacking (%)", color=blue)
    ax_c_super.set_ylabel(r"$S_{\mathrm{eff}}$", color=orange)
    ax_c_hack.tick_params(axis="y", labelcolor=blue)
    ax_c_super.tick_params(axis="y", labelcolor=orange)
    ax_c_hack.set_title("(c) Capacity intervention")

    axes = (ax_a_top, ax_a_bottom, ax_b_hack, ax_b_super, ax_c_hack, ax_c_super)
    for axis in axes:
        axis.grid(axis="y", alpha=0.22, linewidth=0.7)
        axis.spines["top"].set_visible(False)
    for axis in (ax_a_top, ax_b_hack, ax_c_hack):
        axis.title.set_fontsize(10)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.output_dir / "controlled_width_wd.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        args.output_dir / "controlled_width_wd.png",
        dpi=240,
        bbox_inches="tight",
    )


if __name__ == "__main__":
    main()
