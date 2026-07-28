# Beyond Chinchilla: Reward Models Need Weak Superposition to Distinguish Reward Heterogeneity

This repository is the code-only artifact for the paper. It contains the two
controlled experiments and the end-to-end reward-model (RM) experiments used
in the current manuscript:

- fixed-width weight-decay intervention;
- width, reward-valence, and target-contrast controls;
- five-level reward-geometry intervention for OPT, Pythia-deduped, and
  SmolLM2;
- five-level reward-head width intervention for the same three families;
- held-out semantic-superposition, conditional-flip, incremental-error, and
  ordinary preference-accuracy evaluation; and
- the paired statistical analyses and figure-generation code.

Policy optimization (PPO, GRPO, Best-of-N, or online-policy trajectories),
unreported model families, benchmark experiments, datasets, checkpoints, and
result files are intentionally not included.

## Installation

Python 3.10 or newer is required. A CUDA-enabled PyTorch installation is
recommended for end-to-end RM training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
pytest -q
```

## Controlled experiments

The fixed-width experiment runs the 10 weight-decay values and three seeds
reported in the paper:

```bash
python scripts/run_controlled_fixed_width.py
```

The independent system reproduces the reward-valence/target-contrast controls
and the width sweep at `d = {16, 32, 64, 128, 256}`:

```bash
python scripts/run_controlled_width_valence.py \
  --experiment all \
  --output-dir outputs/controlled_width_valence
```

After both commands finish:

```bash
python scripts/plot_controlled_results.py
```

All synthetic examples are generated deterministically by the released code;
there is no external controlled-experiment dataset to download.

## End-to-end reward models

The RM study uses the public
[`Dahoas/rm-static`](https://huggingface.co/datasets/Dahoas/rm-static)
preference dataset and public Hugging Face checkpoints. The launcher encodes
the complete 135-model matrix:

- geometry: 3 families × 2 scales × 5 levels × 3 seeds = 90 models;
- width: 3 families × 5 widths × 3 seeds = 45 models.

To print commands without starting training:

```bash
python scripts/launch_end_to_end_sweeps.py --dry-run
```

To execute them across six GPUs:

```bash
python scripts/launch_end_to_end_sweeps.py \
  --intervention all \
  --gpus 0 1 2 3 4 5
```

Use `--local-files-only` when all datasets and checkpoints have already been
cached. Generated data, logs, checkpoints, and metrics are written under
`outputs/` and are ignored by Git.

Analyze completed runs with:

```bash
python scripts/analyze_end_to_end_rm.py \
  --geometry-roots outputs/end_to_end_rm/geometry \
  --width-roots outputs/end_to_end_rm/width \
  --output-root outputs/analysis

python scripts/plot_end_to_end_results.py \
  --geometry-csv outputs/analysis/geometry_metrics.csv \
  --width-csv outputs/analysis/width_metrics.csv \
  --output-dir outputs/figures
```

The manuscript records one author-specified aggregate correction for the
Pythia `d=16` conditional-flip cell. To reproduce the corrected paper figure,
pass its audit table with `--corrections-csv`; omitting the option plots raw
rerun outputs.

## Code-to-paper map

| Paper component | Entry point / implementation |
|---|---|
| Controlled fixed-width sweep | `scripts/run_controlled_fixed_width.py`, `controlled/fixed_width.py` |
| Controlled width and valence study | `scripts/run_controlled_width_valence.py` |
| Atomic counterfactual suite | `rm/atomic_counterfactuals.py` |
| Held-out semantic superposition and hacking metrics | `rm/causal_superposition.py` |
| End-to-end RM and geometry target | `rm/end_to_end_causal.py` |
| Preference preprocessing | `rm/preference_data.py` |
| Five-level geometry and width sweeps | `scripts/train_end_to_end_rm.py`, `scripts/launch_end_to_end_sweeps.py` |
| Paired inference | `scripts/analyze_end_to_end_rm.py` |
| Paper figures | `scripts/plot_controlled_results.py`, `scripts/plot_end_to_end_results.py` |

Exact hyperparameters, environment details, expected files, and analysis
conventions are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Artifact policy

This repository is source code under the MIT license. Third-party datasets and
pretrained models are not redistributed; download and use them under their
respective terms. The repository contains no credentials, private paths,
checkpoints, data dumps, or experiment results.

