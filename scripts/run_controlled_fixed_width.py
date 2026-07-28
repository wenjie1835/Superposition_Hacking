from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from superposition_hacking.controlled.fixed_width import (
    run_synthetic_degree_sweep,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/controlled_fixed_width.yaml",
    )
    parser.add_argument(
        "--output-root",
        default="outputs/controlled_fixed_width",
    )
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    config["project"]["run_id"] = "controlled_fixed_width"
    config["paths"]["output_dir"] = str(root)
    config["synthetic"]["representation_dim"] = int(args.width)
    config["weight_decay_sweep"]["seeds"] = list(map(int, args.seeds))
    output = run_synthetic_degree_sweep(config)
    print(output, flush=True)


if __name__ == "__main__":
    main()
