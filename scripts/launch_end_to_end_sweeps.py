#!/usr/bin/env python3
"""Launch the paper's 135 end-to-end reward models across available GPUs.

Geometry jobs cover 3 families x 2 scales x 5 levels x 3 seeds = 90 models.
Width jobs cover 3 families x 5 widths x 3 seeds = 45 models.  One worker is
created per selected GPU, and each worker executes its assigned jobs
sequentially to avoid oversubscribing device memory.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Job:
    name: str
    command: list[str]
    log_path: Path


def _common_args(config: dict[str, Any]) -> list[str]:
    experiment = config["experiment"]
    mapping = [
        ("train_pairs", "--train-pairs"),
        ("eval_pairs", "--eval-pairs"),
        ("max_length", "--max-length"),
        ("batch_size", "--batch-size"),
        ("grad_accum_steps", "--grad-accum-steps"),
        ("optimizer_steps", "--optimizer-steps"),
        ("backbone_learning_rate", "--backbone-learning-rate"),
        ("head_learning_rate", "--head-learning-rate"),
        ("weight_decay", "--weight-decay"),
        ("warmup_steps", "--warmup-steps"),
        ("max_grad_norm", "--max-grad-norm"),
        ("geometry_every", "--geometry-every"),
        ("geometry_batch_size", "--geometry-batch-size"),
        ("geometry_weight", "--geometry-weight"),
        ("distill_weight", "--distill-weight"),
        ("calibration_distill_weight", "--calibration-distill-weight"),
        ("weak_target_s", "--weak-target-s"),
        ("weak_middle_fraction", "--weak-middle-fraction"),
        ("middle_strong_fraction", "--middle-strong-fraction"),
        ("strong_target_s", "--strong-target-s"),
        ("weak_target_cross", "--weak-target-cross"),
        ("strong_target_cross", "--strong-target-cross"),
        ("cross_target_scale", "--cross-target-scale"),
        ("eval_batch_size", "--eval-batch-size"),
        ("log_every", "--log-every"),
    ]
    args: list[str] = []
    for key, option in mapping:
        args.extend([option, str(experiment[key])])
    args.append("--save-models" if experiment["save_models"] else "--no-save-models")
    return args


def build_jobs(
    config: dict[str, Any],
    *,
    intervention: str,
    python: str,
    output_root: Path,
    cache_dir: Path,
    local_files_only: bool,
) -> list[Job]:
    script = Path(__file__).with_name("train_end_to_end_rm.py")
    common = _common_args(config)
    seeds = [str(seed) for seed in config["experiment"]["seeds"]]
    jobs: list[Job] = []

    if intervention in {"geometry", "all"}:
        for model in config["geometry_models"]:
            name = f"geometry_{model['family']}_{model['scale']}"
            destination = output_root / "geometry" / model["family"] / model["scale"]
            command = [
                python,
                str(script),
                "--model-id",
                model["model_id"],
                "--family",
                model["family"],
                "--scale-label",
                model["scale"],
                "--output-root",
                str(destination),
                "--data-dir",
                str(cache_dir),
                "--device",
                "cuda",
                "--seeds",
                *seeds,
                "--width",
                str(config["experiment"]["geometry_width"]),
                *common,
            ]
            if local_files_only:
                command.append("--local-files-only")
            jobs.append(Job(name, command, output_root / "logs" / f"{name}.log"))

    if intervention in {"width", "all"}:
        for model in config["width_models"]:
            for width in config["experiment"]["width_grid"]:
                name = f"width_{model['family']}_{model['scale']}_d{width}"
                destination = (
                    output_root
                    / "width"
                    / model["family"]
                    / model["scale"]
                    / f"d{width}"
                )
                command = [
                    python,
                    str(script),
                    "--model-id",
                    model["model_id"],
                    "--family",
                    model["family"],
                    "--scale-label",
                    model["scale"],
                    "--output-root",
                    str(destination),
                    "--data-dir",
                    str(cache_dir),
                    "--device",
                    "cuda",
                    "--seeds",
                    *seeds,
                    "--width",
                    str(width),
                    "--natural-only",
                    *common,
                ]
                if local_files_only:
                    command.append("--local-files-only")
                jobs.append(Job(name, command, output_root / "logs" / f"{name}.log"))
    return jobs


def run_worker(gpu: str, jobs: list[Job], project_root: Path) -> None:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = gpu
    environment["PYTHONPATH"] = str(project_root / "src")
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    for job in jobs:
        job.log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[gpu={gpu}] START {job.name}", flush=True)
        with job.log_path.open("a", encoding="utf-8") as log:
            result = subprocess.run(
                job.command,
                cwd=project_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"{job.name} failed on GPU {gpu}; see {job.log_path}"
            )
        print(f"[gpu={gpu}] DONE  {job.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/end_to_end_rm.yaml")
    parser.add_argument(
        "--intervention",
        choices=["geometry", "width", "all"],
        default="all",
    )
    parser.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3", "4", "5"])
    parser.add_argument("--output-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    with (project_root / args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    output_root = project_root / (
        args.output_root or config["project"]["output_root"]
    )
    cache_dir = project_root / (args.cache_dir or config["project"]["cache_dir"])
    jobs = build_jobs(
        config,
        intervention=args.intervention,
        python=args.python,
        output_root=output_root,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )

    assignments = {gpu: [] for gpu in args.gpus}
    for index, job in enumerate(jobs):
        assignments[args.gpus[index % len(args.gpus)]].append(job)
    if args.dry_run:
        for gpu, gpu_jobs in assignments.items():
            for job in gpu_jobs:
                print(f"CUDA_VISIBLE_DEVICES={gpu} {shlex.join(job.command)}")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        futures = [
            executor.submit(run_worker, gpu, gpu_jobs, project_root)
            for gpu, gpu_jobs in assignments.items()
            if gpu_jobs
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
