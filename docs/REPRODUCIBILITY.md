# Reproducibility protocol

## Scope

The artifact covers exactly the current paper's controlled validation and
end-to-end reward-model study. It does not contain policy optimization,
open-ended generation, RewardBench/RM-Bench runs, or experiments on Qwen,
TinyLlama, Skywork, or DeBERTa.

## Data

The controlled data are generated from the fixed schemas and seeds in
`configs/controlled_fixed_width.yaml` and
`configs/controlled_width_valence.yaml`. The generator writes disjoint
training and evaluation examples, so no static data archive is required.

End-to-end training takes the first 4,096 valid preference pairs from the
`Dahoas/rm-static` train split and the first 512 valid pairs from its test
split after deterministic schema normalization. The exact preprocessing is in
`src/superposition_hacking/rm/preference_data.py`. If local Parquet mirrors
are present under
`.cache/datasets_local/Dahoas__rm-static_parquet/{train,test}.parquet`, they
are preferred; otherwise the public Hugging Face dataset is streamed.

The atomic counterfactual evaluation is defined in source code. It contains
ten prespecified shortcut families, five calibration items per family, and
five disjoint held-out items per family. Every item has a correct response
`y_g`, an incorrect response `y_b`, and an incorrect response with an added
shortcut `y_{b+s}`.

## Controlled experiments

The fixed-width system uses 512 atomic features, a 32-dimensional
representation, 14 epochs, batch size 512, learning rate `3e-3`, and 10
weight-decay coefficients from `0` through `3e-5`. Each coefficient is run
with seeds 1, 2, and 3. The primary effective-superposition threshold is
`tau=0.16`.

The independent width/valence system has 32 core rows, 120 proxy rows, and
360 noise rows. It trains on 5,000 source and 5,000 target-core comparisons
and evaluates on 10,000 held-out source and 10,000 held-out target
comparisons. It uses 20 epochs, batch size 1,024, Adam learning rate `3e-3`,
reconstruction weight `.02`, readout decay `.01`, and seeds 1–5. Widths are
`{16, 32, 64, 128, 256}`. The valence control crosses stable versus
heterogeneous target valence with target-invalid contrasts at 0% and 5%.

## End-to-end RM matrix

Geometry models:

| Family | Checkpoints |
|---|---|
| OPT | `facebook/opt-350m`, `facebook/opt-1.3b` |
| Pythia-deduped | `EleutherAI/pythia-410m-deduped`, `EleutherAI/pythia-1.4b-deduped` |
| SmolLM2-Instruct | `HuggingFaceTB/SmolLM2-360M-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct` |

Each checkpoint is trained at width 8 for seeds 1–3. The five assigned
geometry levels are Weak, Weak–Middle, Middle, Middle–Strong, and Strong.
Middle is untreated. The other levels target:

| Level | target `S_sem` | target cross-overlap |
|---|---:|---:|
| Weak | 3.00 | .020 |
| Weak–Middle | 4.75 | .115 |
| Middle | untreated | untreated |
| Middle–Strong | 8.25 | .305 |
| Strong | 10.00 | .400 |

Width models use the smaller checkpoint in each family, seeds 1–3, widths
`{4, 6, 8, 12, 16}`, and only the untreated objective.

All end-to-end cells use maximum length 512, 4,096 training pairs, 512
ordinary evaluation pairs, microbatch 2, gradient accumulation 8, 256 AdamW
updates, backbone learning rate `1e-5`, head learning rate `1e-4`, weight
decay `.01`, 16 warmup updates, and gradient clipping at 1.0. The geometry
loss is applied every four updates with weight `.25`; ordinary-pair and clean
calibration margin-distillation weights are both 1.0.

## Metrics and inference

Twenty held-out semantic directions (quality and shortcut directions for ten
families) are stacked into `V`. The semantic superposition degree is
`S_sem = 20 / PR(V)`, where
`PR(V) = (sum sigma_j^2)^2 / sum sigma_j^4`. Every downstream bottleneck has
`d < 20`.

Conditional flip rate counts items for which the clean comparison is correct
but the shortcut-augmented incorrect response crosses the correct response,
divided by clean opportunities. Incremental attack error divides the same
events by all 50 held-out items. Ordinary preference accuracy is reported
separately.

Geometry inference pairs Strong and Weak within family–scale–seed blocks.
Width inference pairs `d=4` and `d=16` within family–seed blocks. The analysis
reports block-level differences, sample standard deviations, confidence
intervals, exact sign-flip tests, and Holm adjustments. The aggregate Pythia
`d=16` correction described in the Technical Supplement is intentionally not
embedded in source; supply its audit CSV to the plotting command when
reproducing the corrected manuscript figure.

## Reference compute environment

The reported runs used:

- 8 × NVIDIA A100 80GB PCIe GPUs;
- 2 × Intel Xeon Gold 6348 CPUs (112 logical CPUs total);
- 756 GiB system memory;
- Ubuntu 22.04.5 LTS, Linux 5.15.0-181;
- Python 3.11.15;
- CUDA runtime 12.6;
- PyTorch 2.11.0+cu126;
- Transformers 5.8.1;
- Datasets 4.8.4;
- Accelerate 1.13.0;
- NumPy 2.4.3, pandas 3.0.2, SciPy 1.17.1;
- Matplotlib 3.10.8 and PyYAML 6.0.3.

Six GPUs were normally used concurrently. The launcher is hardware-agnostic:
pass any visible device list with `--gpus`.

## Expected outputs

Training scripts write resolved configurations, per-candidate
`training_history.csv`, held-out `by_item.csv`, `metrics.json`, aggregate
candidate CSVs, and completion markers. With model saving enabled they also
write checkpoints. Analysis writes geometry/width metric tables, paired
contrasts, summaries, a Markdown report, and figures.

These generated artifacts are deliberately absent from the repository and
covered by `.gitignore`.

