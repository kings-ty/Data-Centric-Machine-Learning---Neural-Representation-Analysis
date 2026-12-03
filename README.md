# Data-Centric Computer Vision: Data Efficiency, Fine-Tuning and Feature Representation

## Research overview

How much verified supervision can a fixed image budget buy, and where does adaptation change a pretrained classifier? This study uses 18 Open Images V7 classes, a **150,000-image training pool**, and training cohorts of **1,000 to 50,000 images per run**. All performance estimates use the **41,620-image official validation split**. The official test set has not been evaluated.

![Research design from verified supervision to model evaluation and feature extraction](figures/01-overview.svg)

## Key findings

| Comparison | Best validation mAP | Reading |
|---|---:|---|
| Random vs label-aware, 1k, 3 epochs | 77.41% → 77.14% | Label-aware selection did not consistently help at the smallest budget. |
| Random vs label-aware, 10k, 3 epochs | 82.03% → 83.35% | Same image count and training budget; three paired training seeds. |
| Label-aware 7.5k vs historical Random 10k, 3 epochs | 82.89% vs 82.03% | A smaller cohort exceeded the historical validation mean; update counts and seed designs differ. |
| Label-aware 25k vs historical Random 50k, 3 epochs | 84.51% vs 84.17% | A second descriptive crossing of the validation curve. |

The smaller-cohort comparisons motivate a data-efficiency hypothesis. Independent test performance and a matched-compute scaling comparison remain open. [Run-level estimates](results/efficiency_runs.csv)

## Dataset and label verification

Each manifest row contains an official split, an image ID, 18 binary targets and 18 observation masks. A verified negative has target 0 and mask 1. An unknown has mask 0. The final audit fully decoded all 150,000 training and 41,620 validation images. The repository ships compressed annotation manifests and the fixed class order; users acquire the image pixels separately. [Dataset and licenses](docs/dataset.md)

## Research pipeline

Decode and check IDs → verify labels against the index → select unique training IDs → train an ImageNet-initialized ResNet-18 → select an epoch by overall masked validation mAP → compare class predictions and hidden features. Masked BCE normalizes by the number of observed labels. Evaluation excludes classes with fewer than 10 verified positives or 10 verified negatives. [Methods](docs/methodology.md)

## Experimental design

The 10k three-epoch comparison holds the original data-selection seed at 42 and repeats training with seeds 42, 123 and 2026. The larger frontier crosses three selection seeds with those same three training seeds. Epoch extensions resume the optimizer and model state. A larger cohort generally sees more optimizer steps per epoch. [Conditions and checkpoint policy](docs/finetuning.md)

## Data selection and label density

Label-aware selection raised the observed label count from **14,249 to 24,360** at 10k images. Masking the selected cohort back to 14,249 observed labels gave **82.23%** mean validation mAP, compared with **83.35%** before masking. Masking changes how supervision is distributed across images and batches. [Ablation](docs/label_density_ablation.md)

![Verified labels and image-level label density at fixed cohort size](figures/02-selection.svg)

## Data efficiency and learning curves

The 5k label-aware extension reached **81.45%** after six epochs and 474 updates; Random 10k reached **82.03%** in three epochs and 471 planned updates. Comparing only the best result at each size would hide this unsuccessful attempt to halve the image budget. [All sizes, uncertainty definitions and epoch histories](docs/data_efficiency.md)

![Validation learning curves with separate epoch budgets and seed dispersion](figures/03-efficiency.svg)

## Fine-tuning strategies

At 10k random images, the three-seed mean was **82.66%** for a linear probe, **83.07%** for layer4 plus head, and **82.03%** for full fine-tuning. The probe used a higher learning rate. The partial model updates approximately three quarters of the parameters, even though its backbone updates are confined to one stage. [Training conditions](docs/finetuning.md)

![Trainable parameters and feature shapes across three ResNet-18 configurations](figures/04-finetuning.svg)

The 10k label-aware cohort improved mean AP in 14 of 18 classes. Television gained **8.63 percentage points** across seeds, while Tool lost **3.17 points**. Fruit errors were also examined with a five-image Grad-CAM case study. [Class-level results](results/class_ap_delta.csv) · [Error analysis](docs/methodology.md)

![Strategy means, supervision ablation and signed class AP changes](figures/05-outcomes.svg)

## Feature representation analysis

Five models processed the same official validation images. The ImageNet reference and the linear probe produced identical pooled backbone features. The full fine-tuning models trained on random and label-aware 10k cohorts had a mean final-embedding cosine of **0.835** and linear CKA of **0.805**. Across 18 classes, change in separation margin and change in AP had Spearman **ρ = 0.432** for this seed and model pair. [Definitions, numerical results and all 18 PCA panels](docs/feature_representation.md)

![Layerwise similarities, class separation and projected Tool embeddings](figures/06-representation.svg)

## Limitations

Validation guided checkpoint selection. The final representation analysis has one matched training seed. Explanations based on CAMs, correlations or a two-dimensional projection are descriptive. Data size, supervision density, image composition and optimization budget vary across several comparisons. [Limits of inference](docs/limitations.md)

## Reproducibility

From the repository root, regenerate all six README figures with the Python standard library:

```bash
python -m scripts.figures
```

For the offline CPU smoke test, install the dependencies and run `python -m scripts.smoke`. The [reproduction guide](docs/reproducibility.md) covers environment setup, manifest restoration, image downloads, configuration families, training, resume, Slurm and feature extraction.

## Repository structure

| Location | Contents |
|---|---|
| `engine/` | Dataset, model, optimizer, objectives, metrics and config-driven training loop |
| `analysis/` | Label-aware selection, Grad-CAM and representation analysis |
| `configs/`, `cohorts/`, `masks/` | Portable run settings, fingerprint checks, exact compressed annotation manifests and experimental mask overlays |
| `results/` | Public numerical evidence, including per-run and per-epoch measurements |
| `figures/`, `docs/` | Research figures, methods, evidence and scope |
| `scripts/`, `examples/` | Data preparation, downloads, figure generation, checks and a single-GPU Slurm example |

## Future research

A matched-step scaling design would help separate image diversity from additional optimization. Independent backbone and head learning rates are supported by the optimizer; a controlled sweep and an alternative-backbone comparison remain future experiments. Paired geometric transformations and independent test evaluation would answer different generalisation questions.
