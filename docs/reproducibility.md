# Reproducing the study

## Environment and short checks

Use Linux, Python 3.12 and a fresh environment. The original training stack used PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1. Install the matching wheel for your hardware. The configured trainer expects one visible CUDA device. Figure generation and the offline smoke test also work without Slurm.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.smoke
python -m scripts.figures
```

The smoke decodes generated images, checks masked gradients, updates a head once, and evaluates masked AP. Its weights are synthetic initialization. No downloads are needed. Public numerical summaries are already in results/. The six overview SVGs can be regenerated without PyTorch. The 18 full PCA panels are exported research artifacts; the analysis command below regenerates them given the matching trained models.

## Restore exact cohort membership

```bash
python -m scripts.prepare
python -m scripts.check_configs
export OI_DATA_ROOT="$PWD/local_data"
python -m scripts.download manifests/official_validation.jsonl
python -m scripts.download expansion50k/combined_valid_train_150k.jsonl
```

Preparation decompresses 22 cohort files, verifies SHA-256 and builds SQLite indexes. The packs include ID, official split, 18 values and 18 masks. The archive contains no image pixels. Training and validation image payloads together were about 59.17 GB; allow additional room for models, predictions and temporary files. The downloader fetches one official CVDF object at a time and revalidates existing files; rerun after network interruptions. Smaller studies can download a selected manifest instead of the entire pool. Check upstream availability and applicable rights. To inspect the deterministic selector on the restored index:

```bash
python -m analysis.select_balanced_10k --size 10000 --seed 42 --output selected_example.jsonl
```

## Run or resume

```bash
python -m engine.train --config configs/seed_repeats/full_finetune_10k_seed123.yaml
python -m engine.train --config configs/seed_repeats/full_finetune_10k_seed123.yaml --resume
sbatch examples/train.slurm configs/e1_balanced/e1_balanced_10k_seed123.yaml
```

Choose direct invocation or Slurm. The batch script inherits the activated environment; set a partition/account according to your site. The official ImageNet weights must be cached or downloadable for a fresh training run. Existing configs use a single AdamW group. New experiments may set both training.backbone_learning_rate and training.head_learning_rate; give each experiment a fresh output directory and independently verified cohort fingerprints. A changed optimizer layout requires a new run.

| Family under configs/ | Training cohort and comparison |
|---|---|
| Top-level strategy YAML | Seed-42 A/B/C/D original five-epoch runs; restrict archived scores to epochs 1–3 for the matched comparison |
| seed_repeats | Other training seeds, 3 epochs |
| e1_balanced, e1m_clean | Selected 10k, with full supervision or a fixed experimental mask |
| data_efficiency_small, data_efficiency_extension | 1k/5k, then same-run epoch extensions |
| data_efficiency_frontier, data_efficiency_frontier_10epochs | 7.5k/25k/50k frontier and same-run extensions |

The trainer saves best.pt, resumable last.pt, resolved configuration, epoch metrics and per-image validation predictions. Resume restores optimizer and RNG states. Only an increase of training.epochs is accepted. Run the three-epoch version first, archive any checkpoint needed for later analysis, then resume with the matching extended config. Paths in the public configs are portable; an original private resume state embeds the old resolved paths, so byte-for-byte resume compatibility across layouts is not promised. Trained state_dict keys are unchanged.

## Recompute representation and attribution results

Prepare the four seed-123 A/B/D/E1 runs at their original output paths. The reference weights path in configs/representation_seed123.json uses the default PyTorch cache; edit it for a custom cache. From the repository root:

```bash
python -m analysis.representation_analysis --config configs/representation_seed123.json --output reports/representation_seed123 --stage prepare
python -m analysis.representation_analysis --config configs/representation_seed123.json --output reports/representation_seed123 --stage smoke
python -m analysis.representation_analysis --config configs/representation_seed123.json --output reports/representation_seed123 --stage extract --device cuda --batch-size 64
python -m analysis.representation_analysis --config configs/representation_seed123.json --output reports/representation_seed123 --stage compare
python -m analysis.fruit_gradcam_abd
```

Feature extraction needs about 1.23 GB for the pooled arrays, plus summaries. Full scientific comparisons require matching weights at the selected epoch. Third-party library versions, GPU kernels and image availability can affect exact replication. No private checkpoint or full embedding archive is bundled.

## Source audit

The working project contained ten train.py files, including nine archived copies representing five distinct byte versions in total. The active config-driven engine and the latest scheduler-pool snapshot had identical contents at the pre-refactoring audit. Earlier snapshots documented mask overlays, run locking, resume and time-boundary changes. The initial legacy smoke/baseline loop used a train-derived development holdout. This release carries the configured research loop and modular dataset, model, objective, optimizer and metrics; legacy entry points, environment vendors, repair jobs, scheduler deployment scripts, repeated snapshots and raw logs are omitted. The numerical evidence comes from the original completed runs. Portable code is an adaptation; smoke checks establish interface behaviour, rather than replicating historical training.

## Publication

Review the source-code license choice, image credit and public diff before uploading. Dataset annotations and the credited image retain their upstream license terms. From the reviewed repository, use `git add .`, `git diff --cached --stat`, `git commit -m "Publish Open Images research portfolio"`, then `git push -u origin main`. If the remote already contains history, fetch and review it before integrating. No force push is required by this workflow.
