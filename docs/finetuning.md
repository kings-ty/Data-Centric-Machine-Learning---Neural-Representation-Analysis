# Fine-tuning and comparison contracts

All trained models use torchvision ResNet-18, ImageNet-1K V1 initialization and a fresh 512 → 18 classifier. AdamW uses weight decay 0.01 and batch size 64. A, B and D share the same 10,000 IDs. C uses 50,000 random images. E1 uses 10,000 label-aware images. Each run starts independently. Frozen BatchNorm modules remain in evaluation mode. Counts exclude running-statistic buffers.

| Experiment | Trainable parameters | Learning rate | Three-epoch mean mAP ± SD (percentage points) |
|---|---:|---:|---:|
| A · linear probe | 9,234 | 0.001 | 82.66 ± 0.11 |
| D · layer4 + fc | 8,402,962 | 0.0001 | 83.07 ± 0.31 |
| B · full, random 10k | 11,185,746 | 0.0001 | 82.03 ± 0.45 |
| C · full, random 50k | 11,185,746 | 0.0001 | 84.17 ± 0.67 |
| E1 · full, selected 10k | 11,185,746 | 0.0001 | 83.35 ± 0.04 |

Selection seed 42; training seeds 42, 123 and 2026. Each value uses the epoch with highest overall masked validation mAP in epochs 1–3. Seed 42 originally continued to five epochs for A/B/C/D; the comparison uses the first three recorded metrics. Availability of a score or prediction archive does not imply preservation of that epoch's weights. [Per-run checkpoint epochs](../results/strategy_runs.csv)

The B/D comparison changes the trainable stages at fixed LR. A/B also changes LR. The B/C comparison changes image count and optimizer budget. See [architecture and training modes](../engine/models.py) and [optimizer group construction](../engine/optim.py).
