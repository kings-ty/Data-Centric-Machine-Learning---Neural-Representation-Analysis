# Holding image identity fixed while masking supervision

| Condition | Images | Verified cells | Mean validation mAP |
|---|---:|---:|---:|
| B, random subset | 10,000 | 14,249 | 82.03% |
| E1, label-aware subset | 10,000 | 24,360 | 83.35% |
| E1-M, E1 images with a separate mask | 10,000 | 14,249 | 82.23% |

All three conditions use full fine-tuning, 3 epochs, batch size 64 and LR 0.0001. Best overall validation mAP selects the epoch. The primary E1-M comparison pairs each mask seed with its matching training seed (42, 123, 2026). Masking retains approximately 58.49% of E1 cells, stratified by class and sign with integer targets. Integer quotas use largest-remainder rounding across 36 class/sign cells, followed by sampling without replacement within each cell. Original unknowns stay unknown. The files under masks/ record the mask, image IDs, ordered class IDs, source manifest fingerprint and mask seed.

B contains 2,683 zero-observation images and E1 contains 1,548. Equal totals need not produce equal per-image distributions or equal class contributions to a batch gradient. E1-M moves toward B on aggregate; this is consistent with additional supervision contributing to E1's advantage. These three conditions do not identify independent causal effects of supervision density, label balance and image composition. [Per-seed class AP](../results/ablation_class_ap.csv) · [Mask histograms](../results/density.csv) · [Random baseline histogram](../results/baseline_density.csv)

The coverage CSV also records the proposed E2 Fruit-focused cohort. E2 coverage is a selection audit and has no training outcome in this release. [Selection audit](../results/coverage.csv)
