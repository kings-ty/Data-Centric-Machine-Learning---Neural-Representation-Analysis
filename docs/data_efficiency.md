# Validation curves and compute budgets

Each point reports the mean of the best overall validation mAP within the indicated epoch window. Small cohorts, historical 10k and historical random 50k have one fixed selection and three training seeds. Each new frontier condition crosses selection seeds 42, 123 and 2026 with the same three training seeds. For the frontier, average within selection first; its SD is the sample SD of three selection means. For fixed selection, SD is across training seeds. Vertical bars in Figure 3 are descriptive SDs. Connecting segments guide the eye between measured sizes.

| Images | Cohort | Epochs | Runs | Mean mAP | SD (pp) | SD across |
|---:|---|---:|---:|---:|---:|---|
| 1,000 | label-aware | 3 | 3 | 77.14% | 0.29 | training seed |
| 1,000 | label-aware | 10 | 3 | 78.10% | 0.31 | training seed |
| 1,000 | random | 3 | 3 | 77.41% | 0.68 | training seed |
| 1,000 | random | 10 | 3 | 77.86% | 0.14 | training seed |
| 5,000 | label-aware | 3 | 3 | 81.30% | 0.53 | training seed |
| 5,000 | label-aware | 6 | 3 | 81.45% | 0.34 | training seed |
| 5,000 | random | 3 | 3 | 81.10% | 0.38 | training seed |
| 5,000 | random | 6 | 3 | 81.30% | 0.22 | training seed |
| 7,500 | label-aware | 3 | 9 | 82.89% | 0.28 | selection mean |
| 7,500 | label-aware | 10 | 9 | 83.07% | 0.32 | selection mean |
| 7,500 | random | 3 | 9 | 82.24% | 0.39 | selection mean |
| 7,500 | random | 10 | 9 | 82.41% | 0.44 | selection mean |
| 10,000 | label-aware | 3 | 3 | 83.35% | 0.04 | training seed |
| 10,000 | random | 3 | 3 | 82.03% | 0.45 | training seed |
| 25,000 | label-aware | 3 | 9 | 84.51% | 0.15 | selection mean |
| 25,000 | label-aware | 10 | 9 | 84.64% | 0.05 | selection mean |
| 25,000 | random | 3 | 9 | 83.81% | 0.11 | selection mean |
| 25,000 | random | 10 | 9 | 83.98% | 0.21 | selection mean |
| 50,000 | label-aware | 3 | 9 | 85.11% | 0.22 | selection mean |
| 50,000 | label-aware | 10 | 9 | 85.65% | 0.06 | selection mean |
| 50,000 | random | 3 | 3 | 84.17% | 0.67 | training seed |

At 7.5k, label-aware exceeds the historical 10k random mean by 0.86 pp. Random 7.5k also exceeds that historical reference, so the crossing alone cannot identify a selection advantage. The within-7.5k contrast is approximately +0.66 pp. At 25k the label-aware mean exceeds historical Random 50k by 0.34 pp. Both comparisons use validation and different cohort-seed designs. At 1k, the three-epoch contrast goes the other way.

Three-epoch runs were extended from saved optimizer and model states. The small extension used 10 epochs for 1k and 6 epochs for 5k. The frontier used 10 epochs for 7.5k, 25k and label-aware 50k. There is no matched ten-epoch historical random 50k point. More epochs can raise the best-so-far score even if the final epoch performs worse. The 45 frontier three-epoch runs and their 45 extensions are paired trajectories.

[Run-level scores, checkpoint epochs and steps](../results/efficiency_runs.csv) · [Small-cohort loss and mAP by epoch](../results/small_epoch_history.csv) · [Frontier loss and mAP over 450 epoch records](../results/frontier_epoch_history.csv)
