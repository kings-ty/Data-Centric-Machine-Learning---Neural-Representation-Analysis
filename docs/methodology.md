# Methods and error analysis

**Input.** RGB images use ImageNet normalization. Training applies random resized crop to 224 pixels and horizontal flip. Validation resizes the shorter side to 256 and takes a 224-pixel centre crop. Independent sigmoid logits allow several classes to be present in one image.

**Supervision.** For observed mask m, masked BCE is the sum of m times elementwise BCE-with-logits divided by the number of observed elements. A zero-observation batch skips the optimizer update. Validation loss aggregates sums and observed counts across batches. Per-class AP ranks predictions on verified positives and negatives. Masked mAP is the unweighted mean over supported classes. The support table records unknown counts separately.

**Selection.** Random cohorts use a stable BLAKE2b hash of seed and image ID. Label-aware selection builds 36 columns from SQLite-verified positive and negative indicators, cross-checks them against the manifest, and scores unique images by the sum of outstanding quota weights. The weights scale with relative quota deficit and inverse square root of pool support. Up to 32 images are selected per iteration; the remaining slots use stable order. At 10k, targets use the larger of random support and 350 positives or 250 negatives per class, capped by availability. Smaller cohorts use scaled quotas. This procedure accounts for a photograph satisfying several cells. Training uses ordinary shuffled batches once the cohort is fixed. The release ships the exact selected cohorts. [Selection implementation](../analysis/select_balanced_10k.py) · [Class coverage](../results/coverage.csv)

**Error analysis.** Classwise paired AP and rank reviews identified difficult Fruit, Chair and Television cases. For the Fruit attribution study, three seed-123 epoch-3 models backpropagated the Fruit logit to layer4 on five selected images. Spatially averaged gradients weighted the activations; maps were rectified, resized and normalized separately. The verified-negative corn example below received Fruit scores of 0.868 (A), 0.993 (B) and 0.962 (D). Individually normalized maps cannot measure absolute gradient strength or establish shortcut causation. [Scores for all 15 evaluations](../results/gradcam_scores.csv)

![Original corn photograph and the A, B and D Fruit Grad-CAM overlays](../figures/corn-gradcam.png)

Photograph by Rosana Prada, CC BY 2.0. [Attribution and alterations](dataset.md)
