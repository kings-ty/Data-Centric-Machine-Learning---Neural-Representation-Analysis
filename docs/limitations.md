# Scope of the evidence

- All model selection and reported performance use official validation. Frequent inspection of the same split limits the independence of subsequent comparisons. Independent test mAP is unknown.
- Stable subsets and repeated training seeds capture different uncertainties. The three-seed SD at fixed cohort and the SD of three selection-seed means answer different questions. Neither is a confidence interval.
- Fixed epochs give larger cohorts more updates. Resumed ten-epoch runs also provide more opportunities to select a high validation score. Final-epoch scores are retained where available.
- Label-aware selection changes image content, co-occurrence and positive/negative counts. Matching an aggregate label count leaves per-image density and gradient weighting free to vary.
- Average Precision is estimated on observed labels. Television has 52 verified positives and 74 negatives. Class AP should be read together with support.
- Representation comparisons use one matched training seed. Pooling removes spatial coordinates. The study did not measure equivariance to rotations, shifts or scale.
- PCA, CAM overlays and cross-class correlations describe model behaviour. They do not establish the cause of errors. No completed backbone architecture search or hyperparameter sweep is claimed.
