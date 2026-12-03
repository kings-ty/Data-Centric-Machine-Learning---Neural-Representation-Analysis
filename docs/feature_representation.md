# Hidden representations on official validation

Training seed 123 has all four task checkpoints matching the historical rule of highest overall mAP in epochs 1–3. A, B and D selected epoch 3; E1 selected epoch 2. The ImageNet reference retains its original classifier. Each model receives identical RGB crops in evaluation mode. Earlier seed-42 plumbing checks used eight images and mismatched diagnostic epochs for some models; their outputs are excluded from all scientific figures here. A checkpoint audit for seed 2026 alone does not constitute a second full representation analysis.

Forward hooks collect layer1–4 and avgpool. Global spatial means yield 64, 128, 256, 512 and 512 features per image. Pooled layer4 equals avgpool. Cosine compares vectors for the same image in channel coordinates. Centered linear CKA compares relationships among images using a fixed 4,096-ID subset. The complete extraction used 41,620 images per model. The A backbone matched ImageNet exactly. For D, pooled hidden features agreed through layer3. At layer4, ImageNet–D mean cosine was 0.851 and CKA was 0.707. For ImageNet–B the corresponding values were 0.799 and 0.636. [Layerwise measurements](../results/layer_similarity.csv)

## Separability

Use mean cosine distances over distinct verified-positive pairs, distinct verified-negative pairs, and positive–negative pairs. The margin subtracts half the sum of the two within-group distances from the cross-group distance. Between-class comparisons allow shared positives but exclude identical-image pairs. Unknown entries do not enter these sets. Support of at least ten applicable examples is required for each estimate. [Within-class distances](../results/class_distances.csv) · [Class-pair distances](../results/between_class_distances.csv)

For B → E1 the avgpool margin–AP change correlation across 18 classes is 0.432 (Spearman); for B → D it is 0.018. Tool loses 8.00 AP points in B → E1 at this seed, with a margin change of approximately −0.000014. The head can rerank hard negatives while the average geometry barely changes. AP was matched to the same selected checkpoint and the head's scores were checked against archived predictions. [Changes](../results/ap_separation_changes.csv) · [Prediction check](../results/checkpoint_prediction_checks.csv)

## PCA atlas

One basis is fitted to ImageNet avgpool features and reused for every model. PC1 and PC2 explain 5.49% and 3.89% of the reference variance. Gray is a context sample drawn from all images, blue is verified negative and red is verified positive. Counts in titles describe available support; plotting caps dense groups. The 2D projection preserves 9.39% of variance, while the head operates in 512 dimensions. In the README inset only verified Tool examples are plotted; orange squares denote positives and blue circles negatives.

### Person

![Person on common PCA axes](../figures/pca/00_Person.png)

### Clothing

![Clothing on common PCA axes](../figures/pca/01_Clothing.png)

### Dog

![Dog on common PCA axes](../figures/pca/02_Dog.png)

### Bird

![Bird on common PCA axes](../figures/pca/03_Bird.png)

### Fish

![Fish on common PCA axes](../figures/pca/04_Fish.png)

### Car

![Car on common PCA axes](../figures/pca/05_Car.png)

### Boat

![Boat on common PCA axes](../figures/pca/06_Boat.png)

### Bicycle

![Bicycle on common PCA axes](../figures/pca/07_Bicycle.png)

### Chair

![Chair on common PCA axes](../figures/pca/08_Chair.png)

### Bottle

![Bottle on common PCA axes](../figures/pca/09_Bottle.png)

### Television

![Television on common PCA axes](../figures/pca/10_Television.png)

### Microphone

![Microphone on common PCA axes](../figures/pca/11_Microphone.png)

### Fruit

![Fruit on common PCA axes](../figures/pca/12_Fruit.png)

### Bread

![Bread on common PCA axes](../figures/pca/13_Bread.png)

### Tool

![Tool on common PCA axes](../figures/pca/14_Tool.png)

### Sports equipment

![Sports equipment on common PCA axes](../figures/pca/15_Sports_equipment.png)

### Tree

![Tree on common PCA axes](../figures/pca/16_Tree.png)

### Flower

![Flower on common PCA axes](../figures/pca/17_Flower.png)
