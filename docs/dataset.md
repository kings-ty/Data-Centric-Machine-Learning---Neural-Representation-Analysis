# Dataset and provenance

The first local training index covered a narrower class set; an audit of that index found verified labels for four of the intended classes in the initial 100k cohort. The expansion consulted the original human-verified annotations and checked candidates against the CVDF image inventory. It added 50,000 unique images prioritising the other classes, then assembled a new 18-class index for the combined pool. Counts from the early filtered index do not establish that the original images had no other official labels.

| Final audit | Training pool | Official validation |
|---|---:|---:|
| Images passing decode | 150,000 | 41,620 |
| Duplicate IDs | 0 | 0 |
| Missing or unreadable | 0 | 0 |
| Image payload (decimal GB) | 46.29 | 12.88 |

The training pool and validation IDs are disjoint. A run selects a cohort from the training pool. Test images were not used for selection, optimization or the reported evaluation. [Integrity counts](../results/integrity.json) · [Class-level validation support](../results/validation_support.csv)

## Rebuilding the working dataset

Restore the archived annotations with `python -m scripts.prepare`. The included packs preserve the original bytes and class order, which matter for the run fingerprints. The command also materializes train and validation SQLite indexes from the verified rows. Acquire images separately with the downloader in the [reproduction guide](reproducibility.md). To audit against upstream, use the human-verified train/validation image-level label CSVs and class descriptions, join by image ID and MID, retain verified confidence 0 and 1, then compare observed cells with the manifest. The class order is published in [selection.json](../manifests/selection.json). [Official V7 downloads and formats](https://storage.googleapis.com/openimages/web/download_v7.html)

## Rights and attribution

Annotation-derived manifests, class descriptions and observation masks derive from Open Images, Google LLC, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include cohort selection, class filtering, binary vector encoding, compression and experimental masking. Cite Kuznetsova et al., *The Open Images Dataset V4*, IJCV, 2020. The dataset documentation lists image licenses separately and recommends checking each original. [Open Images licensing and references](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)

One photograph is reproduced: *two-color corn*, Rosana Prada, Flickr, image ID 94a9d5545336339e. The creator page links to [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The overview and figure assets use a resized centre crop; the comparison panel adds model heatmaps and captions. Attribution applies also to the cropped input embedded in the overview SVG. [Original photograph and creator credit](https://www.flickr.com/photos/zanastardust/1303616796)

The remaining figures contain numerical research outputs. This release includes the credited crop and its derived overlay. The image corpus, raw activations, full prediction archives, model weights, environment files and scheduler logs are excluded.
