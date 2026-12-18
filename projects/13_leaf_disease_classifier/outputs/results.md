### Overall

| model | test set | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|---|
| kNN (colour + LBP + GLCM) | lab (PlantVillage) | 0.866 | 0.803 | 0.823 |
| resnet18 CNN (transfer) | lab (PlantVillage) | 0.972 | 0.963 | 0.965 |
| kNN (colour + LBP + GLCM) | field (PlantDoc) | 0.135 | 0.123 | 0.089 |
| resnet18 CNN (transfer) | field (PlantDoc) | 0.335 | 0.260 | 0.215 |
| CNN + field-adapted head | field (PlantDoc) | 0.438 | 0.379 | 0.377 |
| CNN + field-adapted head | lab (PlantVillage) | 0.956 | 0.946 | 0.940 |

**Accuracy delta, CNN - kNN, lab test set: +0.106** (2703 test photos of leaves never seen in training).

Frozen backbone + new head only: accuracy 0.926, macro-F1 0.905; after fine-tuning the last block: 0.972 / 0.965.

### Recall per class

| class | test photos (lab) | kNN lab | CNN lab | field photos | kNN field | CNN field | CNN adapted, field |
|---|---|---|---|---|---|---|---|
| Bacterial_spot | 316 | 0.93 | 0.96 | 55 | 0.04 | 0.00 | 0.33 |
| Early_blight | 148 | 0.57 | 0.82 | 44 | 0.20 | 0.32 | 0.27 |
| Late_blight | 283 | 0.75 | 1.00 | 55 | 0.20 | 0.87 | 0.75 |
| Leaf_Mold | 140 | 0.64 | 0.96 | 45 | 0.04 | 0.04 | 0.29 |
| Septoria | 262 | 0.88 | 0.99 | 75 | 0.08 | 0.52 | 0.45 |
| Spider_mites | 248 | 0.83 | 0.96 | 1 | 0.00 | 0.00 | 0.00 |
| Target_Spot | 210 | 0.84 | 0.98 | 0 | - | - | - |
| Yellow_Leaf_Curl | 803 | 0.98 | 0.99 | 37 | 0.54 | 0.46 | 0.68 |
| Mosaic_virus | 55 | 0.65 | 0.98 | 27 | 0.00 | 0.00 | 0.26 |
| healthy | 238 | 0.95 | 1.00 | 31 | 0.00 | 0.13 | 0.39 |
