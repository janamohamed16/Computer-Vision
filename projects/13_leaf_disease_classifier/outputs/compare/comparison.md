| model | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| kNN (colour + LBP + GLCM) | 0.850 | 0.850 | 0.848 |
| CNN (smallcnn, trained from scratch) | 1.000 | 1.000 | 1.000 |

**Accuracy delta (CNN - kNN): +0.150** on 40 validation images.

Per-class recall:

| class | kNN | CNN |
|---|---|---|
| early_blight | 0.88 | 1.00 |
| healthy | 0.75 | 1.00 |
| late_blight | 0.62 | 1.00 |
| leaf_mold | 1.00 | 1.00 |
| powdery_mildew | 1.00 | 1.00 |
