# 13 · Egyptian Crop Leaf-Disease Classifier

Classifies leaf diseases from phone photos and compares a classical
baseline with a transfer-learned CNN on the same split.

## Pipeline
* `classical.py` (Week 11): segment the leaf (Otsu on saturation) → HSV
  colour histograms, uniform **LBP** texture histogram, **GLCM** statistics,
  lesion share → standardise → **kNN** (k and weighting chosen by
  cross-validation).
* `train_cnn.py` (Week 12): **frozen ImageNet backbone + new head**
  (`resnet18` by default; `mobilenet_v3_small` / `efficientnet_b0`
  available), optional fine-tuning of the whole network
  (`--fine-tune-epochs`).
* `compare.py`: runs both on the identical stratified split and writes
  `comparison.md` with the **accuracy delta** and per-class recall.
* Stretch goal: `app.py`, a **Gradio** app (prediction + Grad-CAM + advice) ready
  for a free Hugging Face Space.

## Run
```bash
python compare.py data/plantvillage_tomato -o runs/compare --arch resnet18 --epochs 8
python app.py --model runs/compare/cnn/model.pt
python demo.py          # synthetic leaves, small CNN, ~1 min on CPU
```
Data layout: one folder per class (`data/healthy/*.jpg`, `data/early_blight/*.jpg`, ...),
or `train/` and `val/` sub-folders.

## Results (synthetic data: a pipeline check, not a benchmark)

5 synthetic classes: kNN 0.85, small CNN 1.00 (delta +0.15).

| kNN confusion matrix | CNN confusion matrix |
|---|---|
| <img src="outputs/compare/knn/confusion_matrix.png" width="420"> | <img src="outputs/compare/cnn/confusion_matrix.png" width="420"> |

| CNN training curves |
|---|
| <img src="outputs/compare/cnn/history.png" width="420"> |

Console output of `python demo.py`:

```text
classes: ['early_blight', 'healthy', 'late_blight', 'leaf_mold', 'powdery_mildew'] | train 160 | val 40
val accuracy 1.000 | balanced 1.000 | macro-F1 1.000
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
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`compare/comparison.md`](outputs/compare/comparison.md), [`compare/cnn/model.pt`](outputs/compare/cnn/model.pt), [`compare/knn/knn.joblib`](outputs/compare/knn/knn.joblib). Re-running `python demo.py` regenerates all of them.

## Your data
PlantVillage (Kaggle) tomato subset for training; add 50-100 self-captured
local leaves (tomato, date palm) as a separate **field test set**: lab
photos on plain backgrounds generalise poorly to the field, and showing
that gap (and what fine-tuning on a few local images does) is the
interesting result. Report accuracy, macro-F1 and the confusion matrix.

### Hugging Face Space
Create a Gradio Space, upload `app.py`, the `cvcommon/` folder (inside this project), `model.pt`
and a `requirements.txt` with `torch torchvision opencv-python-headless gradio`;
set `MODEL_PATH=model.pt`.
