# 18 · Medical Imaging Screening Classifier

Normal vs abnormal classification of medical images (diabetic retinopathy
from fundus photos, or pneumonia from chest X-rays), evaluated the way a
screening tool should be.

## Pipeline
* `data.py`: APTOS 2019 → binary ImageFolder (grade 0 = normal, 1-4 =
  abnormal), split stratified **by grade**, fundus border crop, optional
  Ben Graham local-colour normalisation; grades kept in `manifest.csv`.
  The chest X-ray dataset is already an ImageFolder.
* `train.py`: **frozen pretrained backbone + new head** (ResNet-50 default),
  **class-weighted loss** for the imbalance, model selection by balanced accuracy.
* `evaluate.py` (Week 11): confusion matrix, precision / recall,
  sensitivity / specificity, ROC-AUC, at 0.5 **and** at the threshold that
  reaches a target sensitivity (screening should not miss disease);
  **occlusion maps** for confident true positives and for missed cases (Week 12).
* Stretch goal: **recall stratified by severity grade**.

## Run
```bash
python data.py aptos /data/aptos2019 -o data/aptos --size 384 --ben-graham
python train.py data/aptos -o runs/aptos --epochs 8 --fine-tune-epochs 3
python evaluate.py runs/aptos/model.pt data/aptos/val --manifest data/aptos/manifest.csv \
       --target-sensitivity 0.95 -o runs/aptos/eval
python demo.py    # synthetic fundus images, ~2 min on CPU
```

## Synthetic results (pipeline check only)
Imbalanced synthetic set (50 % normal): AUC 0.91; at 0.5, sensitivity 0.70
and specificity 1.00; at the 95 %-sensitivity threshold, sensitivity 0.96
and specificity 0.43. Per grade: grades 2-4 all caught, **grade 1 (mild)
missed entirely**: exactly the pattern the stratified report is meant to
expose, and why "accuracy" alone is misleading.

## Your data and responsible use
APTOS 2019 (Kaggle) or Chest X-ray Pneumonia (Kaggle). This is a teaching /
research prototype, not a medical device. In the write-up, report per-grade
recall, the operating point you would choose and why, and dataset
limitations (single source, label noise).
