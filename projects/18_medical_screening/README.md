# 18 · Medical Imaging Screening Classifier

Screens **retinal fundus photos for diabetic retinopathy**: normal (no
retinopathy) vs abnormal (any grade), evaluated the way a screening tool
should be: sensitivity first, at an operating point chosen before seeing the
test set, with recall reported **per severity grade**.

| | |
|---|---|
| Data | APTOS 2019: 3,662 clinically graded fundus photos (grade 0-4) |
| Split | 70 / 15 / 15 train/val/test, stratified **by grade** |
| Model | EfficientNet-B0 (ImageNet), frozen backbone + new head, then the last 3 blocks fine-tuned; class-weighted loss |
| Test (554 photos) | **ROC-AUC 0.994**, accuracy 96.4 %, sensitivity 95.0 %, specificity 97.8 % |
| Mild DR (grade 1) | recall 91 % at 0.5, **95 %** at the threshold chosen on validation |
| Compute | about 50 min on a 4-core CPU, no GPU |

## Data

**APTOS 2019 Blindness Detection** (Asia Pacific Tele-Ophthalmology Society,
Kaggle 2019): fundus photos from rural eye camps, each graded by clinicians
on the international scale 0 (no DR), 1 (mild), 2 (moderate), 3 (severe),
4 (proliferative). `get_data.py` downloads the 224 x 224 copy on Hugging Face
(`bumbledeep/aptos`) and writes `data/split.csv`. Normal = grade 0 (1,805
photos), abnormal = grades 1-4 (1,857). The split is stratified by grade,
so the test set has every grade in proportion: 272 normal, and 56 / 151 / 30
/ 45 photos of grades 1 / 2 / 3 / 4. The grade stays in the CSV so recall
can be broken down by severity.

## Pipeline

1. **`train.py`**: ImageNet-pretrained **EfficientNet-B0** with a new 2-class head.
   * Stage 1, frozen backbone + new head: features are cached once and the
     head is trained for 40 epochs (AdamW, cosine schedule) with a
     **class-weighted loss**; the best epoch is picked by validation
     balanced accuracy (`cvcommon/transfer.py`).
   * Stage 2: the last 3 blocks are unfrozen and fine-tuned for 4 epochs
     with augmentation (random resized crop, flips, colour jitter). The
     fine-tuned weights are kept only if validation improves.
2. **`evaluate.py`** chooses three operating points **on the validation
   set** (0.5, Youden's J, and the threshold reaching 95 % sensitivity),
   then applies them unchanged to the test set. It reports sensitivity,
   specificity, precision, ROC and precision-recall curves, a confusion
   matrix per threshold, **recall per grade**, and **occlusion maps**
   (Week 12) for caught and missed cases.

## Run
```bash
python get_data.py                                   # APTOS -> data/aptos, data/split.csv
python train.py data/split.csv -o runs/aptos --arch efficientnet_b0 --img-size 224 \
       --fine-tune-epochs 4 --unfreeze-blocks 3
python evaluate.py runs/aptos/model.pt data/split.csv -o outputs/eval
```
The trained weights are in [`outputs/model.pt`](outputs/model.pt) (fp16, 8 MB).

## Results (test set, 554 photos, never used for training or threshold choice)

Test set: 554 photos. ROC-AUC 0.994 (val 0.991).

| threshold (chosen on val) | t | sensitivity | specificity | precision (abnormal) | accuracy | balanced acc. |
|---|---|---|---|---|---|---|
| default 0.5 | 0.50 | 0.950 | 0.978 | 0.978 | 0.964 | 0.964 |
| Youden (val) | 0.23 | 0.965 | 0.971 | 0.971 | 0.968 | 0.968 |
| sensitivity 95% (val) | 0.55 | 0.947 | 0.978 | 0.978 | 0.962 | 0.962 |

Recall by severity grade (test):

| threshold | grade 1 (n=56) | grade 2 (n=151) | grade 3 (n=30) | grade 4 (n=45) | grade 0 specificity |
|---|---|---|---|---|---|
| default 0.5 | 0.91 | 0.95 | 1.00 | 0.98 | 0.98 |
| Youden (val) | 0.95 | 0.96 | 1.00 | 0.98 | 0.97 |
| sensitivity 95% (val) | 0.91 | 0.94 | 1.00 | 0.98 | 0.98 |

The frozen-backbone model alone (stage 1) reached 95.3 % test accuracy;
fine-tuning the last blocks added 1.1 points.

**What the numbers say.**
- At the default threshold the model misses **14 of 282** abnormal eyes and
  wrongly flags 6 of 272 healthy ones. For screening, a miss is the costly
  error, so the threshold matters more than the last point of accuracy.
- The **Youden threshold** chosen on validation (0.23) moves the test
  operating point to 96.5 % sensitivity at 97.1 % specificity, and mild
  retinopathy recall goes from 91 % to 95 %. The "95 % sensitivity"
  threshold chosen on validation (0.55) lands at 94.7 % on test: a reminder
  that a threshold tuned on 546 photos does not transfer exactly.
- Recall rises with severity: grades 3 and 4 are caught almost always
  (100 % and 98 %); the misses are mostly **grade 1 and 2**, where the
  signs are a few microaneurysms or small haemorrhages. That is exactly the
  pattern the per-grade report exists to show, and the hardest part of real
  DR screening.
- The occlusion maps show the model's evidence on the lesions (bright hard
  exudates, haemorrhages) in caught cases. In the missed cases the photos
  look almost normal at 224 px and the maps are diffuse: higher-resolution
  input (APTOS originals are 2-3 k px) is the obvious next step.

| ROC and precision-recall (thresholds marked) | Recall by severity grade |
|---|---|
| <img src="outputs/eval/roc_pr.png" width="430"> | <img src="outputs/eval/recall_by_grade.png" width="400"> |

| Confusion matrix, threshold 0.5 | Confusion matrix, Youden threshold |
|---|---|
| <img src="outputs/eval/confusion_default_05.png" width="380"> | <img src="outputs/eval/confusion_Youden.png" width="380"> |

Occlusion maps (Week 12): red = the region whose masking most lowers the
"abnormal" probability. Top rows: caught cases; bottom rows: missed ones.

<img src="outputs/eval/occlusion_grid.jpg" width="700">

| Training curves: head on frozen features | Fine-tuning the last 3 blocks |
|---|---|
| <img src="outputs/curves_head.png" width="420"> | <img src="outputs/curves_finetune.png" width="420"> |

Files: [`outputs/eval/results.md`](outputs/eval/results.md),
[`outputs/eval/evaluation.json`](outputs/eval/evaluation.json) (every
number above), [`outputs/report_train.json`](outputs/report_train.json).
`demo.py` still runs the whole pipeline on synthetic fundus images in two
minutes, as a quick check that everything is installed.

## Your data and responsible use
This is a teaching and research prototype, not a medical device. APTOS is
one source (Aravind Eye Hospital, India), graded once per image, and the
grades are known to be noisy, especially between grades 0, 1 and 2. A real
screening programme would need validation on its own cameras and
population, and a clinician reviewing every positive. The chest X-ray
pneumonia dataset (an ImageFolder) also works with `train.py` and
`evaluate.py`.
