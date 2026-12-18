# 13 · Egyptian Crop Leaf-Disease Classifier

Diagnoses **tomato leaf diseases** from a photo. Tomato is one of Egypt's
largest vegetable crops, and early blight, late blight, leaf curl virus and
spider mites are among its most common problems. Following the brief, the
project compares a **classical colour/texture + kNN baseline** (Week 11) with
a **transfer-learned CNN** (Week 12), reports the accuracy delta, and then
tests both on **real field photos** to measure how far lab accuracy carries
over to the field.

| | |
|---|---|
| Data | PlantVillage tomato: 18,160 photos, 10 classes (9 diseases + healthy); PlantDoc tomato: 744 field photos |
| Split | grouped by **physical leaf**: 70 / 15 / 15 train/val/test, so no leaf appears in two splits |
| Best model | ResNet-18 (ImageNet), frozen backbone + new head, then the last block fine-tuned |
| Lab test | **97.2 %** accuracy, macro-F1 0.965 (kNN: 86.6 %, 0.823): **delta +10.6 points** |
| Field test | 33.5 % accuracy; 43.8 % after adapting the head with 374 field photos |
| Compute | about 25 min on a 4-core CPU, no GPU |

## Data

* **PlantVillage** (Hughes & Salathé 2015, CC BY-SA 3.0), the authors' own
  copy on Hugging Face (`mohanty/PlantVillage`). `get_data.py` extracts the
  10 tomato classes in colour. PlantVillage photographs each physical leaf
  several times, and its `leaf-map.json` records which photos show the same
  leaf. With a random split, photos of one leaf land in both train and test
  and inflate the score. **This project splits by leaf** (9,589 leaves,
  70/15/15 per class): 12,729 train / 2,728 val / 2,703 test photos.
* **PlantDoc** (Singh et al. 2020, CC BY-SA 4.0, `Project-AgML/plant_doc_classification`)
  has leaf crops from real field and web photos, with cluttered backgrounds,
  shadows and several leaves per image. Its 9 tomato classes that also exist
  in PlantVillage (744 photos) are split 50/50 into `field_train` (374, only
  used for the adaptation experiment) and `field_test` (370, never trained
  on). Target spot has no PlantDoc class, and spider mites has only 2 photos.

## Pipeline

1. **`classical.py`, the baseline (Week 11).** The leaf is segmented from its
   background (Otsu threshold on saturation, largest component, holes filled).
   From the leaf pixels it computes a 106-dimensional descriptor: HSV colour
   histograms (disease changes colour), a uniform **LBP** texture histogram
   (spots, mosaic and mildew texture), **GLCM** contrast, homogeneity, energy
   and entropy in 3 directions, and the lesion share (the fraction of the
   leaf that is not healthy green). Features are standardised and classified
   with **kNN**. k and the weighting are chosen on the validation split
   (k=5, distance-weighted), and the final model is fitted on train+val.
2. **`train_cnn.py`, transfer learning (Week 12).** An ImageNet-pretrained
   **ResNet-18** is used with its classifier replaced by a new 10-class head.
   * Stage 1, **frozen backbone + new head**, exactly as in the brief. The
     backbone is frozen, so every image is passed through it once and its
     512-d features are cached. The head is then trained on the cache for 60
     epochs (AdamW, cosine schedule, best epoch by validation balanced
     accuracy). This is the same model as training the head inside the
     network, but about 30x faster on a CPU
     (`cvcommon/transfer.py`).
   * Stage 2 (extra): the last residual block (`layer4`) is unfrozen and
     fine-tuned for 2 epochs with augmentation (random resized crop, flips,
     colour jitter, lr 1e-4).
3. **`evaluate.py`** scores both models on the lab test split and the
   field photos, runs the field-adaptation experiment, and draws the
   confusion matrices, Grad-CAM maps and error gallery.
4. **`app.py`**, the stretch goal: a **Gradio** app for a free Hugging Face
   Space. It shows the top 3 diagnoses, a Grad-CAM map and short advice for
   each class.

## Results

### Lab test set: the accuracy delta (2,703 photos of unseen leaves)

| model | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| kNN on colour + LBP + GLCM | 0.866 | 0.803 | 0.823 |
| ResNet-18, frozen backbone + new head | 0.926 | 0.900 | 0.905 |
| ResNet-18, + last block fine-tuned | **0.972** | **0.963** | **0.965** |

**CNN minus kNN: +10.6 accuracy points and +14.2 macro-F1 points.** The
frozen backbone alone already beats the hand-crafted features by 6 points.
Fine-tuning one block adds another 4.6, because ImageNet features are not
tuned to the fine texture of leaf lesions.

| kNN confusion matrix | ResNet-18 confusion matrix |
|---|---|
| <img src="outputs/confusion_knn_lab.png" width="420"> | <img src="outputs/confusion_cnn_lab.png" width="420"> |

Per-class recall on the lab test set (kNN → CNN): early blight 0.57 → 0.82,
leaf mold 0.64 → 0.96, mosaic virus 0.65 → 0.98, late blight 0.75 → 1.00.
The kNN mainly confuses the diseases that look like brown spots (early
blight, target spot, bacterial spot, septoria). Its colour and texture
statistics are similar, and only the *shape and arrangement* of the lesions
(concentric rings in early blight, small dark specks in bacterial spot)
separate them, which the CNN learns. **Early blight remains the hardest
class for both models** (CNN recall 0.82). The CNN confuses it mainly with
late blight (14 of 148) and target spot (6). Both produce dark, spreading
lesions on older leaves, and the two blights are also confused in the field
by eye.

Training curves: [head](outputs/curves_head.png), [fine-tuning](outputs/curves_finetune.png).
The CNN's most confident mistakes are in [errors_lab.jpg](outputs/errors_lab.jpg).

### Real field photos (PlantDoc): the lab-to-field gap

| model | field accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| kNN | 0.135 | 0.123 | 0.089 |
| ResNet-18 (lab-trained) | 0.335 | 0.260 | 0.215 |
| ResNet-18 + head re-trained with 374 field photos | **0.438** | **0.379** | **0.377** |
| (same adapted model, back on the lab test set) | 0.956 | 0.946 | 0.940 |

This is the most important result of the project. **A model that scores
97 % on PlantVillage scores 34 % on real field photos.** PlantVillage leaves
are cut off the plant and photographed one at a time on a plain table under
even light. In the field there are other leaves, soil and hands in the
frame, plus shadows and blur. The classical kNN collapses completely (13 %),
because its leaf segmentation and colour histograms assume a plain background.
The CNN keeps some skill on the visually distinctive classes (late blight
0.87, septoria 0.52, leaf curl virus 0.46). It fails on bacterial spot, leaf
mold and mosaic virus. **Late blight becomes the model's default answer in
the field**: 173 of the 370 field photos are predicted as late blight,
including 31 of 45 leaf-mold photos. Dark, irregular, cluttered field
backgrounds resemble the large dark lesions of late blight more than
anything else the model saw in the lab (see
[the field confusion matrix](outputs/confusion_cnn_field.png)).

Re-training only the classifier head on 374 field photos (mixed with 3,000
lab photos, field photos up-weighted 3x, fixed 40 epochs with no tuning on
the field test set) raises field accuracy by 10 points and costs only 1.6
points on the lab set. The practical lesson for a deployment in Egypt:
**collect and label a few hundred local field photos**. They are worth more
than further tuning on PlantVillage, and the brief's suggestion to add
self-captured local leaves turns out to be essential, not optional.

### Where the model looks (Grad-CAM)

Lab test leaves, one per class (all correct):

<img src="outputs/gradcam_lab.jpg" width="860">

Field photos. Top row: correctly diagnosed. Bottom row: wrong.

<img src="outputs/gradcam_field.jpg" width="860">

On the lab photos the heat sits on the lesions. On the field photos it often
spreads to the background or to neighbouring leaves, which shows that the
model has partly learned the PlantVillage photo setup and not only the
disease.

All numbers: [results.md](outputs/results.md), [results.json](outputs/results.json),
[report_cnn.json](outputs/report_cnn.json), [report_knn.json](outputs/report_knn.json).

## Run

```bash
pip install -r requirements.txt
python demo.py                 # everything: download (2.2 GB), kNN, CNN, evaluation (~30 min CPU)

# or step by step
python get_data.py                                        # data/split.csv, data/field_split.csv
python classical.py data/split.csv -o runs/knn            # kNN baseline (~1 min)
python train_cnn.py data/split.csv -o runs/cnn --arch resnet18 --fine-tune-epochs 2   # ~20 min
python evaluate.py --knn runs/knn --cnn runs/cnn -o outputs

python app.py                  # Gradio web app on http://127.0.0.1:7860 (uses outputs/model.pt)
```

`outputs/model.pt` is the trained ResNet-18, stored in half precision
(22 MB, same predictions).

### Hugging Face Space (stretch goal)

Create a Gradio Space and upload `app.py`, the `cvcommon/` folder,
`outputs/model.pt` (as `model.pt`) and a `requirements.txt` containing
`torch torchvision opencv-python-headless gradio`. Set the Space variable
`MODEL_PATH=model.pt`.

## Limitations and next steps

* **The field gap.** Lab accuracy says little about field use. Next steps:
  fine-tune the whole network on field photos, add background augmentation
  (paste PlantVillage leaves onto field backgrounds), and collect labelled
  local photos (Egyptian tomato fields and date palms).
* PlantDoc labels are noisy (several leaves per crop, some mislabelled
  images), and the field set is small (370 test photos, 1 spider-mite photo),
  so field numbers have wide confidence intervals (about ±5 points).
* Some PlantVillage photos may not be in `leaf-map.json`. Those are treated
  as their own leaf, so a small amount of leakage between splits is possible.
* No date-palm data: no public labelled date-palm leaf-disease dataset was
  available. The same pipeline applies unchanged once one is collected.

## Files

| file | what it does |
|---|---|
| `get_data.py` | downloads PlantVillage and PlantDoc, writes the leaf-grouped split CSVs |
| `classical.py` | leaf segmentation, colour/LBP/GLCM features, kNN |
| `train_cnn.py` | transfer learning (`cvcommon/transfer.py`: cached-feature head, then fine-tuning) |
| `evaluate.py` | lab and field evaluation, field adaptation, Grad-CAM, figures and tables |
| `app.py` | Gradio web app |
| `demo.py` | runs everything end to end |
| `synthetic.py`, `compare.py` | tiny synthetic dataset and an ImageFolder comparison, used by the unit tests |
