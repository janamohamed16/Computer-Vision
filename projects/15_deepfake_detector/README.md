# 15 · Deepfake / Face-Swap Frame Detector

Classifies face frames as real or manipulated, aggregates to a video
verdict, and shows where the evidence is.

## Results on FaceForensics++ (c23)

**Data.** FaceForensics++ (Rössler et al., ICCV 2019) at c23 compression,
the "high quality" setting most papers report. The first **400 YouTube
identities** are used, with their original video and the four manipulations
of the benchmark: **Deepfakes** and **FaceSwap** (identity swap),
**Face2Face** and **NeuralTextures** (expression re-enactment). From each
video, 10 evenly spaced frames are taken and the largest face is cropped
(Haar cascade, 1.3x box, 224 px; `get_data.py`). This gives 17,068 face
crops from 1,712 videos.

**Split by identity, not by frame.** Target identities are split 70/15/15. A
fake whose source face belongs to another split is dropped, so **no face
appears in two splits**. Random frame splits put frames of the same video in
train and test, and then any detector looks near-perfect.

| split | real frames | fake frames |
|---|---|---|
| train | 2,786 | 10,125 |
| val | 600 | 1,240 |
| test | 599 | 1,718 (232 test videos in all) |

**Model.** EfficientNet-B0 (ImageNet) with class-balanced loss. The new head
is trained on frozen features first, then the last 3 blocks are fine-tuned
for 2 epochs (87 min on a 4-core CPU, `train.py`). The decision threshold is
chosen on the validation identities (`evaluate.py`).

| model | frame ROC-AUC | frame balanced accuracy |
|---|---|---|
| frozen ImageNet features + head | - | 64.9% |
| **fine-tuned EfficientNet-B0** | **0.859** | **77.2%** |

| level (test identities) | n | ROC-AUC | balanced accuracy |
|---|---|---|---|
| frame | 2,317 | 0.859 | 76.8% |
| **video** (mean of its 10 frames) | 232 | **0.901** | **80.6%** |

| test videos | detected | video AUC vs the real videos |
|---|---|---|
| original (real) | 95% passed as real | - |
| Deepfakes | 86% caught | 0.962 |
| Face2Face | 63% caught | 0.895 |
| FaceSwap | 58% caught | 0.876 |
| NeuralTextures | 58% caught | 0.872 |

<img src="outputs/eval/roc.png" width="420"> <img src="outputs/eval/gradcam.jpg" width="230">

**Generalisation to a method never seen in training.** A logistic head on
frozen features is trained twice: once on all four methods, and once on
Deepfakes + Face2Face only. Both are then tested on all four methods (frame
AUC, test identities):

| trained on | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| all four methods | 0.741 | 0.671 | 0.622 | 0.629 |
| Deepfakes + Face2Face only | 0.775 | 0.714 | **0.541** | **0.599** |

**Findings**

* **Use one verdict per video.** Averaging 10 frames raises AUC from 0.86 to
  0.90. Single frames are noisy because of motion blur, profile views and
  compression blocks.
* **Deepfakes is the easiest method** (86% caught). Its blending boundary and
  colour mismatch are visible even at c23. The re-enactment methods only
  change the mouth and expression of the real person, and they are the
  hardest: 58 to 63% caught at a threshold that passes 95% of real videos.
* **Grad-CAM agrees with what each method changes.** The evidence sits on the
  mouth and lower face, where Face2Face and NeuralTextures edit and where the
  Deepfakes mask ends. It does not sit on the background or the hair, which
  would be a shortcut.
* **Detectors do not carry over to new generators.** Dropping FaceSwap and
  NeuralTextures from training brings their AUC down to 0.54 and 0.60, close
  to chance, while the methods seen in training get slightly better. A
  deployed detector must be retested, and usually retrained, for every new
  face-manipulation tool.
* **Compute limits this result.** Published EfficientNet detectors reach
  about 0.95 to 0.98 frame AUC on FF++ c23, with all 1,000 identities, more
  frames, a GPU and tens of epochs. Here it is 400 identities, 10 frames
  each, and 2 fine-tuning epochs on a CPU. The validation curve was still
  improving ([`outputs/ffpp/curves_finetune.png`](outputs/ffpp/curves_finetune.png)),
  so more epochs are the first thing to add.

The trained model (fp16) is [`outputs/ffpp/model.pt`](outputs/ffpp/model.pt).
Full numbers are in [`outputs/eval/results.json`](outputs/eval/results.json)
and [`outputs/ffpp/report.json`](outputs/ffpp/report.json).

```bash
pip install -r requirements.txt
python get_data.py --ids 400 --frames 10                     # FF++ c23 -> data/faces + data/split.csv
python train.py data/split.csv -o runs/ffpp --arch efficientnet_b0 --img-size 224 --fine-tune-epochs 2
python evaluate.py runs/ffpp data/split.csv -o outputs/eval
python predict_video.py clip.mp4 --model outputs/ffpp/model.pt
```

## Synthetic faces (pipeline check)

### Pipeline
* `extract_faces.py`: sample frames → face detection (bundled Haar cascade,
  or YuNet with `--yunet`) → square crops with context margin (blending
  seams live at the face border) → ImageFolder. **Split by video / source
  identity, never by frame** (frames of one video are near-duplicates, so a
  frame-level split leaks). Understands the FaceForensics++ folder layout.
* `train.py`: transfer-learned CNN (EfficientNet-B0 by default), with
  `--balance loss|sampler` for FF++'s 1:4 real:fake ratio; model selection
  by balanced accuracy.
* `predict_video.py`: **frame-level** fake probability → **video-level**
  majority vote (and mean-probability verdict).
* Stretch goal: **Grad-CAM** and **occlusion maps** on the most suspicious frame.

### Run
```bash
python extract_faces.py /data/FaceForensics --ffpp --compression c23 -o data/ffpp
python train.py data/ffpp -o runs/ffpp --epochs 6 --fine-tune-epochs 4 --balance loss
python predict_video.py videos/ --labels --model runs/ffpp/model.pt -o outputs/
python demo.py     # synthetic face-swap crops and clips, ~1 min
```

### Results (synthetic data: a pipeline check, not a benchmark)

Synthetic "faces" with pasted, recoloured, resampled inner regions:
frame classifier 100 % on held-out crops; video level 6/8 because two real
clips were flagged after MP4 compression. That is the real-world lesson:
compression artifacts resemble manipulation traces, so train and test on
the same compression level (c23 vs c40 in FF++) and report cross-compression
results.

| Fake clip: Grad-CAM | Fake clip: occlusion map |
|---|---|
| <img src="outputs/explain/fake_0_gradcam.jpg" width="420"> | <img src="outputs/explain/fake_0_occlusion.jpg" width="420"> |

| Real clip: Grad-CAM | Training curves |
|---|---|
| <img src="outputs/explain/real_0_gradcam.jpg" width="420"> | <img src="outputs/run/history.png" width="420"> |

Console output of `python demo.py`:

```text
classes: ['fake', 'real'] | train 240 | val 60
val accuracy 1.000 | balanced 1.000 | macro-F1 1.000
real_0.mp4: real (0/10 frames, mean p_fake 0.29)
real_1.mp4: real (0/10 frames, mean p_fake 0.28)
real_2.mp4: fake (7/10 frames, mean p_fake 0.54)
real_3.mp4: fake (9/10 frames, mean p_fake 0.61)
fake_0.mp4: fake (10/10 frames, mean p_fake 0.77)
fake_1.mp4: fake (10/10 frames, mean p_fake 0.78)
fake_2.mp4: fake (10/10 frames, mean p_fake 0.78)
fake_3.mp4: fake (10/10 frames, mean p_fake 0.76)
video-level accuracy: 0.75  (Grad-CAM / occlusion maps in outputs/explain)
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`run/report.json`](outputs/run/report.json), [`run/model.pt`](outputs/run/model.pt). Re-running `python demo.py` regenerates all of them.

## Data and ethics
FaceForensics++ requires an access request and has terms of use; read them
before committing. Report frame-level and video-level AUC, cross-method
generalisation (train on some manipulation methods, test on the others),
and include the Grad-CAM figures.
