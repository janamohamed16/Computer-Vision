# 15 · Deepfake / Face-Swap Frame Detector

Classifies face frames as real or manipulated, aggregates to a video
verdict, and shows where the evidence is.

## Pipeline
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

## Run
```bash
python extract_faces.py /data/FaceForensics --ffpp --compression c23 -o data/ffpp
python train.py data/ffpp -o runs/ffpp --epochs 6 --fine-tune-epochs 4 --balance loss
python predict_video.py videos/ --labels --model runs/ffpp/model.pt -o outputs/
python demo.py     # synthetic face-swap crops and clips, ~1 min
```

## Results (synthetic data: a pipeline check, not a benchmark)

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
