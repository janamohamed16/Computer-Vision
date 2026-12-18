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

## Synthetic results (pipeline check only)
Synthetic "faces" with pasted, recoloured, resampled inner regions:
frame classifier 100 % on held-out crops; video level 6/8 because two real
clips were flagged after MP4 compression. That is the real-world lesson:
compression artifacts resemble manipulation traces, so train and test on
the same compression level (c23 vs c40 in FF++) and report cross-compression
results.

## Data and ethics
FaceForensics++ requires an access request and has terms of use; read them
before committing. Report frame-level and video-level AUC, cross-method
generalisation (train on some manipulation methods, test on the others),
and include the Grad-CAM figures.
