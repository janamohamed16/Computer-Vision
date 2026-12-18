# Computer Vision: Capstone & Portfolio Projects

Working implementations of all **18 projects** from the CSE381 / CSE5635
*Capstone & Portfolio Project Catalog*: classical geometry and image
processing in Tier 1, calibration / ISP / background modelling in Tier 2,
and learned methods (transfer learning, density regression) in Tier 3.

Every project:

* is a self-contained folder under [`projects/`](projects) with its own README;
* runs **today, without collecting data**: `python demo.py` generates a
  synthetic dataset with ground truth, runs the full pipeline and prints
  measured accuracy;
* has a command-line tool for your **own photos / videos / public datasets**;
* implements the catalog's **stretch goal**;
* is covered by the test suite (`pytest`, 20 tests, about 30 s on a laptop CPU).

The synthetic data only proves the pipeline works end to end. The real
capstone work is collecting your own photos / footage (or downloading the
public dataset named in each brief), tuning, and reporting results on them;
each README lists exactly what to capture and how to run on it.

## The projects

| # | Project | Tier | Core techniques | Stretch goal |
|---|---------|------|-----------------|--------------|
| 01 | [Document & ID scanner](projects/01_document_scanner) | 1 | Canny, contour quad, homography, adaptive threshold | Hough-line corners, batch to (searchable) PDF |
| 02 | [Ring-Road lane detector](projects/02_lane_detector) | 1 | Canny, ROI, HoughLinesP, slope split, EMA smoothing | Lane-departure warning, day/night robustness report |
| 03 | [Panorama stitcher](projects/03_panorama_stitcher) | 1 | SIFT/ORB, ratio test, RANSAC homography, multi-band blending | N images with automatic ordering |
| 04 | [Egyptian coin counter](projects/04_coin_counter) | 1 | HoughCircles, ArUco scale calibration, size binning | Colour check (gold / silver / bimetal) |
| 05 | [Bubble-sheet grader](projects/05_bubble_sheet_grader) | 1 | Marker homography, adaptive threshold, contours, fill ratio | Flags blank / multiple / ambiguous marks; item analysis |
| 06 | [Court top-down view](projects/06_court_topdown_view) | 1 | Line segmentation, Hough, template matching, homography | Project players onto the tactical diagram |
| 07 | [Smart parking counter](projects/07_parking_occupancy) | 2 | Bay ROIs, edge density, MOG2, temporal hysteresis | Occupancy log + occupancy-rate chart |
| 08 | [Produce sizer](projects/08_produce_sizer) | 2 | Calibration, metric plane homography, Otsu + GrabCut | Ripeness grade by colour |
| 09 | [ID & luggage-tag rectifier](projects/09_id_tag_rectifier) | 2 | Rectification + white balance, illumination flattening, CLAHE | Tesseract OCR + character accuracy |
| 10 | [HDR fusion](projects/10_hdr_fusion) | 2 | Linearisation, weighted radiance merge, Reinhard & Durand tone mapping | Ghost removal |
| 11 | [Build-your-own ISP](projects/11_isp_demo) | 2 | Black level, demosaic, white balance, CCM, gamma; Streamlit app | Side-by-side with the phone JPEG |
| 12 | [AR exhibit guide](projects/12_ar_exhibit_guide) | 2 | ArUco, solvePnP (IPPE), projected info cards | Multiple markers with different content |
| 13 | [Leaf-disease classifier](projects/13_leaf_disease_classifier) | 3 | Colour/LBP/GLCM + kNN vs frozen-backbone CNN | Gradio app for Hugging Face Spaces |
| 14 | [Arabic OCR](projects/14_arabic_ocr) | 3 | Binarisation, connected components with dot merging, CNN (AHCD) | Full-word reader with word accuracy |
| 15 | [Deepfake frame detector](projects/15_deepfake_detector) | 3 | Face crops, transfer CNN, video-level majority vote | Grad-CAM and occlusion maps |
| 16 | [Junction vehicle counter](projects/16_vehicle_counter) | 3 | MOG2, morphology, tracking, line crossing, crop CNN | Speed from the calibrated ground plane |
| 17 | [Crowd density estimator](projects/17_crowd_density) | 3 | Texture regression, LoG blobs, CSRNet density regression | Rate-of-increase alarm on video |
| 18 | [Medical screening classifier](projects/18_medical_screening) | 3 | Transfer CNN, class weighting, P/R, ROC, threshold choice | Recall stratified by severity grade; occlusion maps |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # all projects, ~30 s
cd projects/03_panorama_stitcher && python demo.py     # any project: results in ./outputs/
```

Tier 1-2 projects only need NumPy + OpenCV. Tier 3 needs PyTorch (CPU is
fine for the demos; use a GPU or Colab/Kaggle for real training).

## Repository layout

```
cvcommon/            shared helpers (no project logic)
  geometry.py        corner ordering, quad detection, Hough-line quads, rectification
  docquad.py         document/card quad finder (projects 01, 09)
  calib.py           chessboard calibration, ArUco helpers, plane homographies
  io.py              image/video IO, labels
  dl.py              transfer learning: models, training loop, imbalance handling,
                     metrics, confusion matrix, Grad-CAM, occlusion maps
projects/NN_name/    one folder per project: pipeline module(s), synthetic.py, demo.py, README.md
tests/               pytest suite (synthetic data, CPU)
```

Each script adds the repository root to `sys.path`, so `cvcommon` works
without installing anything. If you split a project into its own repo, copy
`cvcommon/` alongside it.

## Data

No datasets are committed. Generated demo data and outputs go to
`projects/*/outputs/` (git-ignored). Public datasets referenced by the briefs:
PlantVillage (13), AHCD / Hijja (14), FaceForensics++ (15, requires an access
request; read its terms), ShanghaiTech (17), APTOS 2019 or Chest X-ray
Pneumonia (18), all on Kaggle or their official pages. Project 16 and 7 work
on your own fixed-camera footage.
