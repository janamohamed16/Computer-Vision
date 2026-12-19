# Computer Vision: Capstone & Portfolio Projects

Working implementations of all **18 projects** from the CSE381 / CSE5635
*Capstone & Portfolio Project Catalog*: classical geometry and image
processing in Tier 1, calibration / ISP / background modelling in Tier 2,
and learned methods (transfer learning, density regression) in Tier 3.

Every project:

* is a self-contained folder under [`projects/`](projects), with its own
  README written as a short report: data, method, results, failure cases and
  what to try next;
* is **evaluated on a public real-world dataset**, with a proper split
  (by identity, video, day, leaf or writer group where the data allows it, so
  test images never leak from training);
* commits its results (tables, figures, and small trained models) in
  `projects/*/outputs/`, and shows them in its README;
* also keeps a synthetic demo (`python demo.py`), which checks the whole
  pipeline in seconds with exact ground truth, and the test suite
  (`pytest`, 20 tests).

Everything was trained and evaluated on a 4-core CPU, without a GPU.

## Results on real data

| # | Project | Dataset (test set) | Headline result |
|---|---|---|---|
| 01 | Document scanner | MIDV-2020 + MIDV-500 (573 phone photos) | learned segmenter: 60% of photos within 2% corner error (classical 15%), median error 1.7% |
| 02 | Lane detector | TuSimple (233 test clips) | ego-lane point accuracy 15% (hand-set) → 55% (tuned + vanishing-point extension); departure decision agrees 88% |
| 03 | Panorama stitcher | UDIS-D (1,106 pairs) | overlap PSNR 23.0 dB (SIFT + ECC refinement) vs 12.9 dB unaligned |
| 04 | Coin counter | Eurocoin Vision (26 photos, 220 coins) | Faster R-CNN 96% precision / 90% recall vs Hough 86% / 100% |
| 05 | Bubble-sheet grader | UConn ballot bubbles (10,652) | mark decision 99.3% (CNN) vs 87.0% (fixed fill ratio) |
| 06 | Court top-down view | TennisCourtDetector (400 frames) | median keypoint error 2.1 px; 80% of frames within 5 px |
| 07 | Parking occupancy | PKLot (3 car parks, later days) | CNN 90 to 99.8% of bays correct on later days (edge threshold 76 to 89%); 81 to 97% on an unseen car park |
| 08 | Produce sizer | Sapota grades (6,010 photos) | 95.1% grade accuracy with the background hidden (the background alone gives 97.7%: a shortcut) |
| 09 | ID-tag rectifier | MIDV-2020 (276 photos) | date-of-birth OCR 12% of digits with classical corners, 53% with learned corners, 68% with perfect corners |
| 10 | HDR fusion | MEFLUT (60 scenes) | Mertens fusion MEF-SSIM 0.943 vs 0.939 for the best single frame |
| 11 | Build-your-own ISP | Pixel DNGs (33 RAW files) | 39 dB PSNR and 2.6 Delta E against LibRaw |
| 12 | AR exhibit guide | ICRA 2020 AprilTag benchmark | AprilTag-3 corners 0.15 px error vs 0.25 px for OpenCV ArUco sub-pixel |
| 13 | Leaf-disease classifier | PlantVillage tomato + PlantDoc field photos | 97.2% lab (kNN 86.6%); 33.5% on field photos |
| 14 | Arabic OCR | Hijja (7,141 children's letters) | letters 89.4%; word reader 82% letters, 82% words with a lexicon |
| 15 | Deepfake detector | FaceForensics++ c23 (unseen identities) | video AUC 0.90; unseen methods fall to 0.54 to 0.60 |
| 16 | Vehicle counter | UA-DETRAC (8 videos, 474 vehicles) | crossings 83% precision / 87% recall (pretrained detector) vs 76% / 74% (MOG2) |
| 17 | Crowd density | ShanghaiTech B (316) + Mall video | CNN MAE 14.1 (classical 54); on an unseen camera the rate alarm tracks the true rate (r = 0.92) |
| 18 | Medical screening | APTOS 2019 retina photos | sensitivity 95.0% at 97.8% specificity |

Each README explains the numbers, including where the method fails.

## Extras beyond the catalogue

Five projects got an extra feature on top of the catalogue brief. Each one is
tested on real data and has its own section in that project's README.

| # | Extra | Result |
|---|---|---|
| 04 | [Spot fake and foreign coins](projects/04_coin_counter#spotting-fake-and-foreign-coins-fakespy) | Colour judged against the other coins in the photo catches 83% of real Indonesian coins and about 2/3 of nickel-plated or off-colour fakes, at about 4% false alarms. Classifier confidence catches 0–21%. Size fakes need a scale marker. |
| 05 | [Erased-and-changed answers](projects/05_bubble_sheet_grader#erased-and-changed-answers-erasurespy) and [copying between students](projects/05_bubble_sheet_grader#copying-between-students-copyingpy) | CNN finds 99.7% of (synthetic, real-scan-based) erasures; a fill threshold finds 18%. On the real answers of 600 students to a 32-question test, the copying index catches 78% of students who copied half their answers (counting identical answers: 5%). |
| 06 | [In / out line calls](projects/06_court_topdown_view#in--out-line-calls-from-the-court-geometry-line_callspy) | From the court geometry alone: calls 10 cm from the line are right 95% of the time on well-registered frames. At 1 cm only 60% are right: closer calls need a sharper camera. |
| 08 | [Ripeness and days until spoiling](projects/08_produce_sizer#ripeness-and-days-until-it-spoils-avocadopy) | 9,899 daily photos of avocados followed until they spoiled: ripeness stage right 75% (within one stage 98%), days left to ±2.4 days from one photo. That is about as good as knowing the delivery date (±2.1). A light-box shortcut that leaked the photo date was found and removed first. |
| 17 | [Zone alarm: where is it dangerously packed](projects/17_crowd_density#zone-alarm-where-is-it-dangerously-packed-zone_alarmpy) | A 4×4 zone grid finds 90% of dangerously packed zones (90% precision). An alarm on the whole photo's count finds 13%. |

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
| 14 | [Arabic OCR](projects/14_arabic_ocr) | 3 | Binarisation, connected components with dot merging, CNN (Hijja) | Full-word reader with word accuracy |
| 15 | [Deepfake frame detector](projects/15_deepfake_detector) | 3 | Face crops, transfer CNN, video-level majority vote | Grad-CAM and occlusion maps |
| 16 | [Junction vehicle counter](projects/16_vehicle_counter) | 3 | MOG2, morphology, tracking, line crossing, crop CNN | Speed from the calibrated ground plane |
| 17 | [Crowd density estimator](projects/17_crowd_density) | 3 | Texture regression, LoG blobs, CSRNet density regression | Rate-of-increase alarm on video |
| 18 | [Medical screening classifier](projects/18_medical_screening) | 3 | Transfer CNN, class weighting, P/R, ROC, threshold choice | Recall stratified by severity grade; occlusion maps |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # all projects, synthetic data, ~30 s
cd projects/03_panorama_stitcher
python demo.py                                         # synthetic check, results in ./outputs/
python get_data.py                                     # the real dataset (see the project README)
python udis_eval.py -o outputs/udis                    # the real evaluation
```

Tier 1-2 projects mostly need NumPy + OpenCV. Tier 3 needs PyTorch. Every
result here was produced on a CPU; a GPU makes the training steps minutes
instead of hours.

## Repository layout

```
projects/NN_name/    one self-contained folder per project:
  *.py               pipeline module(s), synthetic.py + demo.py (synthetic check)
  get_data.py        downloads the real dataset and builds the split
  *_eval.py / ...    the real-data training and evaluation scripts
  cvcommon/          local copy of the helpers this project uses
  requirements.txt   just what this project needs
  outputs/           committed results: real-data reports, figures, models; demo results
  README.md          method, results and how to run it on real data
tests/               pytest suite (synthetic data, CPU)
```

Every project folder runs on its own: copy it anywhere, `pip install -r
requirements.txt`, then `python demo.py`. Nothing is imported from outside the
folder.

## Data

No datasets are committed: each project's `get_data.py` downloads its public
dataset (from Hugging Face, Zenodo or the authors' pages) into the project's
`data/` folder, which git ignores. Read each dataset's licence before reusing
it. Several are for research or non-commercial use only (FaceForensics++,
UA-DETRAC, MIDV, APTOS), and FaceForensics++ asks for an access request
before any published use.
