# 11 · Build-Your-Own-ISP Demo

The Lab 9 mini-ISP packaged as an interactive web app: upload a RAW-like
image and step through each stage of the camera pipeline.

## Pipeline (`isp.py`)
`raw (Bayer, 12-bit)` → **black level** subtraction & normalisation →
**demosaic** (own bilinear implementation by normalised convolution; OpenCV
edge-aware and VNG for comparison) → **white balance** (camera gains,
grey-world, white-patch) → **colour-correction matrix** → **sRGB gamma**.
Each stage is returned as a viewable image (linear stages deliberately look
dark).

`simulate_raw` runs the pipeline backwards (undo gamma, undo white balance,
mosaic, add shot/read noise, quantise), so any photo becomes a realistic RAW;
`make_samples.py` bundles a colour chart and a scene with ground truth.

## Run
```bash
python get_data.py                # 33 real Pixel-phone DNGs -> data/dng/
python realraw.py                 # real-RAW evaluation -> outputs/real/
python demo.py                    # PSNR of each demosaic method vs ground truth
streamlit run app.py              # web app: slider through the stages
python isp.py samples/colour_chart.npy -o outputs/ --demosaic vng --reference phone.jpg
```
Real camera RAWs (DNG, CR2, NEF, ARW) load through `rawpy` (`pip install rawpy`).
Stretch goal: upload the phone's own JPEG of the same shot in the app (or
`--reference`) for a side-by-side comparison.

## Results on real phone RAW files

**Data.** 33 DNG files from a Google Pixel phone (public dataset
`Temporarium/HDR_Photos_VAE_Training_DNG` on Hugging Face, CC0): indoor and
outdoor scenes, day and night, 12 MP (one 3 MP), 14-bit BGGR Bayer. Each DNG
also carries the phone's own rendered JPEG preview and its auto-white-balance
("as shot") gains, which give us two real references without any labelling.

**Method (`realraw.py`).**
1. *Demosaicing.* Real RAWs have no full-colour ground truth, so we build one:
   every 2x2 Bayer cell is binned into one RGB pixel (half resolution, nothing
   interpolated). That image is mosaicked again and each method rebuilds it;
   PSNR is computed on the displayed image (after white balance, colour matrix,
   exposure and gamma), on a 1024x1024 centre crop of every photo.
2. *White balance.* The phone's AWB is the reference illuminant; grey-world,
   white-patch (99th percentile) and shades-of-grey (p = 6) are scored by the
   angular error of the estimated illuminant colour.
3. *Whole pipeline vs LibRaw.* Our pipeline (edge-aware demosaic, as-shot WB,
   the DNG colour matrix, sRGB gamma) against LibRaw, the open-source decoder
   behind most RAW tools, with the same settings.
4. *Phone JPEG.* Both are compared with the phone's own rendering, before and
   after adding two phone-style stages of our own: auto exposure (median
   luminance to 0.09) and a global S-curve.

Results on 33 real DNG photos (mean / median).

| demosaicing (PSNR vs binned ground truth) | mean | median |
|---|---|---|
| bilinear | 32.21 dB | 32.47 dB |
| ea | 32.09 dB | 32.43 dB |
| vng | 28.95 dB | 29.45 dB |

| white balance (angular error vs phone AWB) | mean | median |
|---|---|---|
| gray world | 3.06° | 2.35° |
| white patch | 4.08° | 2.70° |
| shades of gray | 4.82° | 3.20° |

| whole pipeline vs LibRaw | mean | median |
|---|---|---|
| PSNR | 39.01 dB | 39.18 dB |
| colour difference (Delta E 76) | 2.55 | 2.61 |

| colour difference vs the phone's own JPEG (Delta E 76) | mean | median |
|---|---|---|
| ours (fixed exposure) | 22.15 | 21.77 |
| ours + auto exposure + S-curve | 17.08 | 14.12 |
| LibRaw | 22.21 | 21.96 |

**What the numbers say.**
- Our textbook pipeline reproduces LibRaw closely: 39 dB PSNR and a mean
  colour difference of 2.6 Delta E, about the threshold where a person can
  just notice it. The remaining gap is mostly demosaicing (LibRaw uses AHD).
- Bilinear and OpenCV's edge-aware demosaic score the same on real data
  (32.2 vs 32.1 dB); VNG is 3 dB worse here because OpenCV's VNG only takes
  8-bit input, so it loses precision in dark areas. On the synthetic chart
  (sharp edges, no noise) the ranking was different, which is why testing on
  real sensor data matters. The zoomed crops show the typical bilinear
  artefacts on fine hair: colour fringes and zipper edges.
- Grey-world is the best simple white-balance estimate on these photos
  (median 2.4° from the phone's AWB; under 3° is generally invisible). It
  fails on scenes dominated by one colour: on a dim close-up of a red rose
  it is 16° off, white-patch 33°.
- Against the phone's own JPEG, both LibRaw and our pipeline are far off
  (Delta E 22): the phone brightens shadows and adds contrast and colour
  styling (HDR+ tone mapping). Our two extra stages, auto exposure and an
  S-curve, cut the difference to 17 (median 14). The rest is local tone
  mapping, which a global pipeline cannot copy.

| Pipeline stages on a real DNG (mosaic, demosaiced, white balanced, colour corrected, final) |
|---|
| <img src="outputs/real/PXL_20240905_052812937_stages.jpg" width="860"> |

| Ours / ours + auto exposure + S-curve / LibRaw / phone's own JPEG |
|---|
| <img src="outputs/real/PXL_20240904_181052702_compare.jpg" width="860"> |
| <img src="outputs/real/PXL_20240905_052812937_compare.jpg" width="860"> |

| Demosaic close-up: binned ground truth / bilinear / edge-aware / VNG |
|---|
| <img src="outputs/real/PXL_20240905_052812937_demosaic_zoom.png" width="860"> |

Per-file numbers: [`outputs/real/results.json`](outputs/real/results.json).
The web app (`streamlit run app.py`) accepts any `.dng` upload.

## Results on synthetic data (known ground truth)


Sunset scene: 30.7 dB (bilinear), 34.0 dB (edge-aware), 33.2 dB (VNG);
skipping white balance drops it to 13 dB. The colour chart's fine-line area
shows demosaicing moiré clearly (5.9 dB bilinear vs 9.1 dB VNG).

| Stage 0: raw Bayer | Stage 2: demosaiced |
|---|---|
| <img src="outputs/sunset_scene_stage0.png" width="420"> | <img src="outputs/sunset_scene_stage2.png" width="420"> |

| Stage 4: final | Colour chart, final |
|---|---|
| <img src="outputs/sunset_scene_stage4.png" width="420"> | <img src="outputs/colour_chart_stage4.png" width="420"> |

Console output of `python demo.py`:

```text
colour_chart  bilinear PSNR patches+sweep 22.01 dB, fine-line moire area 5.93 dB
colour_chart  ea       PSNR patches+sweep 22.16 dB, fine-line moire area 5.80 dB
colour_chart  vng      PSNR patches+sweep 23.82 dB, fine-line moire area 9.10 dB
colour_chart  without white balance:  10.82 dB
sunset_scene  bilinear PSNR vs ground truth: 30.70 dB
sunset_scene  ea       PSNR vs ground truth: 33.97 dB
sunset_scene  vng      PSNR vs ground truth: 33.23 dB
sunset_scene  without white balance:  13.04 dB
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

## Deploy
Push this folder to a free Streamlit Community Cloud or
Hugging Face Space (Streamlit SDK) with `requirements.txt`.
