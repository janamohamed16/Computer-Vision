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
python demo.py                    # PSNR of each demosaic method vs ground truth
streamlit run app.py              # web app: slider through the stages
python isp.py samples/colour_chart.npy -o outputs/ --demosaic vng --reference phone.jpg
```
Real camera RAWs (DNG, CR2, NEF, ARW) load through `rawpy` (`pip install rawpy`).
Stretch goal: upload the phone's own JPEG of the same shot in the app (or
`--reference`) for a side-by-side comparison.

## Results (synthetic data)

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
