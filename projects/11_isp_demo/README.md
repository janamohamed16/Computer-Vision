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

## Synthetic results
Sunset scene: 30.7 dB (bilinear), 34.0 dB (edge-aware), 33.2 dB (VNG);
skipping white balance drops it to 13 dB. The colour chart's fine-line area
shows demosaicing moiré clearly (5.9 dB bilinear vs 9.1 dB VNG).

## Deploy
Push the folder plus `cvcommon/` to a free Streamlit Community Cloud or
Hugging Face Space (Streamlit SDK) with `requirements.txt`.
