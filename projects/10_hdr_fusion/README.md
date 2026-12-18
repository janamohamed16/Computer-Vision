# 10 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

Recovers detail in both blinding sun and deep shadow from an exposure bracket.

## Results on real phone brackets (`realhdr.py`)

**Data.** The 60 test scenes of the MEFLUT dataset (Jiang et al., ICCV 2023):
hand-held phone brackets of 6 exposures, 1 EV apart, indoor and outdoor,
day and night, resized to 1200 px. `get_data.py` downloads them.

**Measure.** Real scenes have no "true" HDR picture, so the score is
MEF-SSIM (Ma, Zeng & Wang 2015), the standard no-reference measure for
exposure fusion: for every patch it builds the ideal patch from the inputs
(the strongest local contrast any exposure has, with the structure of the
well-exposed ones) and checks how much of it the result keeps (1.0 = all).
We also count blown-out (>= 250) and crushed (<= 5) pixels.

"Best single" is an **oracle**: the one input frame with the highest
MEF-SSIM for that scene, i.e. the best a camera without HDR could do if it
picked the perfect exposure every time.

| method | MEF-SSIM mean | median | best on # scenes | blown-out pixels | crushed pixels | seconds / scene |
|---|---|---|---|---|---|---|
| best single | 0.939 | 0.957 | 33 | 4.34 % | 0.12 % | 0.0 |
| mertens | 0.943 | 0.949 | 27 | 0.68 % | 1.22 % | 0.1 |
| merge+reinhard | 0.861 | 0.879 | 0 | 0.75 % | 0.21 % | 0.3 |
| merge+durand | 0.790 | 0.813 | 0 | 0.82 % | 0.00 % | 7.3 |
| merge+durand, aligned + deghost | 0.764 | 0.796 | 0 | 0.82 % | 0.00 % | 8.1 |

High-contrast scenes only (31 scenes where the best single frame clips > 2 % of pixels):

| method | MEF-SSIM mean | clipped pixels |
|---|---|---|
| best single | 0.922 | 7.92 % |
| mertens | 0.943 | 2.94 % |
| merge+reinhard | 0.835 | 1.38 % |
| merge+durand | 0.760 | 0.89 % |
| merge+durand, aligned + deghost | 0.724 | 0.91 % |

Main findings:

* **Mertens exposure fusion is the best method here.** On the 31
  high-contrast scenes it keeps more detail than even the oracle single
  frame (MEF-SSIM 0.943 vs 0.922) and cuts clipped pixels from 7.9% to 2.9%.
  Over all 60 scenes it ties with the oracle (0.943 vs 0.939); on scenes
  where one exposure already captures everything, fusion cannot add detail.
* **Merging to radiance and tone mapping scores lower** (0.86 Reinhard,
  0.79 Durand) although it clips the least. Two reasons: the camera response
  has to be estimated from JPEGs of a hand-held bracket (Debevec-Malik),
  and tone mapping changes local contrast, which MEF-SSIM penalises by
  design. Durand's local operator also flattens the image (see below). The
  radiance map is still the right output when absolute light levels matter
  (relighting, measuring), but not for a nice-looking photo.
* **Alignment + ghost removal lowers the score slightly** (0.79 to 0.76).
  Most MEFLUT scenes are static and the hand-held shake is small, so
  aligning mostly resamples the frames; MEF-SSIM is computed against the
  unaligned inputs, so this is partly a bias of the measure. On the
  synthetic scene with a walking person (below) de-ghosting clearly helps.
* Speed: Mertens 0.1 s per 1200 px scene, the merge 0.3 s, Durand 7 s
  (bilateral filter in Python/OpenCV on one core).

| Scene 12: the six inputs (top), the methods (bottom) |
|---|
| <img src="outputs/real/scene_12.jpg" width="820"> |

| Scene 40 | Scene 0 |
|---|---|
| <img src="outputs/real/scene_40.jpg" width="410"> | <img src="outputs/real/scene_0.jpg" width="410"> |

Per-scene scores: [`outputs/real/per_scene.json`](outputs/real/per_scene.json).

```bash
python get_data.py                         # MEFLUT test brackets -> data/meflut
python realhdr.py -o outputs/real          # all scenes (--n 20 for a quick run)
```

## Pipeline (`hdr.py`)
1. Load a 3-5 exposure bracket; exposure times from EXIF or `--times`.
2. **Alignment** for hand-held shots (median threshold bitmaps).
3. **Linearise**: inverse sRGB gamma, or a Debevec-calibrated response (`--calibrate`).
4. **Weighted merge** to radiance: `E = Σ w(z)·lin(z)/t / Σ w(z)` with a hat
   weight that ignores clipped and near-black pixels; pixels clipped
   everywhere fall back to the shortest exposure.
5. Stretch goal: **ghost removal**: every well-exposed sample predicts the
   same radiance; samples far from the per-pixel median (something moved)
   are masked with a feathered edge.
6. **Tone mapping**: global Reinhard, and local Durand-Dorsey (bilateral
   base/detail: compress the base only), plus Mertens exposure fusion for
   comparison. The radiance map is saved as `.hdr`.

## Run
```bash
python hdr.py bracket/*.jpg -o outputs/                 # times from EXIF
python hdr.py a.jpg b.jpg c.jpg --times 1/1000 1/250 1/60 --deghost
python demo.py
```

## Results on a synthetic desert scene (with ground truth)

Synthetic desert scene (sun, sunlit sand and a dark doorway, about 14
stops), 5 exposures with a person walking through one of them: radiance
error 0.07 stops; blown-out pixels 14.8 % in the middle exposure vs 0.6 %
after HDR + Durand, with no crushed shadows; the ghost disappears with
`--deghost`.

| Longest exposure | Shortest exposure |
|---|---|
| <img src="outputs/bracket_0_t0.5000.jpg" width="420"> | <img src="outputs/bracket_4_t0.0020.jpg" width="420"> |

| HDR + Reinhard (ghost visible) | HDR + Durand, de-ghosted |
|---|---|
| <img src="outputs/hdr_reinhard.jpg" width="420"> | <img src="outputs/hdr_durand_deghosted.jpg" width="420"> |

| Mertens exposure fusion |
|---|
| <img src="outputs/exposure_fusion_mertens.jpg" width="420"> |

Console output of `python demo.py`:

```text
radiance error (log2 stops): whole image 0.069, ghost region 0.015 -> deghosted 0.012
middle exposure :  14.8% blown out,   3.3% crushed
HDR + Reinhard  :   0.5% blown out,   7.7% crushed
HDR + Durand    :   0.6% blown out,   0.0% crushed
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`radiance.hdr`](outputs/radiance.hdr). Re-running `python demo.py` regenerates all of them.

## Your data
Use a tripod or the phone's bracketing / pro mode (fixed ISO and white
balance, vary only shutter speed, 2 stops apart) on high-contrast scenes:
a doorway or arcade in full sun, a car interior. Show before/after crops of
the shadows and highlights and the ghost-removal on a scene with people.
