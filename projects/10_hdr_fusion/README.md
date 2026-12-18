# 10 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

Recovers detail in both blinding sun and deep shadow from an exposure bracket.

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

## Results (synthetic data)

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
