# 04 · Egyptian Currency Coin Counter & Sorter

Counts and values scattered Egyptian coins from one overhead photo.

## Pipeline (`coins.py`)
1. **Scale calibration** from a reference object: a printed ArUco marker
   (4x4_50) of known size in the frame, or a known px/mm.
2. Gaussian blur → **HoughCircles**, restricted to plausible coin radii.
3. Sub-pixel radius refinement along 72 radial rays.
4. **Diameter binning** to the nearest denomination.
5. **Colour check** (stretch goal): gold / silver / bimetal (silver centre with a
   gold ring) from the centre and ring hue/saturation, used to separate
   similar sizes.
6. Count per denomination and the total in EGP.

> The diameters in `COINS` (1 EGP 25 mm, 50 pt 23 mm, 25 pt 21 mm,
> 10 pt 19 mm) are nominal values for the current series. **Measure your own
> coins with calipers and edit the table**: older series differ.

## Run
```bash
python demo.py
python ../12_ar_exhibit_guide/ar_guide.py markers --ids 0 --mm 40 -o printable/   # printable marker
python coins.py photo.jpg --marker-mm 40 -o outputs/annotated.jpg --json outputs/coins.json
```
Print `printable/marker_0.png` at 100 % so that the black square measures exactly what you pass
as `--marker-mm` (measure it after printing).

## Results (synthetic data)

12 coins, 4 denominations: scale 7.99 px/mm (true 8.00), all coins
classified correctly, total 5.55 EGP exact.

| Input | Detected and valued coins |
|---|---|
| <img src="outputs/sample_coins.jpg" width="420"> | <img src="outputs/sample_coins_annotated.jpg" width="420"> |

Console output of `python demo.py`:

```text
scale 7.99 px/mm (true 8.00)
detected 12 coins, total 5.55 EGP (truth: 12 coins, 5.55 EGP)
detected: {'1 EGP': 3, '50 pt': 3, '25 pt': 3, '10 pt': 3}
truth:    {'1 EGP': 3, '50 pt': 3, '25 pt': 3, '10 pt': 3}
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

## Your data
Photograph coins on a plain, contrasting background from straight above
(perspective changes apparent size), with the marker in the frame. Vary the
counts, touching coins and lighting. Report count accuracy, per-denomination
confusion and the total-value error; show what the colour check fixes.
