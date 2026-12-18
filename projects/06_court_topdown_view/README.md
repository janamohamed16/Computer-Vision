# 06 · Sports Court Line Detector & Top-Down Tactical View

Finds a basketball or futsal court in a photo from the stands and warps it
into a top-down tactical diagram.

## Pipeline (`court.py`)
1. **Line segmentation**: bright, low-saturation pixels clearly brighter
   than the local floor; tiny specks removed.
2. **HoughLinesP** segments, clustered into the two court directions.
3. The outermost line of each direction = court boundary (refitted from
   all collinear segments); intersections = 4 corners.
4. **Template matching**: the corners are assigned to the FIBA (28 x 15 m) or
   futsal (40 x 20 m) template so the long image side maps to the court length.
5. **Homography** → warp to the diagram; the template is back-projected onto
   the photo to show the fit.
6. Stretch goal: **project player / ball pixels** (`--points`) onto the court in metres.

## Run
```bash
python demo.py
python court.py frame.jpg --sport basketball --points "412,530;700,610" -o outputs/
python court.py frame.jpg --corners "x,y;x,y;x,y;x,y"     # manual corners if detection fails
```

## Results (synthetic data)

Broadcast-style views with players and a crowd: corner error ≤ 3.4 px,
projected player positions within 0.04 m (basketball) and 0.16 m (futsal).

| Basketball: fitted court lines | Basketball: top-down view |
|---|---|
| <img src="outputs/basketball_fit.jpg" width="420"> | <img src="outputs/basketball_topdown.jpg" width="420"> |

| Futsal: fitted court lines | Futsal: players on the tactical diagram |
|---|---|
| <img src="outputs/futsal_fit.jpg" width="420"> | <img src="outputs/futsal_diagram.png" width="420"> |

Console output of `python demo.py`:

```text
basketball: max corner error 0.9px, player position error mean 0.02 m / max 0.03 m
futsal: max corner error 3.4px, player position error mean 0.14 m / max 0.16 m
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

## Your data
Photograph the campus court from the stands or a fixed camera, ideally with
all four corners visible. If a corner is hidden, the next step is matching
inner lines (centre line, key) to the template; `draw_detection` makes
misfits easy to see. Use the player projection to plot positions over a
few frames of a match.
