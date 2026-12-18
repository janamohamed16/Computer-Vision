# 12 · AR Museum & Campus Exhibit Guide

Point a camera at a printed marker next to an exhibit or building and an
information card appears, anchored to the marker in 3D.

## Pipeline (`ar_guide.py`)
1. One-time **camera calibration** (chessboard, see `cvcommon/calib.py`), or a
   65° field-of-view guess.
2. **ArUco detection** (4x4_50 dictionary, sub-pixel corners).
3. **solvePnP** with `SOLVEPNP_IPPE_SQUARE` → 6-DoF pose per marker
   (reprojection error reported).
4. A virtual card floating above the marker is **projected** with the pose
   and the rendered card is warped into the frame, with a "string" to the marker.
5. Stretch goal: **multiple markers** each trigger their own content from a
   JSON file; cards are drawn far to near.

## Run
```bash
python ar_guide.py markers --ids 0 1 2 --mm 80 -o printable/     # print at 100 %
python ar_guide.py run walk.mp4 --content content.json --marker-mm 80 --camera camera.json -o outputs/ar.mp4
python ar_guide.py run photo.jpg --marker-mm 80
python demo.py
```
`content.json`: `{"0": {"title": "Main Library", "body": ["Opened 1996", "..."], "color": [180, 90, 20]}}`

## Results (synthetic data)

45-frame camera sweep past 3 markers on a brick wall about 1.1 m away:
mean translation error 6 mm (max 16 mm).

| AR overlay on a marker |
|---|
| <img src="outputs/ar_frame.jpg" width="420"> |

Console output of `python demo.py`:

```text
135 marker poses, translation error mean 6.0 mm, max 16.4 mm (camera ~1.1 m away)
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`ar_demo.mp4`](outputs/ar_demo.mp4). Re-running `python demo.py` regenerates all of them.

## Your data
Print markers (measure the printed black square), place them next to exhibits
or on building facades, record walking videos. Report pose jitter (std of
the pose of a static marker), the maximum working distance and angle, and the
effect of calibration vs the FOV guess. Next steps: pose smoothing (a
Kalman filter) and occlusion handling.
