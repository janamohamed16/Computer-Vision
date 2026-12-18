"""Count, classify and time vehicles on a synthetic junction clip."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import counter
from synthetic import ground_json, make_clip, world_to_image_H

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    clip = OUT / "synthetic_junction.mp4"
    truth = make_clip(str(clip))
    (OUT / "ground.json").write_text(json.dumps(ground_json()))
    # counting line across the road at X = 30 m
    H = world_to_image_H()
    line = cv2.perspectiveTransform(np.float32([[[30, -1]], [[30, 16]]]), H).reshape(2, 2)
    res = counter.run(str(clip), (tuple(line[0]), tuple(line[1])), OUT,
                      ground=counter.GroundPlane.load(OUT / "ground.json"))
    print("counted:", res.counts, "| truth:", dict(Counter(v["kind"] for v in truth)))
    print("by direction:", res.by_direction)
    true_speed = {k: sorted(round(v["speed"] * 3.6, 1) for v in truth if v["kind"] == k) for k in counter.CLASSES}
    for k in counter.CLASSES:
        print(f"  {k:10s} est. km/h {sorted(res.speeds_kmh.get(k, []))}  true {true_speed[k]}")

    # the CNN loop: save crops (labelled by the size rule here; by hand in real use),
    # train a classifier on them, then count again with the CNN doing the labelling
    import shutil
    from cvcommon import dl
    if (OUT / "crops").exists():
        shutil.rmtree(OUT / "crops")
    counter.run(str(clip), (tuple(line[0]), tuple(line[1])), None,
                ground=counter.GroundPlane.load(OUT / "ground.json"), save_crops=OUT / "crops")
    dl.run_training(OUT / "crops", OUT / "cnn", arch="smallcnn", epochs=15, img_size=64, batch_size=16,
                    pretrained=False, freeze=False, lr=3e-3, log=lambda s: None)
    res2 = counter.run(str(clip), (tuple(line[0]), tuple(line[1])), None, model=str(OUT / "cnn" / "model.pt"))
    print("counted with CNN labels:", res2.counts)


if __name__ == "__main__":
    main()
