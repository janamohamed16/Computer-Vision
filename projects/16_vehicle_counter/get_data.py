"""Prepare UA-DETRAC: test videos for counting + labelled vehicle crops.

    python get_data.py                  # downloads ~10 GB once, keeps ~1.5 GB

UA-DETRAC (Wen et al., CVIU 2020): 100 videos (60 train, 40 test) from 24
road and junction cameras in Beijing and Tianjin, 25 fps, 960x540, sunny /
cloudy / rainy / night, with every vehicle boxed and tracked in every frame
and typed as car, van, bus or others (trucks and the rest). Licence
CC BY-NC-SA 3.0 (non-commercial). Copy used: Hugging Face
``ShantyCam/ua-detrac`` (ua-detrac-orig.zip, the original release).

Outputs:
  data/detrac/xml/MVI_*.xml                     the annotations (100 videos)
  data/detrac/videos/MVI_*/img%05d.jpg          frames of 8 test videos used
                                                for counting (2 per weather) and
                                                2 training videos for tuning
  data/detrac/crops/<seq>_<track>_<frame>.jpg   vehicle crops: every track,
                                                one crop per 20 frames, up to 4
  data/detrac/crops.csv                         path,label,group,split
Crop split by video: train videos -> train (52) / val (8); test videos -> test.
"""
from __future__ import annotations

import argparse
import csv
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
COUNT_VIDEOS = ["MVI_39051", "MVI_39271",          # sunny
                "MVI_40701", "MVI_40854",          # cloudy
                "MVI_40864", "MVI_40892",          # rainy
                "MVI_40743", "MVI_40793"]          # night
TUNE_VIDEOS = ["MVI_40181", "MVI_40752"]           # training videos for setting the counter's parameters


def parse_xml(path) -> dict:
    r = ET.parse(path).getroot()
    attr = r.find("sequence_attribute")
    ignore = [[float(b.get(k)) for k in ("left", "top", "width", "height")]
              for b in r.find("ignored_region").findall("box")]
    frames = {}
    for f in r.findall("frame"):
        objs = []
        for t in f.find("target_list").findall("target"):
            b = t.find("box")
            objs.append({"id": int(t.get("id")), "type": t.find("attribute").get("vehicle_type"),
                         "box": [float(b.get(k)) for k in ("left", "top", "width", "height")]})
        frames[int(f.get("num"))] = objs
    return {"name": r.get("name"), "weather": attr.get("sence_weather"), "camera": attr.get("camera_state"),
            "ignore": ignore, "frames": frames}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "data" / "detrac"))
    ap.add_argument("--zip", help="path to ua-detrac-orig.zip if already downloaded")
    a = ap.parse_args(argv)
    out = Path(a.out)
    zpath = a.zip
    if zpath is None:
        from huggingface_hub import hf_hub_download
        zpath = hf_hub_download("ShantyCam/ua-detrac", "ua-detrac-orig.zip", repo_type="dataset",
                                local_dir=out / "download")
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    (out / "xml").mkdir(parents=True, exist_ok=True)
    split_of = {}
    for n in names:
        if n.endswith(".xml"):
            (out / "xml" / Path(n).name).write_bytes(z.read(n))
            split_of[Path(n).stem] = "train" if "Train" in n else "test"
    img_index = {}
    for n in names:
        if n.startswith("DETRAC-Images/") and n.endswith(".jpg"):
            p = Path(n)
            img_index[(p.parent.name, int(p.stem[3:]))] = n

    # 1. frames of the counting videos
    for seq in COUNT_VIDEOS + TUNE_VIDEOS:
        d = out / "videos" / seq
        d.mkdir(parents=True, exist_ok=True)
        for (s, k), n in img_index.items():
            if s == seq and not (d / f"img{k:05d}.jpg").exists():
                (d / f"img{k:05d}.jpg").write_bytes(z.read(n))
        print("frames", seq, len(list(d.glob("*.jpg"))), flush=True)

    # 2. crops from every video
    train_seqs = sorted(s for s, v in split_of.items() if v == "train")
    random.Random(0).shuffle(train_seqs)
    val_seqs = set(train_seqs[:8])
    (out / "crops").mkdir(exist_ok=True)
    rows = []
    for seq in sorted(split_of):
        ann = parse_xml(out / "xml" / f"{seq}.xml")
        taken = defaultdict(list)
        for k in sorted(ann["frames"]):
            for o in ann["frames"][k]:
                t = taken[o["id"]]
                if len(t) < 4 and (not t or k - t[-1] >= 20):
                    t.append(k)
        need = defaultdict(list)
        for tid, ks in taken.items():
            for k in ks:
                need[k].append(tid)
        split = "test" if split_of[seq] == "test" else ("val" if seq in val_seqs else "train")
        for k, tids in sorted(need.items()):
            n = img_index.get((seq, k))
            if n is None:
                continue
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            for o in ann["frames"][k]:
                if o["id"] not in tids:
                    continue
                x, y, w, h = o["box"]
                if w * h < 24 * 24:
                    continue
                m = 0.08
                x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h))
                x1, y1 = int(min(img.shape[1], x + w * (1 + m))), int(min(img.shape[0], y + h * (1 + m)))
                f = out / "crops" / f"{seq}_{o['id']:04d}_{k:05d}.jpg"
                cv2.imwrite(str(f), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"path": f"crops/{f.name}", "label": o["type"], "group": f"{seq}_{o['id']}", "split": split})
        print(f"crops {seq} ({split}): {len(rows)} so far", flush=True)
    with open(out / "crops.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    print(Counter((r["split"], r["label"]) for r in rows))


if __name__ == "__main__":
    main()
