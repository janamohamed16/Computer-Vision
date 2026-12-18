"""Download PKLot and turn it into bay polygons + per-image labels.

    python get_data.py                  # -> data/pklot/

PKLot (de Almeida et al., Expert Systems with Applications 2015) is 12,416
photos from fixed cameras over three car parks in Curitiba, Brazil, taken
every 5 minutes over 30-37 days per lot, in sunny, cloudy and rainy weather,
with every bay labelled occupied / empty. We use the Hugging Face copy
``Voxel51/PKLot`` (FiftyOne format).

  lot     days  bays  photos
  pucpr    37   100   4,473   (10th floor, wide view)
  ufpr04   30    28   3,791   (4th floor)
  ufpr05   33    40   4,152   (5th floor)

Outputs:
  data/pklot/bays_<lot>.json   bay polygons in pixels (fixed per camera)
  data/pklot/labels.csv        image (relative to data/), lot, day, time, weather, split, status per bay
                               (1 occupied, 0 empty, -1 unknown)
Split: per lot, the first 60 % of days train, the next 10 % val, the last
30 % test (whole days, so test photos are from days never seen in training).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("Voxel51/PKLot", repo_type="dataset", local_dir=Path(a.out) / "download"))
    out = Path(a.out) / "pklot"
    out.mkdir(parents=True, exist_ok=True)
    samples = json.load(open(root / "samples.json"))["samples"]
    bays, rows = {}, []
    for s in samples:
        lot = s["source"]
        W, H = s["metadata"]["width"], s["metadata"]["height"]
        pls = sorted(s["parking_spaces"]["polylines"], key=lambda p: p["space_id"])
        if lot not in bays:
            bays[lot] = [{"id": p["space_id"],
                          "polygon": [[round(x * W, 1), round(y * H, 1)] for x, y in p["points"][0]]} for p in pls]
        code = {"occupied": 1, "not occupied": 0}
        status = {p["space_id"]: code.get(p["occupancy_status"], -1) for p in pls}
        ts = s["parking_timestamp"]["$date"]
        rows.append({"image": str(Path("download") / s["filepath"]), "lot": lot, "day": ts[:10], "time": ts[11:19],
                     "weather": s["weather"]["label"],
                     "status": " ".join(str(status.get(b["id"], -1)) for b in bays[lot])})
    for lot in bays:
        days = sorted({r["day"] for r in rows if r["lot"] == lot})
        n = len(days)
        split = {d: "train" if i < round(0.6 * n) else "val" if i < round(0.7 * n) else "test" for i, d in enumerate(days)}
        for r in rows:
            if r["lot"] == lot:
                r["split"] = split[r["day"]]
        json.dump(bays[lot], open(out / f"bays_{lot}.json", "w"))
    rows.sort(key=lambda r: (r["lot"], r["day"], r["time"]))
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "lot", "day", "time", "weather", "split", "status"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(len(rows), "photos", dict(Counter((r["lot"], r["split"]) for r in rows)))


if __name__ == "__main__":
    main()
