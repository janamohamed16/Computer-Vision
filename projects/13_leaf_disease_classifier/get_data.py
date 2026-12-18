"""Download PlantVillage (tomato) and make a leaf-grouped train/val/test split.

    python get_data.py                     # -> data/plantvillage_tomato/ + data/split.csv
                                           #    data/plantdoc_tomato/ + data/field_split.csv

Source: PlantVillage (Hughes & Salathe 2015, CC BY-SA 3.0), the copy published by
its authors on Hugging Face (``mohanty/PlantVillage``, 2.2 GB zip; only the
10 tomato classes, 18,160 colour photos, are extracted).

Field photos: PlantVillage leaves are shot on a plain table in a lab, so a model
trained on it is optimistic about real fields. PlantDoc (Singh et al. 2020,
CC BY-SA 4.0, ``Project-AgML/plant_doc_classification``) has leaf crops from
real field/web photos; its 9 tomato classes that exist in PlantVillage are
extracted and split 50/50 into ``field_train`` (for adapting the model) and
``field_test`` (never trained on).

Why a *grouped* split: PlantVillage photographs the same physical leaf several
times. The dataset's ``leaf-map.json`` says which photos show the same leaf.
A random split puts photos of one leaf in both train and test and inflates
accuracy; here every leaf is in exactly one split (70 / 15 / 15, per class).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon.transfer import group_split, write_split

HERE = Path(__file__).resolve().parent
REPO = "mohanty/PlantVillage"
PLANTDOC = "Project-AgML/plant_doc_classification"
PLANTDOC_TO_PV = {
    "Tomato Early blight leaf": "Early_blight", "Tomato Septoria leaf spot": "Septoria_leaf_spot",
    "Tomato leaf": "healthy", "Tomato leaf bacterial spot": "Bacterial_spot",
    "Tomato leaf late blight": "Late_blight", "Tomato leaf mosaic virus": "Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato_Yellow_Leaf_Curl_Virus", "Tomato mold leaf": "Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Spider_mites Two-spotted_spider_mite",
}


def get_plantdoc(out: Path) -> None:
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    d = snapshot_download(PLANTDOC, repo_type="dataset", local_dir=out / "download" / "plantdoc")
    names = None
    items = []
    for f in sorted(Path(d, "data").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        if names is None:
            meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
            names = meta["info"]["features"]["label"]["names"]
        for i, r in enumerate(pf.read().to_pylist()):
            name = names[r["label"]]
            if name not in PLANTDOC_TO_PV:
                continue
            label = PLANTDOC_TO_PV[name]
            dst = out / "plantdoc_tomato" / label / f"{f.stem[:14]}_{i:05d}.jpg"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(dst, quality=92)
            items.append((str(dst), label, dst.name))
    rows = group_split(items, fracs=(0.5, 0.0, 0.5), seed=0)
    for r in rows:
        r["split"] = "field_train" if r["split"] == "train" else "field_test"
    write_split(rows, out / "field_split.csv", root=out)
    from collections import Counter
    c = Counter(r["split"] for r in rows)
    print(f"PlantDoc field photos: {len(rows)} tomato leaves -> field_train {c['field_train']} / field_test {c['field_test']}")


def leaf_id(name: str, label: str, leaf_map: dict) -> str:
    """PlantVillage file names end in '___<code>.JPG'; leaf-map keys are the
    lower-cased code. Unknown photos get their own group."""
    m = re.search(r"___(.+?)(?:_final_masked)?\.(?:jpe?g|png)$", name, re.I)
    code = m.group(1).lower() if m else name.lower()
    for v in leaf_map.get(code, []):
        cls, _, lid = v.partition(":::")
        if cls == label:
            return f"{label}:{lid}"
    return f"{label}:photo:{code}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--crop", default="Tomato", help="PlantVillage crop prefix to extract")
    a = ap.parse_args(argv)
    from huggingface_hub import hf_hub_download
    out = Path(a.out)
    dl_dir = out / "download"
    z = hf_hub_download(REPO, "data.zip", repo_type="dataset", local_dir=dl_dir)
    lm = hf_hub_download(REPO, "leaf_grouping/leaf-map.json", repo_type="dataset", local_dir=dl_dir)
    leaf_map = json.load(open(lm))
    img_root = out / f"plantvillage_{a.crop.lower()}"
    items = []
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            parts = n.split("/")
            if len(parts) != 4 or parts[1] != "color" or not parts[2].startswith(a.crop + "___") or not parts[3]:
                continue
            label = parts[2].split("___", 1)[1]
            dst = img_root / label / parts[3]
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(n))
            items.append((str(dst), label, leaf_id(parts[3], parts[2], leaf_map)))
    rows = group_split(items, seed=0)
    write_split(rows, out / "split.csv", root=out)
    from collections import Counter
    c = Counter((r["split"]) for r in rows)
    g = len({r["group"] for r in rows})
    print(f"{len(rows)} photos of {g} leaves, {len({r['label'] for r in rows})} classes -> "
          f"train {c['train']} / val {c['val']} / test {c['test']}  ({out / 'split.csv'})")
    get_plantdoc(out)


if __name__ == "__main__":
    main()
