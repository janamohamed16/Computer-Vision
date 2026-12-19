"""Download real ID-document photos with ground truth for the benchmark.

    python get_data.py        # -> data/midv/<subset>/*.jpg + data/midv/annotations.json

Source: "MIDV-DoB mini" (Hugging Face ``zimka/midv-DoB-mini``), a subset of
MIDV-2020 (Bulatov et al. 2022, Smart Engines; mock identity documents with
artificially generated faces and data, free for research). 31 document types
from many countries (ID cards, passports, driving licences); for every photo:
the 4 card corners and the date of birth printed on the card, with its
position on the template.
  * ``distortion``: 184 phone photos, cards held in the hand or lying on a
    table at strong angles, glare, blur.
  * ``lightning``: 92 photos under poor or harsh lighting (very dark scenes,
    lamp glare, colour casts), the condition this project targets.
  * ``template``: 46 flat scans (the reference size and DoB box per type).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "zimka/midv-DoB-mini"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    out = Path(a.out) / "midv"
    d = Path(snapshot_download(REPO, repo_type="dataset", local_dir=Path(a.out) / "download"))
    templates, items = {}, []
    for subset in ("template", "distortion", "lightning"):
        for i, r in enumerate(pq.read_table(d / "data" / f"{subset}-00000-of-00001.parquet").to_pylist()):
            m, meta = r["markup"], r["markup"]["meta"]
            dst = out / subset / f"{subset}_{i:03d}_{meta['template_name']}.jpg"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(dst, quality=95)
            rec = {"path": str(dst.relative_to(out)), "subset": subset, "template_id": m["template_id"],
                   "template_name": meta["template_name"], "date_of_birth": m["date_of_birth"],
                   "card_quad": meta["card_quad"], "image_size": meta["image_size"]}
            if subset == "template":
                templates[m["template_id"]] = {"size": meta["image_size"], "dob_quad": meta["dob_quad"],
                                               "name": meta["template_name"], "path": rec["path"]}
            else:
                items.append(rec)
    json.dump({"templates": templates, "photos": items}, open(out / "annotations.json", "w"), indent=1)
    print(f"{len(items)} photos ({sum(i['subset'] == 'distortion' for i in items)} distortion, "
          f"{sum(i['subset'] == 'lightning' for i in items)} lightning), {len(templates)} templates "
          f"of {len({t['name'] for t in templates.values()})} document types")


if __name__ == "__main__":
    main()
