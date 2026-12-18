"""Download APTOS 2019 and make a grade-stratified train/val/test split.

    python get_data.py          # -> data/aptos/<grade>/*.png + data/split.csv

Source: APTOS 2019 Blindness Detection (Asia Pacific Tele-Ophthalmology
Society; Kaggle competition data), the 224x224 copy on Hugging Face
(``bumbledeep/aptos``, MIT): 3,662 retinal fundus photos graded 0-4 by
clinicians (0 none, 1 mild, 2 moderate, 3 severe, 4 proliferative DR).

Screening task: normal (grade 0) vs abnormal (grades 1-4). The grade is
kept in the CSV so recall can be reported per severity grade. The split is
stratified by GRADE (not just by normal/abnormal), so every grade appears in
train, val and test in the same proportion.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import numpy as np

from cvcommon.transfer import write_split

HERE = Path(__file__).resolve().parent
REPO = "bumbledeep/aptos"
GRADES = ["no_dr", "mild", "moderate", "severe", "proliferative"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    out = Path(a.out)
    d = snapshot_download(REPO, repo_type="dataset", local_dir=out / "download")
    rows, i = [], 0
    for f in sorted(Path(d, "data").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            g = int(r["label_code"])
            dst = out / "aptos" / str(g) / f"aptos_{i:05d}.png"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(dst)
            rows.append({"path": str(dst), "label": "normal" if g == 0 else "abnormal", "grade": g})
            i += 1
    rng = np.random.default_rng(0)
    for g in range(5):
        idx = [k for k, r in enumerate(rows) if r["grade"] == g]
        idx = [idx[k] for k in rng.permutation(len(idx))]
        n_tr, n_va = int(0.7 * len(idx)), int(0.15 * len(idx))
        for j, k in enumerate(idx):
            rows[k]["split"] = "train" if j < n_tr else "val" if j < n_tr + n_va else "test"
    write_split(rows, out / "split.csv", root=out)
    from collections import Counter
    c = Counter((r["split"], r["grade"]) for r in rows)
    print(f"{len(rows)} fundus photos")
    for s in ("train", "val", "test"):
        print(f"  {s:5s}: " + "  ".join(f"g{g}={c[(s, g)]}" for g in range(5)))


if __name__ == "__main__":
    main()
