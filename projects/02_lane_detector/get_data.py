"""Download the TuSimple lane benchmark.

    python get_data.py            # -> data/tusimple/  (~1.9 GB)

Source: Hugging Face dataset ``dotblue/TuSimple`` (a copy of
https://github.com/TuSimple/tusimple-benchmark, Apache-2.0). It has every
label file (3,626 training and 2,782 test clips) but only 500 of the clips'
frames: 267 training and 233 test clips of 20 frames each, 1280x720.
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "data" / "tusimple"))
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    snapshot_download("dotblue/TuSimple", repo_type="dataset", local_dir=a.out,
                      allow_patterns=["clips/**", "*.json", "README.md"])
    print("TuSimple in", a.out)
