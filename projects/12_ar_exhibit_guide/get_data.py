"""Download the ICRA 2020 AprilTag localisation benchmark (forward + circle).

    python get_data.py          # -> data/apriltag/{forward,circle}/  (about 1.1 GB download)

Kallwies, Forkel & Wuensche, "Determining and Improving the Localization
Accuracy of AprilTag Detection", ICRA 2020, mirrored on Hugging Face as
``NoeFontana/apriltag-validation-data``. Each scenario has rendered frames
(pure_tags_images/) and tags.csv with the true position of every tag corner.
The "random" (1.6 GB) and "rotation" (2.5 GB) scenarios are not needed here.
"""
from __future__ import annotations

import tarfile
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "apriltag"


def main():
    from huggingface_hub import hf_hub_download
    OUT.mkdir(parents=True, exist_ok=True)
    for scen in ("forward", "circle"):
        if (OUT / scen / "tags.csv").exists():
            continue
        p = hf_hub_download("NoeFontana/apriltag-validation-data", f"{scen}.tar.xz", repo_type="dataset",
                            local_dir=OUT)
        with tarfile.open(p) as t:
            t.extractall(OUT, filter="data")
        Path(p).unlink()
        print(scen, "->", OUT / scen)


if __name__ == "__main__":
    main()
