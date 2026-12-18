"""Download real scanned ballot bubbles (UConn VoterCenter, Zenodo record 18344123).

    python get_data.py        # -> data/uconn/postprint/*.pt  (686 MB zip, keeps the post-print files)

"UConn Voter Center - Voting Bubbles with Marginal Marks" v2 (BSD-4-Clause):
40x50 grey crops of oval bubbles from Connecticut ballots, printed and scanned
again, labelled marked / not marked. The files are PyTorch tensor dicts; they
are read with torch.load(weights_only=True), which refuses anything but tensors.
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/18344123/files/uconn_votercenter_v2.zip?download=1"
OUT = Path(__file__).resolve().parent / "data" / "uconn"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = OUT / "uconn_votercenter_v2.zip"
    if not z.exists():
        print("downloading 686 MB ...", flush=True)
        urllib.request.urlretrieve(URL, z)
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if n.startswith("postprint/") and n.endswith(".pt"):
                f.extract(n, OUT)
    z.unlink()
    print("->", OUT / "postprint")


if __name__ == "__main__":
    main()
