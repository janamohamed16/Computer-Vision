"""Download the Eurocoin Vision Dataset (96 labelled photos, 911 coins).

    python get_data.py             # -> data/eurocoin/data/train/{*.jpg,*.png,...,metadata.jsonl}
    python get_data.py --foreign   # also Indonesian rupiah coins for fakes.py -> data/idr (285 MB)

Source: Hugging Face ``3v3r51nc3/eurocoin-vision-dataset`` (MIT licence).
Real phone photos of euro coins on varied backgrounds, 8 denominations,
bounding boxes per coin, 7 photo groups (one photographer / phone each).
About 380 MB.

Note: in the rotated phone photos of groups gp1 and gp4 the boxes are stored
in the wrong frame; eurocoins.load() corrects this (see the comment there).
"""
from pathlib import Path


def main():
    import sys
    from huggingface_hub import snapshot_download
    out = Path(__file__).resolve().parent / "data" / "eurocoin"
    snapshot_download("3v3r51nc3/eurocoin-vision-dataset", repo_type="dataset", local_dir=out, max_workers=4)
    print("->", out)
    if "--foreign" in sys.argv:
        # IDR Coins Dataset (MIT): 395 phone photos of single Indonesian coins with boxes
        idr = Path(__file__).resolve().parent / "data" / "idr"
        snapshot_download("IceKhoffi/idr-coins", repo_type="dataset", local_dir=idr, max_workers=4)
        print("->", idr)


if __name__ == "__main__":
    main()
