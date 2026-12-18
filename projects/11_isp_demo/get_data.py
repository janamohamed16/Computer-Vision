"""Download real phone RAW files for realraw.py.

    python get_data.py            # -> data/dng/*.dng  (33 files, ~430 MB)

Source: Hugging Face dataset ``Temporarium/HDR_Photos_VAE_Training_DNG``
(CC0), folder ``cellphonequality/``: 33 DNGs shot on a Google Pixel phone
(12 MP and 3 MP, 14-bit BGGR Bayer). Each DNG also stores the phone's own
JPEG preview, which realraw.py uses as the "phone output" for comparison.
"""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download("Temporarium/HDR_Photos_VAE_Training_DNG", repo_type="dataset",
                               allow_patterns=["cellphonequality/*.dng"], local_dir=Path(a.out) / "download"))
    dst = Path(a.out) / "dng"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted((d / "cellphonequality").glob("*.dng")):
        if not (dst / f.name).exists():
            shutil.copy(f, dst / f.name)
    print(len(list(dst.glob("*.dng"))), "DNG files in", dst)


if __name__ == "__main__":
    main()
