"""Run the ISP on the bundled samples; compare demosaic methods by PSNR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2

import isp
from make_samples import SAMPLES_DIR, ensure_samples

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for p in ensure_samples(force=True):
        raw, meta = isp.load_raw(p)
        ref = cv2.cvtColor(cv2.imread(str(SAMPLES_DIR / f"{p.stem}_reference.png")), cv2.COLOR_BGR2RGB)
        for dm in ("bilinear", "ea", "vng"):
            stages = isp.run(raw, meta, isp.ISPConfig(demosaic=dm))
            final = list(stages.values())[-1]
            if p.stem == "colour_chart":   # report patches and the aliasing stress area apart
                print(f"{p.stem:13s} {dm:8s} PSNR patches+sweep {isp.psnr(final[:310], ref[:310]):.2f} dB, "
                      f"fine-line moire area {isp.psnr(final[320:], ref[320:]):.2f} dB")
            else:
                print(f"{p.stem:13s} {dm:8s} PSNR vs ground truth: {isp.psnr(final, ref):.2f} dB")
            if dm == "bilinear":
                for k, (name, im) in enumerate(stages.items()):
                    cv2.imwrite(str(OUT / f"{p.stem}_stage{k}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        no_wb = list(isp.run(raw, meta, isp.ISPConfig(wb="none")).values())[-1]
        print(f"{p.stem:13s} without white balance:  {isp.psnr(no_wb, ref):.2f} dB")


if __name__ == "__main__":
    main()
