"""Compare the three counters on synthetic crowds, then monitor a filling clip."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import density as dn
import monitor
from synthetic import crowd_image, make_filling_clip, make_points_dataset

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = make_points_dataset(OUT / "synthetic_crowds", n_images=24)
    samples = dn.load_points_folder(data)
    train, test = samples[:18], samples[18:]
    texture = dn.TextureRegressor().fit(train)
    errs = {"texture regression": [], "LoG blobs": []}
    if "--cnn" in sys.argv:
        import train_cnn
        train_cnn.train(train, test, OUT / "csrnet", epochs=15, pretrained=False, lr=1e-4)
        model, scale = train_cnn.load_model(OUT / "csrnet" / "csrnet.pt")
        errs["CSRNet-lite"] = []
    for s in test:
        img = cv2.imread(str(s.image))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        true = len(s.points)
        errs["texture regression"].append(texture.predict_map(gray).sum() - true)
        errs["LoG blobs"].append(len(dn.count_blobs(gray, 10)) - true)
        if "CSRNet-lite" in errs:
            errs["CSRNet-lite"].append(dn.predict_density(model, img).sum() / scale - true)
    print(f"count error on {len(test)} test images (true counts {[len(s.points) for s in test]}):")
    for k, e in errs.items():
        e = np.array(e)
        print(f"  {k:20s} MAE {np.abs(e).mean():6.1f}   RMSE {np.sqrt((e ** 2).mean()):6.1f}")

    # one annotated image, assuming the view covers 20 m x 15 m of floor
    img, pts = crowd_image(320, seed=3)
    est = monitor.Estimator("blob", head_px=10)
    rep, vis = monitor.analyse(img, est, monitor.area_map(img.shape[:2], 300.0, None))
    cv2.imwrite(str(OUT / "density_overlay.jpg"), vis)
    print(f"single image: true {len(pts)}, estimated {rep.count:.0f}, peak {rep.peak_density:.1f}/m2 -> {rep.level}")

    clip = OUT / "filling_crowd.mp4"
    truth = make_filling_clip(str(clip))
    rows = monitor.run_video(str(clip), est, OUT, area_m2=300.0, alarm_per_min=300)
    first = next((r["t_s"] for r in rows if r["alarm"]), None)
    print(f"clip: count {rows[0]['count']:.0f} -> {rows[-1]['count']:.0f} (true {truth[0]} -> {truth[-1]}); "
          f"surge starts at 15.0 s, first rate alarm at {first} s")


if __name__ == "__main__":
    main()
