import numpy as np
import pytest

torch = pytest.importorskip("torch")

FAST = dict(arch="smallcnn", epochs=1, img_size=64, batch_size=16, pretrained=False, freeze=False,
            log=lambda s: None)


def test_cvcommon_models_and_metrics(load):
    with load("13_leaf_disease_classifier"):
        from cvcommon import dl
    m = dl.build_model("resnet18", 3, pretrained=False, freeze_backbone=True, in_chans=1)
    assert m(torch.zeros(2, 1, 64, 64)).shape == (2, 3)
    assert all(not p.requires_grad for n, p in m.named_parameters() if not n.startswith("fc"))
    rep = dl.classification_report([0, 0, 1, 1], np.array([[.9, .1], [.4, .6], [.2, .8], [.7, .3]]), ["n", "p"])
    assert rep["sensitivity"] == 0.5 and rep["specificity"] == 0.5 and rep["roc_auc"] == 0.75
    x = torch.rand(1, 3, 64, 64)
    small = dl.build_model("smallcnn", 2)
    assert dl.grad_cam(small, x, 1).shape == (64, 64)
    assert dl.occlusion_map(small, x, 1, patch=16, stride=16).shape == (64, 64)


def test_13_leaf_pipeline(load, tmp_path):
    with load("13_leaf_disease_classifier") as imp:
        syn, classical = imp("synthetic"), imp("classical")
        from cvcommon import dl
        data = syn.make_dataset(tmp_path / "leaves", per_class=10, size=96)
        knn = classical.run(data, tmp_path / "knn")
        assert knn["accuracy"] > 0.4                         # 5 classes, chance = 0.2
        cnn = dl.run_training(data, tmp_path / "cnn", **FAST)
        assert (tmp_path / "cnn" / "model.pt").exists() and "confusion_matrix" in cnn
        model, meta = dl.load_checkpoint(tmp_path / "cnn" / "model.pt")
        probs = dl.predict_image(model, meta, np.zeros((80, 80, 3), np.uint8))
        assert abs(sum(probs.values()) - 1) < 1e-5


def test_14_arabic_segmentation_and_reader(load, tmp_path):
    with load("14_arabic_ocr") as imp:
        seg, syn, data, reader = imp("segment"), imp("synthetic"), imp("data"), imp("reader")
        from cvcommon import dl
        img = syn.render_words(["سلام", "مصر"], seed=0)
        glyphs = seg.segment(img)
        assert len(glyphs) == 7
        assert len(seg.split_words(glyphs)) == 2
        # AHCD-style CSV export (column-major 32x32 rows, labels 1..28)
        X = np.zeros((3, 1024), np.uint8); X[:, :32] = 255
        np.savetxt(tmp_path / "csvTrainImages.csv", X, fmt="%d", delimiter=",")
        np.savetxt(tmp_path / "csvTrainLabel.csv", np.array([1, 2, 28]), fmt="%d")
        assert data.export_csv(tmp_path / "csvTrainImages.csv", tmp_path / "csvTrainLabel.csv", tmp_path / "out", "train") == 3
        assert (tmp_path / "out" / "train" / "27_yeh").is_dir()
        ds = syn.make_dataset(tmp_path / "letters", per_class=3)
        dl.run_training(ds, tmp_path / "run", grayscale=True, hflip=False, **{**FAST, "img_size": 32})
        r = reader.Reader(tmp_path / "run" / "model.pt")
        text = r.read(img)
        assert len(text.replace(" ", "")) == 7 and text.count(" ") == 1
        assert reader.cer("abc", "abd") == pytest.approx(1 / 3)


def test_15_deepfake_video_verdict(load, tmp_path):
    with load("15_deepfake_detector") as imp:
        syn, pv, faces = imp("synthetic"), imp("predict_video"), imp("faces")
        from cvcommon import dl
        syn.make_dataset(tmp_path / "crops", per_class=12, size=64)
        syn.make_videos(tmp_path / "vids", n=1, frames=6, size=64)
        dl.run_training(tmp_path / "crops", tmp_path / "run", **FAST)
        det = pv.Detector(tmp_path / "run" / "model.pt", detect_faces=False)
        v = det.video(tmp_path / "vids" / "fake" / "fake_0.mp4", every=1, explain_dir=tmp_path / "x")
        assert v.frames_scored == 6 and v.verdict in ("real", "fake")
        assert (tmp_path / "x" / "fake_0_gradcam.jpg").exists()
        assert faces.crop_face(np.zeros((100, 120, 3), np.uint8), (90, 70, 40, 40), size=50).shape == (50, 50, 3)
        faces.FaceDetector()   # bundled Haar cascade loads


def test_16_vehicle_counts(load, tmp_path):
    with load("16_vehicle_counter") as imp:
        counter, syn = imp("counter"), imp("synthetic")
        import cv2
        from collections import Counter
        truth = syn.make_clip(str(tmp_path / "j.mp4"))
        H = syn.world_to_image_H()
        line = cv2.perspectiveTransform(np.float32([[[30, -1]], [[30, 16]]]), H).reshape(2, 2)
        g = counter.GroundPlane(syn.ground_json()["image"], syn.ground_json()["world_m"])
        res = counter.run(str(tmp_path / "j.mp4"), (tuple(line[0]), tuple(line[1])), ground=g)
        assert res.counts == dict(Counter(v["kind"] for v in truth))
        est = sorted(s for v in res.speeds_kmh.values() for s in v)
        true = sorted(v["speed"] * 3.6 for v in truth)
        assert abs(np.median(est) - np.median(true)) < 5


def test_17_crowd(load):
    with load("17_crowd_density") as imp:
        dn, syn, mon = imp("density"), imp("synthetic"), imp("monitor")
        import cv2
        pts = np.array([[10, 10], [50, 60], [99, 5]], np.float32)
        D = dn.density_map(pts, (80, 120))
        assert D.sum() == pytest.approx(3, abs=1e-3)
        assert dn.downsample_density(D, 8).sum() == pytest.approx(D[:80, :120].sum(), abs=1e-3)
        assert dn.density_map(pts, (80, 120), sigma=None).sum() == pytest.approx(3, abs=1e-3)
        img, p = syn.crowd_image(60, seed=1, hotspot=None)
        n = len(dn.count_blobs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 10))
        assert abs(n - len(p)) <= 0.15 * len(p)
        net = dn.build_csrnet(pretrained=False)
        assert net(torch.zeros(1, 3, 64, 96)).shape == (1, 1, 8, 12)
        rm = mon.RateMonitor(fps=1, window_s=10, alarm_per_min=30)
        flags = [rm.update(t, 100 + 2 * t)[1] for t in range(10)]
        assert flags[-1]                                      # +120 people/min > 30
        assert mon.level(1.0)[0] == "SAFE" and mon.level(5)[0] == "OVERCROWDED"


def test_18_medical(load, tmp_path):
    with load("18_medical_screening") as imp:
        syn, ev = imp("synthetic"), imp("evaluate")
        from cvcommon import dl
        data = syn.make_dataset(tmp_path / "f", n=60)
        dl.run_training(data, tmp_path / "run", balance="loss", **FAST)
        rep = ev.evaluate(str(tmp_path / "run" / "model.pt"), str(data / "val"), str(tmp_path / "e"),
                          str(data / "manifest.csv"), 0.9, n_maps=1)
        assert "by_grade" in rep and "default_threshold" in rep
        y = np.array([1, 1, 1, 1, 0]); p = np.array([.9, .8, .3, .2, .1])
        t = ev.threshold_for_sensitivity(y, p, 0.75)
        assert ((p >= t)[y == 1]).mean() >= 0.75 and t == pytest.approx(0.3)
