import numpy as np


def test_07_parking(load, tmp_path):
    with load("07_parking_occupancy") as imp:
        parking, syn = imp("parking"), imp("synthetic")
        import csv
        import cv2
        gt = syn.make_clip(str(tmp_path / "lot.mp4"), n_frames=80, empty_path=str(tmp_path / "e.png"))
        bays = []
        for prefix, quad, n in syn.ROWS:
            bays += parking.grid_bays(quad, n, prefix)
        for method in ("edge", "mog2"):
            parking.run(str(tmp_path / "lot.mp4"), [parking.Bay(b.id, b.polygon) for b in bays],
                        tmp_path / method, parking.OccupancyConfig(method=method), write_video=False,
                        empty_frame=cv2.imread(str(tmp_path / "e.png")))
            rows = list(csv.reader(open(tmp_path / method / "occupancy_log.csv")))[1:]
            pred = np.array([[int(v) for v in r[1:]] for r in rows], bool)
            assert (pred == gt).mean() > 0.9, method


def test_08_produce_sizes(load):
    with load("08_produce_sizer") as imp:
        sizer, syn = imp("sizer"), imp("synthetic")
        truth = [(120, 40, 62, 58, syn.TOMATO_RED), (90, 130, 48, 46, syn.GREEN), (200, 140, 40, 22, syn.DATE_BROWN)]
        items, _, _ = sizer.run(syn.scene(truth, seed=1), marker_mm=50)
        assert len(items) == 3
        got = sorted((i.length_mm, i.width_mm) for i in items)
        exp = sorted((L, W) for _, _, L, W, _ in truth)
        for (gl, gw), (el, ew) in zip(got, exp):
            assert abs(gl - el) / el < 0.05 and abs(gw - ew) / ew < 0.08
        assert {i.grade for i in items} >= {"red (ripe)", "green (unripe)"}


def test_09_id_rectifier(load):
    with load("09_id_tag_rectifier") as imp:
        rect, syn = imp("rectifier"), imp("synthetic")
        import cv2
        for seed in range(3):
            photo, gt, tm = syn.harsh_photo(seed)
            res = rect.rectify(photo, width=syn.CARD_W)
            assert np.abs(res.corners - gt).max() < 4
            tm = cv2.resize(tm, res.rectified.shape[1::-1])
            assert rect.text_readability(res.stages["binary"], tm) > 0.6
        assert rect.char_accuracy("AB12", "AB13") == 0.75


def test_10_hdr(load):
    with load("10_hdr_fusion") as imp:
        hdr, syn = imp("hdr"), imp("synthetic")
        imgs, times, E = syn.bracket(ghost=False)
        M = hdr.merge_radiance(imgs, times)
        a, b = hdr.luminance(M), hdr.luminance(E)
        d = np.log2(a + 1e-6) - np.log2(b + 1e-6)
        assert np.mean(np.abs(d - np.median(d))) < 0.15
        out = hdr.durand(M)
        hi, lo = hdr.clipped_fraction(out)
        assert hi < 0.02 and lo < 0.02


def test_11_isp(load):
    with load("11_isp_demo") as imp:
        isp, ms = imp("isp"), imp("make_samples")
        rgb = ms.scene()
        raw, meta = isp.simulate_raw(rgb, noise=0.001)
        assert raw.dtype == np.uint16 and raw.max() <= meta.white_level
        final = list(isp.run(raw, meta, isp.ISPConfig(use_ccm=False)).values())[-1]
        assert isp.psnr(final, rgb) > 28
        no_wb = list(isp.run(raw, meta, isp.ISPConfig(wb="none", use_ccm=False)).values())[-1]
        assert isp.psnr(no_wb, rgb) < isp.psnr(final, rgb) - 5


def test_12_ar_pose(load):
    with load("12_ar_exhibit_guide") as imp:
        ar, syn = imp("ar_guide"), imp("synthetic")
        import cv2
        from cvcommon.calib import Intrinsics
        intr = Intrinsics.guess(960, 540, 70)
        markers = {0: (-300.0, -100.0), 1: (300.0, -100.0)}
        rvec, tvec = list(syn.camera_path(5))[2]
        frame = syn.render(intr, markers, 80.0, rvec, tvec)
        out, poses = ar.annotate(frame, intr, 80.0, ar.DEFAULT_CONTENT)
        assert {p.marker_id for p in poses} == {0, 1}
        R, _ = cv2.Rodrigues(rvec)
        for p in poses:
            true_t = R @ np.array([*markers[p.marker_id], 0.0]) + tvec.ravel()
            assert np.linalg.norm(p.tvec.ravel() - true_t) < 25
        assert not np.array_equal(out, frame)
