import numpy as np


def test_01_scanner_corners_and_scan(load):
    with load("01_document_scanner") as imp:
        scanner, syn = imp("scanner"), imp("synthetic")
        for seed in range(3):
            photo, gt = syn.photograph(syn.make_page(rng=np.random.default_rng(seed)), seed=seed)
            res = scanner.scan(photo)
            assert np.abs(res.corners - gt).max() < 4
            assert res.scan.ndim == 2 and set(np.unique(res.scan)) <= {0, 255}
            h, w = res.warped.shape[:2]
            assert abs(h / w - 877 / 620) < 0.15        # perspective: only approximate
            h, w = scanner.scan(photo, aspect=1.414).warped.shape[:2]
            assert abs(h / w - 1.414) < 0.01


def test_01_hough_fallback(load):
    with load("01_document_scanner") as imp:
        scanner, syn = imp("scanner"), imp("synthetic")
        import cv2
        photo, gt = syn.photograph(syn.make_page(), seed=5)
        small = cv2.resize(photo, None, fx=800 / 1200, fy=800 / 1200)
        quad = scanner.find_corners_hough(scanner.edge_map(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
        assert quad is not None
        assert np.abs(quad / (800 / 1200) - gt).max() < 10


def test_02_lanes_offset(load, tmp_path):
    with load("02_lane_detector") as imp:
        lanes, syn = imp("lanes"), imp("synthetic")
        clip = tmp_path / "c.mp4"
        gt = syn.make_clip(str(clip), n=40)
        rep = lanes.run_video(str(clip))
        assert rep["both_lanes_rate"] > 0.9
        assert rep["departure_frames"] > 0


def test_03_panorama_order_and_size(load):
    with load("03_panorama_stitcher") as imp:
        stitch, syn = imp("stitch"), imp("synthetic")
        vs = syn.views(syn.scene(), n=3)
        res = stitch.stitch([vs[2], vs[0], vs[1]], "sift", "multiband")
        assert sorted(res.used) == [0, 1, 2]
        assert res.order in ([1, 2, 0], [0, 2, 1])
        assert res.panorama.shape[1] > 1.8 * vs[0].shape[1]


def test_04_coins_total(load):
    with load("04_coin_counter") as imp:
        coins, syn = imp("coins"), imp("synthetic")
        pile = [(s.name, s.diameter_mm, s.look) for s in coins.COINS for _ in range(2)]
        img, truth = syn.make_photo(pile, seed=1)
        found, ppm = coins.count_coins(img, marker_mm=40)
        assert abs(ppm - 8.0) < 0.2
        assert sorted(c.label for c in found) == sorted(truth)


def test_05_bubble_sheet(load):
    with load("05_bubble_sheet_grader") as imp:
        grader, syn, tpl = imp("grader"), imp("synthetic"), imp("template")
        lay = tpl.Layout(questions=10, choices=4)
        rng = np.random.default_rng(0)
        ans = ["A", "B", "C", "D", None, "A", "B", "C", "D", "A"]
        page = syn.fill(lay, ans, rng, faint={1: "C"}, extra={2: "A"})
        res = grader.grade_image(syn.photograph(page, seed=3), "ABCDAABCDA", lay)
        got = [a.answer for a in res.answers]
        assert got[0] == "A" and got[1] == "B" and got[2] is None and got[3] == "D"
        assert res.answers[4].flag == "blank"
        assert res.answers[1].flag == "ambiguous"
        assert res.answers[2].flag == "multiple"
        assert got[5:] == ["A", "B", "C", "D", "A"]
        rows = grader.item_analysis([res, res], "ABCDAABCDA", 4)
        assert rows[0]["facility"] == 1.0


def test_06_court(load):
    with load("06_court_topdown_view") as imp:
        court, syn = imp("court"), imp("synthetic")
        for sport in ("basketball", "futsal"):
            img, corners, feet, players_m = syn.stands_view(sport, seed=2)
            res = court.to_topdown(img, sport, points=feet)
            assert np.linalg.norm(res.points_m - players_m, axis=1).max() < 0.5
