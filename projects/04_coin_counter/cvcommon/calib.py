"""Camera calibration and ArUco marker helpers (OpenCV >= 4.7 API)."""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DICT = cv2.aruco.DICT_4X4_50


@dataclass
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    rms: float | None = None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "K": self.K.tolist(), "dist": self.dist.ravel().tolist(),
            "image_size": list(self.image_size), "rms": self.rms}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Intrinsics":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["K"], dtype=np.float64), np.array(d["dist"], dtype=np.float64),
                   tuple(d["image_size"]), d.get("rms"))

    @classmethod
    def guess(cls, width: int, height: int, fov_deg: float = 65.0) -> "Intrinsics":
        """A pinhole guess for an uncalibrated phone camera (no distortion)."""
        f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
        return cls(K, np.zeros(5), (width, height))


def calibrate_chessboard(image_paths: list[str], pattern=(9, 6), square_mm: float = 25.0
                         ) -> Intrinsics:
    """Classic Zhang calibration from chessboard photos.

    ``pattern`` counts *inner* corners (columns, rows).
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in image_paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts.append(corners)
    if len(obj_pts) < 3:
        raise RuntimeError(f"Chessboard found in only {len(obj_pts)} images; need >= 3")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return Intrinsics(K, dist, size, float(rms))


def calibrate_cli(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Chessboard camera calibration")
    ap.add_argument("images", help="glob, e.g. 'calib/*.jpg'")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--out", default="camera.json")
    a = ap.parse_args(argv)
    intr = calibrate_chessboard(sorted(glob.glob(a.images)), (a.cols, a.rows), a.square_mm)
    intr.save(a.out)
    print(f"RMS reprojection error: {intr.rms:.3f}px -> {a.out}")


def aruco_detector(dictionary: int = DEFAULT_DICT) -> cv2.aruco.ArucoDetector:
    d = cv2.aruco.getPredefinedDictionary(dictionary)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, params)


def detect_markers(image: np.ndarray, dictionary: int = DEFAULT_DICT
                   ) -> dict[int, np.ndarray]:
    """Return {marker_id: (4, 2) corners in TL, TR, BR, BL order}."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco_detector(dictionary).detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def marker_image(marker_id: int, side_px: int = 200, dictionary: int = DEFAULT_DICT,
                 border_px: int = 0) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(dictionary)
    img = cv2.aruco.generateImageMarker(d, marker_id, side_px)
    if border_px:
        img = cv2.copyMakeBorder(img, border_px, border_px, border_px, border_px,
                                 cv2.BORDER_CONSTANT, value=255)
    return img


def marker_object_points(side: float) -> np.ndarray:
    """3D corners of a square marker centred at the origin (z=0), TL,TR,BR,BL."""
    s = side / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)


def plane_homography_from_marker(corners_px: np.ndarray, side_mm: float) -> np.ndarray:
    """Homography mapping image pixels to millimetres on the marker's plane.

    The marker's top-left corner is the origin, x to the right, y down.
    """
    dst = np.array([[0, 0], [side_mm, 0], [side_mm, side_mm], [0, side_mm]], np.float32)
    return cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst)
