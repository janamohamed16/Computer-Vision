"""Face detection and cropping.

Default: OpenCV's bundled Haar cascade (no download). Better: YuNet
(``face_detection_yunet_2023mar.onnx`` from the OpenCV model zoo), pass its
path with ``--yunet``.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FaceDetector:
    def __init__(self, yunet_path: str | None = None, min_size: int = 60):
        self.min_size = min_size
        self.yunet = None
        if yunet_path:
            self.yunet = cv2.FaceDetectorYN_create(str(yunet_path), "", (320, 320), 0.8)
        else:
            self.haar = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))

    def detect(self, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Face boxes (x, y, w, h), largest first."""
        if self.yunet is not None:
            h, w = img.shape[:2]
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(img)
            boxes = [] if faces is None else [tuple(int(v) for v in f[:4]) for f in faces]
        else:
            gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            boxes = [tuple(int(v) for v in b) for b in
                     self.haar.detectMultiScale(gray, 1.1, 5, minSize=(self.min_size, self.min_size))]
        return sorted(boxes, key=lambda b: -b[2] * b[3])


def crop_face(img: np.ndarray, box, margin: float = 0.3, size: int = 224) -> np.ndarray:
    """Square crop around the box with context margin (blending seams live at the face border)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * (1 + 2 * margin)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = int(round(cx + s / 2)), int(round(cy + s / 2))
    H, W = img.shape[:2]
    pad = [max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W)]
    if any(pad):
        img = cv2.copyMakeBorder(img, *pad, cv2.BORDER_REFLECT)
        x0, x1, y0, y1 = x0 + pad[2], x1 + pad[2], y0 + pad[0], y1 + pad[0]
    return cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def centre_crop(img: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)
