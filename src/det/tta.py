"""TTA 변환과 박스 역변환 (설계 문서 7.1절, K = 8).

forward(img, k)는 변환된 이미지를, inverse(boxes, k, shape)는 변환된 이미지에서 나온
정규화 좌표 박스(x1, y1, x2, y2 ∈ [0, 1])를 원 이미지 정규화 좌표로 되돌린다.
축소(0.9)는 가운데 정렬 후 평균색 테두리, 확대(1.1)는 가운데 자르기다
(Ultralytics가 입력을 512로 다시 맞추므로 단순 크기 변경은 효과가 없다).
"""
from __future__ import annotations

import cv2
import numpy as np

TTA = ["orig", "hflip", "vflip", "hvflip", "zoom_out_0.9", "zoom_in_1.1", "bright_+10", "gamma_0.9"]
K = len(TTA)


def _zoom_geom(h, w, f):
    """배율 f로 바꾼 크기와 원 이미지 대비 오프셋(축소: 붙일 위치, 확대: 자를 위치)."""
    nh, nw = int(round(h * f)), int(round(w * f))
    return nh, nw, abs(h - nh) // 2, abs(w - nw) // 2


def forward(img: np.ndarray, k: int) -> np.ndarray:
    name = TTA[k]
    h, w = img.shape[:2]
    if name == "orig":
        return img
    if name == "hflip":
        return img[:, ::-1].copy()
    if name == "vflip":
        return img[::-1].copy()
    if name == "hvflip":
        return img[::-1, ::-1].copy()
    if name == "zoom_out_0.9":
        nh, nw, oy, ox = _zoom_geom(h, w, 0.9)
        out = np.empty_like(img)
        out[:] = img.reshape(-1, 3).mean(axis=0).round().astype(np.uint8)
        out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        return out
    if name == "zoom_in_1.1":
        nh, nw, oy, ox = _zoom_geom(h, w, 1.1)
        big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return big[oy:oy + h, ox:ox + w].copy()
    if name == "bright_+10":
        return np.clip(img.astype(np.float32) * 1.1, 0, 255).round().astype(np.uint8)
    if name == "gamma_0.9":
        lut = np.clip(((np.arange(256) / 255.0) ** 0.9) * 255.0, 0, 255).round().astype(np.uint8)
        return cv2.LUT(img, lut)
    raise ValueError(name)


def inverse(boxes: np.ndarray, k: int, shape) -> np.ndarray:
    """변환 이미지의 정규화 xyxy (N, 4) → 원 이미지 정규화 xyxy. 이미지 밖은 [0, 1]로 자른다."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    name = TTA[k]
    h, w = shape[:2]
    if name in ("hflip", "hvflip"):
        b[:, [0, 2]] = 1.0 - b[:, [2, 0]]
    if name in ("vflip", "hvflip"):
        b[:, [1, 3]] = 1.0 - b[:, [3, 1]]
    if name == "zoom_out_0.9":
        nh, nw, oy, ox = _zoom_geom(h, w, 0.9)
        b[:, [0, 2]] = (b[:, [0, 2]] * w - ox) / nw
        b[:, [1, 3]] = (b[:, [1, 3]] * h - oy) / nh
    if name == "zoom_in_1.1":
        nh, nw, oy, ox = _zoom_geom(h, w, 1.1)
        b[:, [0, 2]] = (b[:, [0, 2]] * w + ox) / nw
        b[:, [1, 3]] = (b[:, [1, 3]] * h + oy) / nh
    return np.clip(b, 0.0, 1.0)
