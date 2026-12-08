"""입력 손상 함수 (설계 문서 6절).

모든 함수는 BGR uint8 이미지를 받아 같은 크기의 BGR uint8 이미지를 돌려준다.
무작위 요소(방향·위치)는 (stem, 손상 종류)로 정한 시드에서만 나오므로 같은 입력이면 항상 같은 출력이 나온다.
강도는 손상마다 하나의 수치 `s`로 표현한다(값이 클수록 심함).

- design 손상(q 설계용): blur, bright_contrast
- held-out 손상(보류 평가): motion_blur, jpeg, occlusion
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

DESIGN = ["blur", "bright_contrast"]
HELD_OUT = ["motion_blur", "jpeg", "occlusion"]
CORRUPTIONS = DESIGN + HELD_OUT

# 강도 후보 격자 (관문 2 스윕에서 이 중 3단계를 고른다)
GRID = {
    "blur": [0.75, 1.5, 2.5, 3.5, 5.0, 7.0],            # 가우시안 sigma (px)
    "bright_contrast": [0.15, 0.3, 0.45, 0.6, 0.75, 0.9],  # 대비 감소율, 밝기 이동 = ±100·s
    "motion_blur": [5, 9, 13, 19, 27, 37],                # 커널 길이 (px)
    "jpeg": [40, 25, 15, 10, 6, 3],                       # JPEG 품질 (작을수록 심함)
    "occlusion": [0.02, 0.04, 0.07, 0.1, 0.15, 0.2],      # 가림 사각형 면적 비율
}


def rng_for(stem: str, corruption: str) -> np.random.Generator:
    """stem·손상 종류로 정해지는 결정적 난수 생성기 (강도와 무관해 단계 간 방향·위치가 같다)."""
    h = hashlib.sha256(f"{stem}|{corruption}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def blur(img, s, rng=None):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(s), sigmaY=float(s), borderType=cv2.BORDER_REFLECT)


def bright_contrast(img, s, rng):
    """대비를 (1−s)배로 줄이고, 밝기를 무작위 방향(어둡게/밝게)으로 100·s만큼 이동."""
    sign = -1.0 if rng.random() < 0.5 else 1.0
    x = img.astype(np.float32)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * (1.0 - s) + mean + sign * 100.0 * s
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def motion_blur(img, s, rng):
    """길이 s 픽셀, 무작위 각도의 선형 모션 블러."""
    k = int(s)
    angle = rng.uniform(0, 180)
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), angle, 1.0)
    kern = cv2.warpAffine(kern, rot, (k, k))
    kern /= kern.sum()
    return cv2.filter2D(img, -1, kern, borderType=cv2.BORDER_REFLECT)


def jpeg(img, s, rng=None):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(s)])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def occlusion_rect(shape, s, rng) -> tuple[int, int, int, int]:
    """면적 비율 s인 사각형 (x1, y1, x2, y2). 종횡비 0.5–2, 위치 무작위."""
    h, w = shape[:2]
    ar = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    cx, cy = rng.random(), rng.random()  # 강도와 무관하게 먼저 뽑아 단계 간 중심을 고정
    area = s * h * w
    rw = int(round(min(w, np.sqrt(area * ar))))
    rh = int(round(min(h, area / max(rw, 1))))
    x1 = int(round(cx * (w - rw)))
    y1 = int(round(cy * (h - rh)))
    return x1, y1, x1 + rw, y1 + rh


def occlusion(img, s, rng):
    x1, y1, x2, y2 = occlusion_rect(img.shape, s, rng)
    out = img.copy()
    out[y1:y2, x1:x2] = img.reshape(-1, 3).mean(axis=0).round().astype(np.uint8)
    return out


FUNCS = {"blur": blur, "bright_contrast": bright_contrast, "motion_blur": motion_blur,
         "jpeg": jpeg, "occlusion": occlusion}


def apply(img: np.ndarray, corruption: str, s, stem: str) -> np.ndarray:
    """손상 적용. corruption == 'none'이면 원본을 그대로 돌려준다."""
    if corruption == "none":
        return img
    return FUNCS[corruption](img, s, rng_for(stem, corruption))
