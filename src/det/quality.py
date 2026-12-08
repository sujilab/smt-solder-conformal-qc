"""입력 품질 지표와 저하 점수 q, 품질 구간 (설계 문서 6절).

지표는 입력 이미지만으로 계산한다(정답·모델 출력 사용 안 함).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRICS = ["log_lap_var", "log_tenengrad", "brightness", "log_rms_contrast", "blockiness"]
Q_FEATURES = ["log_lap_var", "log_tenengrad", "brightness", "brightness_dev", "log_rms_contrast", "blockiness"]
BIN_QUANTILES = (0.70, 0.85)        # val 혼입(ρ=30%) q 분위수 → 양호 / 저하 / 심각
BIN_NAMES = ["good", "degraded", "severe"]


def blockiness(gray: np.ndarray) -> float:
    """8×8 JPEG 블록 경계의 인접 화소 차이 / 블록 내부 차이 (1에 가까우면 블록 경계가 안 보임)."""
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1))  # 열 사이 차이: 인덱스 j는 열 j|j+1 경계
    dv = np.abs(np.diff(g, axis=0))
    bh = (np.arange(dh.shape[1]) % 8) == 7
    bv = (np.arange(dv.shape[0]) % 8) == 7
    boundary = (dh[:, bh].mean() + dv[bv, :].mean()) / 2
    inner = (dh[:, ~bh].mean() + dv[~bv, :].mean()) / 2
    return float(boundary / (inner + 1e-6))


def metrics(img: np.ndarray) -> dict:
    """BGR uint8 이미지 → 품질 지표."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    g = gray.astype(np.float64)
    return {
        "log_lap_var": float(np.log(lap.var() + 1e-6)),
        "log_tenengrad": float(np.log((gx ** 2 + gy ** 2).mean() + 1e-6)),
        "brightness": float(g.mean()),
        "log_rms_contrast": float(np.log(g.std() + 1e-6)),
        "blockiness": blockiness(gray),
    }


def add_features(df: pd.DataFrame, ref_brightness: float) -> pd.DataFrame:
    """밝기는 양방향(어둡게·밝게)으로 손상되므로 기준(val 원본 중앙값)과의 거리도 넣는다."""
    out = df.copy()
    out["brightness_dev"] = (out["brightness"] - ref_brightness).abs()
    return out


def fit_q(train: pd.DataFrame, y: np.ndarray):
    """설계용 손상 여부(1)를 맞히는 로지스틱 회귀. 손상 버전이 원본보다 많으므로 클래스 균형 가중."""
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    m.fit(train[Q_FEATURES].values, y)
    return m


def predict_q(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[Q_FEATURES].values)[:, 1]


def bin_edges(q_ref: np.ndarray, quantiles=BIN_QUANTILES) -> list[float]:
    return [float(np.quantile(q_ref, a)) for a in quantiles]


def assign_bins(q: np.ndarray, edges: list[float]) -> np.ndarray:
    """0 = 양호, 1 = 저하, 2 = 심각 (경계값은 위 구간에 포함)."""
    return np.searchsorted(np.asarray(edges), q, side="right")


def merge_small_bins(n_defect_per_bin: list[int], min_n: int) -> list[int]:
    """불량 수가 min_n 미만인 구간을 인접(더 나쁜 쪽 우선, 없으면 좋은 쪽) 구간에 병합.

    반환: 원래 구간 → 새 구간 번호 매핑 (길이 = 원래 구간 수).
    """
    groups = [[i] for i in range(len(n_defect_per_bin))]
    counts = list(n_defect_per_bin)
    i = 0
    while i < len(groups):
        if counts[i] < min_n and len(groups) > 1:
            j = i + 1 if i + 1 < len(groups) else i - 1
            lo, hi = min(i, j), max(i, j)
            groups[lo] = groups[lo] + groups[hi]
            counts[lo] = counts[lo] + counts[hi]
            del groups[hi], counts[hi]
            i = 0
        else:
            i += 1
    mapping = [0] * len(n_defect_per_bin)
    for new, members in enumerate(groups):
        for old in members:
            mapping[old] = new
    return mapping
