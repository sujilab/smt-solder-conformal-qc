"""Colab 원시 후보 추출 노트북(02)에서 쓰는 실험 보조 함수.

- 손상 강도 스윕 표와 3단계 강도 선택 규칙 (설계 문서 6절)
- 정답 영역 가림 실험의 가림 박스와 대조군 박스 (설계 문서 9.3절)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TARGET_FRACS = (0.02, 0.05, 0.10)  # 회복 가능 오류 목표: val 이미지 수 대비 비율


def sweep_table(scores: pd.DataFrame, labels: pd.Series, col: str = "p_nor3", rec: float = 0.95):
    """손상·강도별 오류 수 표와 운영 임계값 t_op.

    scores: 열 stem, corruption('none' 포함), level, s, <col>. labels: stem → 0/1.
    t_op는 원본(corruption == 'none')에서 불량 재현율이 rec가 되는 점수.
    n_rec = 원본에서 맞고 손상 버전에서 틀린 이미지 수.
    """
    orig = scores[scores.corruption == "none"].set_index("stem")[col]
    y0 = labels.loc[orig.index]
    t_op = float(np.quantile(orig[y0 == 1], 1 - rec))
    ok = (orig >= t_op).astype(int) == y0
    rows = []
    for (c, lvl, s), g in scores[scores.corruption != "none"].groupby(["corruption", "level", "s"], sort=False):
        g = g.set_index("stem")[col]
        y = labels.loc[g.index]
        pred = (g >= t_op).astype(int)
        wrong = pred != y
        rows.append({
            "corruption": c, "level": int(lvl), "s": float(s), "n": len(g),
            "n_rec": int((wrong & ok.loc[g.index]).sum()),
            "n_fn": int(((pred == 0) & (y == 1)).sum()), "n_fp": int(((pred == 1) & (y == 0)).sum()),
            "auroc": float(roc_auc_score(y, g)) if y.nunique() == 2 else np.nan,
        })
    base = {"corruption": "none", "level": 0, "s": 0.0, "n": len(orig), "n_rec": 0,
            "n_fn": int(((orig < t_op) & (y0 == 1)).sum()), "n_fp": int(((orig >= t_op) & (y0 == 0)).sum()),
            "auroc": float(roc_auc_score(y0, orig)) if y0.nunique() == 2 else np.nan}
    tab = pd.DataFrame([base] + rows).sort_values(["corruption", "level"]).reset_index(drop=True)
    return tab, t_op


def choose_levels(n_rec, targets) -> list[int]:
    """격자 인덱스 3개 선택: 각 목표에 가장 가까운 n_rec, 서로 다르고 강도 순.

    격자 최댓값으로도 첫 목표에 못 미치면 상위 len(targets)개 격자를 쓴다.
    """
    n_rec = np.asarray(n_rec, dtype=float)
    g, m = len(n_rec), len(targets)
    if n_rec.max() < targets[0]:
        return list(range(g - m, g))
    out, lo = [], 0
    for j, t in enumerate(targets):
        hi = g - (m - j)  # 뒤 목표들이 쓸 자리를 남긴다
        i = min(range(lo, hi + 1), key=lambda i: (abs(n_rec[i] - t), i))
        out.append(i)
        lo = i + 1
    return out


def select_levels(tab: pd.DataFrame, n_images: int, fracs=TARGET_FRACS) -> dict:
    """손상별 선택된 강도 값 {corruption: [s_약, s_중, s_강]}."""
    targets = [f * n_images for f in fracs]
    out = {}
    for c, g in tab[tab.corruption != "none"].groupby("corruption", sort=False):
        g = g.sort_values("level")
        idx = choose_levels(g.n_rec.values, targets)
        out[c] = [round(float(g.s.values[i]), 6) for i in idx]
    return out


def yolo_boxes_px(label_text: str, shape) -> np.ndarray:
    """YOLO 라벨(cls cx cy w h, 정규화) → 픽셀 xyxy (N, 4) 정수."""
    h, w = shape[:2]
    rows = [list(map(float, l.split()[1:5])) for l in label_text.splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4), int)
    a = np.array(rows)
    xyxy = np.stack([(a[:, 0] - a[:, 2] / 2) * w, (a[:, 1] - a[:, 3] / 2) * h,
                     (a[:, 0] + a[:, 2] / 2) * w, (a[:, 1] + a[:, 3] / 2) * h], axis=1)
    xyxy = np.rint(xyxy).astype(int)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    return xyxy


def _inter(a, b) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def control_boxes(gt: np.ndarray, shape, rng: np.random.Generator, tries: int = 200) -> np.ndarray:
    """정답 박스와 같은 크기의 박스를 정답 영역과 겹치지 않는 무작위 위치에 놓는다(대조군).

    겹치지 않는 위치가 없으면 겹침이 가장 작은 위치를 쓴다.
    """
    h, w = shape[:2]
    out = []
    for b in gt:
        bw, bh = b[2] - b[0], b[3] - b[1]
        best, best_ov = None, None
        for _ in range(tries):
            x1 = int(rng.integers(0, max(w - bw, 0) + 1))
            y1 = int(rng.integers(0, max(h - bh, 0) + 1))
            c = (x1, y1, x1 + bw, y1 + bh)
            ov = sum(_inter(c, g) for g in gt)
            if best_ov is None or ov < best_ov:
                best, best_ov = c, ov
            if ov == 0:
                break
        out.append(best)
    return np.array(out, dtype=int).reshape(-1, 4)


def mask_boxes(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """박스 영역을 이미지 평균색으로 채운다."""
    out = img.copy()
    color = img.reshape(-1, 3).mean(axis=0).round().astype(np.uint8)
    for x1, y1, x2, y2 in boxes:
        out[y1:y2, x1:x2] = color
    return out
