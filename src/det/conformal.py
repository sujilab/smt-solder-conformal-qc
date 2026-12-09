"""Mondrian conformal 자동 통과 기준과 평가 (설계 문서 8.2·8.4·9.5절).

위험 점수 r이 클수록 불량일 가능성이 높다. 구간 g마다 conf 불량 n_g개의 r을 오름차순 정렬해
k_g = ⌊α(n_g+1)⌋번째 값을 τ_g로 두고, r < τ_g면 자동 통과한다.
→ 교환가능성 가정에서 P(자동 통과 | 불량, g) ≤ α.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def thresholds(risk: np.ndarray, label: np.ndarray, group: np.ndarray, alpha: float, n_groups: int) -> np.ndarray:
    """구간별 τ_g. k_g < 1이면 −inf (자동 통과 불허)."""
    tau = np.full(n_groups, -np.inf)
    for g in range(n_groups):
        r = np.sort(risk[(group == g) & (label == 1)])
        k = int(np.floor(alpha * (len(r) + 1)))
        if k >= 1:
            tau[g] = r[k - 1]
    return tau


def auto_pass(risk: np.ndarray, group: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return risk < tau[group]


def evaluate(passed: np.ndarray, label: np.ndarray) -> dict:
    """실측 미검률(불량 중 자동 통과), 정상 자동 통과율, 자동 통과 건수."""
    d, n = label == 1, label == 0
    return {"n_defect": int(d.sum()), "n_normal": int(n.sum()),
            "n_pass": int(passed.sum()), "n_pass_defect": int((passed & d).sum()),
            "miss_rate": float(passed[d].mean()) if d.any() else np.nan,
            "normal_pass_rate": float(passed[n].mean()) if n.any() else np.nan}


def pass_set_defect_rate(miss_rate: float, normal_pass_rate: float, prevalence: float) -> float:
    """불량 비율 π에서 자동 통과 집합의 불량 비율 = π·m / (π·m + (1−π)·a)."""
    num = prevalence * miss_rate
    den = num + (1 - prevalence) * normal_pass_rate
    return float(num / den) if den > 0 else np.nan


def simulate_actions(df: pd.DataFrame, passed: np.ndarray, risk: np.ndarray, g_score: np.ndarray,
                     passed_if_recaptured: np.ndarray, recapture_cap: float, worker_cap: float,
                     sensitivity: float) -> dict:
    """조치 배정 (설계 8.4).

    df.label 사용. passed_if_recaptured: 원본으로 다시 찍었을 때 자동 통과 여부(같은 정책).
    반환: 조치별 건수와 최종 미검 기댓값·정상 출하율.
    """
    n = len(df)
    y = df["label"].values == 1
    rest = ~passed
    # 1) 재검사: 남은 이미지 중 G 상위
    n_re = int(round(recapture_cap * n))
    idx = np.where(rest)[0]
    re_idx = idx[np.argsort(-g_score[idx], kind="stable")[:n_re]]
    recap = np.zeros(n, bool)
    recap[re_idx] = True
    pass2 = recap & passed_if_recaptured
    rest = rest & ~pass2
    # 2) 작업자 검토: 남은 이미지 중 위험 낮은 순
    n_w = int(round(worker_cap * n))
    idx = np.where(rest)[0]
    w_idx = idx[np.argsort(risk[idx], kind="stable")[:n_w]]
    worker = np.zeros(n, bool)
    worker[w_idx] = True
    hold = rest & ~worker
    shipped_defects = (passed & y).sum() + (pass2 & y).sum() + (1 - sensitivity) * (worker & y).sum()
    shipped_normals = (passed & ~y).sum() + (pass2 & ~y).sum() + (worker & ~y).sum()
    return {"auto_pass": int(passed.sum()), "recapture": int(recap.sum()), "recapture_pass": int(pass2.sum()),
            "worker": int(worker.sum()), "hold": int(hold.sum()),
            "final_miss_rate": float(shipped_defects / max(y.sum(), 1)),
            "final_normal_ship_rate": float(shipped_normals / max((~y).sum(), 1)),
            "hold_normals": int((hold & ~y).sum()), "hold_defects": int((hold & y).sum())}
