"""p 보정, 불확실성 u, 혼입 데이터 배정, 오류 식별 지표 (설계 문서 5·6·7절).

입력은 Colab 원시 후보 추출(02)의 점수 테이블:
stem, split, corruption, level, s, model_id, tta_id, p_max, p_nor3, n_cand_025, n_cand
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.det.corrupt import CORRUPTIONS

KEY = ["stem", "corruption", "level"]
EPS = 1e-6
U_SCORE_VARIANTS = {          # 점수 변동 정의 후보 (3단계에서 val로 하나 선택)
    "logit": dict(scale="logit", clip=EPS),
    "logit_clip6": dict(scale="logit", clip=1 / (1 + np.exp(6))),   # logit ∈ [−6, 6]
    "prob": dict(scale="prob", clip=0.0),
}


def logit(p, clip=EPS):
    p = np.clip(np.asarray(p, dtype=np.float64), clip, 1 - clip)
    return np.log(p / (1 - p))


# ── 혼입 데이터 ──────────────────────────────────────────────────────────────
def _unit(stem: str, salt: str) -> float:
    h = hashlib.sha256(f"{stem}|{salt}".encode()).digest()
    return int.from_bytes(h[:8], "little") / 2 ** 64


def mix_assignment(stems, rho: float) -> pd.DataFrame:
    """이미지마다 한 버전: 확률 ρ로 손상 1종(5종 균등)·1단계(3단계 균등), 나머지는 원본.

    같은 해시를 쓰므로 ρ가 커져도 이전 ρ에서 손상된 이미지는 같은 손상을 유지한다(중첩).
    """
    rows = []
    for s in stems:
        if _unit(s, "mix") < rho:
            c = CORRUPTIONS[int(_unit(s, "mix_c") * len(CORRUPTIONS))]
            lvl = 1 + int(_unit(s, "mix_l") * 3)
        else:
            c, lvl = "none", 0
        rows.append((s, c, lvl))
    return pd.DataFrame(rows, columns=KEY)


# ── p 보정 ──────────────────────────────────────────────────────────────────
class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.m.predict_proba(logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def predict(self, p):
        return self.m.predict(p)


def ece(p, y, n_bins=15) -> float:
    """균등 폭 구간 기대 보정 오차."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


# ── 불확실성 ────────────────────────────────────────────────────────────────
def _spread(p: pd.Series, scale: str, clip: float) -> float:
    v = logit(p.values, clip) if scale == "logit" else p.values.astype(np.float64)
    return float(v.std())


def uncertainty(scores: pd.DataFrame, t_op: float, source: str) -> pd.DataFrame:
    """source='tta': 시드 0의 TTA 8회, source='ens': 시드 0·1·2의 원본 변환.

    반환: KEY + u_{source}_{variant} (점수 변동 후보들), u_{source}_det, f_{source}, p_{source}_mean
    """
    if source == "tta":
        d = scores[scores.model_id == 0]
    elif source == "ens":
        d = scores[scores.tta_id == 0]
    else:
        raise ValueError(source)
    g = d.groupby(KEY, sort=False).p_nor3
    out = pd.DataFrame({f"f_{source}": g.apply(lambda p: float((p >= t_op).mean())),
                        f"p_{source}_mean": g.mean()})
    out[f"u_{source}_det"] = 4 * out[f"f_{source}"] * (1 - out[f"f_{source}"])
    for name, kw in U_SCORE_VARIANTS.items():
        out[f"u_{source}_{name}"] = g.apply(lambda p, kw=kw: _spread(p, **kw))
    return out.reset_index()


def base_table(scores: pd.DataFrame) -> pd.DataFrame:
    """시드 0·원본 변환 점수 (단일 모델 p_raw)."""
    d = scores[(scores.model_id == 0) & (scores.tta_id == 0)]
    return d[KEY + ["split", "s", "p_nor3", "n_cand"]].rename(columns={"p_nor3": "p_raw"}).reset_index(drop=True)
