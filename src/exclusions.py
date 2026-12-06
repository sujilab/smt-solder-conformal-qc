"""모델링에서 배제할 샘플 목록 (splits/exclude.csv).

EDA는 받은 데이터를 그대로 기술하므로 전체 11,637건을 쓰고,
학습·보정·평가(YOLO 변환 등)는 drop_excluded()를 거친 데이터를 쓴다.
분할은 다시 하지 않는다(다른 샘플의 분할 유지).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_CSV = ROOT / "splits" / "exclude.csv"


def load_excluded() -> pd.DataFrame:
    return pd.read_csv(EXCLUDE_CSV, encoding="utf-8")


def drop_excluded(m: pd.DataFrame) -> pd.DataFrame:
    return m[~m.stem.isin(set(load_excluded().stem))].reset_index(drop=True)
