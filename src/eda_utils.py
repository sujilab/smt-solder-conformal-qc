"""EDA 공통 유틸: 데이터 적재·캐시, 이미지 통계, 진단 함수, 그림 스타일.

설계: docs/design/2026-12-03-eda-report-design.md
계획: docs/superpowers/plans/2026-12-03-eda-report.md
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eda"
FIG = ROOT / "figures"
CHAPTER = 2
SEED = 2026

SENSOR_COLS = ["temperature", "humidity", "vibration", "acceleration", "noise"]
SENSOR_UNITS = {
    "temperature": "°C",
    "humidity": "%",
    "vibration": "m/s²",
    "acceleration": "g",
    "noise": "dB",
}
SENSOR_KO = {
    "temperature": "온도",
    "humidity": "습도",
    "vibration": "진동",
    "acceleration": "가속도",
    "noise": "소음",
}

# dataviz 검증 통과 팔레트(light, #ffffff), 채도를 낮춘 버전. 정상 = 파랑, 불량 = 주황, 업체: 회청록·보라·황토·청록 순서
PALETTE = {
    "label": {0: "#527DA5", 1: "#D98258"},
    "label_name": {0: "정상", 1: "불량"},
    "vendor": {"A": "#638F8A", "B": "#9665CE", "C": "#D9A63A", "D": "#1EADB0"},
    "ink": "#191919",
    "ink2": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "neutral": "#9B9DA0",
    "bbox": "#f47230",  # 이미지 위 불량 바운딩박스 선 색
    # 불량 계열 순차 색(연함 → 진함)과 상관 행렬용 양극 색
    "defect_ramp": ["#F6DED2", "#EBB396", "#D98258", "#A85A36"],
    "diverge": ("#3F6B94", "#C9693E"),
}


# ───────────────────────── 적재 ─────────────────────────
def abspath(rel: str) -> Path:
    return ROOT / rel


def load_manifest() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "splits" / "splits.csv", dtype={"date": str}, parse_dates=["shot_time"])
    m["defect_types"] = m["defect_types"].fillna("")
    return m


def _read_cache(name: str, cache: bool):
    p = OUT / name
    if cache and p.exists():
        return pd.read_parquet(p)
    return None


def _write_cache(df: pd.DataFrame, name: str, cache: bool) -> pd.DataFrame:
    if cache:
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / name, index=False)
    return df


def _read_sensor_file(stem: str, rel: str) -> pd.DataFrame:
    from openpyxl import load_workbook

    wb = load_workbook(abspath(rel), read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))[1:]
    wb.close()
    df = pd.DataFrame(rows, columns=["timestamp", *SENSOR_COLS])
    df.insert(0, "t", range(len(df)))
    df.insert(0, "stem", stem)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_sensors(manifest: pd.DataFrame, cache: bool = True) -> pd.DataFrame:
    hit = _read_cache("sensor_long.parquet", cache)
    if hit is not None:
        return hit[hit.stem.isin(manifest.stem)].reset_index(drop=True)
    s = pd.concat([_read_sensor_file(r.stem, r.sensor_path) for r in manifest.itertuples()], ignore_index=True)
    s[SENSOR_COLS] = s[SENSOR_COLS].astype(float)
    return _write_cache(s, "sensor_long.parquet", cache)


def load_boxes(manifest: pd.DataFrame, cache: bool = True) -> pd.DataFrame:
    hit = _read_cache("boxes.parquet", cache)
    if hit is not None:
        return hit[hit.stem.isin(manifest.stem)].reset_index(drop=True)
    rows = []
    for r in manifest.itertuples():
        J = json.loads(abspath(r.json_path).read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in J["categories"]}
        for a in J["annotations"]:
            name = cats[a["category_id"]]
            x, y, w, h = a["bbox"]
            rows.append(dict(stem=r.stem, category=name, is_defect=name.startswith("불량_"),
                             dtype=name.split("_", 1)[1], x=x, y=y, w=w, h=h, area=w * h))
    return _write_cache(pd.DataFrame(rows), "boxes.parquet", cache)


# ───────────────────────── 이미지 ─────────────────────────
def image_stats(img: np.ndarray) -> dict:
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return dict(
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        r_mean=float(img[..., 0].mean()),
        g_mean=float(img[..., 1].mean()),
        b_mean=float(img[..., 2].mean()),
    )


def dhash(img: np.ndarray, size: int = 8) -> int:
    from PIL import Image

    g = np.asarray(Image.fromarray(img).convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def read_rgb(rel: str) -> np.ndarray:
    from PIL import Image

    with Image.open(abspath(rel)) as im:
        return np.asarray(im.convert("RGB"))


def _image_row(args) -> dict:
    stem, rel = args
    img = read_rgb(rel)
    return dict(stem=stem, **image_stats(img), dhash=dhash(img))


def load_image_table(manifest: pd.DataFrame, cache: bool = True, workers: int = 1) -> pd.DataFrame:
    """이미지 통계 + dHash. workers>1은 `if __name__ == "__main__"` 아래에서만 사용."""
    hit = _read_cache("image_stats.parquet", cache)
    if hit is not None:
        return hit[hit.stem.isin(manifest.stem)].reset_index(drop=True)
    jobs = list(zip(manifest.stem, manifest.img_path))
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_image_row, jobs, chunksize=64))
    else:
        rows = [_image_row(j) for j in jobs]
    t = pd.DataFrame(rows)
    t["dhash"] = t["dhash"].astype("uint64")
    return _write_cache(t, "image_stats.parquet", cache)


# ───────────────────────── 진단 ─────────────────────────
SENSOR_BOUNDS = {
    "temperature": (23, 27),
    "humidity": (40, 80),
    "vibration": (0.2, 0.6),
    "acceleration": (0.01, 0.05),
    "noise": (60, 90),
}


def clip_fraction(sensor_long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in SENSOR_COLS:
        lo, hi = SENSOR_BOUNDS[c]
        at_lo = np.isclose(sensor_long[c], lo)
        at_hi = np.isclose(sensor_long[c], hi)
        any_s = (pd.Series(at_lo | at_hi, index=sensor_long.index).groupby(sensor_long.stem).any()).mean()
        rows.append(dict(variable=c, low=lo, high=hi, at_low=at_lo.mean(), at_high=at_hi.mean(), sample_any=any_s))
    return pd.DataFrame(rows).set_index("variable")


def overlapping_pairs(manifest: pd.DataFrame, sensor_long: pd.DataFrame, max_gap_s: int = 4) -> pd.DataFrame:
    """같은 (vendor, date)에서 촬영 시차 0..max_gap_s초인 샘플 쌍과, 공유 타임스탬프에서의 값 차 최대."""
    by_stem = {k: g.set_index("timestamp")[SENSOR_COLS] for k, g in sensor_long.groupby("stem")}
    rows = []
    for _, g in manifest.sort_values("shot_time").groupby(["vendor", "date"]):
        stems, times = g.stem.to_numpy(), g.shot_time.to_numpy()
        for i in range(len(g)):
            j = i + 1
            while j < len(g) and (times[j] - times[i]) / np.timedelta64(1, "s") <= max_gap_s:
                a, b = by_stem[stems[i]], by_stem[stems[j]]
                shared = a.index.intersection(b.index)
                diff = (a.loc[shared] - b.loc[shared]).abs().max()
                rows.append(dict(stem_a=stems[i], stem_b=stems[j],
                                 gap_s=int((times[j] - times[i]) / np.timedelta64(1, "s")),
                                 n_shared_ts=len(shared),
                                 **{f"max_abs_diff_{c}": float(diff[c]) for c in SENSOR_COLS}))
                j += 1
    cols = ["stem_a", "stem_b", "gap_s", "n_shared_ts", *[f"max_abs_diff_{c}" for c in SENSOR_COLS]]
    return pd.DataFrame(rows, columns=cols)


def near_duplicates(image_table: pd.DataFrame, max_dist: int = 4) -> pd.DataFrame:
    """dHash 해밍 거리 ≤ max_dist인 모든 쌍(전수 비교, numpy popcount)."""
    h = image_table["dhash"].to_numpy(dtype=np.uint64)
    stems = image_table["stem"].to_numpy()
    out = []
    for i in range(len(h) - 1):
        d = np.bitwise_count(h[i + 1:] ^ h[i])
        for k in np.nonzero(d <= max_dist)[0]:
            out.append((stems[i], stems[i + 1 + k], int(d[k])))
    return pd.DataFrame(out, columns=["stem_a", "stem_b", "dist"])


# ───────────────────────── 스타일 ─────────────────────────
def setup_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["NanumGothic"],
        "axes.unicode_minus": False,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.edgecolor": PALETTE["axis"],
        "axes.labelcolor": PALETTE["ink2"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink2"],
        "ytick.color": PALETTE["ink2"],
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.facecolor": "white",
    })


def save_fig(fig, num: int, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f"fig{CHAPTER}_{num:02d}_{name}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    return p


def suptitle(fig, text: str, sub: str | None = None) -> None:
    """예시 그림처럼 왼쪽 위 굵은 제목(+보조 설명)."""
    fig.text(0.01, 1.0, text, ha="left", va="bottom", fontsize=12, fontweight="bold", color=PALETTE["ink"])
    if sub:
        fig.text(0.01, 0.985, sub, ha="left", va="top", fontsize=9, color=PALETTE["ink2"])


if __name__ == "__main__":
    # 전체 캐시 생성: python src/eda_utils.py
    import os
    import time

    m = load_manifest()
    t0 = time.time()
    print("sensors", len(load_sensors(m)), "boxes", len(load_boxes(m)))
    print("images", load_image_table(m, workers=max(1, (os.cpu_count() or 2) - 1)).shape, f"{time.time() - t0:.0f}s")
