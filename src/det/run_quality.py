"""val·conf·test × 16버전(원본 + 손상 5종 × 3단계)의 입력 품질 지표 계산 (로컬 CPU).

손상은 Colab 02와 같은 결정적 함수(src/det/corrupt.py)와 같은 강도(outputs/raw/levels.json)로 다시 만든다.
실행: python -m src.det.run_quality  →  outputs/stage3/quality_metrics.parquet
"""
from __future__ import annotations

import json
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.det import corrupt, quality

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "outputs" / "yolo_export" / "smt_yolo.zip"
LEVELS = ROOT / "outputs" / "raw" / "levels.json"
OUT = ROOT / "outputs" / "stage3" / "quality_metrics.parquet"

_zip = None


def versions() -> list[tuple[str, int, float]]:
    lv = json.loads(LEVELS.read_text())["levels"]
    return [("none", 0, 0.0)] + [(c, i + 1, float(s)) for c in corrupt.CORRUPTIONS for i, s in enumerate(lv[c])]


def _work(args):
    global _zip
    if _zip is None:
        _zip = zipfile.ZipFile(ZIP)
    split, stem, vers = args
    img = cv2.imdecode(np.frombuffer(_zip.read(f"smt_yolo/images/{split}/{stem}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    return [{"stem": stem, "split": split, "corruption": c, "level": lvl, "s": s,
             **quality.metrics(corrupt.apply(img, c, s, stem))} for c, lvl, s in vers]


def main(workers: int = 14):
    meta = pd.read_csv(zipfile.ZipFile(ZIP).open("smt_yolo/meta.csv"))
    meta = meta[meta.split.isin(["val", "conf", "test"])]
    vers = versions()
    jobs = [(r.split, r.stem, vers) for r in meta.itertuples()]
    t = time.time()
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=16)):
            rows += r
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t:.0f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT, index=False)
    print(f"done {len(rows)} rows, {time.time() - t:.0f}s → {OUT}")


if __name__ == "__main__":
    main()
