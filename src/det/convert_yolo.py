"""splits.csv + COCO json → YOLO 데이터셋 묶음(zip). 로컬(CPU)에서 실행.

결과: outputs/yolo_export/smt_yolo.zip
  smt_yolo/images/{train,val,conf,test}/{stem}.jpg
  smt_yolo/labels/{train,val,conf,test}/{stem}.txt   (다중 클래스, 불량 박스만)
  smt_yolo/meta.csv                                  (stem, split, label, vendor, folder_type, defect_types, n_bbox)
  smt_yolo/classes.json

splits/exclude.csv의 샘플(라벨 불일치 1건)은 넣지 않는다 → 11,636장.
정상 박스(`정상_*`)는 학습하지 않는다(배경). 단일 클래스 라벨은 Colab에서 클래스 번호를 0으로 바꿔 만든다.

실행: python src/det/convert_yolo.py
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exclusions import drop_excluded  # noqa: E402

# YOLO 클래스 순서 (영문 이름: Colab 그림에서 한글 글꼴 깨짐 방지)
KO_TO_EN = {
    "불량_일어섬": "tombstone",
    "불량_쇼트": "short",
    "불량_냉납": "cold_joint",
    "불량_납금감/핀홀": "pinhole",
    "불량_납볼": "solder_ball",
    "불량_미삽": "missing_comp",
    "불량_미납": "no_solder",
    "불량_밀림": "shift",
}
CLASSES = list(KO_TO_EN.values())


def annotations_to_yolo(annotations, categories, width, height, single=False) -> list[str]:
    """COCO 어노테이션 → YOLO 라벨 줄. 불량 박스만, 이미지 범위로 자름."""
    names = {c["id"]: c["name"] for c in categories}
    lines = []
    for a in annotations:
        name = names[a["category_id"]]
        if not name.startswith("불량_"):
            continue
        cls = 0 if single else CLASSES.index(KO_TO_EN[name])  # 모르는 불량 유형이면 KeyError
        x, y, w, h = a["bbox"]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w), min(float(height), y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        xc, yc = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def sample_to_yolo(json_path, single=False) -> list[str]:
    j = json.load(open(ROOT / json_path, encoding="utf-8"))
    (img,) = j["images"]
    return annotations_to_yolo(j["annotations"], j["categories"], img["width"], img["height"], single)


def build(out_dir: Path = ROOT / "outputs" / "yolo_export") -> Path:
    m = drop_excluded(pd.read_csv(ROOT / "splits" / "splits.csv"))  # 라벨 불일치 샘플 배제
    base = out_dir / "smt_yolo"
    if base.exists():
        shutil.rmtree(base)
    for r in m.itertuples():
        lines = sample_to_yolo(r.json_path)
        assert (len(lines) > 0) == (r.label == 1), f"라벨 불일치: {r.stem}"
        (base / "images" / r.split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / r.split).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / r.img_path, base / "images" / r.split / f"{r.stem}.jpg")
        (base / "labels" / r.split / f"{r.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    m[["stem", "split", "label", "vendor", "date", "folder_type", "defect_types", "n_bbox"]].to_csv(
        base / "meta.csv", index=False, encoding="utf-8")
    (base / "classes.json").write_text(json.dumps({"names": CLASSES, "ko": list(KO_TO_EN)}, ensure_ascii=False), encoding="utf-8")

    zpath = out_dir / "smt_yolo.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # jpg는 압축 이득이 없음
        for p in sorted(base.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out_dir).as_posix())
    n_img = sum(1 for _ in base.rglob("*.jpg"))
    print(f"이미지 {n_img}장, zip {zpath.stat().st_size / 1e9:.2f} GB → {zpath}")
    return zpath


if __name__ == "__main__":
    sys.exit(0 if build() else 1)
