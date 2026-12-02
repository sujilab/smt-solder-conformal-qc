"""샘플 매니페스트 생성 + 라벨 재정의 + 층화 무작위 분할(고정).

설계: docs/design/2026-12-03-labels-splits-design.md

라벨 규칙 (바운딩박스 기준)
- 불량(1): `불량_*` 박스가 1개 이상 (유형 무관: 미삽·미납·밀림 포함)
- 정상(0): 불량 박스가 하나도 없음
- defect_types: 박스에 나온 불량 유형 전부 ('|' 구분, 다중 허용). 제외 샘플 없음.

분할: (업체, 날짜, 폴더유형, 라벨) 층화. 작은 층(<MIN_STRATUM)은 (폴더유형, 라벨)로 병합.
  train 55 / val 15 / conf 15 / test 15 (%)
  - train: 기본 모델 학습
  - val:   확률 보정, 위험 모델 R0–R2, 회복 가능성 모델 G, 모델 선택
  - conf:  conformal 기준 τ_g 계산 전용
  - test:  최종 평가 전용

실행: python src/make_splits.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "18.SMT 공정 개선 멀티모달 데이터" / "3.개방데이터" / "1.데이터"
OUT = ROOT / "splits"
SEED = 2026
MIN_STRATUM = 20
SPLITS = [("train", 0.55), ("val", 0.15), ("conf", 0.15), ("test", 0.15)]
NAME_RE = re.compile(r"^SD_(DEF|NOR)_([A-Z]+)_([A-D])_(\d{8})-(\d{6})_(\d+)$")


def folder_info(name: str):
    # e.g. 'VL_납땜공정_불량_11.납금감,핀홀' -> ('불량', '납금감/핀홀')
    lab, typ = name.split("납땜공정_")[1].split("_", 1)
    return lab, typ.split(".", 1)[1].replace(",", "/")


def build_manifest() -> pd.DataFrame:
    rows = []
    for src, lab_dir, src_dir, ls, ss in [
        ("Train", "Training/02.라벨링데이터", "Training/01.원천데이터", "TL_", "TS_"),
        ("Val", "Validation/02.라벨링데이터", "Validation/01.원천데이터", "VL_", "VS_"),
    ]:
        for d in sorted((DATA / lab_dir).iterdir()):
            if not d.is_dir():
                continue
            f_lab, f_typ = folder_info(d.name)
            suffix = d.name[len(ls):]  # '납땜공정_불량_2.냉납'
            img_dir = DATA / src_dir / f"{ss}이미지데이터_{suffix}"
            sen_dir = DATA / src_dir / f"{ss}센서데이터_{suffix}"
            for jp in sorted(d.glob("*.json")):
                stem = jp.stem
                m = NAME_RE.match(stem)
                J = json.loads(jp.read_text(encoding="utf-8"))
                cats = {c["id"]: c["name"] for c in J["categories"]}
                names = [cats[a["category_id"]] for a in J["annotations"]]
                defect = sorted({n.split("_", 1)[1] for n in names if n.startswith("불량_")})
                img = next(img_dir.glob(stem + ".*"))
                sen = sen_dir / f"{stem}.xlsx"
                assert sen.exists(), sen
                rows.append(dict(
                    stem=stem, source_split=src,
                    img_path=img.relative_to(ROOT).as_posix(),
                    json_path=jp.relative_to(ROOT).as_posix(),
                    sensor_path=sen.relative_to(ROOT).as_posix(),
                    folder_label=f_lab, folder_type=f_typ,
                    vendor=m.group(3), date=m.group(4),
                    shot_time=pd.to_datetime(m.group(4) + m.group(5), format="%Y%m%d%H%M%S"),
                    n_bbox=len(names),
                    defect_types="|".join(defect),
                ))
    df = pd.DataFrame(rows)
    df["label"] = (df.defect_types != "").astype(int)
    df["label_changed"] = df.label != (df.folder_label == "불량").astype(int)
    return df


def assign_splits(df: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(SEED)
    d = df.copy()
    d["stratum"] = d.vendor + "_" + d.date + "_" + d.folder_type + "_" + d.label.astype(str)
    small = d.stratum.map(d.stratum.value_counts()) < MIN_STRATUM
    d.loc[small, "stratum"] = "small_" + d.folder_type + "_" + d.label.astype(str)
    names = np.array([s for s, _ in SPLITS])
    cuts = np.cumsum([p for _, p in SPLITS])
    cuts[-1] = 1.0 + 1e-9
    out = pd.Series(index=df.index, dtype=object)
    for _, g in d.groupby("stratum", sort=True):
        idx = rng.permutation(g.index.to_numpy())
        # 층 내 균등 위치 + 랜덤 오프셋: 비율 보존, 작은 층의 반올림 편향 방지
        pos = (np.arange(len(idx)) + rng.random()) / len(idx)
        out.loc[idx] = names[np.searchsorted(cuts, pos, side="right")]
    return out


def main():
    df = build_manifest()
    df["split"] = assign_splits(df)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "splits.csv", index=False, encoding="utf-8-sig")

    dfx = df[df.label == 1].assign(dtype=df.defect_types.str.split("|")).explode("dtype")
    lines = [
        f"seed={SEED}, total={len(df)}, defect={int(df.label.sum())}, normal={int((df.label == 0).sum())}, "
        f"label_changed={int(df.label_changed.sum())}",
        "", "[split x label]", pd.crosstab(df.split, df.label, margins=True).to_string(),
        "", "[split x vendor]", pd.crosstab(df.split, df.vendor).to_string(),
        "", "[split x vendor x label (vendor A both labels)]",
        pd.crosstab(df.split, [df.vendor, df.label]).to_string(),
        "", "[split x defect type (multi-label, sample counted per type)]",
        pd.crosstab(dfx.split, dfx.dtype, margins=True).to_string(),
        "", "[folder x label]", pd.crosstab([df.folder_type, df.folder_label], df.label).to_string(),
        "", "[label changed]",
        df[df.label_changed].groupby(["folder_label", "folder_type", "defect_types"]).size().to_string(),
        "", "[samples with multiple defect types]",
        df[df.defect_types.str.contains("\\|", regex=True)].defect_types.value_counts().to_string(),
    ]
    (OUT / "splits_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
