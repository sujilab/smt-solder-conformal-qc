# 데이터 명세서·EDA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 납땜공정 5개 유형 데이터(11,637건)의 명세서·EDA를 노트북, PNG 그림, 마크다운 보고서로 만든다.

**Architecture:** 무거운 적재·계산(센서 long 테이블, 박스 테이블, 이미지 통계·해시)은 `src/eda_utils.py`의 테스트된 함수로 두고 `outputs/eda/`에 캐시한다. `notebooks/01_eda.ipynb`는 이 함수를 불러 표·그림을 만들고 `figures/`에 저장한다. 보고서 `reports/EDA_보고서.md`는 노트북 실행 결과 수치로 작성한다.

**Tech Stack:** Python 3, pandas, numpy, matplotlib 3.8 / seaborn 0.13, Pillow, OpenCV(cv2), pyarrow(parquet 캐시), nbformat/nbconvert, pytest(신규 설치)

**Spec:** `docs/design/2026-12-03-eda-report-design.md`

## Global Constraints

- 입력 단일 출처: `splits/splits.csv` (11,637행). 경로는 프로젝트 루트 기준 상대 경로.
- 그림: `figures/fig2_<NN>_<name>.png`, 300dpi, 폰트 NanumGothic, 그림 안 왼쪽 위 굵은 제목, "[그림 2-x]" 캡션은 이미지에 넣지 않음.
- 그림 번호 접두는 상수 `CHAPTER = 2` 하나로 관리.
- 색 고정: 정상/불량 2색, 업체 A–D 4색 — `eda_utils.PALETTE`에서만 정의.
- 노트북은 위에서 아래로 재실행 시 같은 결과(시드 2026).
- docx 생성·python-docx 설치는 하지 않음(최종 단계로 미룸).
- 커밋은 사용자가 요청할 때만.
- 차트 코드 작성 전 `dataviz` 스킬을 로드.

## Review Focus

- 한글 글리프 깨짐(□): NanumGothic 미적용 시 그림의 한글이 깨짐 → `setup_style()` 후 한글 제목 그림을 저장해 폰트가 적용됐는지 테스트(Task 1).
- 동일 촬영 시각 샘플(C 0906에 25쌍): 겹침 쌍 탐지에서 시차 0초 쌍도 포함되어야 함 → Task 3 테스트.
- 이미지 확장자 대소문자(`.JPG`/`.jpg` 혼재): 경로는 splits.csv 값을 그대로 쓰고 재조합하지 않음 → Task 2 테스트가 `.JPG` 파일로 수행.
- 노트북 작업 디렉터리가 `notebooks/`일 때 상대 경로 실패: `eda_utils.ROOT` 기준 절대 경로로 변환 → Task 1 테스트.
- 캐시 재사용: 캐시 파일이 있으면 다시 계산하지 않음(이미지 11,637장 재계산 방지) → Task 2 테스트.

---

### Task 1: 공통 적재·스타일 (`eda_utils` 기본)

**Files:**
- Create: `src/eda_utils.py`, `tests/test_eda_utils.py`, `tests/conftest.py`(src 경로 추가)

**Interfaces:**
- Produces:
  - `ROOT: Path`, `OUT: Path = ROOT/"outputs/eda"`, `FIG: Path = ROOT/"figures"`, `CHAPTER = 2`, `SEED = 2026`
  - `SENSOR_COLS = ["temperature","humidity","vibration","acceleration","noise"]`, `SENSOR_UNITS: dict[str,str]`
  - `PALETTE: dict` — 키 `"label"`→{0: 색, 1: 색}, `"vendor"`→{"A".."D": 색}
  - `load_manifest() -> pd.DataFrame` — splits.csv, `shot_time` datetime, `date` str, `defect_types` 결측→"", 경로 열은 그대로
  - `abspath(rel: str) -> Path`
  - `load_sensors(manifest, cache=True) -> pd.DataFrame` — long: `stem, t(0..4), timestamp, <SENSOR_COLS>`; 캐시 `OUT/"sensor_long.parquet"`
  - `load_boxes(manifest, cache=True) -> pd.DataFrame` — `stem, category, is_defect(bool), dtype, x, y, w, h, area`; 캐시 `OUT/"boxes.parquet"`
  - `setup_style() -> None`, `save_fig(fig, num: int, name: str) -> Path`

- [ ] **Step 1:** `pip install pytest` 후 `python -c "import pytest"` 성공 확인
- [ ] **Step 2: 실패하는 테스트 작성**

```python
def test_manifest(): m = load_manifest(); assert len(m) == 11637 and m.stem.is_unique and m.defect_types.notna().all()
def test_abspath_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); assert abspath(load_manifest().img_path[0]).exists()
def test_sensors_small(): s = load_sensors(load_manifest().head(3), cache=False)
    # 3샘플 × 5행, 열 고정
    assert len(s) == 15 and list(s.columns) == ["stem","t","timestamp", *SENSOR_COLS] and s[SENSOR_COLS].notna().all().all()
def test_boxes_small(): m = load_manifest().head(20); b = load_boxes(m, cache=False)
    assert len(b) == m.n_bbox.sum() and set(b.columns) >= {"stem","category","is_defect","dtype","x","y","w","h","area"}
def test_save_fig_korean(tmp_path, monkeypatch):
    # 300dpi 저장 + NanumGothic 적용
    monkeypatch.setattr(eda_utils, "FIG", tmp_path); setup_style()
    fig, ax = plt.subplots(); ax.set_title("한글 제목"); p = save_fig(fig, 1, "t")
    assert p.name == "fig2_01_t.png" and round(Image.open(p).info["dpi"][0]) == 300
    assert "NanumGothic" in plt.rcParams["font.family"][0]
```

- [ ] **Step 3:** `pytest tests/test_eda_utils.py -v` → import 실패로 FAIL
- [ ] **Step 4:** 위 인터페이스 구현. 센서는 xlsx를 `openpyxl` read_only로 읽고 헤더를 `SENSOR_COLS`로 치환(단위는 `SENSOR_UNITS`로 보관). 박스는 json `annotations`에서 `category`=전체 이름(예: `불량_냉납`), `is_defect`=`불량_` 접두, `dtype`=접두 뒤 이름.
- [ ] **Step 5:** 테스트 PASS 확인 후 전체 캐시 생성: `python -c "import eda_utils as e; m=e.load_manifest(); print(len(e.load_sensors(m)), len(e.load_boxes(m)))"` → `58185` 과 `m.n_bbox.sum()`(= 박스 총수) 출력

### Task 2: 이미지 통계·지각 해시

**Files:**
- Modify: `src/eda_utils.py`, `tests/test_eda_utils.py`

**Interfaces:**
- Consumes: `load_manifest`, `abspath`, `OUT`
- Produces:
  - `image_stats(img: np.ndarray) -> dict` — `brightness`(그레이 평균), `contrast`(그레이 표준편차), `sharpness`(라플라시안 분산, cv2.CV_64F), `r_mean,g_mean,b_mean`
  - `dhash(img: np.ndarray, size: int = 8) -> int` — 그레이를 (size+1)×size로 축소해 가로 인접 비교, 64비트
  - `hamming(a: int, b: int) -> int`
  - `load_image_table(manifest, cache=True) -> pd.DataFrame` — `stem` + 위 통계 + `dhash`; 캐시 `OUT/"image_stats.parquet"`

- [ ] **Step 1: 실패하는 테스트**

```python
def test_image_stats_uniform(): s = image_stats(np.full((64,64,3), 128, np.uint8)); assert s["contrast"] == 0 and s["sharpness"] == 0 and s["brightness"] == 128
def test_blur_lowers_sharpness():
    img = (np.random.default_rng(0).random((64,64,3))*255).astype(np.uint8)
    assert image_stats(cv2.GaussianBlur(img,(7,7),3))["sharpness"] < image_stats(img)["sharpness"]
def test_dhash_identity_and_distance():
    img = (np.random.default_rng(1).random((64,64,3))*255).astype(np.uint8)
    assert hamming(dhash(img), dhash(img.copy())) == 0 and hamming(dhash(img), dhash(255-img)) > 32
def test_image_table_uses_jpg_upper_and_cache(tmp_path, monkeypatch):
    m = load_manifest(); m = m[m.img_path.str.endswith(".JPG")].head(2)
    monkeypatch.setattr(eda_utils, "OUT", tmp_path); t1 = load_image_table(m)
    assert len(t1) == 2 and (tmp_path/"image_stats.parquet").exists()
    monkeypatch.setattr(eda_utils, "image_stats", lambda *_: 1/0)   # 캐시면 재계산 안 함
    assert load_image_table(m).equals(t1)
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현. 이미지는 `PIL.Image.open(...).convert("RGB")` → numpy. 테이블 계산은 `concurrent.futures.ProcessPoolExecutor`(Windows: `if __name__ == "__main__"` 경로에서만 병렬, 노트북에서는 캐시 사용)
- [ ] **Step 4:** PASS 확인 후 전체 캐시 생성: `python -c "import eda_utils as e; print(e.load_image_table(e.load_manifest()).shape)"` → `(11637, 8)`

### Task 3: 진단 함수 (클리핑·겹침 쌍·근사 중복)

**Files:**
- Modify: `src/eda_utils.py`, `tests/test_eda_utils.py`

**Interfaces:**
- Produces:
  - `SENSOR_BOUNDS = {"temperature":(23,27),"humidity":(40,80),"vibration":(0.2,0.6),"acceleration":(0.01,0.05),"noise":(60,90)}`
  - `clip_fraction(sensor_long) -> pd.DataFrame` — 변수별 `at_low, at_high`(행 비율), `sample_any`(경계값을 1번 이상 가진 샘플 비율)
  - `overlapping_pairs(manifest, sensor_long, max_gap_s: int = 4) -> pd.DataFrame` — 같은 (vendor, date)에서 촬영 시차 0..max_gap_s인 샘플 쌍; 열 `stem_a, stem_b, gap_s, n_shared_ts, max_abs_diff_<col>`(공유 타임스탬프에서의 값 차 최대)
  - `near_duplicates(image_table, max_dist: int = 4) -> pd.DataFrame` — `stem_a, stem_b, dist`; dhash 상위 16비트 버킷으로 후보를 줄인 뒤 전수 비교(버킷 밖 근사 중복 누락 가능성은 노트북에 명시)

- [ ] **Step 1: 실패하는 테스트** (합성 데이터)

```python
def test_clip_fraction():
    s = pd.DataFrame({"stem":["a"]*5, "t":range(5), **{c:[SENSOR_BOUNDS[c][0]]*5 for c in SENSOR_COLS}})
    assert (clip_fraction(s).at_low == 1).all()
def test_overlapping_pairs_includes_zero_gap():
    m = pd.DataFrame({"stem":["a","b","c"],"vendor":"C","date":"20250906",
                      "shot_time":pd.to_datetime(["2025-09-06 09:00:00"]*2+["2025-09-06 09:00:03"])})
    ts = lambda st: [pd.Timestamp(st)+pd.Timedelta(seconds=i) for i in range(5)]
    s = pd.concat([pd.DataFrame({"stem":k,"t":range(5),"timestamp":ts(v),**{c:[x]*5 for c in SENSOR_COLS}})
                   for k,v,x in [("a","2025-09-06 09:00:00",1.0),("b","2025-09-06 09:00:00",1.0),("c","2025-09-06 09:00:03",2.0)]])
    p = overlapping_pairs(m, s).set_index(["stem_a","stem_b"])
    assert p.loc[("a","b"),"gap_s"] == 0 and p.loc[("a","b"),"n_shared_ts"] == 5 and p.loc[("a","b"),"max_abs_diff_temperature"] == 0
    assert p.loc[("a","c"),"n_shared_ts"] == 2 and p.loc[("a","c"),"max_abs_diff_temperature"] == 1.0
def test_near_duplicates():
    t = pd.DataFrame({"stem":["a","b","c"],"dhash":[0b1010, 0b1011, (1<<63)]})
    d = near_duplicates(t); assert set(map(tuple, d[["stem_a","stem_b"]].values)) == {("a","b")}
```

- [ ] **Step 2:** FAIL 확인 → **Step 3:** 구현 → **Step 4:** `pytest tests -v` 전체 PASS

### Task 4: 노트북 — 개요·명세서·공정/샘플 구조·수집 구조 (2-1 ~ 2-4절)

**Files:**
- Create: `notebooks/01_eda.ipynb` (nbformat으로 생성), `outputs/eda/table2_*.csv`, `figures/fig2_01..04_*.png`

**Interfaces:**
- Consumes: Task 1–3의 함수 전부

- [ ] **Step 1:** `dataviz` 스킬 로드, 그 규칙에 맞춰 `PALETTE` 확정(Task 1 값 수정 가능)
- [ ] **Step 2:** 노트북 셀 작성. 각 절은 마크다운 제목 셀 + 코드 셀 + 해석 메모 셀
  - 2-1 개요: [표 2-1] 사용 범위(구축 51,355 → 납땜 5유형 폴더 12,931 → 개방 11,637), [표 2-2] 파일명 규칙, [표 2-3] 라벨 정의·재정의 결과, [표 2-4] 분할 요약
  - 2-2 명세서: [표 2-5] 이미지, [표 2-6] 라벨 json 필드, [표 2-7] 센서 변수(이름·단위·타입·관측 min/max·결측), [표 2-8] 파생 변수
  - [그림 2-1] `process_flow`: SMT 라인 개념도(인쇄→SPI→실장→리플로우→AOI 박스와 화살표, AOI 지점 강조), 아래에 샘플 타임라인(촬영 t0 이미지 마커 + 센서 t0..t0+4s 5칸)
  - [그림 2-2] `sample_anatomy`: 5유형 × (정상, 불량) 이미지 + 박스(정상 박스 회색 점선, 불량 박스 빨강 실선) + 각 이미지 아래 해당 샘플 센서 5변수 소형 라인(정규화)
  - [그림 2-3] `session_timeline`: y=업체·날짜 행, x=하루 중 시각(시), 각 샘플을 짧은 세로선으로, 색=라벨, 행 오른쪽에 "건수·정상·불량·주 유형" 텍스트 (예시 그림 2 형식)
  - [그림 2-4] `vendor_label`: 업체×수집유형별 정상/불량 누적 막대
- [ ] **Step 3:** 노트북 실행 `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` → 오류 없이 종료, `figures/fig2_01`~`04` 4개 존재. PNG를 열어 한글·겹침 확인

### Task 5: 노트북 — 결측·이상치·정합성, 변수별 분포, 센서 생성 진단 (2-5 ~ 2-8절)

**Files:**
- Modify: `notebooks/01_eda.ipynb`; Create: `figures/fig2_05..11_*.png`, `outputs/eda/table2_*.csv`

- [ ] **Step 1:** 셀 추가
  - 2-5: [표 2-9] 정합성 점검(항목·방법·결과 건수), 결측 0건, [표 2-10] 중복(동일 촬영 시각 쌍 수, dhash 근사 중복 쌍 수), [그림 2-5] `sensor_clipping`(변수별 히스토그램 + 경계선, 경계값 비율 주석), [표 2-11] IQR 이상치 비율, [그림 2-6] `bbox_stats`(이미지당 박스 수, 유형별 박스 면적 박스플롯, 박스 중심 위치 히트맵)
  - 2-6: [그림 2-7] `sensor_dist`(5변수 × 라벨 분포, 전체 vs 업체 A만 비교), [그림 2-8] `sensor_dynamics`(5초 내 기울기·범위의 라벨별 분포), [그림 2-9] `sensor_corr`(샘플 평균 기준 변수 간 상관 히트맵), [그림 2-10] `image_stats`(밝기·대비·선명도·RGB 평균의 업체별·라벨별 분포)
  - 2-7: [그림 2-11] `overlap_evidence`(겹침 쌍 중 하나를 골라 같은 시각 두 샘플의 센서 선을 겹쳐 그림 + 전체 겹침 쌍의 max_abs_diff 분포; 연속 기록이면 0이어야 함을 주석)
  - 2-8: 요약 셀(수치는 앞 셀 변수로 출력)
- [ ] **Step 2:** 노트북 재실행(Task 4 Step 3 명령) → 오류 없음, `figures/fig2_01`~`11` 11개, PNG 육안 확인

### Task 6: 마크다운 보고서

**Files:**
- Create: `reports/EDA_보고서.md`

- [ ] **Step 1:** 설계 문서의 8개 절 순서로 작성. 표는 마크다운 표, 그림은 `![](../figures/fig2_NN_name.png)` + 아래 줄 `[그림 2-N] 제목`, 표 위 `[표 2-N] 제목`, 그림마다 해석 2~4문장
- [ ] **Step 2:** 수치 대조: 보고서의 모든 수치가 노트북 출력·`outputs/eda/table2_*.csv`와 일치하는지 스크립트로 확인(보고서에서 숫자를 뽑아 표 CSV 값 집합과 비교, 불일치 목록 0건)
- [ ] **Step 3:** 그림 링크 11개가 모두 실제 파일을 가리키는지 확인
