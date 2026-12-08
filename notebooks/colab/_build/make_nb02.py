"""notebooks/colab/02_raw_candidates.ipynb 생성기.

손상·TTA·실험 함수는 src/det/*.py를 그대로 노트북 셀(%%writefile)로 넣는다 → 로컬 테스트한 코드와 동일.
실행: python notebooks/colab/_build/make_nb02.py notebooks/colab/02_raw_candidates.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[3]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 02. 손상 강도 결정 + 원시 후보 추출 + test 탐지 평가

설계 문서: `docs/design/2026-12-06-detection-methodology-design.md` 4·6·7·9.1·9.3절

| 단계 | 내용 | 대상 | 예상 시간 (T4) |
| --- | --- | --- | --- |
| A | 손상 강도 스윕: 5종 × 6단계, TTA 없음 | val, 시드 0 | 약 10분 |
| B | 강도 3단계 자동 선택 (설계 6절 규칙) → `levels.json` | — | 즉시 |
| C | 원시 후보 추출: 원본 + 5종 × 3단계 = 16버전 × TTA 8 | val·conf·test, 시드 0 | 약 2–3시간 |
| D | 앙상블 원시 후보: 16버전 × 원본 변환 | 시드 1·2 (학습 완료된 것만) | 모델당 약 20–30분 |
| E | test 박스 mAP, 정답 영역 가림 실험 | test, 시드 0 | 약 5분 |

**전제:** 관문 1 노트북(`01_yolo_gate`)에서 학습한 `runs/multi_yolo11s_s0`가 Drive에 있어야 한다.
앙상블 모델(`01b_ensemble_seeds`)은 아직 학습 중이어도 된다. 끝난 뒤 이 노트북을 다시 실행하면 **D 단계에서 빠진 부분만** 추출한다.

**실행 순서:** `SMOKE_TEST = True`로 전체 실행(약 5분) → 오류 없으면 `False`로 다시 전체 실행.
결과는 조각 파일로 Drive에 바로 저장되므로, 런타임이 끊기면 처음부터 다시 실행해도 끝난 조각은 건너뛴다.

**가져올 결과:** `results/raw.zip` → 로컬 `outputs/raw/`에 풀기
""")

md("## 0. Drive 연결 및 경로 설정")
code(r"""
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path

# ── 경로 설정 (관문 1 노트북과 같게) ─────────────────────────────────────────────
DRIVE_ROOT = Path('/content/drive/MyDrive/26-2 데이터분석보고서')
ZIP_PATH   = DRIVE_ROOT / 'data' / 'smt_yolo.zip'
RUNS_DIR   = DRIVE_ROOT / 'runs'                       # 관문 1·앙상블 학습 가중치
LOCAL_ROOT = Path('/content')
DATA       = LOCAL_ROOT / 'smt_yolo'
# ──────────────────────────────────────────────────────────────────────────────

SMOKE_TEST  = True    # True: 분할마다 소수 이미지로 동작만 확인 / False: 본 실험
RESULTS_DIR = DRIVE_ROOT / 'results' / ('raw_smoke' if SMOKE_TEST else 'raw')

IMGSZ  = 512
BATCH  = 64     # 한 번에 GPU에 넣는 이미지 수. 메모리 부족(OOM) 시 32
CHUNK  = 128    # 조각 파일 하나에 들어가는 원본 이미지 수 (끊겨도 조각 단위로 이어서 실행)
TOPK   = 10     # 추론 1회당 저장하는 상위 후보 박스 수 (점수 요약은 모든 후보로 계산)
SEEDS  = [0, 1, 2]                                     # 앙상블 M = 3 (관문 1 결정)
WEIGHTS = {m: RUNS_DIR / f'multi_yolo11s_s{m}' for m in SEEDS}

for sub in ['', 'scores', 'boxes']:
    (RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)
assert ZIP_PATH.exists(), f'zip이 없습니다: {ZIP_PATH}'
assert (WEIGHTS[0] / 'weights' / 'best.pt').exists(), f'관문 1 가중치가 없습니다: {WEIGHTS[0]}'
print('OK', RESULTS_DIR)
""")

md("## 1. 환경")
code(r"""
!pip -q install -U ultralytics
!nvidia-smi --query-gpu=name,memory.total --format=csv

import itertools, json, os, shutil, subprocess, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd, torch, ultralytics
from ultralytics import YOLO
from sklearn.metrics import roc_auc_score

assert torch.cuda.is_available(), 'GPU 런타임이 아닙니다'
ENV = {'ultralytics': ultralytics.__version__, 'torch': torch.__version__,
       'gpu': torch.cuda.get_device_name(0), 'smoke_test': SMOKE_TEST}
print(ENV)
""")

md("## 2. 데이터 준비 (로컬 디스크에 풀기)")
code(r"""
if not (DATA / 'meta.csv').exists():
    t = time.time()
    shutil.copy(ZIP_PATH, LOCAL_ROOT / 'smt_yolo.zip')
    subprocess.run(['unzip', '-q', '-o', str(LOCAL_ROOT / 'smt_yolo.zip'), '-d', str(LOCAL_ROOT)], check=True)
    os.remove(LOCAL_ROOT / 'smt_yolo.zip')
    print(f'압축 해제 {time.time() - t:.0f}s')

meta = pd.read_csv(DATA / 'meta.csv')
LABELS = meta.set_index('stem').label

def stems_of(split, n_smoke=16):
    d = meta[meta.split == split]
    if SMOKE_TEST:   # 정상·불량 반반
        d = d.groupby('label').sample(n=n_smoke // 2, random_state=0)
    return sorted(d.stem)

for s in ['val', 'conf', 'test']:
    print(s, len(stems_of(s)), '장')
""")

md(r"""
## 3. 손상·TTA·실험 함수 (저장소 `src/det/`와 동일한 코드)

로컬에서 단위 테스트(`tests/test_corrupt_tta.py`, `tests/test_experiments.py`)를 통과한 코드다. 수정하지 말 것.
""")
code("Path('/content/smtdet').mkdir(exist_ok=True)\nPath('/content/smtdet/__init__.py').touch()")
for mod in ["corrupt", "tta", "experiments"]:
    src = (ROOT / "src" / "det" / f"{mod}.py").read_text(encoding="utf-8")
    code(f"%%writefile /content/smtdet/{mod}.py\n" + src)
code(r"""
sys.path.insert(0, '/content')
from smtdet import corrupt, tta, experiments as ex
print(corrupt.CORRUPTIONS, tta.TTA)
""")

md(r"""
## 4. 추론 엔진

- 이미지 한 장을 읽어 손상 버전들 × TTA 변환을 만들고, `BATCH`장씩 모아 YOLO에 넣는다.
  (Ultralytics는 리스트 입력을 한 배치로 처리하므로 반드시 나눠서 넣는다. 관문 1의 OOM 원인.)
- 이미지 전처리(손상·변환)는 CPU 스레드에서 미리 준비해 GPU와 겹친다.
- 추론 1회마다 점수 요약 1행(모든 후보로 계산), 상위 `TOPK`개 박스(원 이미지 정규화 좌표로 역변환)를 남긴다.
- 관문 1과 같게 FP32로 추론한다(FP16은 0.999 근처 점수 해상도가 낮아 logit 계산에 불리).
""")
code(r"""
SCOLS = ['stem', 'split', 'corruption', 'level', 's', 'model_id', 'tta_id', 'p_max', 'p_nor3', 'n_cand_025', 'n_cand']
BCOLS = ['stem', 'split', 'corruption', 'level', 'model_id', 'tta_id', 'rank', 'cls', 'score', 'x1', 'y1', 'x2', 'y2']
EX = ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 2))

def prefetch(fn, items, depth=4):
    # fn(item)을 최대 depth개 미리 계산 (메모리 제한)
    it, q = iter(items), deque()
    for x in itertools.islice(it, depth):
        q.append(EX.submit(fn, x))
    while q:
        f = q.popleft()
        for x in itertools.islice(it, 1):
            q.append(EX.submit(fn, x))
        yield f.result()

def load_model(m):
    return YOLO(str(WEIGHTS[m] / 'weights' / 'best.pt'))

def extract(model, model_id, split, stems, versions, ttas, keep_boxes=True):
    # versions: [(corruption, level, s)], ttas: [tta_id] → (점수 DataFrame, 박스 DataFrame)
    def make_jobs(stem):
        img = cv2.imread(str(DATA / 'images' / split / f'{stem}.jpg'))
        jobs = []
        for c, lvl, s in versions:
            x = corrupt.apply(img, c, s, stem)
            jobs += [((stem, c, lvl, s, k), tta.forward(x, k)) for k in ttas]
        return jobs

    srows, brows, buf = [], [], []
    def flush():
        res = model.predict([x for _, x in buf], imgsz=IMGSZ, conf=0.001, iou=0.6, max_det=100, verbose=False)
        for ((stem, c, lvl, s, k), x), r in zip(buf, res):
            sc = r.boxes.conf.float().cpu().numpy()
            o = np.argsort(-sc)
            sc = sc[o]
            srows.append((stem, split, c, lvl, s, model_id, k, float(sc[0]) if len(sc) else 0.0,
                          float(1 - np.prod(1 - sc[:3])), int((sc >= 0.25).sum()), len(sc)))
            if keep_boxes and len(sc):
                top = o[:TOPK]
                bx = tta.inverse(r.boxes.xyxyn.float().cpu().numpy()[top], k, x.shape)
                cl = r.boxes.cls.cpu().numpy()[top].astype(int)
                brows.extend((stem, split, c, lvl, model_id, k, j, cl[j], float(sc[j]), *bx[j]) for j in range(len(top)))
        buf.clear()

    for jobs in prefetch(make_jobs, stems):
        for j in jobs:
            buf.append(j)
            if len(buf) == BATCH:
                flush()
    if buf:
        flush()
    S = pd.DataFrame(srows, columns=SCOLS)
    B = pd.DataFrame(brows, columns=BCOLS)
    for df, cols in ((S, ['p_max', 'p_nor3']), (B, ['score', 'x1', 'y1', 'x2', 'y2'])):
        df[[c for c in cols if c in df]] = df[[c for c in cols if c in df]].astype('float32')
    return S, B

def save(df, path):
    tmp = path.with_name(path.name + '.tmp')
    df.to_parquet(tmp, index=False)
    tmp.rename(path)
""")

md(r"""
## A. 손상 강도 스윕 (val, 시드 0, TTA 없음)

손상 5종 × 격자 6단계를 val에 적용해 이미지 점수를 계산한다. 결과: `sweep_val_scores.parquet`.
""")
code(r"""
SWEEP_F = RESULTS_DIR / 'sweep_val_scores.parquet'
VERSIONS_SWEEP = [('none', 0, 0.0)] + [(c, i + 1, float(s)) for c in corrupt.CORRUPTIONS
                                        for i, s in enumerate(corrupt.GRID[c])]
val_stems = stems_of('val', n_smoke=60)
if not SWEEP_F.exists():
    t = time.time()
    S, _ = extract(load_model(0), 0, 'val', val_stems, VERSIONS_SWEEP, [0], keep_boxes=False)
    save(S, SWEEP_F)
    print(f'스윕 {len(S):,}회 추론, {time.time() - t:.0f}s')
sweep = pd.read_parquet(SWEEP_F)
""")

md(r"""
## B. 강도 3단계 선택 (설계 문서 6절 규칙)

회복 가능 오류 n_rec(원본에서 맞고 손상에서 틀린 val 이미지 수)가 val의 2%, 5%, 10%에 가장 가까운 격자 값을 고른다.
한 번 정해지면 `levels.json`에 저장되고, 다시 실행해도 바뀌지 않는다.
""")
code(r"""
TAB, T_OP = ex.sweep_table(sweep, LABELS)
TAB.to_csv(RESULTS_DIR / 'sweep_table.csv', index=False)
LEVELS_F = RESULTS_DIR / 'levels.json'
if not LEVELS_F.exists():
    LEVELS_F.write_text(json.dumps({'t_op_val_rec95': T_OP, 'n_val': len(val_stems),
                                    'target_fracs': list(ex.TARGET_FRACS),
                                    'levels': ex.select_levels(TAB, len(val_stems))}, indent=1))
LEVELS = json.loads(LEVELS_F.read_text())['levels']
pd.set_option('display.width', 200)
print(f't_op = {T_OP:.4f}')
print(TAB.to_string(index=False))
print(json.dumps(LEVELS, indent=1))
""")

md(r"""
## C. 원시 후보 추출 — 시드 0, 16버전 × TTA 8 (val·conf·test)

조각(`CHUNK`장)마다 `scores/`, `boxes/`에 저장. 이미 있는 조각은 건너뛴다.
""")
code(r"""
VERSIONS = [('none', 0, 0.0)] + [(c, i + 1, float(s)) for c in corrupt.CORRUPTIONS for i, s in enumerate(LEVELS[c])]
assert len(VERSIONS) == 16, VERSIONS

def model_ready(m):
    return (WEIGHTS[m] / 'DONE.json').exists() and (WEIGHTS[m] / 'weights' / 'best.pt').exists()

def run_model(m):
    if not model_ready(m):
        print(f'시드 {m}: 학습 미완료 → 건너뜀 (학습이 끝난 뒤 이 셀을 다시 실행)'); return
    ttas = list(range(tta.K)) if m == 0 else [0]
    model, t0, done = load_model(m), time.time(), 0
    for split in ['val', 'conf', 'test']:
        stems = stems_of(split)
        parts = [stems[i:i + CHUNK] for i in range(0, len(stems), CHUNK)]
        for pi, part in enumerate(parts):
            f = RESULTS_DIR / 'scores' / f'{split}_m{m}_{pi:03d}.parquet'
            if f.exists():
                continue
            t = time.time()
            S, B = extract(model, m, split, part, VERSIONS, ttas)
            save(B, RESULTS_DIR / 'boxes' / f.name)
            save(S, f)   # 점수 파일이 조각 완료 표시
            done += len(part)
            print(f'시드 {m} {split} {pi + 1}/{len(parts)}: {len(S):,}회 추론, {time.time() - t:.0f}s '
                  f'(누적 {(time.time() - t0) / 60:.1f}분)')
    print(f'시드 {m} 완료')

run_model(0)
""")

md("## D. 앙상블 원시 후보 — 시드 1·2 (학습이 끝난 모델만)")
code(r"""
for m in SEEDS[1:]:
    run_model(m)
""")

md(r"""
## E. test 박스 성능과 정답 영역 가림 실험 (시드 0)

- **박스 mAP**: 다중 클래스(클래스별)·클래스 무관. 결과는 최종 평가용으로만 쓰며, 설계 결정에는 쓰지 않는다.
- **정답 영역 가림**: test 불량 이미지의 정답 불량 박스를 평균색으로 가렸을 때 점수가 얼마나 떨어지는지.
  대조군은 같은 크기의 박스를 정답 영역과 겹치지 않는 곳에 가린 경우. 떨어지지 않으면 배경·업체 단서를 쓴다는 증거.
""")
code(r"""
raw = (DATA / 'classes.json').read_bytes()
try:
    CLASSES = json.loads(raw.decode('utf-8'))['names']
except UnicodeDecodeError:
    CLASSES = json.loads(raw.decode('cp949'))['names']
TEST_YAML = DATA / 'data_test.yaml'
TEST_YAML.write_text(f"path: {DATA}\ntrain: images/train\nval: images/test\n"
                     "names:\n" + ''.join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))

BOX_F = RESULTS_DIR / 'test_box_metrics.json'
if not BOX_F.exists():
    out = {}
    for agnostic in [False, True]:
        r = load_model(0).val(data=str(TEST_YAML), split='val', imgsz=IMGSZ, batch=32, conf=0.001, iou=0.6,
                              single_cls=agnostic, plots=not agnostic, project=str(RESULTS_DIR),
                              name='test_multi' + ('_agnostic' if agnostic else ''), exist_ok=True, verbose=False)
        key = 'agnostic' if agnostic else 'perclass'
        out[f'{key}_map50'], out[f'{key}_map50_95'] = float(r.box.map50), float(r.box.map)
        if not agnostic:
            pd.DataFrame([{'class': r.names[int(c)], **dict(zip(['precision', 'recall', 'ap50', 'ap50_95'],
                                                                 r.box.class_result(i)))}
                          for i, c in enumerate(r.box.ap_class_index)]).to_csv(RESULTS_DIR / 'test_perclass_multi.csv', index=False)
    BOX_F.write_text(json.dumps(out, indent=1))
print(BOX_F.read_text())
""")
code(r"""
OCC_F = RESULTS_DIR / 'test_gt_occlusion.csv'
if not OCC_F.exists():
    model = load_model(0)
    stems = [s for s in stems_of('test') if LABELS[s] == 1]
    def make(stem):
        img = cv2.imread(str(DATA / 'images' / 'test' / f'{stem}.jpg'))
        gt = ex.yolo_boxes_px((DATA / 'labels' / 'test' / f'{stem}.txt').read_text(), img.shape)
        ctrl = ex.control_boxes(gt, img.shape, corrupt.rng_for(stem, 'gt_control'))
        area = lambda b: float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sum()) / (img.shape[0] * img.shape[1])
        info = {'stem': stem, 'n_gt': len(gt), 'gt_area_frac': area(gt), 'ctrl_area_frac': area(ctrl)}
        return info, [img, ex.mask_boxes(img, gt), ex.mask_boxes(img, ctrl)]
    rows, buf = [], []
    def flush():
        res = model.predict([x for _, x in buf], imgsz=IMGSZ, conf=0.001, iou=0.6, max_det=100, verbose=False)
        for (key, _), r in zip(buf, res):
            sc = np.sort(r.boxes.conf.float().cpu().numpy())[::-1]
            rows.append({**key, 'p_nor3': float(1 - np.prod(1 - sc[:3]))})
        buf.clear()
    for info, imgs in prefetch(make, stems):
        for cond, x in zip(['orig', 'gt_masked', 'ctrl_masked'], imgs):
            buf.append(({**info, 'cond': cond}, x))
            if len(buf) >= BATCH:
                flush()
    if buf:
        flush()
    occ = pd.DataFrame(rows).pivot_table(index=['stem', 'n_gt', 'gt_area_frac', 'ctrl_area_frac'],
                                         columns='cond', values='p_nor3').reset_index()
    occ.to_csv(OCC_F, index=False)
occ = pd.read_csv(OCC_F)
print(occ[['orig', 'gt_masked', 'ctrl_masked']].describe().round(3))
print('t_op 기준 불량 판정 비율:', {c: round(float((occ[c] >= T_OP).mean()), 3) for c in ['orig', 'gt_masked', 'ctrl_masked']})
""")

md("## 결과 묶기 → `results/raw.zip`을 내려받아 로컬 `outputs/raw/`에 풀어 주세요")
code(r"""
done = {m: sorted(p.name for p in (RESULTS_DIR / 'scores').glob(f'*_m{m}_*.parquet')) for m in SEEDS}
(RESULTS_DIR / 'manifest.json').write_text(json.dumps({
    'env': ENV, 'imgsz': IMGSZ, 'topk': TOPK, 'tta': tta.TTA, 'versions': VERSIONS,
    'parts_done': {m: len(v) for m, v in done.items()}}, indent=1, ensure_ascii=False))
print({m: len(v) for m, v in done.items()}, '조각 완료 (본 실험 기대값: 시드마다 val 14 + conf 14 + test 14 = 42)')
zip_path = shutil.make_archive(str(RESULTS_DIR), 'zip', RESULTS_DIR)
print(zip_path, f'{os.path.getsize(zip_path) / 1e6:.0f} MB')
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
