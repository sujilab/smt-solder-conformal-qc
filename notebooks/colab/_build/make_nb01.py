"""notebooks/colab/01_yolo_gate.ipynb 생성기."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 01. YOLOv11 기본 모델 학습 — 관문 1

설계 문서: `docs/design/2026-12-06-detection-methodology-design.md` 3절

**목적:** 다중 클래스(8종)와 단일 클래스 YOLOv11s를 학습하고 val에서 비교해, 이후 설계(다중/단일, 모델 크기, 앙상블 수)를 정한다. **test·conf는 이 노트북에서 평가하지 않는다.**

**사전 준비**
1. 로컬에서 `python src/det/convert_yolo.py` 실행 → `outputs/yolo_export/smt_yolo.zip` (약 1.6 GB)
2. zip을 Google Drive의 `MyDrive/smt_project/data/smt_yolo.zip`에 업로드 (다른 위치면 아래 `DRIVE_ROOT` 수정)
3. Colab 메뉴 → 런타임 → 런타임 유형 변경 → **GPU (T4 이상)**

**실행 순서:** 처음에는 `SMOKE_TEST = True`로 전체 셀을 한 번 돌려 오류가 없는지 확인(약 5분) → `False`로 바꿔 다시 전체 실행.
런타임이 끊기면 같은 셀들을 다시 실행하면 된다. 학습은 Drive에 저장된 `last.pt`에서 이어서 진행한다.

**가져올 결과:** 마지막 셀이 만드는 `MyDrive/smt_project/results/gate1.zip`
""")

md("## 0. Drive 연결 및 경로 설정")
code(r"""
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path

# ── 경로 설정 (본인 Drive 구조에 맞게 이 부분만 수정) ──────────────────────────
DRIVE_ROOT  = Path('/content/drive/MyDrive/smt_project')
ZIP_PATH    = DRIVE_ROOT / 'data' / 'smt_yolo.zip'      # 로컬에서 만든 YOLO 데이터 묶음
RUNS_DIR    = DRIVE_ROOT / 'runs'                       # 학습 가중치·로그 (Drive에 저장 → 끊겨도 유지)
LOCAL_ROOT  = Path('/content')                          # 학습용 데이터는 Colab 로컬 디스크에 풀기 (Drive 직접 읽기는 느림)
DATA_MULTI  = LOCAL_ROOT / 'smt_yolo'                   # 다중 클래스 (zip 원본)
DATA_SINGLE = LOCAL_ROOT / 'smt_yolo_single'            # 단일 클래스 (아래에서 생성)
# ──────────────────────────────────────────────────────────────────────────────

SMOKE_TEST = True    # True: 1 epoch·10% 데이터로 동작만 확인 / False: 본 실험
RESULTS_DIR = DRIVE_ROOT / 'results' / ('gate1_smoke' if SMOKE_TEST else 'gate1')   # 로컬로 가져올 결과

MODEL      = 'yolo11s.pt'
IMGSZ      = 512
EPOCHS     = 100
PATIENCE   = 20
BATCH      = 32       # T4 기준. 메모리 부족(OOM) 시 16
SEED       = 0

for p in (RUNS_DIR, RESULTS_DIR):
    p.mkdir(parents=True, exist_ok=True)
assert ZIP_PATH.exists(), f'zip이 없습니다: {ZIP_PATH}'
print('OK', ZIP_PATH)
""")

md("## 1. 환경")
code(r"""
!pip -q install -U ultralytics
!nvidia-smi --query-gpu=name,memory.total --format=csv

import json, os, shutil, subprocess, time
import numpy as np, pandas as pd, torch, ultralytics
from ultralytics import YOLO
from sklearn.metrics import roc_auc_score, average_precision_score

assert torch.cuda.is_available(), 'GPU 런타임이 아닙니다 (런타임 → 런타임 유형 변경 → GPU)'
ENV = {'ultralytics': ultralytics.__version__, 'torch': torch.__version__,
       'gpu': torch.cuda.get_device_name(0), 'smoke_test': SMOKE_TEST}
print(ENV)
""")

md("## 2. 데이터 준비 (로컬 디스크에 풀기 + 단일 클래스 라벨 생성)")
code(r"""
if not (DATA_MULTI / 'meta.csv').exists():
    t = time.time()
    shutil.copy(ZIP_PATH, LOCAL_ROOT / 'smt_yolo.zip')
    subprocess.run(['unzip', '-q', '-o', str(LOCAL_ROOT / 'smt_yolo.zip'), '-d', str(LOCAL_ROOT)], check=True)
    os.remove(LOCAL_ROOT / 'smt_yolo.zip')
    print(f'압축 해제 {time.time() - t:.0f}s')

# 단일 클래스: 이미지는 하드링크(용량 0), 라벨은 클래스 번호만 0으로
if not (DATA_SINGLE / 'labels').exists():
    shutil.rmtree(DATA_SINGLE, ignore_errors=True)   # 중간에 실패한 흔적이 있으면 지우고 새로
    DATA_SINGLE.mkdir(parents=True)                  # cp -al은 대상의 상위 폴더가 있어야 함
    r = subprocess.run(['cp', '-al', str(DATA_MULTI / 'images'), str(DATA_SINGLE / 'images')],
                       capture_output=True, text=True)
    assert r.returncode == 0, f'이미지 하드링크 실패: {r.stderr}'
    for src in (DATA_MULTI / 'labels').rglob('*.txt'):
        dst = DATA_SINGLE / 'labels' / src.relative_to(DATA_MULTI / 'labels')
        dst.parent.mkdir(parents=True, exist_ok=True)
        lines = [l for l in src.read_text().splitlines() if l.strip()]
        dst.write_text(''.join('0 ' + l.split(' ', 1)[1] + '\n' for l in lines))

raw = (DATA_MULTI / 'classes.json').read_bytes()
try:
    CLASSES = json.loads(raw.decode('utf-8'))['names']
except UnicodeDecodeError:   # Windows에서 만든 zip은 cp949로 저장되어 있을 수 있음
    CLASSES = json.loads(raw.decode('cp949'))['names']
meta = pd.read_csv(DATA_MULTI / 'meta.csv')

def write_yaml(root, names):
    y = root / 'data.yaml'
    y.write_text(f"path: {root}\ntrain: images/train\nval: images/val\n"
                 f"names:\n" + ''.join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return y

YAML = {'multi': write_yaml(DATA_MULTI, CLASSES), 'single': write_yaml(DATA_SINGLE, ['defect'])}

# 점검: 분할별 이미지 수, 불량 이미지 수(=비어 있지 않은 라벨 파일) — 기대값 train 6401/4057 (배제 1건 제외), val 1749/1109, conf 1741/1103, test 1745/1106
for s in ['train', 'val', 'conf', 'test']:
    n_img = len(list((DATA_MULTI / 'images' / s).glob('*.jpg')))
    n_def = sum(1 for f in (DATA_MULTI / 'labels' / s).glob('*.txt') if f.stat().st_size > 0)
    n_def1 = sum(1 for f in (DATA_SINGLE / 'labels' / s).glob('*.txt') if f.stat().st_size > 0)
    print(s, n_img, n_def, n_def1)
print(CLASSES)
""")

md("## 3. 학습 (끊기면 이어서 학습)")
code(r"""
def train(variant, model=MODEL, seed=SEED):
    name = f'{variant}_{Path(model).stem}_s{seed}' + ('_smoke' if SMOKE_TEST else '')
    run = RUNS_DIR / name
    done, last = run / 'DONE.json', run / 'weights' / 'last.pt'
    if done.exists():
        print('이미 완료:', name); return run
    t = time.time()
    if last.exists():
        print('이어서 학습:', name)
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(model).train(
            data=str(YAML[variant]), imgsz=IMGSZ, epochs=1 if SMOKE_TEST else EPOCHS,
            fraction=0.1 if SMOKE_TEST else 1.0, patience=PATIENCE, batch=BATCH,
            seed=seed, deterministic=True, flipud=0.5,   # TTA에서 상하 반전을 쓰므로 학습에 포함
            project=str(RUNS_DIR), name=name, exist_ok=True, workers=8, plots=True)
    res = pd.read_csv(run / 'results.csv')
    done.write_text(json.dumps({'name': name, 'epochs_run': len(res),
                                'train_sec_this_session': round(time.time() - t),
                                **ENV}, ensure_ascii=False, indent=1))
    return run

RUN = {'multi': train('multi')}
""")
code(r"""
RUN['single'] = train('single')
""")

md(r"""
## 4. val 평가

- 박스 단위: mAP50, mAP50-95 (다중 클래스 모델은 클래스별 + 클래스 무관 둘 다)
- 이미지 단위: 탐지 후보(conf ≥ 0.001)를 집계한 점수 `p_max`, `p_nor3`로 AUROC·AUPRC
- 원시 후보 박스를 모두 저장 (이후 로컬 분석용)
""")
code(r"""
meta_val = meta[meta.split == 'val'].reset_index(drop=True)
if SMOKE_TEST:   # 정상·불량 각 100장
    meta_val = meta_val.groupby('label').head(100).reset_index(drop=True)
VAL_IMGS = [DATA_MULTI / 'images' / 'val' / f'{s}.jpg' for s in meta_val.stem]

def box_metrics(weights, variant):
    out = {}
    for agnostic in ([False, True] if variant == 'multi' else [False]):
        m = YOLO(str(weights)).val(data=str(YAML[variant]), split='val', imgsz=IMGSZ, batch=BATCH,
                                   conf=0.001, iou=0.6, single_cls=agnostic, plots=not agnostic,
                                   project=str(RESULTS_DIR), name=f'val_{variant}' + ('_agnostic' if agnostic else ''),
                                   exist_ok=True, verbose=False)
        key = 'agnostic' if agnostic else 'perclass'
        out[f'{key}_map50'], out[f'{key}_map50_95'] = float(m.box.map50), float(m.box.map)
        out['speed_ms'] = m.speed
        if not agnostic:
            rows = []
            for i, c in enumerate(m.box.ap_class_index):
                p, r, ap50, ap = m.box.class_result(i)
                rows.append({'class': m.names[int(c)], 'precision': p, 'recall': r, 'ap50': ap50, 'ap50_95': ap})
            pd.DataFrame(rows).to_csv(RESULTS_DIR / f'val_perclass_{variant}.csv', index=False)
    return out

def raw_candidates(weights, variant):
    model, rows = YOLO(str(weights)), []
    paths = [str(p) for p in VAL_IMGS]
    chunks = (paths[i:i + BATCH] for i in range(0, len(paths), BATCH))
    for r in (r for ch in chunks for r in model.predict(ch, imgsz=IMGSZ, conf=0.001, iou=0.6, max_det=100,
                                                         batch=BATCH, verbose=False)):
        b = r.boxes
        stem = Path(r.path).stem
        if len(b) == 0:
            rows.append({'stem': stem, 'cls': -1, 'score': 0.0, 'x1': np.nan, 'y1': np.nan, 'x2': np.nan, 'y2': np.nan})
        for (x1, y1, x2, y2), c, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
            rows.append({'stem': stem, 'cls': int(c), 'score': float(s), 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
    df = pd.DataFrame(rows)
    df.to_parquet(RESULTS_DIR / f'val_raw_{variant}.parquet', index=False)
    return df

def image_scores(raw):
    def agg(s):
        s = np.sort(s.values)[::-1]
        return pd.Series({'p_max': s[0] if len(s) else 0.0,
                          'p_nor3': 1 - np.prod(1 - s[:3]) if len(s) else 0.0,
                          'n_cand_025': int((s >= 0.25).sum())})
    sc = raw[raw.cls >= 0].groupby('stem').score.apply(agg).unstack()
    return meta_val.merge(sc, left_on='stem', right_index=True, how='left').fillna({'p_max': 0.0, 'p_nor3': 0.0, 'n_cand_025': 0})

def image_metrics(df, col):
    y, s = df.label.values, df[col].values
    out = {'auroc': roc_auc_score(y, s), 'auprc': average_precision_score(y, s)}
    a = (df.vendor == 'A').values
    out['auroc_vendorA'] = roc_auc_score(y[a], s[a]) if len(set(y[a])) == 2 else None
    # 불량 재현율 95%·99% 임계값에서 정상 특이도 (= 자동 통과 가능한 정상 비율의 대략적 상한)
    for rec in (0.95, 0.99):
        t = np.quantile(s[y == 1], 1 - rec)
        out[f'spec_at_rec{int(rec*100)}'] = float((s[y == 0] < t).mean())
        out[f'thr_at_rec{int(rec*100)}'] = float(t)
    return out

def per_type_recall(df, col, thr):
    rows = []
    for t in ['일어섬', '쇼트', '냉납', '납금감/핀홀', '납볼', '미삽', '미납', '밀림']:
        d = df[df.defect_types.fillna('').str.split('|').apply(lambda x: t in x)]
        rows.append({'type': t, 'n': len(d), 'recall': float((d[col] >= thr).mean()) if len(d) else np.nan})
    return pd.DataFrame(rows)

SUMMARY = {'env': ENV}
for variant in ['multi', 'single']:
    w = RUN[variant] / 'weights' / 'best.pt'
    bm = box_metrics(w, variant)
    sc = image_scores(raw_candidates(w, variant))
    sc.to_csv(RESULTS_DIR / f'val_image_scores_{variant}.csv', index=False)
    im = {col: image_metrics(sc, col) for col in ['p_max', 'p_nor3']}
    per_type_recall(sc, 'p_max', im['p_max']['thr_at_rec95']).to_csv(RESULTS_DIR / f'val_type_recall_{variant}.csv', index=False)
    res = pd.read_csv(RUN[variant] / 'results.csv')
    res.columns = res.columns.str.strip()
    SUMMARY[variant] = {'box': bm, 'image': im, 'epochs_run': len(res),
                        'best_epoch': int(res['metrics/mAP50-95(B)'].idxmax()) + 1,
                        'done': json.loads((RUN[variant] / 'DONE.json').read_text())}
    shutil.copy(RUN[variant] / 'results.csv', RESULTS_DIR / f'train_results_{variant}.csv')
    print(variant, json.dumps(SUMMARY[variant], indent=1, default=float))
""")

md(r"""
## 5. 관문 1 판정 (설계 문서 3절 기준, 참고용 자동 계산)

최종 결정은 결과를 가져온 뒤 함께 검토한다.
""")
code(r"""
m_, s_ = SUMMARY['multi']['image'], SUMMARY['single']['image']
best_agg = max(['p_max', 'p_nor3'], key=lambda c: m_[c]['auprc'])
DECISION = {
    'aggregation': best_agg,
    'multi_vs_single': 'multi' if m_[best_agg]['auprc'] >= s_[best_agg]['auprc'] - 0.01 else 'single',
    'consider_yolo11m': m_[best_agg]['auroc'] < 0.95,
    'multi_auprc': m_[best_agg]['auprc'], 'single_auprc': s_[best_agg]['auprc'],
}
SUMMARY['decision_hint'] = DECISION
(RESULTS_DIR / 'summary.json').write_text(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=float))
print(json.dumps(DECISION, indent=1, default=float))
""")

md("## 6. 결과 묶기 → 이 zip을 내려받아 로컬 `outputs/gate1/`에 풀어 주세요")
code(r"""
for v in ['multi', 'single']:   # 학습 곡선 그림 등 (가중치는 제외: 용량)
    for f in ['results.png', 'confusion_matrix_normalized.png', 'args.yaml']:
        if (RUN[v] / f).exists():
            shutil.copy(RUN[v] / f, RESULTS_DIR / f'{v}_{f}')
zip_path = shutil.make_archive(str(RESULTS_DIR), 'zip', RESULTS_DIR)
print(zip_path)
!ls -la "{RESULTS_DIR}"
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
