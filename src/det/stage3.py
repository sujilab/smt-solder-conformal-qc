"""3단계: p 보정, q 모델·구간, u 정의 선택, 오류 식별력 (설계 문서 5·6·7절, 7.4 규칙).

입력: outputs/raw/scores/*.parquet (Colab 02), outputs/stage3/quality_metrics.parquet (run_quality)
출력: outputs/stage3/
  features.parquet      (stem, corruption, level)별 p_raw, p_ens_mean, q, u 전부 — 4단계 입력
  calibration.csv       보정 전후 ECE·Brier
  q_model.csv           q 로지스틱 회귀 계수
  q_detect.csv          손상 종류·단계별 q의 손상 식별 AUROC
  q_bins.json           구간 경계·병합 결과
  q_bin_counts.csv      분할·ρ·구간별 이미지·불량 수, 업체 구성
  u_select.csv          u_score 후보 비교 (val 혼입)
  error_auroc.csv       u·q의 오류 식별 AUROC (val·test × ρ)
실행: python -m src.det.stage3
"""
from __future__ import annotations

import glob
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.det import quality as ql
from src.det import reliability as rl
from src.det.corrupt import DESIGN

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "outputs" / "raw"
OUT = ROOT / "outputs" / "stage3"
RHOS = [0.0, 0.3]
MIN_N_ALPHA1 = 99


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def load():
    meta = pd.read_csv(zipfile.ZipFile(ROOT / "outputs" / "yolo_export" / "smt_yolo.zip").open("smt_yolo/meta.csv"))
    scores = pd.concat([pd.read_parquet(f) for f in glob.glob(str(RAW / "scores" / "*.parquet"))], ignore_index=True)
    qm = pd.read_parquet(OUT / "quality_metrics.parquet")
    t_op = json.loads((RAW / "levels.json").read_text())["t_op_val_rec95"]
    return meta, scores, qm, t_op


def mixed(df, split, rho):
    stems = sorted(df.loc[df.split == split, "stem"].unique())
    return df.merge(rl.mix_assignment(stems, rho), on=rl.KEY)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, scores, qm, t_op = load()

    # ── 특징 테이블 ──
    feat = rl.base_table(scores)
    for src in ["tta", "ens"]:
        feat = feat.merge(rl.uncertainty(scores, t_op, src), on=rl.KEY)
    feat = feat.merge(qm.drop(columns=["split", "s"]), on=rl.KEY)
    feat = feat.merge(meta[["stem", "label", "vendor", "defect_types"]], on="stem")
    feat["pred"] = (feat.p_raw >= t_op).astype(int)
    feat["err"] = (feat.pred != feat.label).astype(int)
    feat["fn"] = ((feat.pred == 0) & (feat.label == 1)).astype(int)
    assert len(feat) == len(qm) == 5235 * 16, len(feat)

    # ── q 모델 (val 원본 vs val 설계용 손상) ──
    val = feat[feat.split == "val"]
    ref_b = float(val.loc[val.corruption == "none", "brightness"].median())
    feat = ql.add_features(feat, ref_b)
    val = feat[feat.split == "val"]
    tr = val[val.corruption.isin(["none"] + DESIGN)]
    qmodel = ql.fit_q(tr, (tr.corruption != "none").astype(int).values)
    feat["q"] = ql.predict_q(qmodel, feat)
    coef = qmodel[-1].coef_[0]
    pd.DataFrame({"feature": ql.Q_FEATURES, "coef_std": coef}).to_csv(OUT / "q_model.csv", index=False)

    rows = []
    for split in ["val", "conf", "test"]:
        d = feat[feat.split == split]
        base = d[d.corruption == "none"]
        for (c, lvl), g in d[d.corruption != "none"].groupby(["corruption", "level"]):
            both = pd.concat([base, g])
            rows.append({"split": split, "corruption": c, "level": lvl, "design": c in DESIGN,
                         "q_auroc": auc((both.corruption != "none").astype(int), both.q),
                         "q_mean": float(g.q.mean())})
        rows.append({"split": split, "corruption": "none", "level": 0, "design": None,
                     "q_auroc": np.nan, "q_mean": float(base.q.mean())})
    pd.DataFrame(rows).to_csv(OUT / "q_detect.csv", index=False)

    # ── 혼입 데이터와 q 구간 ──
    mix = {(sp, r): mixed(feat, sp, r) for sp in ["val", "conf", "test"] for r in RHOS}
    edges = ql.bin_edges(mix[("val", 0.3)].q.values)
    for d in mix.values():
        d["bin_raw"] = ql.assign_bins(d.q.values, edges)
    conf30 = mix[("conf", 0.3)]
    n_def = [int(((conf30.bin_raw == b) & (conf30.label == 1)).sum()) for b in range(3)]
    mapping = ql.merge_small_bins(n_def, MIN_N_ALPHA1)
    for d in mix.values():
        d["bin"] = np.array(mapping)[d.bin_raw.values]
    (OUT / "q_bins.json").write_text(json.dumps({
        "edges": edges, "quantiles": list(ql.BIN_QUANTILES), "conf_rho30_defects_per_raw_bin": n_def,
        "min_n": MIN_N_ALPHA1, "merge_mapping": mapping, "ref_brightness": ref_b}, indent=1))
    rows = []
    for (sp, r), d in mix.items():
        for b, g in d.groupby("bin"):
            rows.append({"split": sp, "rho": r, "bin": b, "n": len(g), "n_defect": int(g.label.sum()),
                         "n_corrupted": int((g.corruption != "none").sum()),
                         "vendor_A_frac": float((g.vendor == "A").mean()),
                         "err_rate": float(g.err.mean()), "fn_rate_defects": float(g[g.label == 1].fn.mean())})
    pd.DataFrame(rows).to_csv(OUT / "q_bin_counts.csv", index=False)

    # ── p 보정 (val 원본) ──
    v0 = mix[("val", 0.0)]
    platt = rl.Platt().fit(v0.p_raw.values, v0.label.values)
    iso = rl.Isotonic().fit(v0.p_raw.values, v0.label.values)
    platt_ens = rl.Platt().fit(v0.p_ens_mean.values, v0.label.values)
    feat["p"] = platt.predict(feat.p_raw.values)
    feat["p_ens"] = platt_ens.predict(feat.p_ens_mean.values)
    rows = []
    for (sp, r), d in mix.items():
        y = d.label.values
        for name, p in [("raw", d.p_raw.values), ("platt", platt.predict(d.p_raw.values)),
                        ("isotonic", iso.predict(d.p_raw.values))]:
            rows.append({"split": sp, "rho": r, "method": name, "ece": rl.ece(p, y), "brier": rl.brier(p, y)})
    pd.DataFrame(rows).to_csv(OUT / "calibration.csv", index=False)

    # ── u_score 선택 (val 혼입 ρ=30%) ──
    v30 = mix[("val", 0.3)]
    rows = [{"variant": n, "auroc_tta": auc(v30.err, v30[f"u_tta_{n}"]), "auroc_ens": auc(v30.err, v30[f"u_ens_{n}"])}
            for n in rl.U_SCORE_VARIANTS]
    sel = pd.DataFrame(rows)
    sel["mean"] = sel[["auroc_tta", "auroc_ens"]].mean(axis=1)
    sel.to_csv(OUT / "u_select.csv", index=False)
    best = sel.sort_values("mean", ascending=False).variant.iloc[0]
    for s in ["tta", "ens"]:
        feat[f"u_{s}_score"] = feat[f"u_{s}_{best}"]

    # ── 오류 식별 AUROC ──
    cols = ["u_tta_score", "u_tta_det", "u_ens_score", "u_ens_det", "q"]
    keep = feat.set_index(rl.KEY)[["u_tta_score", "u_ens_score"]]   # 혼입 테이블은 선택 전에 만들어졌으므로 붙인다
    rows = []
    for (sp, r), d in mix.items():
        if sp == "conf":
            continue
        d = d.join(keep, on=rl.KEY)
        dd = d[d.label == 1]
        for c in cols:
            rows.append({"split": sp, "rho": r, "measure": c, "n_err": int(d.err.sum()),
                         "auroc_err": auc(d.err, d[c]), "n_fn": int(dd.fn.sum()), "auroc_fn": auc(dd.fn, dd[c])})
    pd.DataFrame(rows).to_csv(OUT / "error_auroc.csv", index=False)

    feat.to_parquet(OUT / "features.parquet", index=False)
    (OUT / "stage3_summary.json").write_text(json.dumps({
        "t_op": t_op, "u_score_variant": best, "q_edges": edges, "bin_mapping": mapping,
        "platt": {"coef": float(platt.m.coef_[0, 0]), "intercept": float(platt.m.intercept_[0])}}, indent=1))
    print("u_score =", best, "| q edges", np.round(edges, 4), "| conf ρ30 defects/bin", n_def, "→", mapping)


if __name__ == "__main__":
    main()
