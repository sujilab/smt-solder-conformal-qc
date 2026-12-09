"""4단계: 위험 모델, Mondrian conformal, 정책 비교, 반복 분할 검증, 조치 배정 (설계 8·9.5절, 8.4 규칙).

입력: outputs/stage3/features.parquet, q_bins.json
출력: outputs/stage4/
  risk_models.csv     위험 모델 계수·식별력
  policies.csv        test 정책 결과 (ρ, α, 모델, 구간 방식) — 전체
  policy_bins.csv     구간별 실측 미검률
  by_corruption.csv   손상 종류별 실측 미검률 (test ρ=30%)
  by_type.csv         불량 유형별 실측 미검률 (test)
  alpha_curve.csv     α–정상 자동 통과율 곡선 (test)
  resplit.csv         반복 분할 200회 요약,  resplit_paired.csv  짝지은 차이
  actions.csv         조치 배정 시뮬레이션
실행: python -m src.det.stage4
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.det import conformal as cf
from src.det import quality as ql
from src.det import reliability as rl

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "outputs" / "stage3"
OUT = ROOT / "outputs" / "stage4"
ALPHAS = [0.01, 0.02]
RHOS = [0.0, 0.3]
N_RESPLIT = 200
RECAPTURE_CAP, WORKER_CAP, SENSITIVITY = 0.05, 0.20, 0.95
TYPES = ["일어섬", "쇼트", "냉납", "납금감/핀홀", "납볼", "미삽", "미납", "밀림"]

FEATS = {
    "R1": ["lp", "q"],
    "R2-TTA": ["lp", "q", "u_tta_score", "u_tta_det"],
    "R2-ENS": ["lp", "q", "u_ens_score", "u_ens_det"],
    # 탐색적 추가 (사전 규칙 외, 2026-12-08): val 계수에서 u의 부호가 음수로 나와 p 수준에 따라 u의 효과가
    # 반대가 되는 문제를 확인 → logit p와 u의 상호작용 항을 넣은 변형. 보고서에 사후 분석으로 표시.
    "R2-TTA-int": ["lp", "q", "u_tta_score", "u_tta_det", "lpxu_tta", "lpxdet_tta"],
    "R2-ENS-int": ["lp", "q", "u_ens_score", "u_ens_det", "lpxu_ens", "lpxdet_ens"],
}


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e3, max_iter=2000))


class RiskModels:
    """val로 학습해 고정. risk(df) → {모델명: 위험 점수}."""

    def fit(self, val0, val30):
        self.m = {
            "R0": rl.Platt().fit(val0.p_raw.values, val0.label.values),
            "R0-mix": rl.Platt().fit(val30.p_raw.values, val30.label.values),
            "R0-ENS": rl.Platt().fit(val0.p_ens_mean.values, val0.label.values),
        }
        for name, cols in FEATS.items():
            self.m[name] = lr().fit(val30[cols].values, val30.label.values)
        return self

    def risk(self, d) -> dict:
        out = {"R0": self.m["R0"].predict(d.p_raw.values), "R0-mix": self.m["R0-mix"].predict(d.p_raw.values),
               "R0-ENS": self.m["R0-ENS"].predict(d.p_ens_mean.values)}
        for name, cols in FEATS.items():
            out[name] = self.m[name].predict_proba(d[cols].values)[:, 1]
        return out


MODELS = ["R0", "R0-mix", "R1", "R2-TTA", "R2-ENS", "R0-ENS", "R2-TTA-int", "R2-ENS-int"]
SCHEMES = ["global", "mondrian"]


def groups(d, scheme):
    return d["bin"].values if scheme == "mondrian" else np.zeros(len(d), int)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feat = pd.read_parquet(S3 / "features.parquet")
    qb = json.loads((S3 / "q_bins.json").read_text())
    feat["lp"] = rl.logit(feat.p_raw.values)
    for s in ["tta", "ens"]:
        feat[f"lpxu_{s}"] = feat.lp * feat[f"u_{s}_score"]
        feat[f"lpxdet_{s}"] = feat.lp * feat[f"u_{s}_det"]
    mapping = np.array(qb["merge_mapping"])
    feat["bin"] = mapping[ql.assign_bins(feat.q.values, qb["edges"])]
    n_bins = int(mapping.max()) + 1

    def mixed(split, rho):
        stems = sorted(feat.loc[feat.split == split, "stem"].unique())
        return feat.merge(rl.mix_assignment(stems, rho), on=rl.KEY).reset_index(drop=True)

    mix = {(sp, r): mixed(sp, r) for sp in ["val", "conf", "test"] for r in RHOS}
    rm = RiskModels().fit(mix[("val", 0.0)], mix[("val", 0.3)])
    risk = {k: rm.risk(d) for k, d in mix.items()}
    orig = feat[feat.corruption == "none"].set_index("stem")
    orig_risk = pd.DataFrame(rm.risk(orig.reset_index()), index=orig.index)

    # ── 위험 모델 식별력 ──
    rows = []
    for name in MODELS:
        row = {"model": name}
        for (sp, r), d in mix.items():
            row[f"auroc_{sp}_rho{int(r * 100)}"] = float(roc_auc_score(d.label, risk[(sp, r)][name]))
        rows.append(row)
    for name, cols in FEATS.items():
        coef = rm.m[name][-1].coef_[0]
        rows.append({"model": name + " coef(std)", **{c: float(v) for c, v in zip(cols, coef)}})
    pd.DataFrame(rows).to_csv(OUT / "risk_models.csv", index=False)

    # ── test 정책 평가 ──
    pol, pbin, bycor, bytype, acts = [], [], [], [], []
    g_model = lr().fit(mix[("val", 0.3)][["q", "u_tta_score", "lp"]].values,
                       (mix[("val", 0.3)].corruption != "none").astype(int).values)
    for r in RHOS:
        c, t = mix[("conf", r)], mix[("test", r)]
        yc, yt = c.label.values, t.label.values
        for name in MODELS:
            for scheme in SCHEMES:
                gc, gt = groups(c, scheme), groups(t, scheme)
                nb = n_bins if scheme == "mondrian" else 1
                for a in ALPHAS:
                    tau = cf.thresholds(risk[("conf", r)][name], yc, gc, a, nb)
                    passed = cf.auto_pass(risk[("test", r)][name], gt, tau)
                    ev = cf.evaluate(passed, yt)
                    key = {"rho": r, "alpha": a, "model": name, "scheme": scheme}
                    pol.append({**key, **ev, "tau": json.dumps([round(float(x), 6) for x in tau]),
                                "pass_defect_rate_orig": cf.pass_set_defect_rate(ev["miss_rate"], ev["normal_pass_rate"], yt.mean()),
                                "pass_defect_rate_5pct": cf.pass_set_defect_rate(ev["miss_rate"], ev["normal_pass_rate"], 0.05)})
                    for b in range(n_bins):
                        m = t["bin"].values == b
                        pbin.append({**key, "bin": b, **cf.evaluate(passed[m], yt[m])})
                    if scheme == "mondrian":
                        for cor, gg in t.groupby("corruption"):
                            pbin_m = passed[gg.index]
                            bycor.append({**key, "corruption": cor, **cf.evaluate(pbin_m, yt[gg.index])})
                        for ty in TYPES:
                            m = t.defect_types.fillna("").str.split("|").apply(lambda x: ty in x).values
                            bytype.append({**key, "type": ty, **cf.evaluate(passed[m], yt[m])})
                        # 조치 배정
                        o = orig_risk.loc[t.stem, name].values
                        ob = mapping[ql.assign_bins(orig.loc[t.stem, "q"].values, qb["edges"])]
                        rec_pass = o < tau[ob]
                        gs = g_model.predict_proba(t[["q", "u_tta_score", "lp"]].values)[:, 1]
                        acts.append({**key, **cf.simulate_actions(t, passed, risk[("test", r)][name], gs, rec_pass,
                                                                  RECAPTURE_CAP, WORKER_CAP, SENSITIVITY)})
    pd.DataFrame(pol).to_csv(OUT / "policies.csv", index=False)
    pd.DataFrame(pbin).to_csv(OUT / "policy_bins.csv", index=False)
    pd.DataFrame(bycor).to_csv(OUT / "by_corruption.csv", index=False)
    pd.DataFrame(bytype).to_csv(OUT / "by_type.csv", index=False)
    pd.DataFrame(acts).to_csv(OUT / "actions.csv", index=False)

    # ── α 곡선 (test) ──
    rows = []
    for r in RHOS:
        c, t = mix[("conf", r)], mix[("test", r)]
        for name in MODELS:
            for scheme in SCHEMES:
                nb = n_bins if scheme == "mondrian" else 1
                for a in np.round(np.arange(0.005, 0.0501, 0.0025), 4):
                    tau = cf.thresholds(risk[("conf", r)][name], c.label.values, groups(c, scheme), a, nb)
                    ev = cf.evaluate(cf.auto_pass(risk[("test", r)][name], groups(t, scheme), tau), t.label.values)
                    rows.append({"rho": r, "model": name, "scheme": scheme, "alpha": a, **ev})
    pd.DataFrame(rows).to_csv(OUT / "alpha_curve.csv", index=False)

    # ── 반복 분할 (conf ∪ test) ──
    rows = []
    for r in RHOS:
        pool = pd.concat([mix[("conf", r)], mix[("test", r)]], ignore_index=True)
        prisk = {n: np.concatenate([risk[("conf", r)][n], risk[("test", r)][n]]) for n in MODELS}
        y, n_conf = pool.label.values, len(mix[("conf", r)])
        rng = np.random.default_rng(2026)
        for i in range(N_RESPLIT):
            perm = rng.permutation(len(pool))
            ci, ti = perm[:n_conf], perm[n_conf:]
            for name in MODELS:
                for scheme in SCHEMES:
                    g = groups(pool, scheme)
                    nb = n_bins if scheme == "mondrian" else 1
                    for a in ALPHAS:
                        tau = cf.thresholds(prisk[name][ci], y[ci], g[ci], a, nb)
                        passed = cf.auto_pass(prisk[name][ti], g[ti], tau)
                        row = {"rho": r, "split_id": i, "alpha": a, "model": name, "scheme": scheme,
                               **cf.evaluate(passed, y[ti])}
                        qbin = pool["bin"].values[ti]   # 정책과 무관하게 실제 q 구간별 미검률
                        for b in range(n_bins):
                            m = (qbin == b) & (y[ti] == 1)
                            row[f"miss_bin{b}"] = float(passed[m].mean()) if m.any() else np.nan
                        rows.append(row)
    rs = pd.DataFrame(rows)
    rs.to_parquet(OUT / "resplit_raw.parquet", index=False)
    agg = rs.groupby(["rho", "alpha", "model", "scheme"]).agg(
        miss_mean=("miss_rate", "mean"), miss_p95=("miss_rate", lambda x: x.quantile(0.95)),
        frac_over_alpha=("miss_rate", "size"),
        npr_mean=("normal_pass_rate", "mean"), npr_lo=("normal_pass_rate", lambda x: x.quantile(0.025)),
        npr_hi=("normal_pass_rate", lambda x: x.quantile(0.975)),
        **{f"miss_bin{b}_mean": (f"miss_bin{b}", "mean") for b in range(n_bins)}).reset_index()
    over = rs.assign(over=rs.miss_rate > rs.alpha).groupby(["rho", "alpha", "model", "scheme"]).over.mean().values
    agg["frac_over_alpha"] = over
    agg.to_csv(OUT / "resplit.csv", index=False)
    # 짝지은 차이: Mondrian 기준 R0 대비, Mondrian vs global (같은 모델)
    piv = rs.pivot_table(index=["rho", "alpha", "split_id"], columns=["model", "scheme"], values="normal_pass_rate")
    rows = []
    comps = [(("R1", "mondrian"), ("R0", "mondrian")), (("R2-TTA", "mondrian"), ("R0", "mondrian")),
             (("R2-ENS", "mondrian"), ("R0", "mondrian")), (("R0-ENS", "mondrian"), ("R0", "mondrian")),
             (("R2-TTA", "mondrian"), ("R1", "mondrian")), (("R2-ENS", "mondrian"), ("R0-ENS", "mondrian")),
             (("R0-mix", "mondrian"), ("R0", "mondrian")), (("R2-TTA", "mondrian"), ("R0-mix", "mondrian")),
             (("R0", "mondrian"), ("R0", "global")), (("R2-TTA", "mondrian"), ("R2-TTA", "global")),
             (("R2-TTA-int", "mondrian"), ("R0", "mondrian")), (("R2-ENS-int", "mondrian"), ("R0", "mondrian")),
             (("R2-TTA-int", "mondrian"), ("R0-ENS", "mondrian"))]
    for (rho, a), g in piv.groupby(level=[0, 1]):
        for A, B in comps:
            dlt = g[A] - g[B]
            rows.append({"rho": rho, "alpha": a, "compare": f"{A[0]}/{A[1]} - {B[0]}/{B[1]}",
                         "diff_mean": float(dlt.mean()), "lo": float(dlt.quantile(0.025)), "hi": float(dlt.quantile(0.975))})
    pd.DataFrame(rows).to_csv(OUT / "resplit_paired.csv", index=False)
    print("done", OUT)


if __name__ == "__main__":
    main()
